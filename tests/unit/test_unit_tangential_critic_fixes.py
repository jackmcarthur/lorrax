"""Regression tests for Final Gate 3 Adversarial Diff Audit tangential GW fixes.

Covers all 4 audit findings:
- P0-2: Exact ``q_norm2 = ||Q_j||_2^2`` threading into ``density_gram=True`` across all 4
  TRS-even routes (local, face non-compact, face compact complex, face compact real_paired),
  ``_reduce_even_local_batch``, explicit & implicit ``H``, and ``"conj_q"`` / ``"output"`` /
  mixed ``conj_q_mask``.
- P1-2: Explicit ``(W^T == W, dW^T == dW)`` transpose-symmetry certification before
  ``act_pair_sym()`` and safe per-parent ``symmetric_complex`` sequence/ndarray handling
  (zero fabrication on asymmetric ``W`` or ``dW``, zero ``ValueError`` / silent corruption
  on ``[True, False]`` or ``np.array([True, False])``) on both ``face`` and ``batch`` layouts.
- P1-3: ``prepare_real_paired_face_round`` extent invariants: no upward expansion past
  ``capacity`` when ``selected <= capacity < column_extent(selected)`` and no downward clamp
  when grow-only ``min_extent > capacity`` (with live sentinel-column packing & reduction).
- P2-1: ``_precompile_face_reduce_ahead(..., real_paired=True)`` precompiles only the
  matching ``float64`` ``real_paired`` Stage-1 and ``pack_panels`` (paired widths, ``pairs=1``)
  executables with zero wasted ``complex128`` compiles.
"""
from __future__ import annotations

from concurrent.futures import Future
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Need 4 JAX host devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _synthetic_trim_system(b_dim: int = 2, n_out: int = 16, k_true: int = 6, seed: int = 20261229):
    """Build a strictly real-residue TRS-even TRIM pole system with non-orthogonal modes."""
    rng = np.random.default_rng(seed)
    poles_true = np.geomspace(0.4, 3.0, k_true)
    # Non-orthogonal residues with varied strengths so Im(G_ij conj(H_ij)) != 0 and
    # singular values span a wide dynamic range (exposing q_norm2=None corruption!).
    weights = np.geomspace(1.0, 0.3, k_true)
    b_true = (rng.standard_normal((b_dim, n_out, k_true)) / np.sqrt(n_out)) * weights[None, None, :]

    def eval_w(s_val: complex):
        inv1 = 1.0 / (s_val - poles_true)
        inv2 = -inv1 * inv1
        w = np.einsum("bik,k,bjk->bij", b_true, inv1, b_true)
        dw = np.einsum("bik,k,bjk->bij", b_true, inv2, b_true)
        return w.astype(np.complex128), dw.astype(np.complex128)

    m1 = (0.5 * np.einsum("bik,bjk->bij", b_true, b_true)).astype(np.complex128)
    m3 = (0.5 * np.einsum("bik,k,bjk->bij", b_true, poles_true, b_true)).astype(np.complex128)
    return b_true, poles_true, eval_w, m1, m3


def _build_trim_states(eval_w, m1, m3, *, b_dim: int, n_out: int, conj_modes: list[str]):
    """Construct complex states for ``conj_modes`` per parent (``'conj_q'`` or ``'output'``)."""
    s_l0 = (0.85 + 0.35j) ** 2
    s_l1 = (0.60 + 0.55j) ** 2
    s_im0 = -0.30 + 0.0j
    s_im1 = -1.50 + 0.0j

    w_l0, dw_l0 = eval_w(s_l0)
    w_l1, dw_l1 = eval_w(s_l1)
    w_im0, dw_im0 = eval_w(s_im0)
    w_im1, dw_im1 = eval_w(s_im1)

    def _svd_v(w_arr, r):
        out = np.empty((b_dim, n_out, r), dtype=np.complex128)
        for bi in range(b_dim):
            _, _, vh = np.linalg.svd(w_arr[bi])
            out[bi] = vh[:r].conj().T
        return out

    def _eigh_top(m_arr, r):
        out = np.empty((b_dim, n_out, r), dtype=np.float64)
        for bi in range(b_dim):
            _, vec = np.linalg.eigh(m_arr[bi].real)
            out[bi] = vec[:, -r:]
        return out

    q_l0 = _svd_v(w_l0, 4)
    q_l1 = _svd_v(w_l1, 2)
    q_im0 = _eigh_top(-w_im0, 4)
    q_im1 = _eigh_top(-w_im1, 2)
    qi = _eigh_top(m1, 4)

    def _pair_states(s_val, w_arr, dw_arr, q_pos):
        o0 = np.einsum("bij,bjr->bir", w_arr, q_pos)
        d0 = np.einsum("bij,bjr->bir", dw_arr, q_pos)
        q1 = np.empty_like(q_pos)
        o1 = np.empty_like(o0)
        d1 = np.empty_like(d0)
        for bi, mode in enumerate(conj_modes):
            if mode == "conj_q":
                q1[bi] = q_pos[bi].conj()
                o1[bi] = o0[bi].conj()
                d1[bi] = d0[bi].conj()
            elif mode == "output":
                q1[bi] = o0[bi]
                o1[bi] = w_arr[bi].conj().T @ o0[bi]
                d1[bi] = dw_arr[bi].conj().T @ o0[bi]
            else:
                raise ValueError(mode)
        return (s_val, q_pos, o0, d0), (s_val.conjugate(), q1, o1, d1)

    st_l0_p, st_l0_c = _pair_states(s_l0, w_l0, dw_l0, q_l0)
    st_l1_p, st_l1_c = _pair_states(s_l1, w_l1, dw_l1, q_l1)

    def _real_state(s_val, w_arr, dw_arr, q_r):
        q_c = q_r.astype(np.complex128)
        o_c = np.einsum("bij,bjr->bir", w_arr, q_c)
        d_c = np.einsum("bij,bjr->bir", dw_arr, q_c)
        return (s_val, q_c, o_c, d_c)

    st_im0 = _real_state(s_im0, w_im0, dw_im0, q_im0)
    st_im1 = _real_state(s_im1, w_im1, dw_im1, q_im1)

    qi_c = qi.astype(np.complex128)
    m1qi_c = np.einsum("bij,bjr->bir", m1, qi_c)
    m3qi_c = np.einsum("bij,bjr->bir", m3, qi_c)
    states = [st_l0_p, st_l0_c, st_l1_p, st_l1_c, st_im0, st_im1]
    infinity = (qi_c, m1qi_c, m3qi_c)
    counts = np.broadcast_to(np.array([[4, 4, 2, 2, 4, 2]], dtype=np.int64), (b_dim, 6)).copy()
    return states, infinity, counts


# ===========================================================================
# P0-2: density_gram=True q_norm2 exact parity across all 4 TRS-even routes
# ===========================================================================


def test_p0_2_density_gram_q_norm2_all_four_routes_and_mixed_mask():
    """Exact (< 1e-13) density_gram parity across local, face non-compact, face compact
    complex, face compact real_paired, and _reduce_even_local_batch under conj_q, output,
    and mixed conj_q_mask."""
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_constructor import (
        _face_reduce_even_compact,
        prepare_real_paired_face_round,
    )
    from gw.tangential_execution import face_reduce_decoupled
    from gw.tangential_local import reduce_round, round_tables
    from gw.tangential_pencil import assemble_tangential_pencil, col_norm2
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import (
        _density_gram_scale,
        _local_matmul,
        even_density_gram_weights,
        even_members,
        reduce_tangential_pencil,
    )

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    put_f = lambda a: jax.device_put(jnp.asarray(a, jnp.complex128), face_sh)
    put_b = lambda a: jax.device_put(jnp.asarray(a, jnp.complex128), batch_sh)

    b_dim, n_out, k_true = 4, 16, 6
    _, _, eval_w, m1, m3 = _synthetic_trim_system(b_dim=b_dim, n_out=n_out, k_true=k_true)

    states_out, inf_out, counts = _build_trim_states(
        eval_w, m1, m3, b_dim=b_dim, n_out=n_out, conj_modes=["output"] * b_dim,
    )
    states_cq, inf_cq, _ = _build_trim_states(
        eval_w, m1, m3, b_dim=b_dim, n_out=n_out, conj_modes=["conj_q"] * b_dim,
    )
    states_mix, inf_mix, _ = _build_trim_states(
        eval_w, m1, m3, b_dim=b_dim, n_out=n_out, conj_modes=["conj_q", "output", "conj_q", "output"],
    )

    # Pad state 5 (im1, width 2) to width 4 so finite capacity = 4+4+2+2+4+4 = 20 (multiple of 4).
    def _pad_state_list(st_list):
        out = []
        for idx, (s_v, q, o, d) in enumerate(st_list):
            if idx == 5:
                pad_spec = ((0, 0), (0, 0), (0, 2))
                out.append((s_v, np.pad(q, pad_spec), np.pad(o, pad_spec), np.pad(d, pad_spec)))
            else:
                out.append((s_v, q, o, d))
        return out

    states_out_p = _pad_state_list(states_out)
    states_cq_p = _pad_state_list(states_cq)
    states_mix_p = _pad_state_list(states_mix)
    widths = [4, 4, 2, 2, 4, 4]
    col_ext = lambda w: max(2, int(-(-int(w) // 2) * 2))

    # 1. Direct equation checks: explicit H, implicit H (h_meta["q_norm2"] auto-populated
    #    AND fallback from h["q_f"]), weights, scales, and negative control with q_norm2=None.
    def _concat_local(st_list, inf_tuple):
        q_all = jnp.concatenate([jnp.asarray(st[1]) for st in st_list], axis=-1)
        o_all = jnp.concatenate([jnp.asarray(st[2]) for st in st_list], axis=-1)
        d_all = jnp.concatenate([jnp.asarray(st[3]) for st in st_list], axis=-1)
        pts_all = jnp.concatenate(
            [jnp.broadcast_to(jnp.asarray(st[0], jnp.complex128), (b_dim, st[1].shape[-1])) for st in st_list],
            axis=-1,
        )
        n_fin = int(q_all.shape[-1])
        r_inf = int(inf_tuple[0].shape[-1])
        live_f = jnp.ones((b_dim, n_fin), dtype=bool)
        # Last 2 columns of padded im1 (columns 18, 19) are inert.
        live_f = live_f.at[:, 18:20].set(False)
        act = jnp.concatenate((live_f, jnp.ones((b_dim, r_inf), dtype=bool)), axis=-1)
        inf_j = tuple(jnp.asarray(a, jnp.complex128) for a in inf_tuple)
        return q_all, o_all, d_all, pts_all, act, inf_j

    q_out, o_out, d_out, pts_all, act_all, inf_j = _concat_local(states_out_p, inf_out)
    q_cq, o_cq, d_cq, _, _, _ = _concat_local(states_cq_p, inf_cq)
    q_mix, o_mix, d_mix, _, _, _ = _concat_local(states_mix_p, inf_mix)

    qn2_out = col_norm2(q_out)
    qn2_cq = col_norm2(q_cq)
    qn2_mix = col_norm2(q_mix)

    # Weights check: w_conj_q / w_output == qn2_output on negative-imag conjugate columns.
    w_out = even_density_gram_weights(pts_all, (o_out, inf_j[1]), act_all, q_norm2=qn2_out)
    w_cq = even_density_gram_weights(pts_all, (o_cq, inf_j[1]), act_all, q_norm2=qn2_cq)
    w_mix = even_density_gram_weights(pts_all, (o_mix, inf_j[1]), act_all, q_norm2=qn2_mix)
    neg_mask = (np.asarray(pts_all.imag) < 0) & np.asarray(act_all[:, :20])
    np.testing.assert_allclose(
        np.asarray(w_cq)[neg_mask],
        np.asarray(w_out * qn2_out)[neg_mask],
        rtol=1e-14, atol=1e-14,
    )
    np.testing.assert_allclose(np.asarray(w_mix)[0], np.asarray(w_cq)[0], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(w_mix)[1], np.asarray(w_out)[1], rtol=1e-14, atol=1e-14)

    # Explicit H vs implicit H (auto h_meta["q_norm2"] and fallback from q_f)
    g_out, h_out, o_f_out = assemble_tangential_pencil([(pts_all, q_out, o_out, d_out)], inf_j, matmul=_local_matmul)
    g_cq, h_cq, o_f_cq = assemble_tangential_pencil([(pts_all, q_cq, o_cq, d_cq)], inf_j, matmul=_local_matmul)
    g_cq_i, h_cq_i, o_f_cq_i = assemble_tangential_pencil(
        [(pts_all, q_cq, o_cq, d_cq)], inf_j, matmul=_local_matmul, need_h=False, phase_weights=w_cq,
    )
    assert "q_norm2" in h_cq_i, "_finalize_even_pencil must populate h_meta['q_norm2']"
    np.testing.assert_allclose(np.asarray(h_cq_i["q_norm2"]), np.asarray(qn2_cq), rtol=1e-14, atol=1e-14)

    r_out = dict(points=pts_all, derivative_norm=jnp.linalg.norm(d_out, axis=-2), rows=n_out, q_norm2=qn2_out)
    r_cq = dict(points=pts_all, derivative_norm=jnp.linalg.norm(d_cq, axis=-2), rows=n_out, q_norm2=qn2_cq)
    st_out = even_members((g_out, h_out, o_f_out), act_all, rounding=r_out, density_gram=True)
    st_cq_exp = even_members((g_cq, h_cq, o_f_cq), act_all, rounding=r_cq, density_gram=True)
    st_cq_imp = even_members((g_cq_i, h_cq_i, o_f_cq_i), act_all, rounding=r_cq, density_gram=True)
    h_cq_no_key = {k: v for k, v in h_cq_i.items() if k != "q_norm2"}
    st_cq_fb = even_members((g_cq_i, h_cq_no_key, o_f_cq_i), act_all, rounding=r_cq, density_gram=True)

    # Scale invariance: scale * sqrt(q_norm2) matches < 1e-13 across explicit/implicit/output/conj_q!
    qn2_out_full = jnp.pad(qn2_out, ((0, 0), (0, 4)), constant_values=1.0)
    qn2_cq_full = jnp.pad(qn2_cq, ((0, 0), (0, 4)), constant_values=1.0)
    sc_out_norm = np.asarray(st_out["scale"] * jnp.sqrt(qn2_out_full))
    for st_cand in (st_cq_exp, st_cq_imp, st_cq_fb):
        np.testing.assert_allclose(
            np.asarray(st_cand["scale"] * jnp.sqrt(qn2_cq_full)),
            sc_out_norm, rtol=1e-13, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(st_cand["scale"]), np.asarray(st_cq_exp["scale"]), rtol=1e-13, atol=1e-13,
        )

    # Negative control: legacy q_norm2=None on conj_q states corrupts scale badly (> 1e-2 error!).
    diag_cq = jnp.real(jnp.diagonal(g_cq, axis1=-2, axis2=-1))
    onorm_cq = jnp.linalg.norm(o_f_cq, axis=-2)
    sc_legacy_bug = np.asarray(_density_gram_scale(g_cq, h_cq, diag_cq, onorm_cq, pts_all, act_all, q_norm2=None))
    sc_fixed = np.asarray(st_cq_exp["scale"])
    bug_err = np.nanmax(np.abs(sc_legacy_bug - sc_fixed)) / np.max(np.abs(sc_fixed))
    assert not np.all(np.isfinite(sc_legacy_bug)) or bug_err > 1e-2, (
        f"Negative control did not diverge enough under legacy q_norm2=None (err={bug_err})"
    )

    # Also test _reduce_even_local_batch via reduce_tangential_pencil on face layout!
    side_all = int(act_all.shape[-1])
    plan_lb = _local_eigenplan(mesh, side_all)
    m_lb_cq, diag_lb_cq, _ = reduce_tangential_pencil(
        (put_f(g_cq), put_f(h_cq), put_f(o_f_cq)),
        act_all, eigh=plan_lb.batched, matmul=_local_matmul,
        gates=gates, rounding=r_cq, matrix_sharding=face_sh, density_gram=True,
    )
    assert bool(np.all(np.asarray(jax.device_get(diag_lb_cq["gram_valid"]))))

    # 2. All 4 production routes on 2x2 mesh under conj_q, output, and mixed conj_q_mask!
    tables_c = round_tables(
        counts, widths, [st[0] for st in states_cq_p], [4] * b_dim, 4,
        column_extent=col_ext, ordered=False, odd_moments=False, min_extent=20,
    )
    side = int(tables_c["active"].shape[-1])
    plan_side = _local_eigenplan(mesh, side)

    def _run_local(st_list, inf_t):
        st_b = [(st[0], put_b(st[1]), put_b(st[2]), put_b(st[3])) for st in st_list]
        inf_b = tuple(put_b(a) for a in inf_t)
        model, _, _, diags = reduce_round(
            st_b, inf_b, tables_c, real=b_dim, mesh_xy=mesh,
            native_eigh=plan_side.native_fn, ordered=False, odd_moments=False,
            keep_budget=None, density_gram=True, all_live=True,
        )
        assert bool(np.all(np.asarray(jax.device_get(diags[0]["gram_valid"]))))
        return model

    def _run_face_noncompact(st_list, inf_t):
        st_f = [(st[0], put_f(st[1]), put_f(st[2]), put_f(st[3])) for st in st_list]
        inf_f = tuple(put_f(a) for a in inf_t)
        model, _, _, diags = face_reduce_decoupled(
            st_f, inf_f, tables_c, mesh=mesh, eigh_plans=(plan_side, plan_side),
            width=b_dim, ordered=False, odd_moments=False, keep_budget=None,
            density_gram=True, consume_states=True,
        )
        assert bool(np.all(np.asarray(jax.device_get(diags[0]["gram_valid"]))))
        return model

    def _run_face_compact_complex(st_list, inf_t):
        st_f = [(st[0], put_f(st[1]), put_f(st[2]), put_f(st[3])) for st in st_list]
        inf_f = tuple(put_f(a) for a in inf_t)
        model, _, _, diags, _, _ = _face_reduce_even_compact(
            st_f, inf_f, tables_c, mesh=mesh, eigh_plans=(plan_side, plan_side),
            width=b_dim, keep_budget=None, density_gram=True, consume_states=True,
            resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None),
            min_side=0, real_paired=False,
        )
        assert bool(np.all(np.asarray(jax.device_get(diags[0]["gram_valid"]))))
        return model

    def _run_face_compact_real_paired(st_list, inf_t):
        st_f = [(st[0], put_f(st[1]), put_f(st[2]), put_f(st[3])) for st in st_list]
        inf_f = tuple(put_f(a) for a in inf_t)
        st_r, inf_r, tab_r = prepare_real_paired_face_round(
            st_f, inf_f, counts, widths, [4] * b_dim, 4,
            mesh=mesh, column_extent=col_ext, min_extent=int(tables_c["extent"]),
        )
        assert int(tab_r["active"].shape[-1]) == side
        model, _, _, diags, _, _ = _face_reduce_even_compact(
            st_r, inf_r, tab_r, mesh=mesh, eigh_plans=(plan_side, plan_side),
            width=b_dim, keep_budget=None, density_gram=True, consume_states=True,
            resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None),
            min_side=0, real_paired=True, cast_b_complex=False,
        )
        assert bool(np.all(np.asarray(jax.device_get(diags[0]["gram_valid"]))))
        return model

    ref_model = _run_local(states_out_p, inf_out)
    candidates = {
        "local_conj_q": _run_local(states_cq_p, inf_cq),
        "local_mixed": _run_local(states_mix_p, inf_mix),
        "face_noncompact_output": _run_face_noncompact(states_out_p, inf_out),
        "face_noncompact_conj_q": _run_face_noncompact(states_cq_p, inf_cq),
        "face_noncompact_mixed": _run_face_noncompact(states_mix_p, inf_mix),
        "face_compact_cpx_output": _run_face_compact_complex(states_out_p, inf_out),
        "face_compact_cpx_conj_q": _run_face_compact_complex(states_cq_p, inf_cq),
        "face_compact_cpx_mixed": _run_face_compact_complex(states_mix_p, inf_mix),
        "face_compact_real_paired": _run_face_compact_real_paired(states_cq_p, inf_cq),
        "local_batch_conj_q": m_lb_cq,
    }

    s_probe = 1.1 + 0.4j
    w_exact, _ = eval_w(s_probe)
    ref_b = np.asarray(jax.device_get(ref_model[0]))
    ref_p = np.asarray(jax.device_get(ref_model[1]))
    ref_a = np.asarray(jax.device_get(ref_model[2]))

    for label, mod in candidates.items():
        b_c = np.asarray(jax.device_get(mod[0]))
        p_c = np.asarray(jax.device_get(mod[1]))
        a_c = np.asarray(jax.device_get(mod[2]))
        for bi in range(b_dim):
            ar = ref_a[bi]
            ac = a_c[bi]
            assert int(ac.sum()) == int(ar.sum()) == k_true, (label, bi, ac.sum(), ar.sum())
            np.testing.assert_allclose(
                np.sort(p_c[bi][ac]), np.sort(ref_p[bi][ar]),
                rtol=1e-13, atol=1e-13,
                err_msg=f"Poles diverged on {label} parent {bi}",
            )
            br = ref_b[bi][:, ar]
            bc = b_c[bi][:, ac]
            w_rec_ref = (br * (1.0 / (s_probe - ref_p[bi][ar]))[None, :]) @ br.conj().T
            w_rec_c = (bc * (1.0 / (s_probe - p_c[bi][ac]))[None, :]) @ bc.conj().T
            np.testing.assert_allclose(
                w_rec_c, w_rec_ref, rtol=1e-13, atol=1e-13,
                err_msg=f"W(s) diverged on {label} parent {bi}",
            )
            np.testing.assert_allclose(w_rec_c, w_exact[bi], rtol=1e-12, atol=1e-12)


# ===========================================================================
# P1-2: Explicit (W, dW) symmetry certification & per-parent symmetric_complex
# ===========================================================================


@pytest.mark.parametrize("layout", ["face", "batch"])
def test_p1_2_line_sample_states_symmetry_cert_and_per_parent_mask(layout: str):
    """Verify:
    (i) Non-transpose-symmetric W OR dW with symmetric_complex=True falls back to act_pair (zero fabrication).
    (ii) Per-parent symmetric_complex=[True, False] / np.array([True, False]) handles each parent
         faithfully without crashing or corrupting the False parent, and records exact conj_q_mask.
    """
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_directions import (
        LineSelection,
        line_panel_states,
        line_sample_states,
    )
    from gw.tangential_recipe import ROLE_CODES

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    # Batch layout requires B divisible by mesh.size=4; use 4 parents on both layouts.
    nq, n = 4, 16
    sh = NamedSharding(mesh, P(None, "x", "y") if layout == "face" else P(("x", "y"), None, None))
    put = lambda a: jax.device_put(jnp.asarray(a, jnp.complex128), sh)

    z_line = 0.8 + 0.4j
    recipe = dict(
        z_ry=np.asarray([z_line], dtype=np.complex128),
        role=np.asarray([ROLE_CODES["line"]], dtype=np.int8),
        distinct_id=np.asarray([0], dtype=np.int64),
        held=np.asarray([False], dtype=np.bool_),
        fit_ids=np.asarray([0], dtype=np.int64),
        direction_cutoff=1e-3,
        line_direction_cap=4,
        multiplet_relative_tolerance=1e-6,
    )
    plan = _local_eigenplan(mesh, n)
    col_ext = lambda w: max(2, int(-(-int(w) // 2) * 2))

    # Build 4 parents: parents 0,2 complex-symmetric TRIM; parents 1,3 non-transpose-symmetric!
    rng = np.random.default_rng(12026)
    _, _, eval_w_sym, _, _ = _synthetic_trim_system(b_dim=nq, n_out=n, k_true=6, seed=77)
    w_sym, dw_sym = eval_w_sym(z_line ** 2)

    asym_noise = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))
    asym_part = 0.25 * (asym_noise - np.swapaxes(asym_noise, -1, -2))

    # Case (i-a): ALL parents have W^T != W, symmetric_complex=True -> MUST fall back to act_pair!
    w_asym_all = w_sym + asym_part
    dw_asym_all = dw_sym + 0.5 * asym_part
    res_asym_w = line_sample_states(
        put(w_asym_all), put(dw_asym_all), recipe, sid=0, ordered=False, real=nq,
        mesh_xy=mesh, eigh_plan=plan, column_extent=col_ext, logical_n=n,
        symmetric_complex=True,
    )
    assert res_asym_w["conjugate_direction"] == "output"
    assert not bool(np.any(res_asym_w["conj_q_mask"]))
    o0 = np.asarray(jax.device_get(res_asym_w["states"][0][2]))
    q1 = np.asarray(jax.device_get(res_asym_w["states"][1][1]))
    o1 = np.asarray(jax.device_get(res_asym_w["states"][1][2]))
    d1 = np.asarray(jax.device_get(res_asym_w["states"][1][3]))
    np.testing.assert_allclose(q1, o0, rtol=1e-13, atol=1e-13)
    for bi in range(nq):
        np.testing.assert_allclose(o1[bi], w_asym_all[bi].conj().T @ o0[bi], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(d1[bi], dw_asym_all[bi].conj().T @ o0[bi], rtol=1e-13, atol=1e-13)

    # Case (i-b): W^T == W (passes rSVD symmetry check!) BUT dW^T != dW -> MUST fall back to act_pair!
    res_asym_dw = line_sample_states(
        put(w_sym), put(dw_asym_all), recipe, sid=0, ordered=False, real=nq,
        mesh_xy=mesh, eigh_plan=plan, column_extent=col_ext, logical_n=n,
        symmetric_complex=True,
    )
    assert res_asym_dw["conjugate_direction"] == "output"
    assert not bool(np.any(res_asym_dw["conj_q_mask"]))
    o0_dw = np.asarray(jax.device_get(res_asym_dw["states"][0][2]))
    d1_dw = np.asarray(jax.device_get(res_asym_dw["states"][1][3]))
    for bi in range(nq):
        np.testing.assert_allclose(d1_dw[bi], dw_asym_all[bi].conj().T @ o0_dw[bi], rtol=1e-13, atol=1e-13)

    # Case (ii-a): Per-parent symmetric_complex = np.array([True, False, True, False]) and list
    # on a mixed batch (parents 0,2 symmetric, parents 1,3 asymmetric)!
    w_mixed = w_sym.copy()
    dw_mixed = dw_sym.copy()
    w_mixed[1::2] += asym_part[1::2]
    dw_mixed[1::2] += 0.5 * asym_part[1::2]

    for sym_arg in (
        np.array([True, False, True, False], dtype=bool),
        [True, False, True, False],
        True,  # Scalar True on mixed batch must auto-certify [True, False, True, False]!
    ):
        res_m = line_sample_states(
            put(w_mixed), put(dw_mixed), recipe, sid=0, ordered=False, real=nq,
            mesh_xy=mesh, eigh_plan=plan, column_extent=col_ext, logical_n=n,
            symmetric_complex=sym_arg,
        )
        np.testing.assert_array_equal(res_m["conj_q_mask"], np.array([True, False, True, False]))
        assert res_m["conjugate_direction"] == "output"
        qm0 = np.asarray(jax.device_get(res_m["states"][0][1]))
        om0 = np.asarray(jax.device_get(res_m["states"][0][2]))
        dm0 = np.asarray(jax.device_get(res_m["states"][0][3]))
        qm1 = np.asarray(jax.device_get(res_m["states"][1][1]))
        om1 = np.asarray(jax.device_get(res_m["states"][1][2]))
        dm1 = np.asarray(jax.device_get(res_m["states"][1][3]))
        for bi in (0, 2):
            np.testing.assert_allclose(qm1[bi], qm0[bi].conj(), rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(om1[bi], om0[bi].conj(), rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dm1[bi], dm0[bi].conj(), rtol=1e-13, atol=1e-13)
        for bi in (1, 3):
            np.testing.assert_allclose(qm1[bi], om0[bi], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(om1[bi], w_mixed[bi].conj().T @ om0[bi], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dm1[bi], dw_mixed[bi].conj().T @ om0[bi], rtol=1e-13, atol=1e-13)

    # Case (ii-b): LineSelection with np.array([True, False, True, False]) -> panels -> line_panel_states!
    exec_mode = "face" if layout == "face" else "local"
    sel = LineSelection(
        [dict(name="charge", index=0, recipe=recipe, logical_n=n, rows=n, cross=False)],
        lambda val, _: val,
        mesh_xy=mesh, ordered=False, execution=exec_mode, nq=nq,
        eigh_backend="auto", room=(4 << 30) if exec_mode == "face" else None,
        symmetric_complex=np.array([True, False, True, False], dtype=bool),
    )
    assert sel.symmetric_complex == (True, False, True, False)
    lines = sel.select(0, [put(w_mixed), put(dw_mixed)])
    payload = sel.panels(0, lines)
    np.testing.assert_array_equal(payload["conj_q_mask"], np.array([True, False, True, False]))
    assert payload["conjugate_direction"] == "output"
    origs, _, _ = line_panel_states(
        payload["panels"]["charge"], payload["counts"]["charge"], recipe,
        sid=0, ordered=False, mesh_xy=mesh,
        conjugate_direction=payload["conjugate_direction"],
        conj_q_mask=payload["conj_q_mask"],
    )
    # Reconstructed Q1 matches conj(Q0) on parents 0,2 and O0 on parents 1,3!
    rq0 = np.asarray(jax.device_get(origs[0][1]))
    ro0 = np.asarray(jax.device_get(origs[0][2]))
    rq1 = np.asarray(jax.device_get(origs[1][1]))
    for bi in (0, 2):
        np.testing.assert_allclose(rq1[bi], rq0[bi].conj(), rtol=1e-13, atol=1e-13)
    for bi in (1, 3):
        np.testing.assert_allclose(rq1[bi], ro0[bi], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("execution", ["face", "local"])
def test_a_parent_starts_at_the_rung_it_needed_one_frequency_before(monkeypatch, execution):
    """A rung that was too narrow for a parent at one frequency is not tried for it at the next.

    One parent has more directions than the first rung certifies, three have few. On the face each
    starts at its own rung; whole parents per rank share one, so the largest decides. Other parents
    (``first_parent``) start from the bottom, and the directions are the same either way.
    """
    from gw import tangential_directions as td
    from gw.tangential_recipe import ROLE_CODES

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    nq, n, cap = 4, 512, 100
    recipe = dict(
        z_ry=np.asarray([0.8 + 0.4j]), role=np.asarray([ROLE_CODES["line"]], np.int8),
        distinct_id=np.asarray([0], np.int64), held=np.asarray([False]), fit_ids=np.asarray([0], np.int64),
        direction_cutoff=1e-2, line_direction_cap=cap, multiplet_relative_tolerance=1e-6)
    rng = np.random.default_rng(20261230)
    left, right = (np.linalg.qr(rng.standard_normal((n, 140)) + 1j * rng.standard_normal((n, 140)))[0]
                   for _ in range(2))
    few = np.concatenate([np.geomspace(1.0, 0.05, 20), np.geomspace(1e-4, 1e-8, 120)])
    many = np.concatenate([np.geomspace(1.0, 0.05, 105), np.geomspace(1e-4, 1e-8, 35)])
    w = np.stack([(left * sv[None, :]) @ right.conj().T for sv in (many, few, few, few)])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(
        mesh, P(None, "x", "y") if execution == "face" else P(("x", "y"), None, None)))

    tried = []

    class _Counted:
        def __init__(self, kernel, ell):
            self.kernel, self.ell = kernel, ell

        def __call__(self, *args):
            tried.append(self.ell)
            return self.kernel(*args)

        def call_warm(self, *args):
            tried.append(self.ell)
            return self.kernel.call_warm(*args)

    name = "_rsvd_face_kernel" if execution == "face" else "_rsvd_batch_kernel"
    build = getattr(td, name)
    monkeypatch.setattr(td, name, lambda m, size, ell, *a, **kw: _Counted(build(m, size, ell, *a, **kw), ell))
    sel = td.LineSelection(
        [dict(name="charge", index=0, recipe=recipe, logical_n=n, rows=n, cross=False)],
        lambda value, _: value, mesh_xy=mesh, ordered=False, execution=execution, nq=nq,
        eigh_backend="auto", room=(4 << 30) if execution == "face" else None)
    seen = []
    for first_parent in (0, 0, nq):
        tried.clear()
        line = sel.select(0, [put(w), put(0.5 * w)], first_parent=first_parent)["charge"]
        seen.append((list(tried), line["counts"].tolist(), np.asarray(jax.device_get(line["states"][0][1]))))
    wide = td._rsvd_oversampled_rank(n, cap, mesh=mesh, face_mode=execution == "face")
    climb, start = (([128, wide, 128, 128, 128], [wide, 128, 128, 128]) if execution == "face"
                    else ([128, wide], [wide]))
    assert [ells for ells, _, _ in seen] == [climb, start, climb]
    for _, counts, q in seen[1:]:
        assert counts == seen[0][1] == [cap, 20, 20, 20]
        for b, c in enumerate(counts):
            a0, a1 = seen[0][2][b, :, :c], q[b, :, :c]
            assert np.linalg.norm(a0 @ a0.conj().T - a1 @ a1.conj().T) < 1e-9


# ===========================================================================
# P1-3: prepare_real_paired_face_round extent invariants (no upward/downward bugs)
# ===========================================================================


def test_p1_3_prepare_real_paired_face_round_extent_invariants():
    """Verify prepare_real_paired_face_round matches round_tables under:
    (1) selected <= capacity < column_extent(selected) (no upward expansion past capacity), and
    (2) grow-only min_extent > capacity on SC / multi-round runs (no downward clamp), with
        live pack_panels + _face_reduce_even_compact(real_paired=True) verification.
    """
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_constructor import (
        _face_reduce_even_compact,
        prepare_real_paired_face_round,
    )
    from gw.tangential_directions import port_extent
    from gw.tangential_local import pack_panels, round_tables

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    put_f = lambda a: jax.device_put(jnp.asarray(a, jnp.complex128), face_sh)

    b_dim, n_out, k_true = 2, 16, 6
    _, _, eval_w, m1, m3 = _synthetic_trim_system(b_dim=b_dim, n_out=n_out, k_true=k_true, seed=1337)
    states_cq, inf_cq, _ = _build_trim_states(
        eval_w, m1, m3, b_dim=b_dim, n_out=n_out, conj_modes=["conj_q"] * b_dim,
    )
    # 5 states padded to width 4 each: complex pair (4,4) + complex pair (4,4) + real (4) -> capacity = 20!
    # Under port_extent(mesh2x2): port_extent(4) == 4, port_extent(20) == 32 > capacity == 20!
    col_ext = port_extent(mesh)
    assert int(col_ext(4)) == 4 and int(col_ext(20)) == 32

    st_5 = []
    for idx, (s_v, q, o, d) in enumerate(states_cq[:5]):
        w_cur = int(q.shape[-1])
        if w_cur < 4:
            pad_spec = ((0, 0), (0, 0), (0, 4 - w_cur))
            st_5.append((s_v, put_f(np.pad(q, pad_spec)), put_f(np.pad(o, pad_spec)), put_f(np.pad(d, pad_spec))))
        else:
            st_5.append((s_v, put_f(q), put_f(o), put_f(d)))
    inf_f = tuple(put_f(a) for a in inf_cq)
    widths = [4, 4, 4, 4, 4]
    counts = np.broadcast_to(np.array([[4, 4, 2, 2, 4]], dtype=np.int64), (b_dim, 5)).copy()
    inf_counts = [4] * b_dim
    inf_width = 4

    # (1) Upward expansion guard: round_tables gives extent=20 (clamped at capacity=20 < port_extent(20)=32).
    rt_cap = round_tables(
        counts, widths, [st[0] for st in st_5], inf_counts, inf_width,
        column_extent=col_ext, ordered=False, odd_moments=False,
    )
    assert int(rt_cap["extent"]) == 20

    for min_ext_arg in (int(rt_cap["extent"]), 0, None):
        _, _, tab_cap = prepare_real_paired_face_round(
            st_5, inf_f, counts, widths, inf_counts, inf_width,
            mesh=mesh, column_extent=col_ext, min_extent=min_ext_arg,
        )
        assert int(tab_cap["extent"]) == 20, (
            f"Upward expansion bug: min_extent={min_ext_arg} produced extent={tab_cap['extent']} != 20"
        )
        assert int(tab_cap["active"].shape[-1]) == 20 + inf_width

    # (2) Downward clamp guard: grow-only SC history holds before = 40 > capacity = 20!
    history = {("sc_key", "extent", 1): (40,)}
    rt_grow = round_tables(
        counts, widths, [st[0] for st in st_5], inf_counts, inf_width,
        column_extent=col_ext, ordered=False, odd_moments=False,
        key="sc_key", history=history,
    )
    assert int(rt_grow["extent"]) == 40
    st_r, inf_r, tab_grow = prepare_real_paired_face_round(
        st_5, inf_f, counts, widths, inf_counts, inf_width,
        mesh=mesh, column_extent=col_ext, min_extent=int(rt_grow["extent"]),
    )
    assert int(tab_grow["extent"]) == 40, (
        f"Downward clamp bug: grow-only min_extent=40 clamped to {tab_grow['extent']}"
    )
    assert int(tab_grow["active"].shape[-1]) == 40 + inf_width
    # Trailing columns [20:40] must hold sentinel offset == capacity == 20 and inactive masks.
    assert np.all(tab_grow["order"][:, 20:40] == 20)
    assert not bool(np.any(tab_grow["active"][:, 20:40]))
    assert not bool(np.any(tab_grow["pair"][:, 20:40]))

    # Live pack_panels + _face_reduce_even_compact(real_paired=True) on grow-only extent=40!
    widths_r = [int(s[1].shape[-1]) for s in st_r]
    q_pk, o_pk, d_pk = pack_panels(
        ([s[1] for s in st_r], [s[2] for s in st_r], [s[3] for s in st_r]),
        tab_grow["order"], widths_r, mesh_xy=mesh, layout="face",
    )
    for arr_pk in (q_pk, o_pk, d_pk):
        arr_h = np.asarray(jax.device_get(arr_pk))
        assert arr_h.shape == (b_dim, n_out, 40)
        np.testing.assert_array_equal(arr_h[:, :, 20:40], 0.0)

    side_grow = int(tab_grow["active"].shape[-1])
    plan_grow = _local_eigenplan(mesh, side_grow)
    mod_grow, _, _, diags_grow, _, _ = _face_reduce_even_compact(
        st_r, inf_r, tab_grow, mesh=mesh, eigh_plans=(plan_grow, plan_grow),
        width=b_dim, keep_budget=None, density_gram=True, consume_states=True,
        resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None),
        min_side=0, real_paired=True, cast_b_complex=False,
    )
    assert bool(np.all(np.asarray(jax.device_get(diags_grow[0]["gram_valid"]))))
    s_probe = 1.2 + 0.35j
    w_exact, _ = eval_w(s_probe)
    b_g = np.asarray(jax.device_get(mod_grow[0]))
    p_g = np.asarray(jax.device_get(mod_grow[1]))
    a_g = np.asarray(jax.device_get(mod_grow[2]))
    for bi in range(b_dim):
        bg_i = b_g[bi][:, a_g[bi]]
        pg_i = p_g[bi][a_g[bi]]
        w_rec = (bg_i * (1.0 / (s_probe - pg_i))[None, :]) @ bg_i.T
        np.testing.assert_allclose(w_rec, w_exact[bi], rtol=1e-11, atol=1e-11)

    # (3) Unaligned grow-only min_extent = 42 > capacity = 20 -> aligns up to grain=4 -> 44 (no clamp).
    _, _, tab_unaligned = prepare_real_paired_face_round(
        st_5, inf_f, counts, widths, inf_counts, inf_width,
        mesh=mesh, column_extent=col_ext, min_extent=42,
    )
    assert int(tab_unaligned["extent"]) == 44


# ===========================================================================
# P2-1: _precompile_face_reduce_ahead real_paired=True skips complex128 Stage-1
# ===========================================================================


def test_p2_1_precompile_face_reduce_ahead_real_paired(monkeypatch):
    """Verify _precompile_face_reduce_ahead(..., real_paired=True) compiles ONLY the matching
    float64 real_paired Stage-1 and pack_panels (paired widths, pairs=1)."""
    import common.jax_compile_cache as jcc
    from gw import tangential_constructor as tc
    from gw.tangential_local import _slab_rows

    tc.clear_face_compile_ahead_cache()
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    calls: list[tuple] = []

    def _fake_compile_ahead(prog, *args):
        calls.append((prog, args))
        fut = Future()
        fut.set_result("ok")
        return fut

    monkeypatch.setattr(jcc, "compile_ahead", _fake_compile_ahead)
    monkeypatch.setattr(tc, "_COMPACT_EVEN_MIN_SIDE", 32)

    # Complex conjugate pair (width 8, 8 -> paired float64 width 16) + 2 real nodes (width 8, 8)
    # -> F = 32 (multiple of 2*2=4), side = 40 >= 32!
    tables = {
        "order": np.zeros((4, 32), dtype=np.int32),
        "active": np.ones((4, 40), dtype=bool),
        "nodes": (0.5 + 0.3j, 0.5 - 0.3j, -0.4 + 0.0j, -1.2 + 0.0j),
    }
    futs_rp = tc._precompile_face_reduce_ahead(
        mesh, width_r=4, stage=2, n=16, widths=[8, 8, 8, 8],
        infinity_width=8, n_infinity_panels=3, tables=tables,
        ordered=False, odd_moments=False, keep_budget=16, carrier=16,
        density_gram=True, real_paired=True,
    )
    # The assembly's division program + _pack_start + 2 unique _pack_place widths (16, 8) + _pack_finish = 5
    assert len(futs_rp) == 5 and len(calls) == 5

    # Verify the division program's args are strictly real_paired float64 (zero complex128 anywhere!).
    prod, deriv, weights, rows, cols = calls[0][1]
    for tile in (prod, deriv):
        assert tile.shape == (2, 40, 40) and tile.dtype == jnp.float64 and tile.sharding == face_sh
    assert len(weights) == 1 and weights[0].shape == (2, 32) and weights[0].dtype == jnp.float64
    for nodes in (rows, cols):
        assert [n.dtype for n in nodes] == [jnp.float64, jnp.float64, jnp.bool_]

    # Verify ZERO complex128 leaf in ANY precompiled call when real_paired=True!
    for _, call_args in calls:
        for leaf in jax.tree.leaves(call_args):
            if hasattr(leaf, "dtype"):
                assert leaf.dtype != jnp.complex128, f"Unexpected complex128 precompile: {leaf}"

    # Verify pack_panels uses float64 slab_cols (pairs=1) and paired widths [16, 8].
    expected_slab_cols = int(mesh.size) * _slab_rows(mesh, 16) * 1
    pp_widths = []
    for _, call_args in calls[2:4]:
        assert call_args[0][0].shape == (2 * 32, expected_slab_cols)
        assert call_args[1][0].dtype == jnp.float64
        pp_widths.append(int(call_args[1][0].shape[-1]))
    assert pp_widths == [16, 8]

    # Verify construct_tangential_poles wires real_paired into _precompile_face_reduce_ahead!
    ctor_src = inspect.getsource(tc.construct_tangential_poles)
    assert "real_paired=_pre_real_paired" in ctor_src

    tc.clear_face_compile_ahead_cache()


def test_p1_2_response_bank_reconciles_certified_conj_q_mask():
    """Verify response_bank reconciles line_panels header against actual certified conj_q_mask."""
    from gw import response_bank as rb

    src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "line_conjugate_direction=_line_conj_dir" in src
    assert 'all("conj_q_mask" in p for _, p in span_panels)' in src
    assert '_lp_hdr["conj_q_mask"] = [bool(v) for v in _actual_mask]' in src
    assert "GATE response_line_panel" in src
    assert "_symmetrize_trim_batch_program" in src


def _mesh_for_kind(mesh_kind: str) -> Mesh:
    devs = jax.devices()
    if mesh_kind == "1x1":
        return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))
    assert len(devs) >= 4, f"Need 4 JAX host devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
def test_s6_1_symmetrize_trim_batch_parity_with_face(mesh_kind: str):
    """Section 6.1 Layer A: _symmetrize_trim_batch_program matches face program bit-for-bit."""
    from gw import response_bank as rb

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh_for_kind(mesh_kind)
    n = 16
    rng = np.random.default_rng(20270101)
    base = rng.standard_normal((4, n, n)) + 1j * rng.standard_normal((4, n, n))
    sym = 0.5 * (base + np.swapaxes(base, -1, -2))
    anti = 0.5 * (base - np.swapaxes(base, -1, -2))
    scale0 = float(np.max(np.abs(sym[0])))
    scale1 = float(np.max(np.abs(sym[1])))

    w = sym.copy()
    # Row 0: tiny LU transpose noise (5e-9 <= tol=1e-7) -> MUST symmetrize exactly.
    w[0] = sym[0] + (5.0e-9 * scale0 / max(float(np.max(np.abs(anti[0]))), 1e-30)) * anti[0]
    # Row 1: genuine asymmetry (1e-3 > tol=1e-7) -> MUST remain untouched.
    w[1] = sym[1] + (1.0e-3 * scale1 / max(float(np.max(np.abs(anti[1]))), 1e-30)) * anti[1]
    # Row 2: exact zeros -> stays zero.
    w[2] = 0.0
    # Row 3: NaN entry -> stays NaN untouched.
    w[3, 0, 1] = np.nan

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    face_fn = rb._symmetrize_trim_face_program(mesh)
    batch_fn = rb._symmetrize_trim_batch_program(mesh)

    w_face_in = jax.device_put(jnp.asarray(w, jnp.complex128), face_sh)
    w_batch_in = jax.device_put(jnp.asarray(w, jnp.complex128), batch_sh)
    out_face = np.asarray(jax.device_get(face_fn(w_face_in)))
    out_batch = np.asarray(jax.device_get(batch_fn(w_batch_in)))

    np.testing.assert_allclose(out_batch, out_face, rtol=0.0, atol=1e-15, equal_nan=True)
    # Row 0 is strictly transpose-symmetric and equals 0.5 * (w[0] + w[0].T).
    np.testing.assert_allclose(out_batch[0], out_batch[0].T, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_batch[0], 0.5 * (w[0] + w[0].T), rtol=0.0, atol=1e-15)
    # Row 1 is genuinely asymmetric -> untouched.
    np.testing.assert_array_equal(out_batch[1], w[1])
    # Row 2 stays zero; row 3 preserves NaN.
    np.testing.assert_array_equal(out_batch[2], 0.0)
    assert np.isnan(out_batch[3, 0, 1])

    if mesh_kind == "2x2":
        # Batch symmetrization is purely rank-local: zero cross-rank collectives in HLO.
        w_probe = jax.device_put(jnp.asarray(sym, jnp.complex128), batch_sh)
        hlo = batch_fn.lower(w_probe).compile().as_text()
        assert "all-gather" not in hlo and "all-to-all" not in hlo


def test_s6_1_line_panel_reconcile_gates_and_rank_consensus(monkeypatch):
    """Verify promotion refusal, malformed resume refusal, and rank-agreed pmin reduction."""
    from common import collectives
    from gw import response_bank as rb

    # Rank-consensus pmin: rank 0 sees [True, True], rank 1 sees [True, False] -> [True, False].
    monkeypatch.setattr(collectives, "process_count", lambda: 2)
    monkeypatch.setattr(
        collectives,
        "all_gather_processes",
        lambda arr, **_kw: np.asarray([[1, 1], [1, 0]], dtype=np.uint8),
    )
    agreed = rb._agree_bool_mask(np.array([True, True]))
    np.testing.assert_array_equal(agreed, np.array([True, False]))
    monkeypatch.setattr(collectives, "process_count", lambda: 1)

    # Impossible False -> True promotion MUST raise GATE response_line_panel.
    hdr = {
        "line_panels": {"conjugate_direction": "output", "conj_q_mask": [True, False]},
        "line_written": [[True, False], [True, False]],
    }
    with pytest.raises(ValueError, match="GATE response_line_panel"):
        rb._reconcile_line_panel_mask(
            hdr, 3, np.array([True, True]), np.array([True, False]), p0=2, p1=4,
        )

    # Malformed resume headers MUST raise GATE response_line_panel.
    for bad_lp in (
        {"conjugate_direction": "invalid"},
        {"conjugate_direction": "output", "conj_q_mask": [True]},
        {"conjugate_direction": "output", "conj_q_mask": ["bad", "val"]},
        {"conjugate_direction": "output", "conj_q_mask_by_sample": "not-a-dict"},
        {"conjugate_direction": "output", "conj_q_mask_by_sample": {"2": [True]}},
    ):
        with pytest.raises(ValueError, match="GATE response_line_panel"):
            rb._parse_line_panel_mask(bad_lp, 2)


@pytest.mark.parametrize("mesh_kind", ["1x1", "2x2"])
@pytest.mark.parametrize("execution", ["face", "local"])
def test_s6_1_line_panel_downgrade_sticky_and_exact_loewner(
    mesh_kind: str, execution: str, monkeypatch, tmp_path, caplog,
):
    """Section 6.1 Layer B: True->False downgrade across samples stays sticky and reconstructs exact Loewner poles."""
    import logging
    from types import SimpleNamespace as NS
    from common import collectives, gpu_utils
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io import tangential_store as ts
    from gw import response_bank as rb
    from gw import tangential_constructor as tc
    from gw import tangential_directions as td
    from gw import tangential_execution as te
    from gw import tangential_recipe as tr
    from gw import w_isdf
    from lxkit import memory as lx_mem
    from symmetry_maps import QirrTables

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh_for_kind(mesh_kind)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    face4_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 16e9)
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: int(14e9))
    monkeypatch.setitem(lx_mem._RUN, "budget", float(16 << 30))

    rng = np.random.default_rng(20270102)
    nq, n, k_true = 2, 16, 4
    poles_true = np.geomspace(0.45, 4.5, k_true)
    b_true = rng.standard_normal((nq, n, k_true)) / np.sqrt(n)
    b_true = b_true * (0.35 / max(float(np.max(np.linalg.norm(b_true, axis=(1, 2)))), 1e-12))

    def _eval_w_dw(z_val):
        s_val = complex(z_val) ** 2
        inv1 = 1.0 / (s_val - poles_true)
        inv2 = -inv1 * inv1
        w = np.einsum("bik,k,bjk->bij", b_true, inv1, b_true)
        dw = np.einsum("bik,k,bjk->bij", b_true, inv2, b_true)
        return w.astype(np.complex128), dw.astype(np.complex128)

    m1_np = (0.5 * np.einsum("bik,bjk->bij", b_true, b_true)).astype(np.complex128)
    m3_np = (0.5 * np.einsum("bik,k,bjk->bij", b_true, poles_true, b_true)).astype(np.complex128)

    gates = tr.shared_real_pole_gates_v1_r3b
    # 3 line samples at ids 2, 3, 4; 2 dense imaginary samples at 0, 1; 1 held at 5.
    z_pts = np.asarray(
        [0.5j, 1.4j, 0.85 + 0.35j, 0.65 + 0.50j, 0.45 + 0.65j, 2.0j],
        dtype=np.complex128,
    )
    recipe = dict(
        recipe_version="shared_real_pole_v1_r5",
        recipe_hash="s6_1_downgrade_roundtrip",
        gate_hash=tr.table_hash(gates),
        role_codes=dict(tr.ROLE_CODES),
        z_ry=z_pts,
        role=np.asarray(
            [
                tr.ROLE_CODES["imaginary"],
                tr.ROLE_CODES["imaginary"],
                tr.ROLE_CODES["line"],
                tr.ROLE_CODES["line"],
                tr.ROLE_CODES["line"],
                tr.ROLE_CODES["held_imaginary"],
            ],
            dtype=np.int8,
        ),
        distinct_id=np.arange(6, dtype=np.int64),
        held=np.asarray([False, False, False, False, False, True], dtype=np.bool_),
        support_pair=np.zeros((6, 2), dtype=np.int64),
        fit_ids=np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        held_ids=np.asarray([5], dtype=np.int64),
        census=dict(trs_allowed=True),
        imaginary_width=4,
        infinity_width=4,
        line_direction_cap=4,
        direction_cutoff=1e-3,
        pole_budget=12,
        eta_ev=0.5,
        multiplet_relative_tolerance=1e-6,
        density_gram=False,
    )
    grid_shape = (int(mesh.shape["x"]), int(mesh.shape["y"]))
    groups = np.repeat(np.arange(2, dtype=np.int32), n // 2)
    idx_c = np.zeros((n, 3), dtype=np.int32)
    idx_c[:, 0] = np.arange(n)
    basis = PackedCentroidBasis(
        mesh, build_square_grouped_shard_layout(groups, grid_shape), idx_c, n, (16, 4, 4),
    )
    meta = NS(
        nkx=2, nky=1, nkz=1, nk_tot=nq, nspinor=1, nspinor_wfnfile=1, nspin=1,
        n_rmu=n, n_rmu_padded=basis.n_packed, mu_basis=basis,
        fft_grid=(16, 4, 4), cell_volume=64.0, tangential_recipe=recipe,
    )
    ledger = tr.CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=16 << 30)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger
    qirr = QirrTables(
        irr_idx_q=np.arange(nq, dtype=np.int32),
        sym_idx_q=np.zeros(nq, dtype=np.int32),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        sym_perm=np.arange(n, dtype=np.int32)[None, :],
        L_table=np.zeros((1, n, 3), dtype=np.int32),
        n_sym_spatial=1,
    )
    sym = NS(
        trs_allowed=True,
        q_irr_full_idx=np.arange(nq, dtype=np.int64),
        active_symmetry_rows=np.array([0], dtype=np.int32),
        operation_typing_source="test",
        operation_rows=lambda rows: (
            np.eye(3, dtype=np.int32)[None, ...],
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1,), dtype=np.int8),
        ),
        spinor_action=lambda rows, nspinor=1: np.ones((1, 1, 1), dtype=np.complex128),
    )
    tables = dict(qirr=qirr, q_irr_full_idx=sym.q_irr_full_idx, sym=sym)
    ident = {k: f"s61_{mesh_kind}_{execution}_{k}" for k in ts._IDENTITY_KEYS}

    sel = td.charge_line_selection(
        meta, mesh_xy=mesh, ordered=False, execution="face", nq=nq,
        eigh_backend="auto", room=4 << 30,
    )
    assert sel.symmetric_complex is True

    # Antisymmetric perturbation just above pair_sym_ok's 1e-10 floor (keeps W accurate to ~5e-10).
    raw_asym = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    raw_asym = 0.5 * (raw_asym - raw_asym.T)
    raw_asym /= max(float(np.max(np.abs(raw_asym))), 1e-30)

    dense_ids = (0, 1, 5)
    wc_dense = np.stack([_eval_w_dw(z_pts[i])[0] for i in dense_ids], axis=1)
    dwc_dense = np.stack([_eval_w_dw(z_pts[i])[1] for i in dense_ids], axis=1)
    bank_payload = ts.ResidentBankPayload(
        mesh, carrier=basis.n_packed, label=f"s61_{mesh_kind}_{execution}",
        memory_kind="host", root=tmp_path,
    )
    try:
        ts.initialize_tangential_bank(
            bank_payload, meta=meta, tables=tables, recipe=recipe, identity=ident, mesh_xy=mesh,
        )
        with caplog.at_level(logging.WARNING), ts.tangential_bank_writer(
            bank_payload, meta=meta, expected_identity=ident, mesh_xy=mesh,
            line_conjugate_direction="conj_q",
        ) as (_, hdr_w, write):
            write(
                q_span=(0, nq), sample_span=(0, 2),
                Wc=collectives.device_put_process_local(wc_dense[:, :2], face4_sh),
                dWc_ds=collectives.device_put_process_local(dwc_dense[:, :2], face4_sh),
                M1=collectives.device_put_process_local(m1_np, face_sh),
                M3=collectives.device_put_process_local(m3_np, face_sh),
            )
            write(
                q_span=(0, nq), sample_span=(5, 6),
                Wc=collectives.device_put_process_local(wc_dense[:, 2:3], face4_sh),
                dWc_ds=collectives.device_put_process_local(dwc_dense[:, 2:3], face4_sh),
            )
            p0, p1 = 2, 5
            for sid in (2, 3, 4):
                had_prior = bool(np.asarray(hdr_w["line_written"], bool).any())
                prev_mask = rb._parse_line_panel_mask(hdr_w["line_panels"], nq) if had_prior else None
                w_np, dw_np = _eval_w_dw(z_pts[sid])
                if sid == 3:
                    # Flicker q=1 past pair_sym_ok's 1e-10 tolerance on sample 3 only!
                    w_np[1] = w_np[1] + (5.0e-10 * float(np.max(np.abs(w_np[1])))) * raw_asym
                w_dev = collectives.device_put_process_local(w_np, face_sh)
                dw_dev = collectives.device_put_process_local(dw_np, face_sh)
                lines = sel.select(
                    sid, [w_dev, dw_dev],
                    symmetric_complex=(prev_mask if prev_mask is not None else None),
                )
                payload = sel.panels(sid, lines)
                actual_mask, prev_mask, write_sticky = rb._reconcile_line_panel_mask(
                    hdr_w, sid, payload["conj_q_mask"], prev_mask, p0=p0, p1=p1,
                )
                if write_sticky:
                    lp_hdr = hdr_w["line_panels"]
                    if bool(actual_mask.all()):
                        lp_hdr["conjugate_direction"] = "conj_q"
                        lp_hdr.pop("conj_q_mask", None)
                    elif not bool(actual_mask.any()):
                        lp_hdr["conjugate_direction"] = "output"
                        lp_hdr.pop("conj_q_mask", None)
                    else:
                        lp_hdr["conjugate_direction"] = "output"
                        lp_hdr["conj_q_mask"] = [bool(v) for v in actual_mask]
                write(q_span=(0, nq), line=payload)
            header = hdr_w

        # Verify downgrade record, sticky sample 4, and warning log!
        assert header["complete"] is True
        lp = header["line_panels"]
        assert lp["conjugate_direction"] == "output"
        assert lp["conj_q_mask"] == [True, False]
        assert lp["conj_q_mask_by_sample"] == {
            "2": [True, True],
            "3": [True, False],
            "4": [True, False],
        }
        assert any("downgraded conj_q_mask" in rec.message and "q=[1]" in rec.message for rec in caplog.records)

        # Full construct_tangential_poles on both execution='face' and execution='local'!
        captured_model: dict[str, np.ndarray] = {}

        def _capture_write(target, b_arr, poles_arr, counts_arr, **_kw):
            captured_model["b"] = np.asarray(jax.device_get(b_arr))
            captured_model["poles"] = np.asarray(jax.device_get(poles_arr))
            captured_model["counts"] = np.asarray(counts_arr)
            return dict(q_span=(0, nq), width=int(b_arr.shape[-1]))

        orig_route = tc.constructor_route

        def _force_route(*args, **kwargs):
            _, rec, col_ext, faces, mfields = orig_route(*args, **kwargs)
            return execution, rec, col_ext, faces, mfields

        bank_desc = dict(
            path=bank_payload, identity=ident, tables=tables,
            coulomb=dict(operator="test_coulomb"),
        )
        config = NS(
            backend=NS(),
            debug=NS(sigma_freq_debug_output=False),
            sigma=NS(w_model="tangential", w_accuracy="compact"),
        )
        monkeypatch.setattr(tc, "constructor_route", _force_route)
        monkeypatch.setattr(ts, "write_tangential_model", _capture_write)
        monkeypatch.setattr(
            w_isdf, "response_coulomb_powers",
            lambda _m, _c, *, mesh_xy, bank_io, q_span, need_sqrt=False: (
                None,
                collectives.device_put_process_local(
                    np.broadcast_to(np.eye(n, dtype=np.complex128)[None], (q_span[1] - q_span[0], n, n)).copy(),
                    face_sh,
                ),
                dict(coulomb_identity=dict(sha256="s61_coul"), support_ranks=[n] * (q_span[1] - q_span[0])),
            ),
        )
        orig_fbw = te.staged_face_batch_width
        monkeypatch.setattr(
            te, "staged_face_batch_width",
            lambda *a, **kw: (nq, orig_fbw(*a, **kw)[1]),
        )

        res = tc.construct_tangential_poles(
            bank_desc, bank_desc, meta, config, mesh_xy=mesh,
            output=str(tmp_path / f"model_s61_{mesh_kind}_{execution}.h5"),
            residence=lambda _nq, _w: (None, dict(residence="file")),
        )
        assert res["status"] == "CONSTRUCTED"
        s_probe = 1.15 + 0.35j
        w_exact, _ = _eval_w_dw(np.sqrt(s_probe))
        b_out = captured_model["b"]
        p_out = captured_model["poles"]
        cnt_out = captured_model["counts"]
        for qi in range(nq):
            k_q = int(cnt_out[qi])
            assert k_q == k_true, (mesh_kind, execution, qi, k_q, k_true)
            b_q = b_out[qi, :, 0, :k_q] if b_out.ndim == 4 else b_out[qi, :, :k_q]
            p_q = p_out[qi, :k_q]
            w_rec = (b_q * (1.0 / (s_probe - p_q))[None, :]) @ b_q.conj().T
            np.testing.assert_allclose(w_rec, w_exact[qi], rtol=1e-8, atol=1e-8)
    finally:
        bank_payload.release()

