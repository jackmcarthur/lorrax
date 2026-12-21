"""Wave-43 unit tests: slice-pinned SUMMA HLO layout, honest ordered face_reduction_bytes,
and self-negative q bypass in _minus_q_mirror.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


def test_w43_panel_matmul_slice_pin_eliminates_hoisted_102_copies_and_preserves_parity(mesh_2x2):
    """Slice-level row-major layout pinning prevents XLA from hoisting full-matrix
    {1,0,2}/{2,0,1} copies out of the SUMMA scan while preserving 1e-12 parity
    across N/N, C/N, N/C, weighted, partner, accumulate, kl % w != 0, and 4-D spin.
    """
    from distrib_la._panel_matmul import _interleaved_kernel

    face = NamedSharding(mesh_2x2, P(None, "x", "y"))
    rep = NamedSharding(mesh_2x2, P())
    S = jax.ShapeDtypeStruct

    # 1. Abstract HLO check on a large multi-panel 3-D face GEMM (n_panel > 3).
    q, m, k, n, w = 1, 2048, 2048, 512, 128
    kern = _interleaved_kernel(
        mesh_2x2, q, m, k, n, w,
        transa="N", transb="N", compiler_options=False, fp64=True,
    )
    compiled = kern.lower(
        S((q, m, k), jnp.complex128, sharding=face),
        S((q, k, n), jnp.complex128, sharding=face),
    ).compile()
    hlo = compiled.as_text()
    hoisted_a = [
        ln for ln in hlo.splitlines()
        if "1024,1024]{1,0,2}" in ln and ("wrapped_copy" in ln or " copy(" in ln)
    ]
    assert hoisted_a == [], f"unexpected hoisted full-matrix {{1,0,2}} copies: {hoisted_a[:3]}"

    # 2. Numerical parity across N/N, C/N, N/C, weighted, partner, accumulate, kl % w != 0, and 4-D spin.
    rng = np.random.default_rng(4301)
    q_s, m_s, k_s, n_s, w_s = 2, 16, 20, 12, 4  # kl = 10, kl % w_s = 2 != 0
    a_np = rng.standard_normal((q_s, m_s, k_s)) + 1j * rng.standard_normal((q_s, m_s, k_s))
    b_np = rng.standard_normal((q_s, k_s, n_s)) + 1j * rng.standard_normal((q_s, k_s, n_s))
    w_np = rng.standard_normal((q_s, k_s)) + 1j * rng.standard_normal((q_s, k_s))
    c0_np = rng.standard_normal((q_s, m_s, n_s)) + 1j * rng.standard_normal((q_s, m_s, n_s))
    a_d = jax.device_put(jnp.asarray(a_np, jnp.complex128), face)
    b_d = jax.device_put(jnp.asarray(b_np, jnp.complex128), face)
    w_d = jax.device_put(jnp.asarray(w_np, jnp.complex128), rep)
    c0_d = jax.device_put(jnp.asarray(c0_np, jnp.complex128), face)

    out_nn = np.asarray(_interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, compiler_options=False, fp64=True
    )(a_d, b_d))
    np.testing.assert_allclose(out_nn, a_np @ b_np, rtol=1e-12, atol=1e-12)

    # transa='C' (input stored as K x M) and transb='C' (input stored as N x K)
    at_d = jax.device_put(jnp.asarray(np.conj(np.swapaxes(a_np, -1, -2)), jnp.complex128), face)
    bt_d = jax.device_put(jnp.asarray(np.conj(np.swapaxes(b_np, -1, -2)), jnp.complex128), face)
    out_cn = np.asarray(_interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, transa="C", compiler_options=False, fp64=True
    )(at_d, b_d))
    np.testing.assert_allclose(out_cn, a_np @ b_np, rtol=1e-12, atol=1e-12)
    out_nc = np.asarray(_interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, transb="C", compiler_options=False, fp64=True
    )(a_d, bt_d))
    np.testing.assert_allclose(out_nc, a_np @ b_np, rtol=1e-12, atol=1e-12)

    # weighted + partner
    out_w = np.asarray(_interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, weighted=True, compiler_options=False, fp64=True
    )(a_d, b_d, w_d))
    np.testing.assert_allclose(out_w, (a_np * w_np[:, None, :]) @ b_np, rtol=1e-12, atol=1e-12)
    p0_d, p1_d = _interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, weighted=True, partner=True,
        compiler_options=False, fp64=True,
    )(a_d, b_d, w_d)
    np.testing.assert_allclose(np.asarray(p0_d), (a_np * w_np[:, None, :]) @ b_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(p1_d), (np.conj(a_np) * w_np[:, None, :]) @ np.conj(b_np), rtol=1e-12, atol=1e-12
    )

    # accumulate with alpha, beta
    out_acc = np.asarray(_interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, accumulate=True,
        alpha=(2.0, 0.0), beta=(0.5, 0.0), donate=False, compiler_options=False, fp64=True,
    )(a_d, b_d, c0_d))
    np.testing.assert_allclose(out_acc, 2.0 * (a_np @ b_np) + 0.5 * c0_np, rtol=1e-12, atol=1e-12)

    # 4-D spin-centroid a_spin=2 and b_spin=2: (q, k, 2, mu) with P(None, 'x', None, 'y')
    sh4 = NamedSharding(mesh_2x2, P(None, "x", None, "y"))
    a4_np = rng.standard_normal((q_s, k_s, 2, m_s // 2)) + 1j * rng.standard_normal((q_s, k_s, 2, m_s // 2))
    a4_ref = np.transpose(a4_np, (0, 3, 2, 1)).reshape(q_s, m_s, k_s)
    a4_d = jax.device_put(jnp.asarray(a4_np, jnp.complex128), sh4)
    b4_np = rng.standard_normal((q_s, k_s, 2, n_s // 2)) + 1j * rng.standard_normal((q_s, k_s, 2, n_s // 2))
    b4_ref = np.swapaxes(b4_np, 2, 3).reshape(q_s, k_s, n_s)
    b4_d = jax.device_put(jnp.asarray(b4_np, jnp.complex128), sh4)
    out_a4b4 = np.asarray(_interleaved_kernel(
        mesh_2x2, q_s, m_s, k_s, n_s, w_s, a_spin=2, b_spin=2, compiler_options=False, fp64=True
    )(a4_d, b4_d))
    np.testing.assert_allclose(out_a4b4, a4_ref @ b4_ref, rtol=1e-12, atol=1e-12)


def test_w43_ordered_face_reduction_bytes_bounds_fe1536_and_picks_ws1():
    """face_reduction_bytes honestly bounds ordered stage1+pack_panels and stage2+parent_rows
    on exact fe1536 P=16 geometry so stage_width picks ws=1 instead of over-budget ws=2.
    """
    from gw.tangential_execution import face_reduction_bytes, stage_width, staged_scalar_bytes

    mesh_16 = NS(shape={"x": 4, "y": 4}, size=16)
    n, side, carrier, n_inf = 4224, 47104, 4608, 64
    prog_1 = face_reduction_bytes(mesh_16, 1, rows=n, side=side, carrier=carrier, ordered=True)
    prog_2 = face_reduction_bytes(mesh_16, 2, rows=n, side=side, carrier=carrier, ordered=True)

    # X64 P=16 measured stage1 (temp+out+pack_panels) = 11.036 GB/parent;
    # post-slice-pin stage2 (temp+out+parent_rows) = 6.542 GB/parent.
    assert prog_1 >= 11_036_000_000, f"prog_1={prog_1/1e9:.3f} GB underprices stage1 (11.036 GB)"
    assert prog_1 <= 14_000_000_000, f"prog_1={prog_1/1e9:.3f} GB is overly conservative"
    assert prog_2 == 2 * prog_1

    # On Frontier MI250X 51.83 GB budget with ~2.5 GB baseline (room ~49.3 GB) and 7 parents/round:
    stacks_b, _ = staged_scalar_bytes(
        parents=7, ranks=16, side=side, carrier=carrier, packed=n,
        ordered=True, infinity_width=n_inf,
    )
    held_states = -(-16 * 7 * 3 * n * side // 16)
    held_inf = -(-16 * 7 * 5 * n * n_inf // 16)
    prior_out = 2_500_000_000
    resident = stacks_b + held_states + held_inf + prior_out
    room = int(51.83e9 - 2.5e9)

    class _FakeLedger:
        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, concurrent_with):
            ok = (resident_bytes_per_rank + workspace_bytes_per_rank) <= room
            return {"device_budget_status": "PASS" if ok else "FAIL"}

    ws = stage_width(
        _FakeLedger(),
        resident,
        lambda w: face_reduction_bytes(mesh_16, w, rows=n, side=side, carrier=carrier, ordered=True),
        7,
        live=(),
    )
    assert ws == 1, f"expected ws=1 on fe1536 51.83 GB budget, got ws={ws}"


def test_w43_minus_q_mirror_bypasses_inversion_on_self_negative_q(mesh_2x2):
    """_minus_q_mirror uses identity on self-negative q (q=0, TRIM) and inversion on q != -q,
    for both unpacked and orbit-packed (centroid_local_perm) endpoints.
    """
    from gw.response_bank import _minus_q_mirror, _unitary_identity

    n_mu = 8
    # Two spatial ops: row 0 = +I (identity), row 1 = -I (inversion swapping pairs inside each shard of 4)
    ops = np.stack([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)], axis=0)
    ident_perm = np.arange(n_mu, dtype=np.int32)
    inv_perm = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32)
    sym_perm = np.stack([ident_perm, inv_perm], axis=0)
    local_perm = sym_perm % (n_mu // 2)  # axis-local inside each 4-element shard on 2x2 mesh
    L_table = np.zeros((2, n_mu, 3), dtype=np.int32)
    # Give inversion a non-trivial wrap on centroid 0 so inversion is visibly distinct.
    L_table[1, 0] = [1, 0, 0]

    # 3 IBZ q-points on 4x4x4:
    #   0: (0,0,0) -> self-negative (Gamma)
    #   1: (2,0,0) -> self-negative (TRIM, 2*2 % 4 == 0)
    #   2: (1,0,0) -> non-self-negative (-q = (3,0,0) != q)
    q_int = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0]], dtype=np.int32)
    sym = NS(
        active_symmetry_rows=np.array([0, 1], dtype=np.int32),
        q_irr_kgrid_int=q_int,
    )
    meta = NS(nkx=4, nky=4, nkz=4)

    # Deliberately break inversion symmetry in A (A != U_{-I} A U_{-I}^H)
    rng = np.random.default_rng(4302)
    a_np = rng.standard_normal((3, n_mu, n_mu)) + 1j * rng.standard_normal((3, n_mu, n_mu))
    face = NamedSharding(mesh_2x2, P(None, "x", "y"))
    a_dev = jax.device_put(jnp.asarray(a_np, jnp.complex128), face)

    q_frac_2 = np.array([0.25, 0.0, 0.0])
    qL = L_table[1] @ q_frac_2
    phase = np.exp(2j * np.pi * (qL[:, None] - qL[None, :]))
    expected_2 = phase * a_np[2][np.ix_(inv_perm, inv_perm)]

    for clp in (None, local_perm):
        plan = NS(
            n_sym_spatial=2,
            spatial_ops=ops,
            sym_perm=sym_perm,
            L_table=L_table,
            centroid_local_perm=clp,
            sym=sym,
        )
        assert _unitary_identity(plan) == 0
        mirror = _minus_q_mirror(plan, sym, meta, mesh_2x2)
        assert mirror is not None

        (mirrored_dev,) = mirror((a_dev,), 0, 3)
        mirrored = np.asarray(mirrored_dev)

        # q=0 (Gamma) and q=1 (TRIM (2,0,0)) MUST be exact copies of a_np (zero -I defect!)
        np.testing.assert_array_equal(mirrored[0], a_np[0])
        np.testing.assert_array_equal(mirrored[1], a_np[1])

        # q=2 ((1,0,0), q_frac=(0.25, 0, 0)) MUST be unfolded by spatial inversion row 1!
        np.testing.assert_allclose(mirrored[2], expected_2, rtol=1e-13, atol=1e-13)
        assert np.max(np.abs(mirrored[2] - a_np[2])) > 0.1

        # Pure self-negative span (0, 2) works identically
        (mirrored_sn,) = mirror((a_dev[:2],), 0, 2)
        np.testing.assert_array_equal(np.asarray(mirrored_sn), a_np[:2])
