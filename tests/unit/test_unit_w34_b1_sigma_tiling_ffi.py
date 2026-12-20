"""Wave 34 B1 unit tests: native FFI slab/window lg_project, slab-sliced batch_gram,
unified 3-axis Sigma tiling law, decoupled slab W-synthesis, and face SUMMA panel floor.

All tests run on CPU with 4 virtual devices (``XLA_FLAGS=--xla_force_host_platform_device_count=4``).
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _fake_mesh(px: int, py: int):
    return SimpleNamespace(shape={"x": int(px), "y": int(py)}, size=int(px * py))


def _emulate_cpp_lg_project_local(
    plus, partner, x_idx, y_idx,
    local_x, local_y, wraps, op_offsets, op_ids, op_anti,
    parent_mode, parent_scale, q_frac, q2_int, *,
    partner_transposed: bool = False,
):
    """Exact pure-JAX emulator of ``lorrax_lg_project`` C++ contract & math.

    Enforces every C++ handler precondition:
      - ``plus.shape == partner.shape == (B, ml, nl)``
      - ``m_global >= max(ml, nl)``
      - ``0 <= x_idx*ml + r < m_global`` and ``0 <= y_idx*nl + c < m_global``
      - For every op accessed, ``local_x in [0, ml)`` and ``local_y in [0, nl)``
      - When ``partner_transposed=False``, never requires ``x_idx == y_idx`` or ``ml == nl``
    """
    assert plus.shape == partner.shape and plus.ndim == 3
    B, ml, nl = (int(v) for v in plus.shape)
    m_global = int(local_x.shape[1])
    assert int(local_y.shape[1]) == m_global and int(wraps.shape[1]) == m_global
    assert m_global >= max(ml, nl), f"m_global={m_global} < max(ml={ml}, nl={nl})"
    if partner_transposed:
        assert ml == nl, "partner_transposed requires square local tile"
        on_diag = (x_idx == y_idx)
        partner_eff = jnp.where(on_diag, plus, partner).swapaxes(-1, -2)
    else:
        partner_eff = partner

    # Slice the active row [x_idx*ml : (x_idx+1)*ml] and col [y_idx*nl : (y_idx+1)*nl] views.
    lx = jax.lax.dynamic_slice_in_dim(local_x, x_idx * ml, ml, axis=1)
    ly = jax.lax.dynamic_slice_in_dim(local_y, y_idx * nl, nl, axis=1)
    wx = jax.lax.dynamic_slice_in_dim(wraps, x_idx * ml, ml, axis=1).astype(jnp.float64)
    wy = jax.lax.dynamic_slice_in_dim(wraps, y_idx * nl, nl, axis=1).astype(jnp.float64)

    cdtype = plus.dtype
    rdtype = jnp.finfo(cdtype).dtype

    def _one_parent(p):
        mode = parent_mode[p]
        scale = parent_scale[p].astype(rdtype)
        p_plus = plus[p]
        p_part = partner_eff[p]

        def _identity(_):
            return p_plus, p_part

        def _identity_fixed(_):
            avg = jnp.asarray(0.5, rdtype) * (p_plus + p_part)
            return avg, avg

        def _general(_):
            lo_e, hi_e = op_offsets[p], op_offsets[p + 1]
            qf = q_frac[p]

            def _step(idx, acc):
                w_acc, wt_acc = acc
                op = op_ids[idx]
                anti = op_anti[idx] != 0
                sx = lx[op]
                sy = ly[op]
                # Gather source[sx, sy]
                src_w = jnp.where(anti, p_part, p_plus)[sx[:, None], sy[None, :]]
                src_wt = jnp.where(anti, p_plus, p_part)[sx[:, None], sy[None, :]]
                diff_w = wx[op][:, None, :] - wy[op][None, :, :]
                angle = 2.0 * jnp.pi * jnp.einsum("i,mni->mn", qf, diff_w)
                ph = jnp.exp(1j * angle).astype(cdtype)
                ph_w = jnp.where(anti, jnp.conj(ph), ph)
                ph_wt = jnp.where(anti, ph, jnp.conj(ph))
                return w_acc + ph_w * src_w, wt_acc + ph_wt * src_wt

            w_s, wt_s = jax.lax.fori_loop(
                lo_e, hi_e, _step, (jnp.zeros_like(p_plus), jnp.zeros_like(p_part)))
            w_s = scale * w_s
            wt_s = scale * wt_s
            is_fixed = (mode == 4)
            avg = jnp.asarray(0.5, rdtype) * (w_s + wt_s)
            return jnp.where(is_fixed, avg, w_s), jnp.where(is_fixed, avg, wt_s)

        def _trim_paired(_):
            lo_e, hi_e = op_offsets[p], op_offsets[p + 1]
            q2 = q2_int[p]
            triv = (mode == 2)

            def _step(idx, acc):
                op = op_ids[idx]
                sx = lx[op]
                sy = ly[op]
                s_sum = p_plus[sx[:, None], sy[None, :]] + p_part[sx[:, None], sy[None, :]]
                par = ((wraps[op, x_idx * ml + jnp.arange(ml)] @ q2)[:, None]
                       - (wraps[op, y_idx * nl + jnp.arange(nl)] @ q2)[None, :]) & 1
                sgn = jnp.where(triv | (par == 0), jnp.asarray(1.0, rdtype), jnp.asarray(-1.0, rdtype))
                return acc + sgn * s_sum

            w_s = scale * jax.lax.fori_loop(lo_e, hi_e, _step, jnp.zeros_like(p_plus))
            return w_s, w_s

        # parent_mode: 0=general, 1=trim_odd, 2=trim_triv, 3=id, 4=general_fixed, 5=id_fixed
        return jax.lax.switch(
            mode,
            (_general, _trim_paired, _trim_paired, _identity, _general, _identity_fixed),
            None,
        )

    return jax.vmap(_one_parent)(jnp.arange(B, dtype=jnp.int32))


def _make_lg_fixture(mesh2x2):
    """Build a 2x2-mesh fixture with spatial + antiunitary ops, non-zero wraps, and mixed parents."""
    m = 16  # 8 local rows x 8 local cols per rank
    # 4 ops: 0=identity (spatial), 1=2-cycle inversion (spatial),
    #        2=TRS*id (antiunitary, row >= nsp=2), 3=TRS*inv (antiunitary)
    perm_id = np.arange(m, dtype=np.int32)
    perm_inv = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14], dtype=np.int32)
    packed_perm = np.stack([perm_id, perm_inv, perm_id, perm_inv], axis=0)
    local_x = np.stack([perm_id % 8, perm_inv % 8, perm_id % 8, perm_inv % 8], axis=0)
    local_y = local_x.copy()
    wraps = np.zeros((4, m, 3), dtype=np.int32)
    wraps[1, :, 0] = np.array([0, 1, 1, 0, 0, 1, 1, 0] * 2, dtype=np.int32)
    wraps[2, :, 1] = np.array([1, 0, 0, 1, 1, 0, 0, 1] * 2, dtype=np.int32)
    wraps[3, :, 0] = np.array([0, 1, 1, 0, 0, 1, 1, 0] * 2, dtype=np.int32)
    wraps[3, :, 1] = np.array([1, 0, 0, 1, 1, 0, 0, 1] * 2, dtype=np.int32)

    meta = SimpleNamespace(mu_basis=SimpleNamespace(n_packed=m))
    # Grid (4, 2, 1): q_idx 0=(0,0,0) Gamma TRIM, 2=(1,0,0) non-fixed,
    # 4=(2,0,0) zone-edge TRIM, 1=(0,1,0) zone-edge TRIM
    I3 = np.eye(3, dtype=int).tolist()
    mI3 = (-np.eye(3, dtype=int)).tolist()
    header = {
        "grid": [4, 2, 1],
        "q_irr_full_idx": [0, 2, 4, 1],
        "qirr": {"n_sym_spatial": 2},
        "operations": {
            "rotation": [I3, mI3, mI3, I3],
            "authorized_rows": [0, 1, 2, 3],
        },
    }
    tables = {
        "certificates": {
            "x": {"is_local": True, "local_perm": local_x},
            "y": {"is_local": True, "local_perm": local_y},
        },
        "packed_perm": packed_perm,
        "wraps": wraps,
        "policy": SimpleNamespace(kgrid=(4, 2, 1), trs_measured=True),
    }
    return meta, header, tables, m


# ── (a) Windowed native lorrax_lg_project FFI (square & rectangular) ──────────

def test_w34_b1_a_windowed_ffi_lg_project_square_and_rectangular_parity(mesh2x2, monkeypatch):
    """Native lorrax_lg_project FFI matches xla_reference() to <1e-13 on square & rectangular slabs."""
    from common.collectives import device_put_process_local
    from ffi import lg_project as lg_ffi
    from gw import qgrid_symmetry
    from gw.mpa import sigma_tangential as st

    monkeypatch.setattr(qgrid_symmetry, "tangential_operator_realizer",
                        lambda *a, **k: SimpleNamespace(is_identity=False))
    ffi_calls = []

    def _recording_ffi(*args, **kwargs):
        ffi_calls.append((tuple(int(v) for v in args[0].shape), bool(kwargs.get("partner_transposed", False))))
        return _emulate_cpp_lg_project_local(*args, **kwargs)

    # Clear realizer caches so monkeypatched FFI is exercised cleanly.
    st._CLOSED_LG_REALIZER_CACHE.clear()
    st._compiled_traced_lg_kernel.cache_clear()
    monkeypatch.setattr(lg_ffi, "lg_project_local", _recording_ffi)
    monkeypatch.setattr(lg_ffi, "is_lg_project_available", lambda m: not bool(lg_ffi._XLA_REFERENCE))

    meta, header, tables, m = _make_lg_fixture(mesh2x2)
    rng = np.random.default_rng(3401)
    b = 4
    plus_np = rng.standard_normal((b, m, m)) + 1j * rng.standard_normal((b, m, m))
    part_np = rng.standard_normal((b, m, m)) + 1j * rng.standard_normal((b, m, m))
    face_sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh2x2, P())
    plus_d = device_put_process_local(plus_np, face_sh)
    part_d = device_put_process_local(part_np, face_sh)

    # Full-panel XLA reference
    with lg_ffi.xla_reference():
        ref_full = st._tangential_panel_realizer(meta, header, (0, b), mesh_xy=mesh2x2, tables=tables)
        assert not ref_full.uses_ffi
        w_ref_full, wt_ref_full = [np.asarray(jax.device_get(x)) for x in ref_full(plus_d, part_d)]

    # 1. Full-panel FFI parity
    ffi_full = st._tangential_panel_realizer(meta, header, (0, b), mesh_xy=mesh2x2, tables=tables)
    assert ffi_full.uses_ffi
    w_ff, wt_ff = [np.asarray(jax.device_get(x)) for x in ffi_full(plus_d, part_d)]
    assert np.max(np.abs(w_ff - w_ref_full)) < 1e-13
    assert np.max(np.abs(wt_ff - wt_ref_full)) < 1e-13

    # 2. Square (4x4), Rectangular ml>nl (6x2), Rectangular ml<nl (2x6), and 1D (4x8) slabs/windows
    #    Test BOTH traced_tables=True and traced_tables=False, plus live/dead masking!
    cases = [
        # (R, S_nu, col_args, s, lo, hi, cs, clo, chi)
        (4, 4, True, 0, 0, 4, 0, 0, 4),   # square slab (0, 0)
        (4, 4, True, 4, 0, 4, 4, 0, 4),   # square slab (4, 4)
        (4, 4, True, 0, 0, 2, 4, 2, 4),   # square slab with dead rows/cols masked
        (6, 2, True, 2, 0, 4, 4, 0, 2),   # rectangular ml > nl (6 > 2), dead rows [4,6)
        (2, 6, True, 4, 0, 2, 2, 2, 6),   # rectangular ml < nl (2 < 6), dead cols [0,2)
        (4, 8, False, 2, 0, 4, 0, 0, 8),  # 1D row window (ml=4 < nl=8, col_args=False)
    ]
    seen_ffi_shapes: set[tuple] = set()
    for R, S_nu, col_args, s, lo, hi, cs, clo, chi in cases:
        # Build shard-sliced inputs [b, px*R, py*S_nu]
        p_sub = np.concatenate([
            np.concatenate([
                plus_np[:, rx * 8 + s:rx * 8 + s + R, cy * 8 + cs:cy * 8 + cs + S_nu]
                for cy in range(2)
            ], axis=2)
            for rx in range(2)
        ], axis=1)
        pt_sub = np.concatenate([
            np.concatenate([
                part_np[:, rx * 8 + s:rx * 8 + s + R, cy * 8 + cs:cy * 8 + cs + S_nu]
                for cy in range(2)
            ], axis=2)
            for rx in range(2)
        ], axis=1)
        p_sub_d = device_put_process_local(p_sub, face_sh)
        pt_sub_d = device_put_process_local(pt_sub, face_sh)
        s_d = device_put_process_local(np.int32(s), rep_sh)
        lo_d = device_put_process_local(np.int32(lo), rep_sh)
        hi_d = device_put_process_local(np.int32(hi), rep_sh)
        cs_d = device_put_process_local(np.int32(cs), rep_sh)
        clo_d = device_put_process_local(np.int32(clo), rep_sh)
        chi_d = device_put_process_local(np.int32(chi), rep_sh)

        for traced in (True, False):
            ffi_calls.clear()
            if col_args:
                r_ffi = st._tangential_subtile_realizer(
                    meta, header, (0, b), mesh_xy=mesh2x2, R=R, S_nu=S_nu,
                    tables=tables, traced_tables=traced)
            else:
                r_ffi = st._tangential_row_realizer(
                    meta, header, (0, b), mesh_xy=mesh2x2, R=R,
                    tables=tables, traced_tables=traced)
            assert r_ffi.uses_ffi is True
            with lg_ffi.xla_reference():
                if col_args:
                    r_xla = st._tangential_subtile_realizer(
                        meta, header, (0, b), mesh_xy=mesh2x2, R=R, S_nu=S_nu,
                        tables=tables, traced_tables=traced)
                else:
                    r_xla = st._tangential_row_realizer(
                        meta, header, (0, b), mesh_xy=mesh2x2, R=R,
                        tables=tables, traced_tables=traced)
                assert r_xla.uses_ffi is False

            def _call(fn):
                pos = (p_sub_d, pt_sub_d, s_d, lo_d, hi_d) + ((cs_d, clo_d, chi_d) if col_args else ())
                if traced:
                    tbls = tuple(
                        device_put_process_local(a, NamedSharding(mesh2x2, sp))
                        for a, sp in zip(fn.lg_tables_host, fn.lg_tables_specs)
                    )
                    return [np.asarray(jax.device_get(x)) for x in fn(*pos, tbls)]
                return [np.asarray(jax.device_get(x)) for x in fn(*pos)]

            shape_sig = (R, S_nu, col_args, traced)
            w_f, wt_f = _call(r_ffi)
            w_x, wt_x = _call(r_xla)
            if shape_sig not in seen_ffi_shapes:
                seen_ffi_shapes.add(shape_sig)
                assert len(ffi_calls) >= 1, f"FFI not traced on first call for {shape_sig}"
                assert all(pt_flag is False for _, pt_flag in ffi_calls)
            else:
                # Repeated shape hits @lru_cache compiled executable with ZERO re-tracing!
                assert len(ffi_calls) == 0, f"Unexpected re-trace on cached shape {shape_sig}"
            assert np.max(np.abs(w_f - w_x)) < 1e-13, (R, S_nu, col_args, traced)
            assert np.max(np.abs(wt_f - wt_x)) < 1e-13, (R, S_nu, col_args, traced)

            # Verify live slice matches full-panel reference and dead entries are exact zero.
            for rx in range(2):
                for cy in range(2):
                    blk_w = w_f[:, rx * R:(rx + 1) * R, cy * S_nu:(cy + 1) * S_nu]
                    blk_wt = wt_f[:, rx * R:(rx + 1) * R, cy * S_nu:(cy + 1) * S_nu]
                    ref_w = w_ref_full[:, rx * 8 + s + lo:rx * 8 + s + hi, cy * 8 + cs + clo:cy * 8 + cs + chi]
                    ref_wt = wt_ref_full[:, rx * 8 + s + lo:rx * 8 + s + hi, cy * 8 + cs + clo:cy * 8 + cs + chi]
                    assert np.max(np.abs(blk_w[:, lo:hi, clo:chi] - ref_w)) < 1e-13
                    assert np.max(np.abs(blk_wt[:, lo:hi, clo:chi] - ref_wt)) < 1e-13
                    mask = np.zeros((R, S_nu), dtype=bool)
                    mask[lo:hi, clo:chi] = True
                    assert np.all(blk_w[:, ~mask] == 0.0)
                    assert np.all(blk_wt[:, ~mask] == 0.0)

    # 3. @lru_cache kernel reuse across distinct spans with same structural shape
    r_p0 = st._tangential_subtile_realizer(
        meta, header, (0, 2), mesh_xy=mesh2x2, R=4, S_nu=4, tables=tables, traced_tables=True,
        pad_to=2, used_ops_override=(0, 1, 2, 3), pad_op_entries=8, force_csr=True)
    r_p1 = st._tangential_subtile_realizer(
        meta, header, (2, 4), mesh_xy=mesh2x2, R=4, S_nu=4, tables=tables, traced_tables=True,
        pad_to=2, used_ops_override=(0, 1, 2, 3), pad_op_entries=8, force_csr=True)
    assert r_p0._kernel_fn is r_p1._kernel_fn

    # 4. GPU production guard refuses silent _xla_local fallback outside xla_reference()
    monkeypatch.setattr(lg_ffi, "is_lg_project_available", lambda m: False)
    monkeypatch.setattr(lg_ffi, "_mesh_platform", lambda m: "CUDA")
    with pytest.raises(RuntimeError, match="production never falls back to _xla_local"):
        st._tangential_subtile_realizer(
            meta, header, (0, b), mesh_xy=mesh2x2, R=4, S_nu=4, tables=tables, traced_tables=True)
    with lg_ffi.xla_reference():
        r_ref_gpu = st._tangential_subtile_realizer(
            meta, header, (0, b), mesh_xy=mesh2x2, R=4, S_nu=4, tables=tables, traced_tables=True)
        assert not r_ref_gpu.uses_ffi

    st._CLOSED_LG_REALIZER_CACHE.clear()
    st._compiled_traced_lg_kernel.cache_clear()


# ── (b) Slab-sliced batch_gram (layout="local") & partner=True ────────────────

def test_w34_b1_b_slab_sliced_batch_gram_local_and_partner_parity(mesh2x2):
    """Slab-sliced batch_gram (including off-diagonal rectangular partner=True) matches NumPy to <1e-13."""
    from common.collectives import device_put_process_local
    from distrib_la import batch_gram, batch_layout

    rng = np.random.default_rng(3402)
    px, py = 2, 2
    nb = 5  # 5 % 4 != 0 exercises _real_rows padding!
    m, n, K = 12, 16, 10  # l_r = 6, l_c = 8
    l_r, l_c = m // px, n // py
    rep_sh = NamedSharding(mesh2x2, P())

    b_np = rng.standard_normal((nb, m, K)) + 1j * rng.standard_normal((nb, m, K))
    c_np = rng.standard_normal((nb, n, K)) + 1j * rng.standard_normal((nb, n, K))
    w_np = rng.standard_normal((nb, K)) + 1j * rng.standard_normal((nb, K))
    bounds_np = np.array([[0, 7], [2, 9], [3, 3], [1, 10], [4, 8]], dtype=np.int32)

    b_dev = batch_layout(device_put_process_local(b_np, rep_sh), mesh2x2)
    c_dev = batch_layout(device_put_process_local(c_np, rep_sh), mesh2x2)
    w_dev = batch_layout(device_put_process_local(w_np, rep_sh), mesh2x2)
    bnd_dev = batch_layout(device_put_process_local(bounds_np, rep_sh), mesh2x2)

    def _ref_slab(left_a, right_a, rs, s_mu, cs, s_nu):
        row_idx = np.concatenate([rx * l_r + np.arange(rs, rs + s_mu) for rx in range(px)])
        col_idx = np.concatenate([cy * l_c + np.arange(cs, cs + s_nu) for cy in range(py)])
        w_out = np.zeros((nb, px * s_mu, py * s_nu), dtype=np.complex128)
        wt_out = np.zeros_like(w_out)
        for q in range(nb):
            lo, hi = int(bounds_np[q, 0]), int(bounds_np[q, 1])
            if hi <= lo:
                continue
            b_q = left_a[q][row_idx, lo:hi]
            c_q = right_a[q][col_idx, lo:hi]
            d_q = w_np[q, lo:hi]
            w_out[q] = (b_q * d_q[None, :]) @ c_q.conj().T
            wt_out[q] = (b_q.conj() * d_q[None, :]) @ c_q.T
        return w_out, wt_out

    # 1. Self-Gram (same_factor, square m=12) on off-diagonal rectangular slab (rs=2,S_mu=4) x (cs=0,S_nu=2)
    b_sq_np = b_np
    b_sq_dev = b_dev
    for rs, s_mu, cs, s_nu in ((0, 3, 3, 3), (2, 4, 0, 2), (1, 2, 2, 4), (0, 6, 0, 6)):
        w_g, wt_g = batch_gram(
            b_sq_dev, w_dev, bnd_dev, mesh=mesh2x2, nbatch=nb, partner=True,
            row_slice=(rs, s_mu), col_slice=(cs, s_nu),
        )
        # Note: for self-Gram n == m == 12 so l_c_sq = 6!
        row_idx = np.concatenate([rx * 6 + np.arange(rs, rs + s_mu) for rx in range(px)])
        col_idx = np.concatenate([cy * 6 + np.arange(cs, cs + s_nu) for cy in range(py)])
        w_ref = np.zeros((nb, px * s_mu, py * s_nu), dtype=np.complex128)
        wt_ref = np.zeros_like(w_ref)
        for q in range(nb):
            lo, hi = int(bounds_np[q, 0]), int(bounds_np[q, 1])
            if hi > lo:
                b_i = b_sq_np[q][row_idx, lo:hi]
                b_j = b_sq_np[q][col_idx, lo:hi]
                d_q = w_np[q, lo:hi]
                w_ref[q] = (b_i * d_q[None, :]) @ b_j.conj().T
                wt_ref[q] = (b_i.conj() * d_q[None, :]) @ b_j.T
        assert np.max(np.abs(np.asarray(jax.device_get(w_g)) - w_ref)) < 1e-13
        assert np.max(np.abs(np.asarray(jax.device_get(wt_g)) - wt_ref)) < 1e-13

    # 2. Non-Hermitian right != None (b_I != c_J) on rectangular off-diagonal slab
    w_nh, wt_nh = batch_gram(
        b_dev, w_dev, bnd_dev, mesh=mesh2x2, nbatch=nb, right=c_dev, partner=True,
        row_slice=(2, 4), col_slice=(3, 5),
    )
    w_nh_ref, wt_nh_ref = _ref_slab(b_np, c_np, 2, 4, 3, 5)
    assert np.max(np.abs(np.asarray(jax.device_get(w_nh)) - w_nh_ref)) < 1e-13
    assert np.max(np.abs(np.asarray(jax.device_get(wt_nh)) - wt_nh_ref)) < 1e-13

    # 3. Real factors with complex weights: partner must equal value AND retain imag(w)!
    b_real_np = rng.standard_normal((nb, m, K))
    b_real_dev = batch_layout(device_put_process_local(b_real_np, rep_sh), mesh2x2)
    w_rc, wt_rc = batch_gram(
        b_real_dev, w_dev, bnd_dev, mesh=mesh2x2, nbatch=nb, partner=True,
        row_slice=(1, 3), col_slice=(2, 4),
    )
    w_rc_np = np.asarray(jax.device_get(w_rc))
    wt_rc_np = np.asarray(jax.device_get(wt_rc))
    row_rc = np.concatenate([rx * 6 + np.arange(1, 4) for rx in range(px)])
    col_rc = np.concatenate([cy * 6 + np.arange(2, 6) for cy in range(py)])
    ref_rc = np.zeros_like(w_rc_np)
    for q in range(nb):
        lo, hi = int(bounds_np[q, 0]), int(bounds_np[q, 1])
        if hi > lo:
            ref_rc[q] = (b_real_np[q][row_rc, lo:hi] * w_np[q, lo:hi][None, :]) @ b_real_np[q][col_rc, lo:hi].T
    assert np.max(np.abs(w_rc_np - ref_rc)) < 1e-13
    assert np.max(np.abs(wt_rc_np - ref_rc)) < 1e-13


# ── (c) Unified 3-axis chooser across canonical regimes & zero live-room jitter ─

def test_w34_b1_c_unified_3axis_chooser_canonical_regimes_and_warm_cache(monkeypatch):
    """3-axis chooser hits NiO, Fe 6GB/40GB, and MoS2 8x8 with ZERO memory.room sensitivity."""
    from gw.ppm_tau_kernel import choose_sigma_3axis_plan
    from lxkit import memory

    # Warm-cache invariant: memory.room(bucketed=False) MUST NEVER be invoked!
    def _forbid_live_room(*args, **kwargs):
        raise AssertionError("3-axis chooser must NEVER read live memory.room(bucketed=False)!")

    monkeypatch.setattr(memory, "room", _forbid_live_room)

    # Scratch model matching A100-40GB 164 KiB opt-in shared memory.
    from common.fft_helpers import klead_unfold_scratch_bytes

    def _a100_scratch(kgrid, ns, fused_w=True):
        return lambda pairs: klead_unfold_scratch_bytes(
            kgrid, ns, int(pairs), optin=163840, fused_w=fused_w)

    # 1. NiO (Nk=64, Nq=14, N_mu=2116, P=4, 16 GB) -> ("axis", (1, 1), R=1058)
    nio = choose_sigma_3axis_plan(
        nk=64, n_parent=14, n_w=14, n_mu=2116, nb=100, nb_sig=40, ns=1, kmax=1200,
        mesh_xy=_fake_mesh(2, 2), kgrid=(4, 4, 4), budget_bytes=16.0e9,
        scratch_fn=_a100_scratch((4, 4, 4), 1),
    )
    assert nio["w_layout"] == "axis"
    assert nio["slab_grid"] == (1, 1)
    assert nio["R"] == 1058
    assert nio["peak_bytes"] <= 0.85 * 16.0e9

    # 2a. Fe 20x20x20 at 6 GB (16-op orbits -> 16-row blocks):
    #     Branch-and-bound window cost ``area * (3 + n_win)`` picks (1, 3) with R=64
    #     (15 total windows vs 38 windows for (1, 2) at R=16) with peak <= 0.85 * 6.0 GB.
    fe_cuts_156 = list(range(16, 145, 16)) + [156] + list(range(172, 300, 16))
    fe_6g = choose_sigma_3axis_plan(
        nk=8000, n_parent=641, n_w=641, n_mu=1200, nb=120, nb_sig=20, ns=2, kmax=1200,
        mesh_xy=_fake_mesh(4, 4), kgrid=(20, 20, 20), budget_bytes=6.0e9,
        row_cuts=fe_cuts_156, col_cuts=fe_cuts_156,
        scratch_fn=_a100_scratch((20, 20, 20), 2),
    )
    assert fe_6g["w_layout"] == "local", fe_6g
    assert fe_6g["slab_grid"] == (1, 3), fe_6g
    assert fe_6g["R"] >= 48, fe_6g
    assert fe_6g["peak_bytes"] <= 6.0e9 and fe_6g["peak_bytes"] <= 0.85 * 6.0e9, fe_6g

    # 2b. Fe 20x20x20 at 40 GB -> ("axis", (1, 1))
    fe_40g = choose_sigma_3axis_plan(
        nk=8000, n_parent=641, n_w=641, n_mu=1200, nb=120, nb_sig=20, ns=2, kmax=1200,
        mesh_xy=_fake_mesh(4, 4), kgrid=(20, 20, 20), budget_bytes=40.0e9,
        row_cuts=fe_cuts_156, col_cuts=fe_cuts_156,
        scratch_fn=_a100_scratch((20, 20, 20), 2),
    )
    assert fe_40g["w_layout"] == "axis", fe_40g
    assert fe_40g["slab_grid"] == (1, 1), fe_40g
    assert fe_40g["peak_bytes"] <= 0.85 * 40.0e9, fe_40g

    # 3. MoS2 8x8 at 32 GB (Nk=9, Nq=5 < P/2=8, N_mu=60k, Kmax=8000, nb=20032, nb_sig=1216)
    #    -> ("face", (6, 4)) with R=2500, n_r_windows=1 (24 total windows vs 240 windows
    #    for (5, 3) at R=195 under branch-and-bound window cost ``area * (3 + n_win)``).
    mos2 = choose_sigma_3axis_plan(
        nk=9, n_parent=5, n_w=5, n_mu=60000, nb=20032, nb_sig=1216, ns=1, kmax=8000,
        mesh_xy=_fake_mesh(4, 4), kgrid=(3, 3, 1), budget_bytes=32.0e9,
        scratch_fn=_a100_scratch((3, 3, 1), 1),
    )
    assert mos2["w_layout"] == "face", mos2
    assert mos2["slab_grid"] == (6, 4), mos2
    assert mos2["n_r_windows"] == 1 and mos2["R"] == 2500, mos2
    assert mos2["peak_bytes"] <= 0.85 * 32.0e9, mos2

    # 4. Also verify AST of ppm_tau_kernel contains ZERO calls to .room(...)
    import ast
    from gw import ppm_tau_kernel as ptk
    tree = ast.parse(open(ptk.__file__).read())
    room_calls = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "room"
    ]
    assert room_calls == [], f"Found forbidden memory.room(...) calls in ppm_tau_kernel at lines {room_calls}"


# ── (d) Decoupled slab W-synthesis + inner R-slice parity & single-call proof ──

def test_w34_b1_d_decoupled_slab_sigma_parity_and_call_count(mesh2x2, monkeypatch):
    """Decoupled slab W-synth + inner R-slice matches full-panel Sigma to <1e-13 (n_br=1 & n_br=2),
    and invokes W-synthesis ONCE per slab (NOT once per inner R-window)."""
    from common.collectives import device_put_process_local
    from distrib_la import batch_layout
    from gw import qgrid_symmetry
    from gw.mpa import sigma_synthesis_tau as sst
    from gw.mpa import sigma_tangential as st
    from gw.ppm_tau_kernel import SigmaSubTile2DPlan
    from gw.subtile_stream import scan_passes
    from symmetry_maps import QirrOperator, device_load_tables

    monkeypatch.setattr(qgrid_symmetry, "tangential_operator_realizer",
                        lambda *a, **k: SimpleNamespace(is_identity=False))

    rng = np.random.default_rng(3404)
    kgrid = (2, 2, 1)
    nk = 4
    n_parent = 4
    n_w = 4
    nb, nb_sig = 4, 4
    ns = 1
    m = 8  # local_rows = 4, nu = 4
    K = 6

    # Trivial identity symmetry maps on kgrid=(2,2,1) with 2-cycle cuts at 2
    perm_id = np.arange(m, dtype=np.int32)[None, :]
    local_id = (np.arange(m, dtype=np.int32) % 4)[None, :]
    wraps_0 = np.zeros((1, m, 3), dtype=np.int32)
    meta = SimpleNamespace(
        nkx=2, nky=2, nkz=1,
        mu_basis=SimpleNamespace(n_packed=m, n_logical=m, active_mask=np.ones(m, dtype=bool)),
    )
    q_irr_frac = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid, dtype=np.float64)
    header = {
        "representation": "scalar-trs-even-s",
        "grid": list(kgrid),
        "n_q_irr": n_w,
        "n_q_full": nk,
        "n_mu_logical": m,
        "nspinor": ns,
        "Kmax": K,
        "q_irr_full_idx": list(range(n_w)),
        "qirr": {
            "irr_idx_q": list(range(nk)),
            "q_irr_frac": q_irr_frac.tolist(),
            "n_sym_spatial": 1,
        },
        "operations": {
            "rotation": [np.eye(3, dtype=int).tolist()],
            "authorized_rows": [0],
        },
    }
    tables_0 = {
        "parent_span": (0, n_w),
        "rows": np.arange(nk, dtype=np.int32),
        "parent_rows": np.arange(nk, dtype=np.int32),
        "sym_rows": np.zeros(nk, dtype=np.int32),
        "policy": SimpleNamespace(kgrid=kgrid, trs_measured=True, unfold_sym_idx=np.zeros(nk, dtype=np.int32)),
        "q_frac": q_irr_frac,
        "packed_perm": perm_id,
        "wraps": wraps_0,
        "certificates": {
            "x": {"is_local": True, "local_perm": local_id},
            "y": {"is_local": True, "local_perm": local_id},
        },
        "n_sym_spatial": 1,
    }
    q_wedge = QirrOperator(
        values=None,
        irr_idx=np.arange(nk, dtype=np.int32),
        sym_idx=np.zeros(nk, dtype=np.int32),
        sym_perm=perm_id,
        L_table=wraps_0,
        q_irr_frac=q_irr_frac,
        n_sym_spatial=1,
        full_rows=np.arange(nk, dtype=np.int32),
        trs_rule="pair_transpose",
    )
    w_load_dev = device_load_tables(q_wedge.load_tables(mesh2x2), mesh2x2)
    g_tables_host = q_wedge.load_tables(mesh2x2)

    class _DummyKPlan:
        def __init__(self):
            self.n_parent = n_parent
            self.n_full = nk
            self.mesh_xy = mesh2x2
            self.parent_full_rows = np.arange(nk, dtype=np.int32)
            self.sym_idx = np.zeros(nk, dtype=np.int32)
            self.n_sym_spatial = 1

        def unfold_load_tables(self):
            return g_tables_host

        def parent_rows(self, x):
            return x

    k_plan = _DummyKPlan()
    rep_sh = NamedSharding(mesh2x2, P())

    # Random wavefunctions & energies/masks
    psi_np = rng.standard_normal((n_parent, nb, m, ns)) + 1j * rng.standard_normal((n_parent, nb, m, ns))
    E_A_np = rng.uniform(-1.0, 1.0, size=(n_parent, nb))
    mask_A_np = np.ones((n_parent, nb), dtype=bool)
    # Factors [n_w, m, 1, K] and poles2 [n_w, K]
    b_fac_np = rng.standard_normal((n_w, m, 1, K)) + 1j * rng.standard_normal((n_w, m, 1, K))
    poles2_np = rng.uniform(0.2, 2.5, size=(n_w, K))
    intervals_np = np.array([[0, 5], [1, 6], [0, 4], [2, 6]], dtype=np.int32)
    e_ref_a = device_put_process_local(np.float64(0.1), rep_sh)
    e_ref_b = device_put_process_local(np.float64(0.2), rep_sh)
    t_node = device_put_process_local(np.complex128(0.35 - 0.15j), rep_sh)
    E_A_d = device_put_process_local(E_A_np, rep_sh)
    mask_A_d = device_put_process_local(mask_A_np, rep_sh)
    iv_d = device_put_process_local(intervals_np, rep_sh)

    # Full axis operands for reference
    psi_xn_ax = device_put_process_local(
        psi_np.transpose(0, 2, 3, 1), NamedSharding(mesh2x2, P(None, "x", None, None)))
    psi_yr_ax = device_put_process_local(
        psi_np.transpose(0, 1, 2, 3).reshape(n_parent, nb, m * ns), NamedSharding(mesh2x2, P(None, None, "y")))
    psi_proj_xr = device_put_process_local(
        psi_np.transpose(0, 1, 3, 2), NamedSharding(mesh2x2, P(None, None, None, "x")))
    psi_proj_yn = device_put_process_local(
        psi_np.transpose(0, 3, 2, 1), NamedSharding(mesh2x2, P(None, None, "y", None)))
    prepared_full = (psi_xn_ax, psi_yr_ax, psi_proj_xr, psi_proj_yn)

    # Build 2x2 slab plan: S_rows=2, S_cols=2, R=1, W_max=2 (2 inner R-windows per slab!)
    slab_plan = SigmaSubTile2DPlan(
        n_row_slabs=2, n_col_slabs=2, R=1, S_rows=2, S_cols=2, W_max=2,
        row_starts=(0, 2), row_spans=((0, 2), (0, 2)),
        row_windows=(
            np.array([[0, 0, 0, 1], [1, 1, 0, 1]], dtype=np.int32),
            np.array([[2, 0, 0, 1], [3, 1, 0, 1]], dtype=np.int32),
        ),
        col_starts=(0, 2), col_spans=((0, 2), (0, 2)),
        sum_layout="axis", subtile_psi=True,
    )

    # Build axis-layout and local-layout WSynthesis objects cleanly
    def _make_wsyn(w_layout):
        from distrib_la import gemm_plan
        is_loc = (w_layout == "local")
        fspecs = None if is_loc else st._tangential_factor_specs(w_layout)
        if is_loc:
            bx_d = batch_layout(device_put_process_local(b_fac_np[:, :, 0, :], rep_sh), mesh2x2)
            pp_d = batch_layout(device_put_process_local(poles2_np, rep_sh), mesh2x2)
            pf, pp = ((bx_d, None),), (pp_d,)
        else:
            bx_d = device_put_process_local(b_fac_np, NamedSharding(mesh2x2, fspecs[0]))
            by_d = device_put_process_local(b_fac_np, NamedSharding(mesh2x2, fspecs[1]))
            pp_d = device_put_process_local(poles2_np, rep_sh)
            pf, pp = ((bx_d, by_d),), (pp_d,)
        realize_full = st._tangential_panel_realizer(
            meta, header, (0, n_w), mesh_xy=mesh2x2, tables=tables_0, traced_tables=True)
        lg_full = (tuple(
            device_put_process_local(a, NamedSharding(mesh2x2, sp))
            for a, sp in zip(realize_full.lg_tables_host, realize_full.lg_tables_specs)
        ),)
        gemm_full = None if is_loc else gemm_plan(
            mesh2x2, m=m, k=K, n=m, nq=n_w, dtype=np.complex128, layout=w_layout,
            enable_active_range=True, warmup=False)

        def w_kernel(f_bp, p_bp, iv, load, lg_bp, e_ref, t):
            plus, part = st.synthesize_tangential_parents(
                *f_bp[0], p_bp[0], jnp.clip(iv, 0, K), e_ref, t,
                mesh_xy=mesh2x2, gemm=gemm_full, layout=w_layout, active_range=True)
            w_o, wt_o = realize_full(plus, part, lg_bp[0])
            return w_o, wt_o, load

        syn = st.WSynthesis(
            w_kernel,
            lambda _sp, iv, _pf=pf, _pp=pp, _lg=lg_full: (_pf, _pp, iv, w_load_dev, _lg),
            lambda _pf=pf, _pp=pp: (_pf, _pp),
            lambda _r=None: None,
            0, ("test-wsyn", w_layout, m, K),
        )
        syn.q_wedge = q_wedge
        syn.layout = w_layout
        syn.branch_orientation = lambda _sp: "pair"
        syn.w_kernel_for = lambda _sp: w_kernel
        syn._subtile_synth = dict(
            header=header, layout=w_layout, width=K, n_chunks=1, chunked=False,
            panels=(dict(span=(0, n_w), count=n_w, pad_count=n_w, tables=tables_0, identity=False),),
            weights_fn=st._tangential_weights, nq=n_w, m=m, factor_specs=fspecs,
        )
        return syn

    # Count trace invocations of synthesize_tangential_slab to prove it is NOT inside the R-scan!
    orig_synth_slab = sst.synthesize_tangential_slab
    trace_calls = []

    def _counting_synth_slab(*args, **kwargs):
        trace_calls.append(kwargs.get("S_mu"))
        return orig_synth_slab(*args, **kwargs)

    monkeypatch.setattr(sst, "synthesize_tangential_slab", _counting_synth_slab)

    from ffi import fft as fft_ffi
    with fft_ffi.xla_reference():
        for brackets in (None, ((0, 2), (2, 4))):
            spec = sst._SigmaWindowSpec(
                sigma_axis=SimpleNamespace(carrier=nb_sig, logical=nb_sig),
                brackets=brackets, bracketed=(brackets is not None),
                face_kwargs=dict(face_shape=(n_parent, nb, m, ns), face_band_extent=nb_sig, layout="axis"),
                k_unfold_plan=k_plan, spatial_shape=(n_parent, nb_sig, nb_sig),
                output_sharding=NamedSharding(mesh2x2, P(None, None, "x", "y")),
                rep_sharding=rep_sh, defer_finish=False, reduce_fn=None, deferred_reduce=None,
                omega_axis=0, omega=None, keep=None, n_counts=1, n_matrix=1,
                acc_shape=(n_parent, nb_sig, nb_sig), tau_capacity=1,
            )
            # Full-panel 1x1 reference (axis)
            syn_ref = _make_wsyn("axis")
            tau_ref = sst._build_scalar_synthesis_tau(spec, syn_ref, prepared_full, "axis", meta, mesh2x2, slab_plan=None)
            k_ref = tau_ref.window_kernel("cond")
            args_ref = tau_ref.window_arguments(psi_xn_ax, psi_proj_xr, E_A_d, mask_A_d, e_ref_a, e_ref_b, "cond", iv_d)
            sig_ref = np.asarray(jax.device_get(k_ref(*args_ref, t_node, np.int32(1))))

            # Test decoupled 2x2 slab (R=1, W_max=2) for ALL THREE layouts: "local", "axis", AND "face"!
            for w_layout in ("local", "axis", "face"):
                trace_calls.clear()
                syn_sl = _make_wsyn(w_layout)
                tau_sl = sst._build_scalar_synthesis_tau(
                    spec, syn_sl, prepared_full, "axis", meta, mesh2x2, slab_plan=slab_plan)
                k_sl = tau_sl.window_kernel("cond")
                full_fac = syn_sl.resident_operands()[0]
                slicer_y = (
                    None if w_layout == "local"
                    else st._slice_tangential_col_factor_program(mesh2x2, 2, st._tangential_factor_specs(w_layout)[1], 1)
                )
                acc = np.zeros_like(sig_ref)
                for c_idx in range(2):
                    cs = int(slab_plan.col_starts[c_idx])
                    clo, chi = slab_plan.col_spans[c_idx]
                    cs_d = device_put_process_local(np.int32(cs), rep_sh)
                    # Slice right psi/proj to S_cols=2 per Y-rank
                    col_idx_g = np.concatenate([cy * 4 + np.arange(cs, cs + 2) for cy in range(2)])
                    yr_c = device_put_process_local(
                        psi_np[:, :, col_idx_g, 0], NamedSharding(mesh2x2, P(None, None, "y")))
                    yn_c = device_put_process_local(
                        psi_np[:, :, col_idx_g, :].transpose(0, 3, 2, 1), NamedSharding(mesh2x2, P(None, None, "y", None)))
                    fac_c = full_fac if slicer_y is None else ((full_fac[0][0], slicer_y(full_fac[0][1], cs_d)),)
                    for b_idx in range(2):
                        rs = int(slab_plan.row_starts[b_idx])
                        rlo, rhi = slab_plan.row_spans[b_idx]
                        row_idx_g = np.concatenate([rx * 4 + np.arange(rs, rs + 2) for rx in range(2)])
                        xn_b = device_put_process_local(
                            psi_np[:, :, row_idx_g, :].transpose(0, 2, 3, 1),
                            NamedSharding(mesh2x2, P(None, "x", None, None)))
                        xr_b = device_put_process_local(
                            psi_np[:, :, row_idx_g, :].transpose(0, 1, 3, 2), NamedSharding(mesh2x2, P(None, None, None, "x")))
                        col_spec_d = device_put_process_local(
                            np.asarray([cs, clo, chi, rs, rlo, rhi], dtype=np.int32), rep_sh)
                        win_d = device_put_process_local(slab_plan.row_windows[b_idx], rep_sh)
                        args_sl = tau_sl.window_arguments(
                            xn_b, xr_b, E_A_d, mask_A_d, e_ref_a, e_ref_b, "cond", iv_d,
                            right=(yr_c, yn_c), factors_override=fac_c,
                            slab_windows=win_d, col_spec=col_spec_d)
                        acc += np.asarray(jax.device_get(k_sl(*args_sl, t_node, np.int32(1))))

                rel_err = float(np.max(np.abs(acc - sig_ref))) / max(1.0, float(np.max(np.abs(sig_ref))))
                assert rel_err < 1e-13, (brackets, w_layout, rel_err)
                # Compiled ONCE on slab 0: trace_calls has length 1 with S_mu == S_rows == 2 (NOT R == 1!).
                assert trace_calls == [2], f"Expected 1 slab-level W-synthesis trace (S_mu=2), got {trace_calls}"

    # Verify traced (W, 3) windows in scan_passes (zero baked HLO constant!)
    @jax.jit
    def _scan_traced(win_dev, x):
        return scan_passes(win_dev, lambda s, lo, hi, a: a + s + lo + hi, x)

    w_a = jnp.array([[0, 0, 2], [2, 0, 2]], dtype=jnp.int32)
    w_b = jnp.array([[1, 0, 3], [4, 1, 2]], dtype=jnp.int32)
    jaxpr = jax.make_jaxpr(_scan_traced)(w_a, jnp.int32(0))
    assert len(jaxpr.jaxpr.invars) == 2 and tuple(jaxpr.jaxpr.invars[0].aval.shape) == (2, 3)
    assert int(_scan_traced(w_a, jnp.int32(0))) == (0 + 0 + 2) + (2 + 0 + 2)
    assert int(_scan_traced(w_b, jnp.int32(0))) == (1 + 0 + 3) + (4 + 1 + 2)


# ── (e) green_panel_bytes prevents 300-panel SUMMA collapse on small R ────────

def test_w34_b1_e_green_panel_bytes_prevents_summa_collapse():
    """Decoupled green_panel_bytes keeps Fe R=16, S_cols=156 at <=8 panels (not 300-panel cap=1)."""
    from distrib_la._panel_matmul import _interleaved_width
    from gw.greens_function_kernel import green_panel_bytes

    mesh4x4 = _fake_mesh(4, 4)
    # Exact Fe 20x20x20 R=16, S_cols=156 face-SUMMA tile (was 25.6 MB -> cap=1 -> 300 panels!)
    nq, m_tile, n_tile, k_full = 641, 4 * 16, 4 * 156, 1200
    kl = k_full // 4  # local k columns per rank (300)
    per_col = 16 * nq * (16 + 156)

    # Under 6 GB Fe budget (room=4.5 GB -> 0.25*room clamped to TILE_BYTES=1 GiB): n_panels == 4 <= 8!
    pb_full = green_panel_bytes(n_rows=nq, m=m_tile, n=n_tile, mesh=mesh4x4, room=4.5e9)
    assert pb_full >= (512 << 20), f"green_panel_bytes collapsed to {pb_full / (1 << 20):.1f} MiB"
    w_full = _interleaved_width(k_full, 4, max(1, pb_full // per_col))
    n_panels_full = -(-kl // w_full)
    assert w_full >= 38 and n_panels_full <= 8, (
        f"Expected <=8 SUMMA panels on Fe R=16x156, got {n_panels_full} (local width={w_full})")

    # Even at tighter room=2.0 GB: still >=256 MiB and never collapses to cap=1 (300 panels)!
    pb = green_panel_bytes(n_rows=nq, m=m_tile, n=n_tile, mesh=mesh4x4, room=2.0e9)
    assert pb >= (256 << 20), f"green_panel_bytes collapsed to {pb / (1 << 20):.1f} MiB"
    width = _interleaved_width(k_full, 4, max(1, pb // per_col))
    n_panels = -(-kl // width)
    assert width > 1 and n_panels <= 16, (
        f"SUMMA collapsed on tight room: n_panels={n_panels}, local width={width}")

    # Tight explicit room still obeys 0.25 * room (and never falls below 1 column)
    pb_tight = green_panel_bytes(n_rows=nq, m=m_tile, n=n_tile, mesh=mesh4x4, room=128 << 20)
    assert pb_tight <= (32 << 20) and pb_tight >= per_col


# ── Tail-panel padding single-executable reuse in _tangential_w_synthesis ─────

def test_w34_b1_tail_panel_padding_single_executable(mesh2x2, monkeypatch):
    """Multi-panel _tangential_w_synthesis pads tail panel count < bcap so all panels share ONE executable."""
    from common.collectives import device_put_process_local
    from ffi import lg_project as lg_ffi
    from gw import qgrid_symmetry
    from gw.mpa import sigma_tangential as st

    monkeypatch.setattr(qgrid_symmetry, "tangential_operator_realizer",
                        lambda *a, **k: SimpleNamespace(is_identity=False))
    monkeypatch.setattr(lg_ffi, "lg_project_local", _emulate_cpp_lg_project_local)
    monkeypatch.setattr(lg_ffi, "is_lg_project_available", lambda m: not bool(lg_ffi._XLA_REFERENCE))
    st._CLOSED_LG_REALIZER_CACHE.clear()
    st._compiled_traced_lg_kernel.cache_clear()
    st._SYNTHESIS_PROGRAMS.clear()

    rng = np.random.default_rng(3405)
    m, K, nq = 8, 6, 5  # bcap=3 -> panels (0, 3) [count=3] and (3, 5) [count=2 padded to 3]
    kgrid = (5, 1, 1)
    perm_id = np.arange(m, dtype=np.int32)
    perm_inv = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32)
    packed = np.stack([perm_id, perm_inv], axis=0)
    loc = np.stack([perm_id % 4, perm_inv % 4], axis=0)
    wraps = np.zeros((2, m, 3), dtype=np.int32)
    wraps[1, :, 0] = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
    q_frac = np.stack(np.unravel_index(np.arange(nq), kgrid), axis=1) / np.asarray(kgrid, dtype=np.float64)
    header = {
        "representation": "scalar-trs-even-s",
        "grid": list(kgrid),
        "n_q_irr": nq,
        "n_q_full": nq,
        "n_mu_logical": m,
        "nspinor": 1,
        "Kmax": K,
        "q_irr_full_idx": list(range(nq)),
        "qirr": {"irr_idx_q": list(range(nq)), "q_irr_frac": q_frac.tolist(), "n_sym_spatial": 2},
        "operations": {
            "rotation": [np.eye(3, dtype=int).tolist(), (-np.eye(3, dtype=int)).tolist()],
            "authorized_rows": [0, 1],
        },
    }
    meta = SimpleNamespace(
        mu_basis=SimpleNamespace(n_packed=m, n_logical=m, active_mask=np.ones(m, dtype=bool)),
        tangential_capacity=None,
    )
    monkeypatch.setattr(
        qgrid_symmetry, "tangential_packed_action",
        lambda _m, _h, mesh_xy: (packed, wraps, {"x": {"is_local": True, "local_perm": loc},
                                                 "y": {"is_local": True, "local_perm": loc}}))
    monkeypatch.setattr(
        qgrid_symmetry, "qgrid_trs_policy_from_tangential_store",
        lambda _h, announce=False: SimpleNamespace(
            kgrid=kgrid, trs_measured=True, unfold_sym_idx=np.zeros(nq, dtype=np.int32)))

    # Mock store reader returning deterministic factors for any q_span
    from file_io import tangential_store as tstore
    width_k = tstore.face_width(mesh2x2, K)
    b_all = rng.standard_normal((nq, m, 1, width_k)) + 1j * rng.standard_normal((nq, m, 1, width_k))
    p_all = rng.uniform(0.3, 2.0, size=(nq, width_k))

    def _fake_read(_io, span, *, meta, header, column_span=None, orientations=("x", "y")):
        lo, hi = span
        x_sh = NamedSharding(mesh2x2, P(None, "x", None, "y"))
        y_sh = NamedSharding(mesh2x2, P(None, "y", None, "x"))
        r_sh = NamedSharding(mesh2x2, P())
        x_d = device_put_process_local(b_all[lo:hi], x_sh)
        y_d = device_put_process_local(b_all[lo:hi], y_sh) if "y" in orientations else None
        p_d = device_put_process_local(p_all[lo:hi], r_sh)
        return x_d, y_d, p_d, None

    monkeypatch.setattr(tstore, "read_tangential_faces", _fake_read)

    rep_sh = NamedSharding(mesh2x2, P())
    iv_d = device_put_process_local(np.array([[0, K], [1, K], [0, 4], [2, 5], [0, 3]], dtype=np.int32), rep_sh)
    e_ref = device_put_process_local(np.float64(0.1), rep_sh)
    t_val = device_put_process_local(np.complex128(0.25 - 0.1j), rep_sh)

    syn_1 = st._tangential_w_synthesis(
        None, meta, header, None, {"parent_capacity": nq, "column_capacity": K},
        mesh_xy=mesh2x2, layout="axis")
    syn_2 = st._tangential_w_synthesis(
        None, meta, header, None, {"parent_capacity": 3, "column_capacity": K},
        mesh_xy=mesh2x2, layout="axis")

    # Verify BOTH panels of syn_2 (count=3 and tail count=2 padded to 3) share ONE executable!
    p0, p1 = syn_2._subtile_synth["panels"]
    assert p0["pad_count"] == 3 and p1["pad_count"] == 3 and p1["count"] == 2
    assert p0["get_kernel"]("pair") is p1["get_kernel"]("pair")

    # Verify numerical parity to < 1e-13 against single-panel reference
    w1, wt1, _ = syn_1.w_kernel(*syn_1.window_operands("cond", iv_d), e_ref, t_val)
    w2, wt2, _ = syn_2.w_kernel(*syn_2.window_operands("cond", iv_d), e_ref, t_val)
    assert np.max(np.abs(np.asarray(jax.device_get(w1)) - np.asarray(jax.device_get(w2)))) < 1e-13
    assert np.max(np.abs(np.asarray(jax.device_get(wt1)) - np.asarray(jax.device_get(wt2)))) < 1e-13

    syn_1.close()
    syn_2.close()
    st.clear_w_loads()
