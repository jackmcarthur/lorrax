"""P4 GPU / multi-device regression tests for Sprint 2 Worker 3 cold-compile & screening fixes."""
from __future__ import annotations

import runtime

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh():
    import runtime
    stack = runtime.initialize_communicator_stack()
    jax.config.update("jax_enable_x64", True)
    return stack.mesh


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _pencil_reference(zps, size, columns, steps):
    """Independent NumPy wide Hankel SVD reference for shift pencils."""
    out = []
    rank = min(192, size, len(zps) * len(columns))
    for padding, step in steps:
        base = -padding + (np.arange(size)[:, None] + columns[None, :]) * step
        h, shifted = [], []
        for z in zps:
            block = 1.0 / (base - z)
            scale = 1.0 / np.linalg.norm(block)
            h.append(scale * block)
            shifted.append(scale / (base + step - z))
        u, s, vh = np.linalg.svd(np.hstack(h), full_matrices=False)
        out.append((s[:rank], u[:, :rank].conj().T @ np.hstack(shifted) @ vh[:rank].conj().T))
    return out


def test_bucketed_response_pencil_single_compile_and_exact_parity(mesh):
    from gw.response_pencil import DevicePencils, _use_bucketed_pencil

    if not _use_bucketed_pencil():
        pytest.skip("bucketed device pencils are disabled on ROCm")

    source = DevicePencils()
    # Moderate shapes (<= _HOST_PENCIL_MAX_SIZE = 768) run on host SciPy with 0 GPU compiles.
    spinor_shapes = [(300, 16, 114), (320, 24, 82), (290, 5, 269), (310, 11, 151)]
    assert source.prepare(spinor_shapes) == 0, "size <= 768 must use host SciPy (0 compiles)"

    # Four distinct ragged large shapes (> 768) collapse into ONE coarse GPU bucket (1536, 2048).
    large_shapes = [(800, 10, 120), (1100, 12, 100), (1460, 8, 180), (950, 16, 90)]
    compiled = source.prepare(large_shapes)
    assert compiled == 1, f"Expected 1 bucketed compile for 4 large ragged shapes, got {compiled}"

    # Verify numerical accuracy against literal NumPy SVD on moderate host-path shapes.
    rng = np.random.default_rng(2026)
    test_shapes = [(260, 4, 70), (280, 6, 55)]
    assert source.prepare(test_shapes) == 0
    for f in source._ready.values():
        f.result()

    steps = ((0.25, 0.31), (0.42, 0.19))
    for size, n_p, n_c in test_shapes:
        zps = rng.uniform(0.1, 1.5, n_p) + 1j * rng.uniform(0.5, 2.5, n_p)
        cols = np.arange(n_c, dtype=np.int64) * 2
        got = list(source(zps, size, cols, steps))
        ref = _pencil_reference(zps, size, cols, steps)
        for (s, shift), (s_ref, shift_ref) in zip(got, ref):
            assert np.isfinite(s).all() and np.isfinite(shift).all()
            # Compare well-resolved singular values (above dilation rounding floor ~8 eps * s_max).
            live = s_ref > 1e-10 * s_ref[0]
            np.testing.assert_allclose(s[live], s_ref[live], rtol=1e-11, atol=1e-13)
            # Basis-independent spectrum of the leading resolved subspace.
            k = int(min(20, np.sum(s_ref > 1e-6 * s_ref[0])))
            order = lambda x: x[np.lexsort((x.imag, x.real))]
            np.testing.assert_allclose(
                order(np.linalg.eigvals(shift[:k, :k])),
                order(np.linalg.eigvals(shift_ref[:k, :k])),
                rtol=2e-7, atol=2e-8,
            )


def test_canonical_coulomb_stats_single_compile_and_gamma_checks(mesh):
    from common.collectives import device_put_process_local
    from common.gpu_utils import device_budget_bytes
    from gw.gw_init import _canonical_coulomb_stats, _canonical_coulomb_stats_program
    from symmetry_maps import QirrOperator, QirrTables

    device_budget_bytes()
    rng = np.random.default_rng(701)
    n, nq = 16, 12
    parents = np.zeros((4, n, n), np.complex128)
    for p in range(4):
        a = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
        parents[p, :12, :12] = a @ a.conj().T
    parents[0] = parents[0].real
    perm = np.tile(np.arange(n, dtype=np.int32), (4, 1))
    perm[1, :12] = np.roll(np.arange(12), 3)
    perm[3] = perm[1]
    wraps = np.zeros((4, n, 3), np.int64)
    wraps[1, :12] = rng.integers(-1, 2, (12, 3))
    wraps[3] = wraps[1]
    irr, sym = np.zeros(nq, np.int32), np.zeros(nq, np.int32)
    irr[1:4] = np.arange(1, 4)
    for r in range(1, nq // 2 + 1):
        if r >= 4:
            irr[r], sym[r] = 1 + r % 3, 1
        irr[nq - r], sym[nq - r] = irr[r], sym[r] + 2
    q = rng.uniform(-0.5, 0.5, (4, 3))
    q[0] = 0.0
    tables = QirrTables(irr, sym, q, perm, wraps, 2)
    source = device_put_process_local(parents, NamedSharding(mesh, P(None, "x", "y")))
    op = QirrOperator.from_tables(source, tables)

    _canonical_coulomb_stats_program.cache_clear()
    totals, pair, gamma, trace, herm = _canonical_coulomb_stats(
        op, (nq, 1, 1), return_gamma_checks=True)
    # Single unified program compiled (no separate gamma_only program).
    assert _canonical_coulomb_stats_program.cache_info().currsize == 1
    g0_host = _gather(gamma)
    np.testing.assert_allclose(trace, float(np.trace(g0_host).real), rtol=1e-13, atol=1e-14)
    expected_dev = float(np.max(np.abs(g0_host - g0_host.conj().T)))
    expected_scale = float(np.max(np.abs(g0_host)))
    np.testing.assert_allclose(herm[0], expected_dev, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(herm[1], expected_scale, rtol=1e-13, atol=1e-15)
    assert totals[:2] == (0, 0) and pair[1] > 0.0


def test_face_diagonal_and_sharded_gram_rounding_floor_parity_and_no_allgather(mesh):
    from common.collectives import device_put_process_local
    from gw.tangential_reduction import _face_diagonal_real, gram_rounding_floor

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    side = 16 * max(px, py)
    finite = side - 4
    rng = np.random.default_rng(802)
    a = rng.normal(size=(2, side, side)) + 1j * rng.normal(size=(2, side, side))
    a = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))

    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    a_dev = device_put_process_local(a, face)

    diag_sharded = np.asarray(jax.device_get(_face_diagonal_real(a_dev, face)))
    diag_ref = np.real(np.diagonal(a, axis1=-2, axis2=-1))
    np.testing.assert_allclose(diag_sharded, diag_ref, rtol=1e-14, atol=1e-14)

    if mesh.size > 1:
        hlo = jax.jit(lambda x: _face_diagonal_real(x, face)).lower(a_dev).compile().as_text()
        matrix_ag = [ln for ln in hlo.splitlines() if "all-gather(" in ln and "c128[" in ln]
        assert not matrix_ag, f"Unexpected matrix all-gather in _face_diagonal_real HLO:\n{matrix_ag}"

    scale = rng.uniform(0.5, 2.0, size=(2, side))
    points = rng.normal(size=(2, finite)) + 1j * rng.uniform(0.2, 2.0, size=(2, finite))
    dnorm = rng.uniform(0.1, 3.0, size=(2, finite))
    onorm = rng.uniform(0.1, 3.0, size=(2, side))
    scale_d = device_put_process_local(scale, rep)
    onorm_d = device_put_process_local(onorm, rep)
    rounding = dict(points=device_put_process_local(points, rep),
                    derivative_norm=device_put_process_local(dnorm, rep), rows=64)

    fl_sharded = np.asarray(jax.device_get(
        gram_rounding_floor(scale_d, rounding, onorm_d, finite=finite, matrix_sharding=face)))
    fl_ref = np.asarray(jax.device_get(
        gram_rounding_floor(scale_d, rounding, onorm_d, finite=finite, matrix_sharding=None)))
    np.testing.assert_allclose(fl_sharded, fl_ref, rtol=1e-13, atol=1e-14)


def test_rsvd_fori_loop_and_fused_act_pair_parity(mesh):
    from common.collectives import device_put_process_local
    from gw.tangential_directions import _round_kernels, _rsvd_batch_kernel, device_index

    world = int(mesh.size)
    n, r_true, ell = 24, 4, 10
    rng = np.random.default_rng(903)
    w_np = np.zeros((world, n, n), np.complex128)
    for b in range(world):
        u, _ = np.linalg.qr(rng.normal(size=(n, r_true)) + 1j * rng.normal(size=(n, r_true)))
        v, _ = np.linalg.qr(rng.normal(size=(n, r_true)) + 1j * rng.normal(size=(n, r_true)))
        sig = np.linspace(5.0, 1.0, r_true)
        w_np[b] = (u * sig[None, :]) @ v.conj().T

    batch = NamedSharding(mesh, P(("x", "y"), None, None))
    rep = NamedSharding(mesh, P())
    w_dev = device_put_process_local(w_np, batch)
    real_d = device_put_process_local(np.int32(world), rep)
    s_got, v_got = _rsvd_batch_kernel(mesh, n, ell)(w_dev, real_d)
    s_host = np.asarray(jax.device_get(s_got))
    for b in range(world):
        s_ref = np.linalg.svd(w_np[b], compute_uv=False)[:r_true]
        np.testing.assert_allclose(s_host[b, :r_true], s_ref, rtol=1e-11, atol=1e-12)

    # Fused act_pair parity vs sequential act(False) + act(True).
    k = _round_kernels(mesh, "batch")
    dw_np = rng.normal(size=(world, n, n)) + 1j * rng.normal(size=(world, n, n))
    x_np = rng.normal(size=(world, n, r_true)) + 1j * rng.normal(size=(world, n, r_true))
    dw_dev = device_put_process_local(dw_np, batch)
    x_dev = device_put_process_local(x_np, batch)
    pts = device_put_process_local(np.asarray([0.3 + 0.7j], np.complex128), rep)
    j0 = device_index(mesh, 0)
    for ordered in (False, True):
        o0, a0, o1, a1 = k.act_pair(ordered)(w_dev, dw_dev, j0, x_dev, pts, j0)
        ro0, ra0 = k.act(False, (2, False) if ordered else None)(w_dev, dw_dev, j0, x_dev, pts, j0)
        ro1, ra1 = k.act(True, (2, True) if ordered else None)(w_dev, dw_dev, j0, ro0, pts, j0)
        for got, ref in zip((o0, a0, o1, a1), (ro0, ra0, ro1, ra1)):
            np.testing.assert_allclose(_gather(got), _gather(ref), rtol=1e-14, atol=1e-14)


def test_batch_to_face_sliced_and_tangential_store_fused_finite(mesh):
    from common.collectives import device_put_process_local
    from file_io.tangential_store import ResidentBankPayload, _refuse_invalid
    from gw.tangential_local import batch_to_face, face_rows

    world = int(mesh.size)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, width_full = 8 * px, 12 * py
    width_cut = 4 * py
    real = max(1, world - 1)
    rng = np.random.default_rng(1004)
    arr = rng.normal(size=(world, m, width_full)) + 1j * rng.normal(size=(world, m, width_full))
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    arr_d = device_put_process_local(arr, batch_sh)

    got = batch_to_face(mesh, real=real, width=width_cut)(arr_d)
    ref = face_rows(mesh, tuple(range(real)), width_cut)(batch_to_face(mesh)(arr_d))
    np.testing.assert_array_equal(_gather(got), _gather(ref))

    # ResidentBankPayload fused finite check + _refuse_invalid host transfer.
    n = 8 * max(px, py)
    bank = ResidentBankPayload(mesh, carrier=n, label="s2_w3_test", memory_kind="device")
    bank.create_dataset("M1", shape=(2, n - 2, n - 2), dtype=np.complex128)
    face = NamedSharding(mesh, P(None, "x", "y"))
    good_val = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    bank.write_slab("M1", device_put_process_local(good_val, face), offset=(0, 0, 0), require_finite=True)
    bank._refuse_nonfinite_writes()
    read_back = _gather(bank.read_slab("M1", shape=(2, n, n), offset=(0, 0, 0), dtype=np.complex128,
                                       partition_spec=P(None, "x", "y"), valid_shape=(2, n - 2, n - 2)))
    np.testing.assert_array_equal(read_back[:, :n - 2, :n - 2], good_val[:, :n - 2, :n - 2])
    assert np.all(read_back[:, n - 2:, :] == 0) and np.all(read_back[:, :, n - 2:] == 0)

    bad_val = good_val.copy()
    bad_val[0, 1, 1] = np.nan
    bank.write_slab("M1", device_put_process_local(bad_val, face), offset=(0, 0, 0), require_finite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        bank._refuse_nonfinite_writes()

    rep = NamedSharding(mesh, P())
    _refuse_invalid([device_put_process_local(np.bool_(True), rep), True])
    with pytest.raises(ValueError):
        _refuse_invalid([device_put_process_local(np.bool_(True), rep),
                         device_put_process_local(np.bool_(False), rep)])


def test_isdf_add_pad_diagonal_sharded_cache_reuse(mesh):
    from common.collectives import device_put_process_local
    from gw.isdf_fitting import _add_pad_diagonal_program, add_pad_diagonal_sharded

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = 8 * max(px, py)
    rng = np.random.default_rng(1105)
    c_np = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    c_dev = device_put_process_local(c_np, NamedSharding(mesh, P(None, "x", "y")))

    _add_pad_diagonal_program.cache_clear()
    for n_log in (n - 2, n - 4):
        active = np.arange(n) < n_log
        got = _gather(add_pad_diagonal_sharded(c_dev, active, n_log, mesh_xy=mesh))
        ref = c_np.copy()
        for q in range(2):
            tr = float(np.trace(c_np[q]).real) / float(n_log)
            for i in range(n_log, n):
                ref[q, i, i] += tr
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)
    assert _add_pad_diagonal_program.cache_info().currsize == 1


def test_w_isdf_direct_node_poly_frequency_and_moment_parity(mesh):
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw.w_isdf import _get_chi_fractional_contour_kernel_face

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    kgrid = (2, 1, 1)
    nk, nb, n_mu, ns = 2, 4, 4 * max(px, py), 1
    rng = np.random.default_rng(1206)
    psi_mun = device_put_process_local(
        rng.normal(size=(nk, ns, n_mu, nb)) + 1j * rng.normal(size=(nk, ns, n_mu, nb)),
        NamedSharding(mesh, P(None, None, "x", "y")),
    )
    psi_nmu = device_put_process_local(
        rng.normal(size=(nk, nb, ns, n_mu)) + 1j * rng.normal(size=(nk, nb, ns, n_mu)),
        NamedSharding(mesh, P(None, "x", None, "y")),
    )
    enk_np = np.asarray([[-1.2, -0.5, 0.8, 1.7], [-1.0, -0.3, 0.9, 2.0]], np.float64)
    f_np = np.asarray([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], np.float64)
    u_np = 1.0 - f_np
    ref_e = np.asarray([-0.3, 0.8], np.float64)

    rep0 = NamedSharding(mesh, P())
    rep1 = NamedSharding(mesh, P(None))
    rep2 = NamedSharding(mesh, P(None, None))
    carry_sh = NamedSharding(mesh, P(None, None, "x", "y"))

    enk_d = device_put_process_local(enk_np, rep2)
    f_d = device_put_process_local(f_np, rep2)
    u_d = device_put_process_local(u_np, rep2)

    cap, n_out = 4, 2
    with F.xla_reference():
        k_poly = _get_chi_fractional_contour_kernel_face(
            mesh, kgrid, n_out, (nk, nb, n_mu, ns),
            layout="face", selected_q=(0,), pair_mode="direct",
            bank_carry=True, ordered=False, node_poly=True)
        k_plain = _get_chi_fractional_contour_kernel_face(
            mesh, kgrid, n_out, (nk, nb, n_mu, ns),
            layout="face", selected_q=(0,), pair_mode="direct",
            bank_carry=True, ordered=False, node_poly=False)

        # 1. Frequency mode (unit polynomial erel^0 = 1) matches plain direct kernel.
        t_freq = np.asarray([0.2 + 0.1j, 0.5 + 0.2j, 0.0, 0.0], np.complex128)
        w_freq = np.zeros((2, n_out, cap), np.complex128)
        w_freq[:, :, :2] = rng.normal(size=(2, n_out, 2)) + 1j * rng.normal(size=(2, n_out, 2))
        poly_unit = np.zeros((2, 4, cap), np.complex128)
        poly_unit[:, 0, :] = 1.0

        zeros = lambda: device_put_process_local(np.zeros((n_out, 1, n_mu, n_mu), np.complex128), carry_sh)
        out_poly_freq = k_poly(
            device_put_process_local(t_freq, rep1), device_put_process_local(w_freq, rep0),
            psi_mun, psi_nmu, enk_d, f_d, u_d,
            device_put_process_local(ref_e, rep0), device_put_process_local(poly_unit, rep0), zeros())
        out_plain_freq = k_plain(
            device_put_process_local(t_freq, rep1), device_put_process_local(w_freq, rep0),
            psi_mun, psi_nmu, enk_d, f_d, u_d, device_put_process_local(ref_e, rep0), zeros())
        np.testing.assert_allclose(_gather(out_poly_freq), _gather(out_plain_freq), rtol=1e-13, atol=1e-14)
        cache_after_freq = k_poly._cache_size()

        # 2. Moment mode (t=0, erel^a / -1j*erel^b) reuses the EXACT SAME compiled k_poly!
        e0 = 0.25
        erel = enk_np - e0
        terms = [(1, 0), (0, 1), (2, 1), (0, 3)]
        t_mom = np.zeros(cap, np.complex128)
        w_mom = np.zeros((2, n_out, cap), np.complex128)
        w_mom[0, 0, :] = [1.0, -1.0, 0.5, -0.5]
        w_mom[1, 0, :] = [-1.0, 1.0, -0.5, 0.5]
        poly_mom = np.zeros((2, 4, cap), np.complex128)
        f_stack = np.zeros((cap, nk, nb), np.complex128)
        u_stack = np.zeros((cap, nk, nb), np.complex128)
        for i, (a, b) in enumerate(terms):
            poly_mom[0, a, i] = 1.0
            poly_mom[1, b, i] = -1j
            f_stack[i] = f_np * (erel ** a)
            u_stack[i] = -1j * u_np * (erel ** b)

        out_poly_mom = k_poly(
            device_put_process_local(t_mom, rep1), device_put_process_local(w_mom, rep0),
            psi_mun, psi_nmu, enk_d, f_d, u_d,
            device_put_process_local(np.asarray([e0, e0], np.float64), rep0),
            device_put_process_local(poly_mom, rep0), zeros())
        assert k_poly._cache_size() == cache_after_freq, "Moment call recompiled k_poly!"

        out_plain_mom = k_plain(
            device_put_process_local(t_mom, rep1), device_put_process_local(w_mom, rep0),
            psi_mun, psi_nmu, enk_d,
            device_put_process_local(f_stack, rep2), device_put_process_local(u_stack, rep2),
            device_put_process_local(np.asarray([e0, e0], np.float64), rep0), zeros())
        np.testing.assert_allclose(_gather(out_poly_mom), _gather(out_plain_mom), rtol=1e-13, atol=1e-14)
