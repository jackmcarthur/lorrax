"""P4 GPU regression tests for Wave 3 Worker 2: AOT reuse, head scaling, and bank prewarm."""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import runtime  # must precede jax/numpy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh():
    stack = runtime.initialize_communicator_stack()
    jax.config.update("jax_enable_x64", True)
    return stack.mesh


def _put(arr, mesh, spec):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def test_aot_memory_cached_compile_and_agreed_chunks(mesh):
    from runtime import aot_memory

    rep = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((16,), jnp.float64, sharding=rep)

    @jax.jit
    def jitted_fn(a):
        return a * 2.0 + 1.0

    ex1 = aot_memory.cached_compile(jitted_fn, x)
    ex2 = aot_memory.cached_compile(jitted_fn, x)
    assert ex1 is ex2
    # compiled_price must reuse the same cached executable without re-wrapping PjitFunction
    p1 = aot_memory.compiled_price(
        jitted_fn, x, ranks=int(mesh.size), face=False, source="test"
    )
    assert p1.xla.fixed >= 0 and p1.xla.spread >= 0

    def plain_fn(a):
        return a + 3.0

    pex1 = aot_memory.cached_compile(plain_fn, x)
    pex2 = aot_memory.cached_compile(plain_fn, x)
    assert pex1 is pex2

    # agreed_chunks packs multiple scalars into one collective
    from common import collectives
    calls = []
    orig = collectives.all_gather_processes

    def spy(arr):
        calls.append(np.asarray(arr).shape)
        return orig(arr)

    with patch.object(collectives, "all_gather_processes", side_effect=spy):
        got = aot_memory.agreed_chunks(12, -34, 56)
    assert got == (12, -34, 56)
    assert len(calls) == 1

    # native_fft_workspace_bytes / parse_fft_specs_from_hlo fast substring guards
    hlo_txt = ex1.as_text()
    assert aot_memory.native_fft_workspace_bytes(hlo_txt) == 0
    assert aot_memory.parse_fft_specs_from_hlo(hlo_txt) == []


def test_result_check_caches_compiled_and_word_program(mesh):
    from distrib_la import _result_check as rc
    from distrib_la import checked_program

    rep = NamedSharding(mesh, P())
    x = _put(np.arange(8, dtype=np.float64), mesh, P())

    @partial(checked_program, mesh=mesh, in_shardings=(rep,), out_shardings=rep)
    def add_one(a):
        return a + 1.0

    ex1, _run1 = add_one.compiled(x)
    ex2, _run2 = add_one.compiled(x)
    assert ex1 is ex2
    lo1 = add_one.lower(x)
    lo2 = add_one.lower(x)
    assert lo1 is lo2
    out = add_one(x)
    np.testing.assert_allclose(_gather(out), np.arange(8, dtype=np.float64) + 1.0)

    # _read_status keys _WORDS by table count (not float tolerance tuple), so distinct n share one jit
    rc._WORDS.clear()
    failed = _put(np.array(False), mesh, P())
    t1 = _put(np.zeros((1, 1, 2), dtype=np.float64), mesh, P())
    t2 = _put(np.zeros((1, 1, 2), dtype=np.float64), mesh, P())
    assert rc._read_status(failed, (t1,), ((64, np.complex128),)) is False
    assert rc._read_status(failed, (t2,), ((128, np.complex128),)) is False
    assert list(rc._WORDS.keys()) == [1]


def test_nonnegative_and_workspace_cache_and_single_context(mesh):
    from distrib_la import nonnegative, workspace
    from distrib_la.plan import plan

    pol = plan("eigh", mesh, n=64, backend="distributed")
    ctx_term = workspace.provider_contexts(pol)
    assert ctx_term.fixed == pytest.approx(3.6e9)

    dev = jax.local_devices()[0]
    ex1, tb1 = workspace._local_gemm_compiled(((2, 16, 16), (2, 16, 16)), np.complex128, dev)
    ex2, tb2 = workspace._local_gemm_compiled(((2, 16, 16), (2, 16, 16)), np.complex128, dev)
    assert ex1 is ex2
    assert tb1 == tb2

    # nonnegative._cached_executable reuses compiled executable on identical operand signatures
    @jax.jit
    def dummy(a):
        return a @ a.T

    rep = NamedSharding(mesh, P())
    s = jax.ShapeDtypeStruct((8, 8), jnp.float64, sharding=rep)
    nex1, nb1 = nonnegative._cached_executable(dummy, (s,), "test dummy")
    nex2, nb2 = nonnegative._cached_executable(dummy, (s,), "test dummy")
    assert nex1 is nex2
    assert nb1 == nb2


def test_qsgw_head_rotation_cannon_parity_and_no_allgather(mesh):
    from gw.qsgw_head import _rotation_kernel, rotate_velocity_to_qp

    p_side = int(mesh.shape["x"])
    rng = np.random.default_rng(7)
    nk, nb, rank = 2, 4 * p_side, 2 * p_side

    # Square rotation (3, nk, nb, nb) x (nk, nb, nb)
    v_np = (rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb)))
    u_np = (rng.normal(size=(nk, nb, nb)) + 1j * rng.normal(size=(nk, nb, nb)))
    v_dev = _put(v_np, mesh, P(None, None, "x", "y"))
    u_dev = _put(u_np, mesh, P(None, "x", "y"))

    got_sq = rotate_velocity_to_qp(v_dev, u_dev, mesh=mesh)
    ref_sq = np.einsum("kmi,akmn,knj->akij", np.conj(u_np), v_np, u_np)
    np.testing.assert_allclose(_gather(got_sq), ref_sq, atol=1e-12, rtol=1e-12)

    # Verify zero all-gather in lowered HLO
    hlo_sq = _rotation_kernel(mesh).lower(v_dev, u_dev).as_text()
    assert "all-gather" not in hlo_sq

    # Rectangular rotation (orbital.py contract: (1, nk, nb, nb) x (nk, nb, rank))
    v_rect = v_np[:1]
    u_rect = (rng.normal(size=(nk, nb, rank)) + 1j * rng.normal(size=(nk, nb, rank)))
    got_rect = rotate_velocity_to_qp(
        _put(v_rect, mesh, P(None, None, "x", "y")),
        _put(u_rect, mesh, P(None, "x", "y")),
        mesh=mesh,
    )
    ref_rect = np.einsum("kmi,akmn,knj->akij", np.conj(u_rect), v_rect, u_rect)
    np.testing.assert_allclose(_gather(got_rect), ref_rect, atol=1e-12, rtol=1e-12)


def test_qsgw_head_wings_ring_parity_and_no_allgather(mesh):
    from gw.qsgw_head import _head_wing_kernel_face

    p_side = int(mesh.shape["x"])
    rng = np.random.default_rng(19)
    nk, ns, nb, mu = 2, 2, 4 * p_side, 6 * p_side
    n_vertex = 3
    e_np = np.sort(rng.uniform(-1.5, 1.5, (nk, nb)), axis=1)
    e_np[:, nb // 2:] += 0.5
    f_np = np.zeros((nk, nb), dtype=np.float64)
    f_np[:, :nb // 2] = 1.0
    s_np = np.zeros((nk, nb), dtype=np.float64)
    omegas_np = np.array([0.4j, 0.2 + 0.5j, -0.2 - 0.5j], dtype=np.complex128)
    v_np = rng.normal(size=(n_vertex, nk, nb, nb)) + 1j * rng.normal(size=(n_vertex, nk, nb, nb))
    bra_np = rng.normal(size=(nk, ns, mu, nb)) + 1j * rng.normal(size=(nk, ns, mu, nb))
    ket_np = rng.normal(size=(nk, ns, mu, nb)) + 1j * rng.normal(size=(nk, ns, mu, nb))
    pref = 4.0 / (nk * ns)

    # Exact NumPy reference for ordered Lehmann wings (classes=0)
    dE = e_np[:, :, None] - e_np[:, None, :]
    f_diff = f_np[:, None, :] - f_np[:, :, None]
    tr = dE != 0.0
    z = omegas_np[:, None, None, None]
    W = np.where(tr[None], -0.5 * pref * f_diff[None] / np.where(tr[None], dE[None] * (z - dE[None]), 1.0), 0.0)
    Y_ref = np.einsum("akij,wkij,ksmi,ksmj->wam", np.conj(v_np), W, np.conj(bra_np), ket_np)
    Z_ref = np.einsum("bkij,wkij,ksmi,ksmj->wmb", v_np, W, bra_np, np.conj(ket_np))

    # mu_block=2 forces multiple centroid blocks + ring steps
    kernel = _head_wing_kernel_face(
        mesh, nb_logical=nb, include_surface=False, mu_block=2,
        layout="face", classes=0, anti=False,
    )
    args = (
        _put(v_np, mesh, P(None, None, "x", "y")),
        _put(bra_np, mesh, P(None, None, "x", "y")),
        _put(ket_np, mesh, P(None, None, "x", "y")),
        _put(bra_np.transpose(0, 3, 1, 2), mesh, P(None, "x", None, "y")),
        _put(ket_np.transpose(0, 3, 1, 2), mesh, P(None, "x", None, "y")),
        _put(e_np, mesh, P(None, None)),
        _put(f_np, mesh, P(None, None)),
        _put(s_np, mesh, P(None, None)),
        _put(omegas_np, mesh, P(None)),
        _put(np.float64(pref), mesh, P()),
        _put(np.float64(0.0), mesh, P()),
        _put(np.float64(0.0), mesh, P()),
    )
    hlo = kernel.lower(*args).as_text()
    assert "all-gather" not in hlo
    Y_got, Z_got = kernel(*args)
    np.testing.assert_allclose(_gather(Y_got), Y_ref, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(_gather(Z_got), Z_ref, atol=1e-11, rtol=1e-11)

    # Also test classes=2 with anti=True (TRS-broken antiunitary partner contraction)
    class_u = np.array([[1.0, 0.5], [0.25, 0.75]], dtype=np.float64)
    class_a = np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float64)
    Y_k = np.einsum("akij,wkij,ksmi,ksmj->wakm", np.conj(v_np), W, np.conj(bra_np), ket_np)
    Y_ka = np.einsum("akij,wkij,ksmj,ksmi->wakm", v_np, W, np.conj(bra_np), ket_np)
    Y_ref_c = np.einsum("ck,wakm->wacm", class_u, Y_k) + np.einsum("ck,wakm->wacm", class_a, Y_ka)
    Z_k = np.einsum("bkij,wkij,ksmi,ksmj->wkmb", v_np, W, bra_np, np.conj(ket_np))
    Z_ka = np.einsum("bkij,wkij,ksmj,ksmi->wkmb", np.conj(v_np), W, bra_np, np.conj(ket_np))
    Z_ref_c = np.einsum("ck,wkmb->wcmb", class_u, Z_k) + np.einsum("ck,wkmb->wcmb", class_a, Z_ka)

    kernel_c = _head_wing_kernel_face(
        mesh, nb_logical=nb, include_surface=False, mu_block=2,
        layout="face", classes=2, anti=True,
    )
    args_c = args + (_put(class_u, mesh, P(None, None)), _put(class_a, mesh, P(None, None)))
    assert "all-gather" not in kernel_c.lower(*args_c).as_text()
    Y_got_c, Z_got_c = kernel_c(*args_c)
    np.testing.assert_allclose(_gather(Y_got_c), Y_ref_c, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(_gather(Z_got_c), Z_ref_c, atol=1e-11, rtol=1e-11)


def test_qsgw_head_static_intraband_body_panel_parity_and_no_allgather(mesh):
    from gw.qsgw_head import _static_intraband_body_kernel

    p_side = int(mesh.shape["x"])
    rng = np.random.default_rng(31)
    nk, ns, mu, nb = 2, 2, 4 * p_side, 6 * p_side
    lo, hi = 1, nb - 1
    psi_np = rng.normal(size=(nk, ns, mu, nb)) + 1j * rng.normal(size=(nk, ns, mu, nb))
    pref = -0.35

    psi_mun = _put(psi_np, mesh, P(None, None, "x", "y"))
    psi_nmu = _put(psi_np.transpose(0, 3, 1, 2), mesh, P(None, "x", None, "y"))
    pref_d = _put(np.float64(pref), mesh, P())

    # Without classes
    w0 = rng.uniform(0.0, 1.0, size=(nk, 1, nb))
    perm0 = np.zeros((1, 1), dtype=np.int32)
    k0 = _static_intraband_body_kernel(mesh, "face", False, (lo, hi))
    args0 = (psi_mun, psi_nmu, _put(w0, mesh, P()), _put(perm0, mesh, P()), pref_d)
    assert "all-gather" not in k0.lower(*args0).as_text()
    got0 = _gather(k0(*args0))
    dens = np.sum(np.abs(psi_np) ** 2, axis=1)  # (nk, mu, nb)
    ref0 = (pref * np.einsum("kmn,kn,kvn->mv", dens[:, :, lo:hi], w0[:, 0, lo:hi], dens[:, :, lo:hi]))[None]
    np.testing.assert_allclose(got0, ref0, atol=1e-12, rtol=1e-12)

    # With classes (shard-local centroid permutations)
    n_cls = 3
    w_c = rng.uniform(0.0, 1.0, size=(nk, n_cls, nb))
    mu_loc = mu // p_side
    perm_c = np.zeros((n_cls, mu), dtype=np.int32)
    for c in range(n_cls):
        for s in range(p_side):
            perm_c[c, s * mu_loc:(s + 1) * mu_loc] = rng.permutation(mu_loc)
    k_c = _static_intraband_body_kernel(mesh, "face", True, (lo, hi))
    args_c = (psi_mun, psi_nmu, _put(w_c, mesh, P()), _put(perm_c, mesh, P()), pref_d)
    assert "all-gather" not in k_c.lower(*args_c).as_text()
    got_c = _gather(k_c(*args_c))

    ref_c = np.zeros((mu, mu), dtype=np.float64)
    for k in range(nk):
        for c in range(n_cls):
            # perm_c stores shard-local indices inside each rank's slice
            global_perm = np.concatenate([
                s * mu_loc + perm_c[c, s * mu_loc:(s + 1) * mu_loc] for s in range(p_side)
            ])
            d_perm = dens[k, global_perm, lo:hi]
            ref_c += (d_perm * w_c[k, c, lo:hi][None, :]) @ d_perm.T
    np.testing.assert_allclose(got_c, (pref * ref_c)[None], atol=1e-12, rtol=1e-12)

    # Empty window fast path
    k_empty = _static_intraband_body_kernel(mesh, "face", False, (2, 2))
    np.testing.assert_array_equal(_gather(k_empty(*args0)), np.zeros((1, mu, mu), dtype=np.complex128))


def test_qsgw_head_cached_helpers(mesh):
    from gw.qsgw_head import _moveaxis_01_kernel, _slice_head_row_kernel

    assert _moveaxis_01_kernel(mesh) is _moveaxis_01_kernel(mesh)
    assert _slice_head_row_kernel(mesh) is _slice_head_row_kernel(mesh)

    p_side = int(mesh.shape["x"])
    nb = 2 * p_side
    v = np.arange(3 * 2 * nb * nb, dtype=np.complex128).reshape(3, 2, nb, nb)
    got_m = _gather(_moveaxis_01_kernel(mesh)(_put(v, mesh, P(None, None, "x", "y"))))
    np.testing.assert_array_equal(got_m, np.moveaxis(v, 0, 1))

    y = np.arange(4 * 3 * nb, dtype=np.complex128).reshape(4, 3, nb)
    z = np.arange(4 * nb * 3, dtype=np.complex128).reshape(4, nb, 3)
    s = np.arange(4 * 3 * 3, dtype=np.complex128).reshape(4, 3, 3)
    gy, gz, gs = _slice_head_row_kernel(mesh)(
        _put(y, mesh, P(None, None, "x")),
        _put(z, mesh, P(None, "y", None)),
        _put(s, mesh, P()),
        _put(np.int32(2), mesh, P()),
    )
    np.testing.assert_array_equal(_gather(gy), y[2])
    np.testing.assert_array_equal(_gather(gz), z[2])
    np.testing.assert_array_equal(_gather(gs), s[2])


def test_v_q_bispinor_shared_tt_projector_and_cached_kernels(mesh):
    from gw import v_q_bispinor as vqb

    p_side = int(mesh.shape["x"])
    n = 4 * p_side
    rng = np.random.default_rng(43)

    # Cached _reader_carrier_kernel + exact-shape no-op fast path
    arr_np = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    arr_d = _put(arr_np, mesh, P(None, "x", "y"))
    same = vqb._reader_carrier(arr_d, (n, n), (n, n), mesh)
    assert same is arr_d
    assert vqb._reader_carrier_kernel(mesh, n, n, n + p_side, n + p_side) is (
        vqb._reader_carrier_kernel(mesh, n, n, n + p_side, n + p_side)
    )
    padded = _gather(vqb._reader_carrier(arr_d, (n, n), (n + p_side, n + p_side), mesh))
    np.testing.assert_array_equal(padded[:, :n, :n], arr_np)
    np.testing.assert_array_equal(padded[:, n:, :], 0.0)

    # Cached _cartesian_tt_rotate_kernel (takes list of 6 (V_tile, g0) pairs for UNIQUE_TILES[1:])
    u_mat = np.eye(3, dtype=np.complex128)
    tt_results = [
        (_put(rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n)), mesh, P(None, "x", "y")), None)
        for _ in vqb.UNIQUE_TILES[1:]
    ]
    res1 = vqb._cartesian_tt_results(tt_results, u_mat)
    assert len(res1) == 6
    np.testing.assert_allclose(_gather(res1[0][0]), _gather(tt_results[0][0]), atol=1e-13)

    # Cached tile builders & shared TT projector across distinct TT tiles
    bvec = np.eye(3, dtype=np.float64) * 0.5
    q_irr = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    gvecs = np.broadcast_to(
        np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int32)[None, :, :],
        (2, 3, 4),
    ).copy()
    b1 = vqb._make_per_q_v_builder_for_tile(
        mu_L=1, nu_L=1, bvec=bvec, cell_volume=100.0, sys_dim=3, vcoul_cutoff_ry=None,
    )
    b2 = vqb._make_per_q_v_builder_for_tile(
        mu_L=1, nu_L=1, bvec=bvec, cell_volume=100.0, sys_dim=3, vcoul_cutoff_ry=None,
    )
    assert b1 is b2
    b_12 = vqb._make_per_q_v_builder_for_tile(
        mu_L=1, nu_L=2, bvec=bvec, cell_volume=100.0, sys_dim=3, vcoul_cutoff_ry=None,
    )
    vqb._TT_PROJECTOR_CACHE.clear()
    v11 = b1(q_irr, gvecs)
    assert len(vqb._TT_PROJECTOR_CACHE) == 1
    v12 = b_12(q_irr, gvecs)
    # Shared TT projector cache reused across (1,1) and (1,2)
    assert len(vqb._TT_PROJECTOR_CACHE) == 1
    assert v11.shape == (2, 4) and v12.shape == (2, 4)
    assert np.all(np.isfinite(v11)) and np.all(np.isfinite(v12))


def test_cohsex_sigma_compact_2d_occ_and_fused_slice_replicate(mesh):
    from gw.cohsex_sigma import (
        _build_occ_kn,
        _occ_diag_full,
        _replicate_band_sigma,
        _slice_replicate_sigma_kernel,
        build_Gij,
    )

    p_side = int(mesh.shape["x"])
    meta = SimpleNamespace(nk_tot=2, nb_sigma=4, nelec=4, nspin=1, nspinor=2)
    gij = build_Gij(meta, mesh_xy=mesh)
    occ2d = _build_occ_kn(meta, mesh_xy=mesh)
    assert gij.shape == (2, 4, 4)
    assert occ2d.shape == (2, 4)
    np.testing.assert_allclose(
        _gather(_occ_diag_full(occ2d, 4, 4)),
        _gather(_occ_diag_full(gij, 4, 4)),
        atol=1e-14,
    )

    nb_pad = 4 * p_side
    nb_sig = 3
    sig_np = np.arange(2 * nb_pad * nb_pad, dtype=np.complex128).reshape(2, nb_pad, nb_pad)
    sig_dev = _put(sig_np, mesh, P(None, "x", "y"))
    k1 = _slice_replicate_sigma_kernel(mesh, nb_sig)
    k2 = _slice_replicate_sigma_kernel(mesh, nb_sig)
    assert k1 is k2
    got = _gather(k1(sig_dev))
    ref = _gather(_replicate_band_sigma(sig_dev[:, :nb_sig, :nb_sig], mesh))
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(got, sig_np[:, :nb_sig, :nb_sig])


def test_response_bank_prewarm_and_agreed_chunks(mesh):
    from common import collectives
    from gw import response_bank as rb

    rb._prewarm_response_imports()
    rb._wait_response_imports()
    import sys
    assert "minimax.response_rules" in sys.modules
    assert "gw.response_pencil" in sys.modules

    # response_group_size packs its 4 pre-loop agreements into 1 collective (+1 final agreement = 2 total)
    class _Ledger:
        live_stages = ()

        def room_bytes_per_rank(self, _):
            return 1 << 30

        def preview(self, **_):
            return {"device_budget_status": "PASS"}

    meta = SimpleNamespace(tangential_capacity=_Ledger())
    calls = []
    orig = collectives.all_gather_processes

    def spy(arr):
        calls.append(np.asarray(arr).shape)
        return orig(arr)

    from common.gpu_utils import device_budget_bytes
    device_budget_bytes()  # warm cached budget before counting response_group_size collectives
    with patch.object(collectives, "all_gather_processes", side_effect=spy):
        size, fixed, room, live = rb.response_group_size(
            meta, mesh, n_samples=4, carry_per_sample=1024,
            stream_workspace=2048, selection=(512, 1024),
        )
    assert size == 4
    assert fixed == 2048
    assert len(calls) == 2
    assert calls[0] == (4,)
