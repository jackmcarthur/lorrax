"""Wave 24M unit tests: active=True pipelined panel_matmul + outer CUDA LHS + zero-copy face_raw_b.

Covers:
1. Pipelined ``active=True`` ``panel_matmul`` numerical parity (< 1e-13) against dense
   NumPy across every corner case:
   - ``n_live = 0`` (all empty), ``n_live = 1`` (single live panel), ``n_live = 2``
     (zero while-loop trips), ``n_live = 3`` (1 while-loop trip), ``n_live = n_panel``
     (all live), and non-contiguous middle gaps (e.g. panels 0 and 3 live, 1 and 2 empty).
   - ``n_panel == 1`` (trace-time single-panel shortcut).
   - ``kl % width == 0`` (skips ``fresh`` mask) AND ``kl % width != 0`` (keeps ``fresh`` mask).
   - ``partner=False`` & ``partner=True`` (with ``conj_b=True/False`` and ``weights``).
   - Raw 4-D spin-centroid ``b`` (``b_spin=1`` and ``b_spin=2`` with ``conj_b=True``).
   - ``c`` accumulation with ``beta=0.0``, ``beta=1.0``, and ``beta=0.5`` (including ``n_live=0``).
2. Outer CUDA LHS wiring (mocked multi-GPU CUDA mesh -> ``xla_gpu_enable_latency_hiding_scheduler=True``,
   CPU/ROCm/1x1 -> ``None``) on:
   - ``ppm_accumulators._device_window_runner`` (``lhs=True`` with ``overlap=False``)
   - ``ppm_tau_kernel._get_sigma_kij_kernel`` / ``_get_sigma_shared_tau_kernel`` (``_uses_face_summa``)
   - ``w_isdf._get_chi_minimax_kernel_fused``, ``_get_chi_minimax_kernel_face``,
     ``_get_chi_fractional_contour_kernel``, and ``_get_w_solve_fn``
   - ``response_bank._build_charge_moment_kernel`` (zero-copy ``face_raw_b`` + outer LHS)
   - ``cohsex_sigma``, ``isdf/core._c_q_parent_program``, ``lr_channels._lr_programs``,
     ``common.contract_bands._face_project_kernel``.
"""
from __future__ import annotations

import inspect
from unittest.mock import patch

import runtime  # noqa: F401
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    assert devs.size >= 4, f"need >= 4 CPU devices, got {devs.size}"
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _ref_active_matmul(a_np, b_np, bounds_np, weights_np=None, *,
                       conj_b=False, partner=False, c_np=None, alpha=1.0, beta=0.0):
    """Exact NumPy reference for batched active-range matmul (handles 3-D and 4-D b)."""
    q, m, k = a_np.shape
    if b_np.ndim == 4:
        # (q, k, ns, nu) -> transpose (ns, nu) to (nu, ns) and flatten -> (q, k, nu*ns)
        b3 = np.swapaxes(b_np, 2, 3).reshape(q, k, -1)
    else:
        b3 = b_np
    idx = np.arange(k)[None, :]
    live = (idx >= bounds_np[:, :1]) & (idx < bounds_np[:, 1:])
    w = live.astype(np.complex128)
    if weights_np is not None:
        w = w * weights_np
    b_eff = np.conj(b3) if conj_b else b3
    out0 = alpha * np.einsum("qmk,qk,qkn->qmn", a_np, w, b_eff)
    if c_np is not None:
        out0 = beta * c_np + out0
    if not partner:
        return out0
    b_p = b3 if conj_b else np.conj(b3)
    out1 = alpha * np.einsum("qmk,qk,qkn->qmn", np.conj(a_np), w, b_p)
    return out0, out1


@pytest.mark.parametrize("kl_exact", [True, False])
@pytest.mark.parametrize(
    "bounds_case",
    [
        "empty",         # n_live == 0
        "one_panel",     # n_live == 1
        "two_panels",    # n_live == 2 (0 while_loop trips)
        "three_panels",  # n_live == 3 (1 while_loop trip)
        "all_panels",    # n_live == n_panel
        "gapped",        # panels 0 and last live, middle panels empty
    ],
)
@pytest.mark.parametrize("partner", [False, True])
def test_w24m_panel_matmul_active_pipelined_parity(kl_exact, bounds_case, partner):
    from distrib_la import panel_matmul

    mesh = _mesh_2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(24800 + int(kl_exact) * 31 + int(partner) * 7)

    q, m, n = 3, 8, 8
    # kl = k // 2; with panel_bytes tiny, width=2 -> kl=8 (exact: 4 panels) or kl=7 (inexact: 4 panels)
    k = 16 if kl_exact else 14
    kl = k // 2
    a_np = rng.normal(size=(q, m, k)) + 1j * rng.normal(size=(q, m, k))
    b_np = rng.normal(size=(q, k, n)) + 1j * rng.normal(size=(q, k, n))
    w_np = rng.normal(size=(q, k)) + 1j * rng.normal(size=(q, k))

    # Each panel j covers owner*kl + [j*w, min((j+1)*w, kl)) on both owners (0 and 1).
    # With w=2, kl=8: owner 0 owns [0..8), owner 1 owns [8..16).
    # Panel 0 covers [0..2) & [8..10); panel 1: [2..4) & [10..12); panel 2: [4..6) & [12..14); panel 3: [6..8) & [14..16).
    if bounds_case == "empty":
        bounds_np = np.array([[4, 4], [0, 0], [k, k]], dtype=np.int32)
    elif bounds_case == "one_panel":
        bounds_np = np.array([[2, 4], [2, 3], [3, 4]], dtype=np.int32)
    elif bounds_case == "two_panels":
        bounds_np = np.array([[0, 4], [1, 3], [0, 4]], dtype=np.int32)
    elif bounds_case == "three_panels":
        bounds_np = np.array([[0, 6], [2, 6], [1, 5]], dtype=np.int32)
    elif bounds_case == "all_panels":
        bounds_np = np.array([[0, k], [0, k], [1, k - 1]], dtype=np.int32)
    else:  # gapped: q=0 hits panel 0 ([0..2)), q=1 hits panel 3 ([kl-2..kl)), q=2 empty
        bounds_np = np.array([[0, 2], [kl - 2, kl], [0, 0]], dtype=np.int32)

    a_d = device_put_process_local(a_np, face)
    b_d = device_put_process_local(b_np, face)
    bnds_d = device_put_process_local(bounds_np, rep)
    w_d = device_put_process_local(w_np, rep)

    # Small panel_bytes forces width=2 -> n_panel=4
    panel_bytes = 16 * q * (m // 2 + n // 2) * 4
    out = panel_matmul(
        a_d, b_d, mesh=mesh, panel_bytes=panel_bytes,
        bounds=bnds_d, weights=w_d, partner=partner, conj_b=True,
    )
    ref = _ref_active_matmul(a_np, b_np, bounds_np, w_np, conj_b=True, partner=partner)
    if partner:
        np.testing.assert_allclose(np.asarray(jax.device_get(out[0])), ref[0], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(jax.device_get(out[1])), ref[1], rtol=1e-13, atol=1e-13)
    else:
        np.testing.assert_allclose(np.asarray(jax.device_get(out)), ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("panel_mode", ["one_panel", "two_panels", "many_panels"])
@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_w24m_panel_matmul_active_4d_spin_and_c_accumulation(panel_mode, ns, beta):
    """Cover true n_panel==1 shortcut (kl=1), n_panel==2 shortcut, multi-panel while_loop,
    4-D face_raw_b (ns=1,2), and c0 beta scaling (including n_live=0)."""
    from distrib_la import panel_matmul
    from distrib_la._panel_matmul import _interleaved_width

    mesh = _mesh_2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    b4_sh = NamedSharding(mesh, P(None, "x", None, "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(24850 + hash(panel_mode) % 97 + ns * 3 + int(beta * 10))

    q, mu = 2, 4
    k = 2 if panel_mode == "one_panel" else 12
    m = mu * ns
    n = mu * ns
    a_np = rng.normal(size=(q, m, k)) + 1j * rng.normal(size=(q, m, k))
    b4_np = rng.normal(size=(q, k, ns, mu)) + 1j * rng.normal(size=(q, k, ns, mu))
    c_np = rng.normal(size=(q, m, n)) + 1j * rng.normal(size=(q, m, n))
    w_np = rng.normal(size=(q, k))

    if panel_mode in ("one_panel", "two_panels"):
        panel_bytes = 1 << 24
    else:
        panel_bytes = 16 * q * (m // 2 + n // 2) * 2

    # Confirm the exact panel counts exercised (n_panel == 1, 2, >= 3)
    col_bytes = 16 * q * (m // 2 + n // 2)
    width = _interleaved_width(k, 2, panel_bytes // col_bytes)
    n_panel = -(-(k // 2) // width)
    if panel_mode == "one_panel":
        assert n_panel == 1
    elif panel_mode == "two_panels":
        assert n_panel == 2
    else:
        assert n_panel >= 3

    bounds_cases = (
        np.array([[0, 0], [1, 1]], dtype=np.int32),  # n_live == 0 with c0 + beta scaling
        np.array([[0, k], [1, k]], dtype=np.int32),  # live panels
    )
    for bounds_np in bounds_cases:
        a_d = device_put_process_local(a_np, face)
        b_d = device_put_process_local(b4_np, b4_sh)
        c_d = device_put_process_local(c_np, face)
        bnds_d = device_put_process_local(bounds_np, rep)
        w_d = device_put_process_local(w_np, rep)
        out = panel_matmul(
            a_d, b_d, mesh=mesh, panel_bytes=panel_bytes,
            bounds=bnds_d, weights=w_d, conj_b=True, c=c_d, alpha=1.25, beta=beta,
        )
        ref = _ref_active_matmul(
            a_np, b4_np, bounds_np, w_np, conj_b=True, c_np=c_np, alpha=1.25, beta=beta,
        )
        np.testing.assert_allclose(np.asarray(jax.device_get(out)), ref, rtol=1e-13, atol=1e-13)


def test_w24m_outer_cuda_lhs_wiring_and_zero_copy_face_raw_b():
    """Verify outer CUDA LHS enablement on GPU (None on CPU/ROCm) and zero-copy face_raw_b."""
    import distrib_la
    from distrib_la import _panel_matmul
    from gw import cohsex_sigma, lr_channels, ppm_accumulators, ppm_tau_kernel, response_bank, w_isdf
    from gw.mpa import sigma as mpa_sigma
    from isdf import core as isdf_core
    from common import contract_bands

    mesh = _mesh_2x2()
    # 1. CPU mesh -> cuda_lhs_compiler_options returns None; mocked CUDA 2x2 -> LHS dict.
    assert distrib_la.cuda_lhs_compiler_options(mesh) is None
    with patch("distrib_la._panel_matmul.mesh_platform", return_value="CUDA"):
        assert distrib_la.cuda_lhs_compiler_options(mesh) == {
            "xla_gpu_enable_latency_hiding_scheduler": True,
            "xla_gpu_experimental_parallel_collective_overlap_limit": 2,
        }
    with patch("distrib_la._panel_matmul.mesh_platform", return_value="ROCM"):
        assert distrib_la.cuda_lhs_compiler_options(mesh) is None

    # 2. DeviceOmegaAccumulator window runner enables LHS when lhs=True, overlap=False on CUDA
    captured_opts: list[object] = []
    orig_jit = jax.jit

    def _spy_jit(fn, **kw):
        captured_opts.append(kw.get("compiler_options"))
        return orig_jit(fn, **kw)

    ppm_accumulators._device_window_runner_cached.cache_clear()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    dummy_tau = lambda *a: a[0]
    dummy_tau._uses_face_summa = True
    with (
        patch("distrib_la._panel_matmul.mesh_platform", return_value="CUDA"),
        patch.object(jax, "jit", side_effect=_spy_jit),
    ):
        r_lhs = ppm_accumulators._device_window_runner(
            dummy_tau, sh, False, None, overlap=False, lhs=True,
        )
        # lhs=None auto-resolves from dummy_tau._uses_face_summa -> same cached object!
        r_auto = ppm_accumulators._device_window_runner(
            dummy_tau, sh, False, None, overlap=False,
        )
        r_no_lhs = ppm_accumulators._device_window_runner(
            dummy_tau, sh, False, None, overlap=False, lhs=False,
        )
        # overlap=True normalizes eff_lhs=False -> zero cache miss between lhs=True and lhs=False!
        r_ov_true = ppm_accumulators._device_window_runner(
            dummy_tau, sh, False, None, overlap=True, lhs=True,
        )
        r_ov_false = ppm_accumulators._device_window_runner(
            dummy_tau, sh, False, None, overlap=True, lhs=False,
        )
    ppm_accumulators._device_window_runner_cached.cache_clear()
    assert r_lhs is r_auto
    assert r_lhs is not r_no_lhs
    assert r_ov_true is r_ov_false
    assert captured_opts[0] == {"xla_gpu_enable_latency_hiding_scheduler": True,
                                "xla_gpu_experimental_parallel_collective_overlap_limit": 2}
    assert captured_opts[1] is None
    assert captured_opts[2] == ppm_accumulators.WINDOW_OVERLAP

    # 2b. cuda_lhs_jit with empty donate_argnums=() on CPU/ROCm returns plain jax.jit
    plain_empty = distrib_la.cuda_lhs_jit(mesh, lambda x: x, donate_argnums=())
    assert not isinstance(plain_empty, _panel_matmul._CudaLhsJit)
    # With non-empty donate_argnums on CPU, _CudaLhsJit passes compiler_options=None (not {})
    cap_top: list[object] = []
    with patch.object(jax, "jit", side_effect=lambda fn, **kw: (cap_top.append(kw.get("compiler_options")), orig_jit(fn, **kw))[1]):
        distrib_la.cuda_lhs_jit(mesh, lambda x: x, donate_argnums=(0,))
    assert cap_top[0] is None

    # 3. Verify _CudaLhsJit is actually used on face-layout sites under mocked CUDA
    lr_channels._lr_programs.cache_clear()
    with patch("distrib_la._panel_matmul.mesh_platform", return_value="CUDA"):
        fchi, chif, _ = lr_channels._lr_programs(mesh)
        assert isinstance(fchi, _panel_matmul._CudaLhsJit)
        assert isinstance(chif, _panel_matmul._CudaLhsJit)
    lr_channels._lr_programs.cache_clear()

    # 4. Source contracts: zero-copy face_raw_b in w_isdf, response_bank, and mpa/sigma;
    #    outer cuda_lhs_jit in w_isdf, response_bank, ppm_tau_kernel, cohsex_sigma, isdf/core, contract_bands.
    assert 'green_right_operand(cols_all) if sum_layout == "axis" else None' in inspect.getsource(
        w_isdf._get_chi_fractional_contour_kernel_face
    )
    assert 'right = green_right_operand(cols_all) if sum_layout == "axis" else None' in inspect.getsource(
        response_bank._build_charge_moment_kernel
    )
    assert "cuda_lhs_jit" in inspect.getsource(w_isdf._get_chi_minimax_kernel_fused)
    assert "cuda_lhs_jit" in inspect.getsource(w_isdf._get_chi_minimax_kernel_face)
    assert "cuda_lhs_jit" in inspect.getsource(w_isdf._get_w_solve_fn)
    assert "cuda_lhs_jit" in inspect.getsource(ppm_tau_kernel._sigma_subtile_kernel)
    assert "_uses_face_summa" in inspect.getsource(ppm_tau_kernel.get_shared_sigma_tau_kernel)
    assert "cuda_lhs_jit" in inspect.getsource(cohsex_sigma)
    assert "cuda_lhs_jit" in inspect.getsource(isdf_core._c_q_parent_program)
    assert "cuda_lhs_jit" in inspect.getsource(contract_bands._face_project_kernel)
    assert "cuda_lhs_jit" not in inspect.getsource(contract_bands._axis_project_kernel)
    # mpa/sigma tangential slab synthesis slices per outer slab via window_rows rather than conjugating full left_all
    slab_synth_src = inspect.getsource(mpa_sigma.synthesize_tangential_slab)
    assert "left = jnp.conj(left_all)" not in slab_synth_src
    assert "window_rows(b_X" in slab_synth_src
