"""Wave 44-F unit tests:
1. ``lorrax_lg_project`` TRIM pre-sum algebraic identity (modes 0-5) + ``skip_wt`` bit 3
   + axis-layout ``b_Y`` pre-transposed ``(0, 3, 2, 1)`` format.
2. 3-bracket ``use_band_extrapolation=True`` batched fused W-unfold in ``ppm_tau_kernel``
   (static O(1/P) memory gate, tight-memory fallback, and < 1e-13 parity across ``n_live``).
3. ``execution == "face"`` and 2D sub-tiled ``Sigma_c`` ``compile_ahead`` activation,
   exact live-call signature matching, deduplication, and strict cardinality caps.
"""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh_2x2_or_1x1():
    devs = jax.devices("cpu")
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))


def _mesh4():
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires four virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. lorrax_lg_project TRIM pre-sum + skip_wt + b_Y pre-transpose
# ---------------------------------------------------------------------------

def _lg_project_numpy_reference(
    plus: np.ndarray,
    partner: np.ndarray,
    x_rank: int,
    y_rank: int,
    local_x: np.ndarray,
    local_y: np.ndarray,
    wraps: np.ndarray,
    op_offsets: np.ndarray,
    op_ids: np.ndarray,
    op_anti: np.ndarray,
    parent_mode: np.ndarray,
    parent_scale: np.ndarray,
    q_frac: np.ndarray,
    q2_int: np.ndarray,
    *,
    partner_transposed: bool = False,
    use_presum: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of both direct and TRIM pre-sum paths of ``lorrax_lg_project``."""
    B, ml, nl = plus.shape
    w_out = np.zeros_like(plus)
    wt_out = np.zeros_like(plus)
    r_base = x_rank * ml
    c_base = y_rank * nl
    diag = (x_rank == y_rank)

    for p in range(B):
        raw_mode = int(parent_mode[p])
        mode = raw_mode & 7
        skip_wt = (raw_mode & 8) != 0
        scale = float(parent_scale[p])
        p_plus = plus[p]
        if partner_transposed:
            p_part = p_plus.T if diag else partner[p].T
        else:
            p_part = partner[p]

        if mode == 3:
            w_out[p] = p_plus
            if not skip_wt:
                wt_out[p] = p_part
            continue
        if mode == 5:
            avg = 0.5 * (p_plus + p_part)
            w_out[p] = avg
            if not skip_wt:
                wt_out[p] = avg
            continue

        lo, hi = int(op_offsets[p]), int(op_offsets[p + 1])
        if mode in (1, 2):
            if use_presum:
                S = p_plus + p_part
                acc = np.zeros((ml, nl), dtype=plus.dtype)
                for idx in range(lo, hi):
                    op = int(op_ids[idx])
                    sx = local_x[op, r_base:r_base + ml]
                    sy = local_y[op, c_base:c_base + nl]
                    gathered = S[sx[:, None], sy[None, :]]
                    if mode == 1:
                        wx = wraps[op, r_base:r_base + ml]
                        wy = wraps[op, c_base:c_base + nl]
                        par = ((wx[:, None, :] - wy[None, :, :]) @ q2_int[p]) & 1
                        sign = np.where(par != 0, -1.0, 1.0)
                        acc = acc + sign * gathered
                    else:
                        acc = acc + gathered
                w_out[p] = (scale * acc).astype(plus.dtype)
                if not skip_wt:
                    wt_out[p] = w_out[p]
            else:
                acc_w = np.zeros((ml, nl), dtype=plus.dtype)
                for idx in range(lo, hi):
                    op = int(op_ids[idx])
                    sx = local_x[op, r_base:r_base + ml]
                    sy = local_y[op, c_base:c_base + nl]
                    gathered = p_plus[sx[:, None], sy[None, :]] + p_part[sx[:, None], sy[None, :]]
                    if mode == 1:
                        wx = wraps[op, r_base:r_base + ml]
                        wy = wraps[op, c_base:c_base + nl]
                        par = ((wx[:, None, :] - wy[None, :, :]) @ q2_int[p]) & 1
                        sign = np.where(par != 0, -1.0, 1.0)
                        acc_w = acc_w + sign * gathered
                    else:
                        acc_w = acc_w + gathered
                w_out[p] = (scale * acc_w).astype(plus.dtype)
                if not skip_wt:
                    wt_out[p] = w_out[p]
            continue

        # General modes 0 (non-fixed) and 4 (fixed-q averaged)
        acc_w = np.zeros((ml, nl), dtype=plus.dtype)
        acc_wt = np.zeros((ml, nl), dtype=plus.dtype)
        qf = q_frac[p]
        for idx in range(lo, hi):
            op = int(op_ids[idx])
            anti = int(op_anti[idx]) != 0
            sx = local_x[op, r_base:r_base + ml]
            sy = local_y[op, c_base:c_base + nl]
            wx = wraps[op, r_base:r_base + ml].astype(np.float64)
            wy = wraps[op, c_base:c_base + nl].astype(np.float64)
            angle = 2.0 * np.pi * np.einsum("i,mni->mn", qf, wx[:, None, :] - wy[None, :, :])
            ph = np.exp(1j * angle).astype(plus.dtype)
            ph_w = np.conj(ph) if anti else ph
            src_w = p_part if anti else p_plus
            acc_w = acc_w + ph_w * src_w[sx[:, None], sy[None, :]]
            if not (skip_wt and mode == 0):
                ph_wt = ph if anti else np.conj(ph)
                src_wt = p_plus if anti else p_part
                acc_wt = acc_wt + ph_wt * src_wt[sx[:, None], sy[None, :]]
        if mode == 4:
            avg = (0.5 * scale) * (acc_w + acc_wt)
            w_out[p] = avg.astype(plus.dtype)
            if not skip_wt:
                wt_out[p] = w_out[p]
        else:
            w_out[p] = (scale * acc_w).astype(plus.dtype)
            if not skip_wt:
                wt_out[p] = (scale * acc_wt).astype(plus.dtype)

    return w_out, wt_out


def _make_synthetic_lg_inputs(*, ml: int, nl: int, px: int, py: int, dtype, seed: int = 4401):
    rng = np.random.default_rng(seed)
    B = 6
    n_ops = 5
    m_glob = max(px * ml, py * nl)
    plus = (rng.normal(size=(B, ml, nl)) + 1j * rng.normal(size=(B, ml, nl))).astype(dtype)
    partner = (rng.normal(size=(B, ml, nl)) + 1j * rng.normal(size=(B, ml, nl))).astype(dtype)
    local_x = np.zeros((n_ops, m_glob), dtype=np.int32)
    local_y = np.zeros((n_ops, m_glob), dtype=np.int32)
    for op in range(n_ops):
        for r in range(px):
            local_x[op, r * ml:(r + 1) * ml] = rng.permutation(ml)
        for c in range(py):
            local_y[op, c * nl:(c + 1) * nl] = rng.permutation(nl)
    wraps = rng.integers(-2, 3, size=(n_ops, m_glob, 3), dtype=np.int32)
    # 6 parents covering modes [0, 1, 2, 3, 4, 5]
    parent_mode = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    op_offsets = np.array([0, 3, 6, 9, 9, 12, 12], dtype=np.int32)
    op_ids = np.array([0, 1, 2, 1, 2, 3, 0, 3, 4, 1, 3, 4], dtype=np.int32)
    op_anti = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int32)
    parent_scale = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0, 1.0 / 3.0, 1.0], dtype=np.float64)
    q_frac = np.array(
        [
            [0.25, 0.125, -0.375],
            [0.5, 0.0, 0.5],
            [0.0, 0.0, 0.0],
            [0.1, 0.2, 0.3],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    q2_int = np.rint(2.0 * q_frac).astype(np.int32)
    return (
        plus, partner, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
    )


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("partner_transposed", [False, True])
@pytest.mark.parametrize("x_rank,y_rank", [(0, 0), (0, 1), (1, 0)])
def test_trim_presum_algebraic_identity_modes_0_to_5(dtype, partner_transposed, x_rank, y_rank):
    """TRIM pre-sum ``S = plus + partner_logical`` is algebraically identical to two-read gather."""
    ml = 12
    nl = 12 if partner_transposed else 10
    args = _make_synthetic_lg_inputs(ml=ml, nl=nl, px=2, py=2, dtype=dtype, seed=4401 + x_rank * 7 + y_rank)
    (
        plus, partner, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
    ) = args

    w_direct, wt_direct = _lg_project_numpy_reference(
        plus, partner, x_rank, y_rank, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
        partner_transposed=partner_transposed, use_presum=False,
    )
    w_presum, wt_presum = _lg_project_numpy_reference(
        plus, partner, x_rank, y_rank, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
        partner_transposed=partner_transposed, use_presum=True,
    )
    tol = 1e-13 if dtype is np.complex128 else 1e-5
    assert np.max(np.abs(w_presum - w_direct)) < tol
    assert np.max(np.abs(wt_presum - wt_direct)) < tol
    # TRIM modes 1, 2 and fixed modes 4, 5 satisfy W == Wt identically.
    for p in (1, 2, 4, 5):
        assert np.max(np.abs(w_presum[p] - wt_presum[p])) == 0.0

    # Bit 3 (skip_wt=True): w_out must match bit-for-bit across all modes 0..5.
    mode_skip = (parent_mode | np.int32(8)).astype(np.int32)
    w_skip, wt_skip = _lg_project_numpy_reference(
        plus, partner, x_rank, y_rank, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        mode_skip, parent_scale, q_frac, q2_int,
        partner_transposed=partner_transposed, use_presum=True,
    )
    assert np.max(np.abs(w_skip - w_direct)) < tol
    assert np.all(wt_skip == 0)


@pytest.mark.parametrize("partner_transposed", [False, True])
@pytest.mark.parametrize("x_rank,y_rank", [(0, 0), (0, 1)])
def test_lg_project_host_ffi_presum_and_skip_wt_parity(partner_transposed, x_rank, y_rank):
    """Live host ``lorrax_lg_project`` C++ FFI matches reference for modes 0..5 and skip_wt bit 3."""
    from ffi import lg_project as lg_ffi

    mesh = _mesh_2x2_or_1x1()
    if not lg_ffi.require_lg_project(mesh):
        pytest.skip("native host lorrax_lg_project FFI library not loaded in this environment")

    ml = 8
    nl = 8 if partner_transposed else 6
    (
        plus, partner, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
    ) = _make_synthetic_lg_inputs(ml=ml, nl=nl, px=2, py=2, dtype=np.complex128, seed=4410 + y_rank)

    w_ref, wt_ref = _lg_project_numpy_reference(
        plus, partner, x_rank, y_rank, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
        partner_transposed=partner_transposed, use_presum=False,
    )
    w_ffi, wt_ffi = lg_ffi.lg_project_local(
        jnp.asarray(plus), jnp.asarray(partner),
        jnp.int32(x_rank), jnp.int32(y_rank),
        jnp.asarray(local_x), jnp.asarray(local_y), jnp.asarray(wraps),
        jnp.asarray(op_offsets), jnp.asarray(op_ids), jnp.asarray(op_anti),
        jnp.asarray(parent_mode), jnp.asarray(parent_scale),
        jnp.asarray(q_frac), jnp.asarray(q2_int),
        partner_transposed=partner_transposed,
    )
    assert np.max(np.abs(np.asarray(w_ffi) - w_ref)) < 1e-13
    assert np.max(np.abs(np.asarray(wt_ffi) - wt_ref)) < 1e-13

    # skip_wt bit 3 (parent_mode | 8): w_out must match w_ffi to < 1e-14.
    mode_skip = (parent_mode | np.int32(8)).astype(np.int32)
    w_skip, _ = lg_ffi.lg_project_local(
        jnp.asarray(plus), jnp.asarray(partner),
        jnp.int32(x_rank), jnp.int32(y_rank),
        jnp.asarray(local_x), jnp.asarray(local_y), jnp.asarray(wraps),
        jnp.asarray(op_offsets), jnp.asarray(op_ids), jnp.asarray(op_anti),
        jnp.asarray(mode_skip), jnp.asarray(parent_scale),
        jnp.asarray(q_frac), jnp.asarray(q2_int),
        partner_transposed=partner_transposed,
    )
    assert np.max(np.abs(np.asarray(w_skip) - np.asarray(w_ffi))) < 1e-14


def test_lg_project_csr_tables_skip_wt_bit_and_local_fn(monkeypatch):
    """``_lg_project_csr_tables`` sets bit 3 when ``needs_wt=False`` and ``_make_lg_local_fn`` aliases outputs."""
    from ffi import lg_project as lg_ffi
    from gw.mpa.sigma_tangential import (
        _LG_SKIP_WT_BIT,
        _lg_project_csr_tables,
        _make_lg_local_fn,
    )

    assert _LG_SKIP_WT_BIT == 8
    n_ops, m = 4, 8
    local_x = np.broadcast_to(np.arange(m, dtype=np.int32), (n_ops, m)).copy()
    local_y = local_x.copy()
    wraps = np.zeros((n_ops, m, 3), dtype=np.int32)
    stabilizers = [
        np.array([0], dtype=np.int32),
        np.array([0, 2], dtype=np.int32),
    ]
    qfrac = np.array([[0.25, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    fixed_mask = np.array([False, True], dtype=bool)

    csr_keep = _lg_project_csr_tables(
        stabilizers, qfrac, nsp=2, identity_set={0},
        local_x=local_x, local_y=local_y, wraps=wraps, fixed_mask=fixed_mask,
        pad_to=4, needs_wt=True,
    )
    csr_skip = _lg_project_csr_tables(
        stabilizers, qfrac, nsp=2, identity_set={0},
        local_x=local_x, local_y=local_y, wraps=wraps, fixed_mask=fixed_mask,
        pad_to=4, needs_wt=False,
    )
    pm_keep, pm_skip = csr_keep[6], csr_skip[6]
    assert pm_keep.shape == (4,) and pm_skip.shape == (4,)
    assert np.all((pm_keep & _LG_SKIP_WT_BIT) == 0)
    assert np.all((pm_skip & _LG_SKIP_WT_BIT) == _LG_SKIP_WT_BIT)
    assert np.array_equal(pm_skip & 7, pm_keep)

    # Verify _make_lg_local_fn returns (w_out, w_out) when needs_wt=False.
    seen_calls = []

    def _stub_lg(plus, partner, x_idx, y_idx, *tbls, partner_transposed=False):
        seen_calls.append(partner_transposed)
        return plus * 2.0, partner * 3.0

    monkeypatch.setattr(lg_ffi, "lg_project_local", _stub_lg)
    mesh = _mesh_2x2_or_1x1()
    spec = P(None, "x", "y")
    sh = NamedSharding(mesh, spec)
    fn_skip = jax.jit(jax.shard_map(
        _make_lg_local_fn(4, 4, False, False, "ffi_full", False, False, 2, 2, (), needs_wt=False),
        mesh=mesh, in_specs=(spec, spec, ()), out_specs=(spec, spec), check_vma=False,
    ))
    a = jax.device_put(jnp.ones((2, 4 * int(mesh.shape["x"]), 4 * int(mesh.shape["y"])), jnp.complex128), sh)
    b = jax.device_put(jnp.full_like(a, 5.0), sh)
    w_o, wt_o = fn_skip(a, b, ())
    assert np.allclose(np.asarray(w_o), 2.0)
    assert np.allclose(np.asarray(wt_o), 2.0)
    assert len(seen_calls) == 1


def test_axis_y_factor_format_and_zero_copy_transpose_parity():
    """Axis-layout ``b_Y`` uses ``(0, 3, 2, 1)`` / ``(0, 1, 4, 3, 2)`` format with bit-exact transpose."""
    from gw.mpa.sigma_tangential import (
        _axis_y_factor_format,
        _axis_y_placer,
        _chunk_major,
        _pad_panel_axis0,
        _slice_tangential_col_factor_program,
    )

    mesh = _mesh_2x2_or_1x1()
    py = int(mesh.shape["y"])
    y_spec = P(None, "y", None, None)

    fmt_4d = _axis_y_factor_format(mesh, y_spec, chunked=False)
    fmt_5d = _axis_y_factor_format(mesh, y_spec, chunked=True)
    assert fmt_4d.layout.major_to_minor == (0, 3, 2, 1)
    assert fmt_5d.layout.major_to_minor == (0, 1, 4, 3, 2)
    # 5D spec passed directly yields the identical chunked format.
    assert _axis_y_factor_format(mesh, P(None, *y_spec), chunked=True) == fmt_5d

    rng = np.random.default_rng(4420)
    q, m, k = 3, 4 * py, 8
    arr_np = (rng.normal(size=(q, m, 1, k)) + 1j * rng.normal(size=(q, m, 1, k))).astype(np.complex128)
    arr_dev = jax.device_put(jnp.asarray(arr_np), NamedSharding(mesh, y_spec))

    placed = _axis_y_placer(mesh, y_spec)(arr_dev)
    assert placed.format == fmt_4d
    assert np.array_equal(np.asarray(jnp.transpose(placed, (0, 3, 2, 1))), np.transpose(arr_np, (0, 3, 2, 1)))

    padded = _pad_panel_axis0(mesh, y_spec, 5, 0.0, axis_y_layout=True)(arr_dev)
    assert padded.format == fmt_4d
    assert padded.shape == (5, m, 1, k)
    assert np.array_equal(np.asarray(padded)[:q], arr_np)
    assert np.all(np.asarray(padded)[q:] == 0.0)

    chunked = _chunk_major(mesh, y_spec, 2, 4, axis_y_layout=True)(arr_dev)
    assert chunked.format == fmt_5d
    assert chunked.shape == (2, q, m, 1, 4)
    assert np.array_equal(np.asarray(chunked)[0], arr_np[..., :4])
    assert np.array_equal(np.asarray(chunked)[1], arr_np[..., 4:8])

    slicer_4d = _slice_tangential_col_factor_program(mesh, 2, y_spec, 1, axis_y_layout=True)
    sliced = slicer_4d(placed, jnp.int32(1))
    assert sliced.format == fmt_4d
    assert sliced.shape == (q, 2 * py, 1, k)


def test_lg_project_cpp_kernel_contracts():
    """Verify CUDA/ROCm & host C++ ``lg_project`` headers expose pre-sum, skip_wt, and non-aliasing."""
    root = REPO_ROOT / "src" / "ffi" / "cpp" / "lg_project"
    kern_h = (root / "lg_project_kernel.h").read_text(encoding="utf-8")
    dev_cc = (root / "lg_project_device_ffi.cc").read_text(encoding="utf-8")
    host_cc = (root / "lg_project_host_ffi.cc").read_text(encoding="utf-8")

    for tok in (
        "LRX_LG_MODE_MASK",
        "LRX_LG_SKIP_WT_BIT",
        "kLgPartBufs = 2",
        "lrx_lg_presum_z_pt0",
        "lrx_lg_presum_z_pt1",
        "lrx_lg_presum_c_pt0",
        "lrx_lg_presum_c_pt1",
        "lrx_lg_copy_trim_z",
        "lrx_lg_copy_trim_c",
        "nullptr",
    ):
        assert tok in kern_h, f"missing {tok!r} in lg_project_kernel.h"
    assert "can_presum" in dev_cc
    assert "lrx_lg_presum_z_pt0" in dev_cc and "lrx_lg_copy_trim_z" in dev_cc
    assert "raw_mode & 7" in host_cc and "raw_mode & 8" in host_cc


# ---------------------------------------------------------------------------
# 2. 3-bracket batched fused W-unfold in ppm_tau_kernel
# ---------------------------------------------------------------------------

def test_should_batch_brackets_w_unfold_gates_and_scaling():
    """Verify static O(1/P) budget gate, fallback conditions, and 2D mesh scaling."""
    from gw.ppm_tau_kernel import _should_batch_brackets_w_unfold

    base_kw = dict(
        n_br=3,
        use_fused_w=True,
        fused_w_capable=True,
        output_blocks=(None,),
        pole_slab_spec=None,
        n_parent=10,
        ns=2,
        R=256,
        nu_eff=256,
        partner=1,
        base_pass_new_bytes=1.0e9,
        budget_bytes=40.0e9,
    )
    ok, extra = _should_batch_brackets_w_unfold(**base_kw)
    expected_extra = (3 - 1) * (2 + 1) * 16 * 10 * (2 ** 2) * 256 * 256
    assert ok is True
    assert extra == expected_extra

    # 2D square-mesh O(1/P) scaling: 2x px and 2x py halves R and nu_eff -> 4x smaller extra_bytes.
    ok_4p, extra_4p = _should_batch_brackets_w_unfold(**{**base_kw, "R": 128, "nu_eff": 128})
    assert ok_4p is True
    assert extra_4p * 4 == extra

    # Rejection gates -> clean fallback to (False, 0).
    for override in (
        {"n_br": 1},
        {"n_br": 5},
        {"use_fused_w": False},
        {"fused_w_capable": False},
        {"output_blocks": ((0, 64, 64, 1), (64, 64, 64, 1))},
        {"pole_slab_spec": (128, 256, 256, 2, True)},
        {"budget_bytes": 0.0},
        {"budget_bytes": None},
        # Tight budget where extra_bytes > 0.15 * budget (extra_bytes == 0.20 * budget)
        {"budget_bytes": float(expected_extra) / 0.20},
        # Tight budget where base + extra > 0.60 * budget (0.595 * 40e9 + 0.251e9 = 24.05e9 > 24.0e9)
        {"base_pass_new_bytes": 0.595 * 40.0e9, "budget_bytes": 40.0e9},
    ):
        flag, eb = _should_batch_brackets_w_unfold(**{**base_kw, **override})
        assert (flag, eb) == (False, 0), f"expected fallback for override={override!r}"


def _make_bracket_parity_fixture(mesh, *, kgrid=(2, 2, 2), mu=8, nb=6, nb_sig=4, ns=1, seed=4430):
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.ppm_tau_kernel import sigma_kconv_tables
    from gw.subtile_stream import green_operand_program
    from symmetry_maps import QirrOperator, SymMaps

    rng = np.random.default_rng(seed)
    nk = int(np.prod(kgrid))
    kpts = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid, float)
    # Full BZ for identity symmetry group so every k-point maps cleanly.
    kpts_stored = kpts
    eye = np.eye(3, dtype=np.int32)[None]
    zero_t = np.zeros((1, 3), dtype=np.float64)

    class _WfnStub:
        kgrid_ = kgrid
        nspinor = ns

        def __init__(self):
            self.kgrid = np.asarray(kgrid, dtype=np.int32)
            self.nkpts = int(kpts_stored.shape[0])
            self.kpts = kpts_stored
            self.kpoints = kpts_stored
            self.ntran = 1
            self.mtrx = eye
            self.sym_matrices = eye
            self.tnp = zero_t
            self.translations = zero_t
            self.shift = np.zeros(3, dtype=np.float64)
            self.cell_symmetry = 0
            self.nspin = 1
            self.fft_grid = (mu, 1, 1)
            self.a = np.eye(3, dtype=np.float64)
            self.b = np.eye(3, dtype=np.float64)
            self.avec = np.eye(3, dtype=np.float64)
            self.bvec = np.eye(3, dtype=np.float64)
            self.trs_holds = True

        def kvecs(self, k=None):
            return self.kpts

    sym = SymMaps(_WfnStub())
    fft_grid = (mu, 1, 1)
    cidx = np.stack(np.unravel_index(np.arange(mu), fft_grid), axis=1).astype(np.int32)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh, identity=True)
    kplan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns,
        parent_k_frac=kpts[sym.kirr_fullids], layout=basis.layout)
    n_par = int(kplan.n_parent)

    c = lambda sh: (rng.normal(size=sh) + 1j * rng.normal(size=sh)) / np.sqrt(max(sh[-1], 1))
    psi_par = c((n_par, nb, ns, mu))
    put = lambda x, sp: device_put_process_local(np.ascontiguousarray(x), NamedSharding(mesh, sp))
    psi_nmu = put(psi_par, PSI_NMU_SPEC)
    psi_mun = put(psi_par.transpose(0, 2, 3, 1), PSI_MUN_SPEC)
    proj_nmu = put(psi_par[:, :nb_sig], PSI_NMU_SPEC)
    proj_mun = put(psi_par[:, :nb_sig].transpose(0, 2, 3, 1), PSI_MUN_SPEC)
    placed = green_operand_program(mesh, "axis")(psi_mun, psi_nmu, proj_nmu, proj_mun)

    n_sym_spatial = int(len(sym.sym_matrices))
    n_sym_all = int(len(sym.sym_mats_k))
    sym_perm = np.broadcast_to(np.arange(mu, dtype=np.int32)[None, :], (n_sym_all, mu)).copy()
    L_table = np.zeros((n_sym_all, mu, 3), dtype=np.int32)
    full_rows = np.asarray(sym.kirr_fullids, dtype=np.int32)
    q_wedge = QirrOperator(
        values=None,
        irr_idx=np.asarray(sym.irr_idx_k, dtype=np.int32),
        sym_idx=np.asarray(sym.sym_idx_k, dtype=np.int32),
        sym_perm=sym_perm,
        L_table=L_table,
        q_irr_frac=kpts[full_rows],
        n_sym_spatial=n_sym_spatial,
        full_rows=full_rows,
        trs_rule="pair_transpose",
    ).with_load(mesh)
    n_w = int(full_rows.size)
    W_np = c((n_w, mu, mu))
    Wt_np = np.swapaxes(W_np, -1, -2).copy()
    W_dev = put(W_np, P(None, "x", "y"))
    Wt_dev = put(Wt_np, P(None, "x", "y"))
    E_np = np.sort(rng.uniform(-1.0, 2.0, size=(n_par, nb)), axis=-1)
    E_dev = put(E_np, P())
    g_load = sigma_kconv_tables(mesh, kplan)
    return dict(
        kgrid=kgrid, nb=nb, nb_sig=nb_sig, mu=mu, ns=ns, n_par=n_par,
        kplan=kplan, q_wedge=q_wedge, placed=placed,
        W_dev=W_dev, Wt_dev=Wt_dev, E_dev=E_dev, g_load=g_load,
        face_shape=(n_par, nb, mu, ns),
    )


@pytest.mark.parametrize("static", [False, True])
def test_batched_brackets_w_unfold_numerical_parity_and_fallback(monkeypatch, static):
    """Batched rank-6 W-unfold matches 1-by-1 bracket loop to < 1e-13 across ``n_live = 0,1,2,3``."""
    import common.gpu_utils as gpu_utils
    import ffi.fft as ffi_fft
    from common.collectives import device_put_process_local
    from gw.ppm_tau_kernel import _sigma_subtile_kernel

    mesh = _mesh4()
    fx = _make_bracket_parity_fixture(mesh)
    brackets = ((0, 2), (2, 4), (4, 6))
    rep = NamedSharding(mesh, P())

    # Force fused_w_capable=True so CPU exercises the exact rank-6 batched path.
    monkeypatch.setattr(ffi_fft, "has_fused_w_parent", lambda *_a, **_kw: True)

    # 1) Generous budget -> batched_brackets=True
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 64.0e9)
    with ffi_fft.xla_reference():
        kern_batched, price_batched = _sigma_subtile_kernel(
            mesh_xy=mesh, kgrid=fx["kgrid"], brackets=brackets,
            face_shape=fx["face_shape"], face_band_extent=fx["nb_sig"],
            energy_windows=False, k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"],
            static=static, sum_layout="axis",
        )
    assert price_batched["batched_brackets"] is True

    # 2) Tight budget -> clean fallback batched_brackets=False
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 1024.0)
    with ffi_fft.xla_reference():
        kern_seq, price_seq = _sigma_subtile_kernel(
            mesh_xy=mesh, kgrid=fx["kgrid"], brackets=brackets,
            face_shape=fx["face_shape"], face_band_extent=fx["nb_sig"],
            energy_windows=False, k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"],
            static=static, sum_layout="axis",
        )
    assert price_seq["batched_brackets"] is False
    assert price_batched["new"] > price_seq["new"]

    e_ref = device_put_process_local(np.float64(0.15), rep)
    t_node = device_put_process_local(np.complex128(0.4 - 0.25j if not static else 0.0), rep)
    w_pt = None if static else fx["Wt_dev"]
    w_load = fx["q_wedge"].load

    # Test n_live = 3, 2, 1, 0
    masks = [
        np.ones((fx["n_par"], fx["nb"]), dtype=bool),                                   # n_live = 3
        np.broadcast_to(np.array([1, 1, 0, 0, 1, 1], dtype=bool), (fx["n_par"], 6)),    # n_live = 2
        np.broadcast_to(np.array([1, 1, 0, 0, 0, 0], dtype=bool), (fx["n_par"], 6)),    # n_live = 1
        np.zeros((fx["n_par"], fx["nb"]), dtype=bool),                                  # n_live = 0
    ]
    for mask_np in masks:
        mask_d = device_put_process_local(np.ascontiguousarray(mask_np), rep)
        args_b = (
            *fx["placed"], fx["E_dev"], mask_d, e_ref, t_node,
            fx["W_dev"].copy(), w_pt, w_load, fx["g_load"],
        )
        args_s = (
            *fx["placed"], fx["E_dev"], mask_d, e_ref, t_node,
            fx["W_dev"].copy(), w_pt, w_load, fx["g_load"],
        )
        out_b = np.asarray(kern_batched(*args_b))
        out_s = np.asarray(kern_seq(*args_s))
        assert out_b.shape == out_s.shape
        assert np.max(np.abs(out_b - out_s)) < 1e-13
        if not np.any(mask_np):
            assert np.all(out_b == 0.0)


# ---------------------------------------------------------------------------
# 3. face & sub-tiled Sigma_c compile_ahead activation & cardinality bounds
# ---------------------------------------------------------------------------

def test_face_constructor_entry_compile_ahead_gating_and_dedup(monkeypatch):
    """``_precompile_face_constructor_entry_ahead`` gates out unused routes and deduplicates."""
    import distrib_la
    import common.jax_compile_cache as jcc
    from gw.tangential_constructor import (
        _precompile_face_constructor_entry_ahead,
        clear_face_compile_ahead_cache,
    )

    clear_face_compile_ahead_cache()
    mesh = _mesh4()
    calls: list[tuple] = []

    def _fake_compile_ahead(prog, *args):
        calls.append((prog, args))
        f = Future()
        f.set_result("ok")
        return f

    monkeypatch.setattr(jcc, "compile_ahead", _fake_compile_ahead)
    recipe = {
        "infinity_width": 64,
        "imaginary_width": 96,
        "multiplet_relative_tolerance": 1e-6,
    }

    # Case 1: n below _SUBSPACE_EIGH_MIN_N -> 0 compiles.
    futs = _precompile_face_constructor_entry_ahead(
        mesh, n=256, logical_n=256, n_batch=4, n_dense_fit=2, recipe=recipe,
    )
    assert futs == [] and len(calls) == 0

    # Case 2: n=2048 (< 4096) with parallel ROUTE_BATCH_RESHARD -> 0 speculative compiles.
    parallel_plan = NS(
        budget_bytes=40 << 30,
        batched_route=distrib_la.ROUTE_BATCH_RESHARD,
        stack_route=lambda shape, dt, traced=False: NS(route=distrib_la.ROUTE_BATCH_RESHARD, rounds=1),
    )
    futs = _precompile_face_constructor_entry_ahead(
        mesh, n=2048, logical_n=2048, n_batch=4, n_dense_fit=2, recipe=recipe,
        eigh_plan=parallel_plan, room_bytes=40 << 30,
    )
    assert futs == [] and len(calls) == 0

    # Case 3: n=4096 (>= _SUBSPACE_FACE_BATCH_MIN_N) -> precompiles inf_w and imag_w.
    futs = _precompile_face_constructor_entry_ahead(
        mesh, n=4096, logical_n=4096, n_batch=4, n_dense_fit=2, recipe=recipe,
        eigh_plan=parallel_plan, room_bytes=40 << 30,
    )
    assert len(futs) == 2 and len(calls) == 2
    for _prog, args in calls:
        assert len(args) == 2
        assert args[0].shape == (1, 4096, 4096) and args[0].dtype == jnp.complex128
        assert args[0].sharding == NamedSharding(mesh, P(None, "x", "y"))
        assert args[1].shape == () and args[1].dtype == jnp.float64
        assert args[1].sharding == NamedSharding(mesh, P())

    # Repeat identical call -> 100% deduplicated (0 new compiles).
    futs2 = _precompile_face_constructor_entry_ahead(
        mesh, n=4096, logical_n=4096, n_batch=4, n_dense_fit=2, recipe=recipe,
        eigh_plan=parallel_plan, room_bytes=40 << 30,
    )
    assert len(futs2) == 2 and len(calls) == 2

    # Same inf_w == imag_w -> single unique kernel compile.
    clear_face_compile_ahead_cache()
    calls.clear()
    same_recipe = dict(recipe, imaginary_width=64)
    futs3 = _precompile_face_constructor_entry_ahead(
        mesh, n=4096, logical_n=4096, n_batch=4, n_dense_fit=2, recipe=same_recipe,
        room_bytes=40 << 30,
    )
    assert len(futs3) == 2 and len(calls) == 1
    clear_face_compile_ahead_cache()


def test_face_reduce_stage3_and_checks_compile_ahead_signatures(monkeypatch):
    """Verify exact live signatures (including unsharded NumPy args) and dedup for face hooks."""
    import common.jax_compile_cache as jcc
    from gw.tangential_constructor import (
        _precompile_even_stage3_ahead,
        _precompile_face_checks_ahead,
        _precompile_face_reduce_ahead,
        clear_face_compile_ahead_cache,
    )
    from gw.tangential_execution import _even_stage_programs

    clear_face_compile_ahead_cache()
    mesh = _mesh4()
    calls: list[tuple] = []

    def _fake_compile_ahead(prog, *args):
        calls.append((prog, args))
        f = Future()
        f.set_result("ok")
        return f

    monkeypatch.setattr(jcc, "compile_ahead", _fake_compile_ahead)

    # 1) _precompile_face_reduce_ahead (TRS-even): stage1 + _pack_start + 1 unique _pack_place
    #    (widths [12, 16, 10] all bucket to 16) + _pack_finish + _hermitian_stack = 5 compiles.
    tables = {
        "order": np.zeros((4, 32), dtype=np.int32),
        "active": np.ones((4, 40), dtype=bool),
    }
    futs = _precompile_face_reduce_ahead(
        mesh, width_r=4, stage=2, n=16, widths=[12, 16, 10],
        infinity_width=8, n_infinity_panels=3, tables=tables,
        ordered=False, odd_moments=False, keep_budget=16, carrier=16,
    )
    assert len(futs) == 5 and len(calls) == 5
    # Stage-1 args: points and active MUST have sharding=None (NumPy live args).
    s1_args = calls[0][1]
    assert s1_args[0].shape == (2, 32) and s1_args[0].sharding is None
    assert s1_args[1].shape == (2, 40) and s1_args[1].sharding is None
    assert s1_args[2].shape == (2, 16, 32) and s1_args[2].sharding == NamedSharding(mesh, P(None, "x", "y"))
    assert len(s1_args[5]) == 3 and s1_args[5][0].shape == (2, 16, 8)
    # _pack_place dest arg MUST have sharding=None (NumPy live arg).
    pp_args = calls[2][1]
    assert pp_args[2].shape == (2, 16) and pp_args[2].dtype == jnp.int32 and pp_args[2].sharding is None
    # _hermitian_stack takes full width_r=4.
    assert calls[4][1][0].shape == (4, 40, 40)

    # Repeat -> 0 new compiles.
    _precompile_face_reduce_ahead(
        mesh, width_r=4, stage=2, n=16, widths=[12, 16, 10],
        infinity_width=8, n_infinity_panels=3, tables=tables,
        ordered=False, odd_moments=False, keep_budget=16, carrier=16,
    )
    assert len(calls) == 5

    # 2) _precompile_even_stage3_ahead (dict arg dedup + exact r_t shape).
    calls.clear()
    _, _, stage3 = _even_stage_programs(mesh, 16, 16)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    # Minimal mock stage3.checked returning a direct jitted-like stub to test signature & dict dedup.
    stub_jitted = jax.jit(lambda st, p, r: (st["t"], p, r))
    stub_stage3 = NS(checked=lambda *a: NS(_jitted=stub_jitted, lower=stub_jitted.lower))
    S = jax.ShapeDtypeStruct
    fake_stage = {
        "t": S((4, 12, 12), jnp.complex128, sharding=face_sh),
        "b": S((4, 16, 12), jnp.complex128, sharding=face_sh),
        "kept": S((4, 12), jnp.bool_, sharding=rep_sh),
        "scalar": S((), jnp.float64, sharding=rep_sh),
    }
    f_s3_a = _precompile_even_stage3_ahead(stub_stage3, fake_stage, mesh=mesh, nq=4, width=2)
    f_s3_b = _precompile_even_stage3_ahead(stub_stage3, fake_stage, mesh=mesh, nq=4, width=2)
    assert f_s3_a is f_s3_b and len(calls) == 1
    st_arg, pol_arg, rot_arg = calls[0][1]
    assert st_arg["t"].shape == (2, 12, 12) and st_arg["scalar"].shape == ()
    assert pol_arg.shape == (2, 12) and pol_arg.dtype == jnp.float64 and pol_arg.sharding == rep_sh
    assert rot_arg.shape == (2, 12, 12) and rot_arg.dtype == jnp.complex128 and rot_arg.sharding == face_sh
    del stage3

    # 3) _precompile_face_checks_ahead: lean_checks=False skips; lean_checks=True uses leading-axis-1.
    calls.clear()
    fake_model = (
        S((4, 16, 12), jnp.complex128, sharding=face_sh),
        S((4, 12), jnp.float64, sharding=rep_sh),
        S((4, 12), jnp.bool_, sharding=rep_sh),
    )
    assert _precompile_face_checks_ahead(
        fake_model, (), n=16, mesh_xy=mesh, ordered=False, lean_checks=False
    ) is None
    assert len(calls) == 0
    f_chk = _precompile_face_checks_ahead(
        fake_model, (), n=16, mesh_xy=mesh, ordered=False, lean_checks=True
    )
    assert f_chk is not None and len(calls) == 1
    cm1, inv1, eta1 = calls[0][1]
    assert cm1[0].shape == (1, 16, 12) and cm1[1].shape == (1, 12) and cm1[2].shape == (1, 12)
    assert inv1.shape == (1, 16, 16) and inv1.sharding == face_sh
    assert eta1.shape == () and eta1.dtype == jnp.float64 and eta1.sharding == rep_sh
    clear_face_compile_ahead_cache()


def test_sigma_compile_ahead_drain_and_cardinality_contracts(monkeypatch):
    """Verify ``_drain_and_compile_windows`` consumes sub-tiled ``_WINDOW_AHEAD`` futures and cap == 4."""
    from gw import ppm_accumulators as acc_mod
    from gw.mpa import sigma as sigma_mod
    from gw.mpa.sigma_tangential import (
        _WINDOW_AHEAD,
        _clear_window_ahead,
        _default_format,
        _drain_and_compile_windows,
        _start_window_compile_ahead,
    )

    assert sigma_mod._MAX_COMPILE_AHEAD_WINDOWS == 4
    sigma_src = (REPO_ROOT / "src" / "gw" / "mpa" / "sigma.py").read_text(encoding="utf-8")
    # Guard against regression back to skipping GPU face or bypassing _drain_and_compile_windows.
    assert 'if is_gpu and sum_layout != "axis":' not in sigma_src
    assert "_drain_and_compile_windows(" in sigma_src

    _clear_window_ahead()
    mesh = _mesh_2x2_or_1x1()
    rep_sh = NamedSharding(mesh, P())
    S = jax.ShapeDtypeStruct
    abs_s = lambda sh, dt=jnp.complex128: S(sh, dt, sharding=_default_format(len(sh), rep_sh))

    compile_calls = []

    def _fake_runner(*_args, **_kwargs):
        return _fake_runner

    def _fake_compile_ahead(run, *args):
        compile_calls.append((run, args))
        f = Future()
        f.set_result("PRECOMPILED_SUBTILE_EXE")
        return f

    monkeypatch.setattr(acc_mod, "_device_window_runner", _fake_runner)
    import common.jax_compile_cache as jcc
    monkeypatch.setattr(jcc, "compile_ahead", _fake_compile_ahead)

    acc_in = jax.device_put(jnp.zeros((2, 2), jnp.complex128), rep_sh)
    t_pad = jax.device_put(jnp.zeros((4,), jnp.complex128), rep_sh)
    pack = {"alpha": jax.device_put(jnp.zeros((4,), jnp.complex128), rep_sh)}
    omega = jax.device_put(jnp.zeros((2,), jnp.float64), rep_sh)
    n_act = jax.device_put(jnp.int32(4), rep_sh)
    tau_arg = jax.device_put(jnp.zeros((2,), jnp.float64), rep_sh)
    anti_abs = abs_s((), jnp.bool_)

    # Pre-seed _WINDOW_AHEAD with abstract ShapeDtypeStructs matching amortized sub-tiled live args.
    abs_args = (
        abs_s((2, 2), jnp.complex128),
        (abs_s((2,), jnp.float64),),
        abs_s((4,), jnp.complex128),
        {"alpha": abs_s((4,), jnp.complex128), "omega": abs_s((2,), jnp.float64)},
        abs_s((), jnp.int32),
        abs_s((), jnp.int32),
        anti_abs,
    )
    key = _start_window_compile_ahead(_fake_runner, abs_args)
    assert key in _WINDOW_AHEAD and len(compile_calls) == 1

    # Mock amortized sub-tiled target: _drain_and_compile_windows must pop key and populate _WINDOW_COMPILED.
    run_window_seen = []

    class _MockTarget:
        _slab_amortized = True
        _replicated = rep_sh
        _slab_reg_acc = acc_in
        _slab_anti_acc = acc_in
        _total = acc_in
        _sharding = rep_sh
        _reduce = None
        _is_cuda = False
        _omega_axis = None
        _deferred_reduce = None
        is_grid = False
        _omega = omega

        def run_window(self, *args, compile_only=False, **kwargs):
            run_window_seen.append(compile_only)
            return acc_mod._WINDOW_COMPILED[key]

    try:
        res = _drain_and_compile_windows(
            _MockTarget(),
            [(lambda: None, (tau_arg,), t_pad, pack, n_act, n_act)],
            antihermitian=False,
            overlap=False,
        )
        assert key not in _WINDOW_AHEAD
        assert acc_mod._WINDOW_COMPILED.get(key) == "PRECOMPILED_SUBTILE_EXE"
        assert res == ["PRECOMPILED_SUBTILE_EXE"]
        assert run_window_seen == [True]
        assert len(compile_calls) == 1
    finally:
        acc_mod._WINDOW_COMPILED.pop(key, None)
        _clear_window_ahead()
