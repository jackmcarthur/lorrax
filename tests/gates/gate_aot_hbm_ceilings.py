"""Tier 0 (CPU virtual-P4) & Tier 1 (GPU P=4) AOT HBM Ceiling Gate.

Compiles all five GWJAX/BSE hot paths via ``.lower(...).compile().memory_analysis()``
(and ``runtime.aot_memory.compiled_peak_summary``) under ``warnings.catch_warnings``
and asserts:

- **Zero ``"donated"`` warnings** across every hot path.
- **Gate 1 (`zeta_mubatch._face_step_kernel`)**: ``V`` and ``S`` donated and 100%
  aliased; bounded temporary footprint (stationary ``B`` + in-GEMM ``V`` accumulation).
- **Gate 2 (`gw_init._canonical_coulomb_stats_program`, ``width=1``)**:
  - 2a (baseline): ``temp`` scales ``O(M)`` with zero full ``(n_mu, n_mu)`` matrix
    replication in compiled HLO.
  - 2b (``finite_check=True``, ``g0 - jnp.conj(g0.T)``): catches the ``O(P)``
    full-matrix ``all-gather`` replication bug at ``gw_init.py:2762``.  Fails under
    ``LORRAX_STRICT_POST_W21=1`` (or shows ``XFAIL`` pre-merge) until Builder A's
    distributed Hermitian check lands, then turns GREEN automatically.
- **Gate 3 (`w_isdf.dyson_q_chunk` & distributed `_solve_dist`)**: chunks ``q`` down
  before exceeding ``0.40 * room`` and aliases ``chi`` / ``W_acc`` 100% in place.
- **Gate 4 (`subtile_stream.prepare_green_operands` & `ppm_tau_kernel._sigma_subtile_kernel`)**:
  ``face < axis`` footprint, automatic room-bounded fallback to ``face``, O(1)
  multi-bracket spatial temp (``n_br=3 <= 1.15 * n_br=2`` on all backends;
  ``n_br=3 <= 1.15 * n_br=1`` strict on CUDA ``mathdx`` / under ``LORRAX_STRICT_POST_W21=1``).
- **Gate 5 (`bse.bse_stack_matvec._blocked_w_term`)**: ``3x3x1``, ``ns=1``, ``n_c=48``
  with real ``float64`` ``W_R`` exact 50% storage compression and sub-quadratic
  blocked temporary memory ceiling.

Usage
-----
Tier 0 CPU virtual-P4::

    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" \\
        pytest -q tests/gates/gate_aot_hbm_ceilings.py

Tier 0 strict post-W21 (enforces every post-merge ceiling with no xfail)::

    LORRAX_STRICT_POST_W21=1 JAX_PLATFORMS=cpu \\
        XLA_FLAGS="--xla_force_host_platform_device_count=4" \\
        pytest -q tests/gates/gate_aot_hbm_ceilings.py

Tier 1 GPU P=4::

    srun -N 1 -n 4 --gpus-per-node=4 select_gpu.sh python -u tests/gates/gate_aot_hbm_ceilings.py
"""
from __future__ import annotations

import contextlib
import os
import re
import warnings
from types import SimpleNamespace
from unittest.mock import patch

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from runtime.aot_memory import compiled_peak_summary

jax.config.update("jax_enable_x64", True)

STRICT_POST_W21 = os.environ.get("LORRAX_STRICT_POST_W21", "0").strip().lower() in (
    "1", "true", "yes", "on",
)


def _donated_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "donated" in str(w.message).lower()]


def _sds(mesh: Mesh, shape, spec, dtype=jnp.complex128):
    return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))


def _kconv_context(mesh: Mesh):
    """Use native GPU/host kconv when available; fall back to ``xla_reference`` on FFI-less CPU."""
    from ffi import fft as ffi_fft
    if mesh.devices.flat[0].platform != "cpu":
        return contextlib.nullcontext()
    try:
        from ffi.gate import probe_target
        if probe_target("lorrax_mklfft_gw_conv", "cpu").usable:
            return contextlib.nullcontext()
    except Exception:  # noqa: BLE001
        pass
    return ffi_fft.xla_reference()


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"gate_aot_hbm_ceilings requires >= 4 devices (2x2 mesh), got {len(devs)}; "
            "set XLA_FLAGS='--xla_force_host_platform_device_count=4' on CPU"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# Gate 1: zeta_mubatch._face_step_kernel
# ---------------------------------------------------------------------------


def test_gate1_zeta_face_step_kernel_donation_and_bounded_temp(mesh2x2):
    """V/S carries are 100% donated & aliased; temp stays bounded (B stationary, in-GEMM V acc)."""
    from distrib_la._panel_matmul import _PREPARED_WORKSPACE_BYTES
    from isdf import zeta_mubatch

    Q, g_tile, n_keep = 4, 16, 4
    is_gpu = mesh2x2.devices.flat[0].platform != "cpu"
    ffi_ws = _PREPARED_WORKSPACE_BYTES if is_gpu else 0
    ratios: dict[int, float] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for mu in (512, 1024):
            step = zeta_mubatch._face_step_kernel(
                mesh2x2, Q=Q, g_tile=g_tile, with_v=True,
                inverse=False, direct_face=True, need_zt=False, room_hint=1 << 28,
            )
            args = (
                _sds(mesh2x2, (Q, mu, mu), P(None, "x", "y")),          # F (B factor)
                _sds(mesh2x2, (Q, mu, g_tile), P(None, "x", "y")),      # Z_in
                _sds(mesh2x2, (Q, g_tile), P()),                        # v_q(g)
                _sds(mesh2x2, (Q,), P(), jnp.int32),                    # ngk
                _sds(mesh2x2, (Q, n_keep), P(), jnp.int32),             # sl
                _sds(mesh2x2, (), P(), jnp.int32),                      # t
                _sds(mesh2x2, (Q, mu, mu), P(None, "x", "y")),          # V (donated)
                _sds(mesh2x2, (Q, mu, n_keep), P(None, ("x", "y"), None)),  # S (donated)
            )
            compiled = step.lower(*args).compile()
            summary = compiled_peak_summary(compiled, name=f"face_step_mu{mu}")
            qm_bytes = 16 * Q * mu * mu // 4
            s_bytes = 16 * Q * mu * n_keep // 4
            assert summary["alias_bytes"] == qm_bytes + s_bytes, (
                f"mu={mu}: expected V+S 100% aliased ({qm_bytes + s_bytes} B), got {summary}"
            )
            # Subtract fixed cuBLAS FFI scratch workspace (4 MiB constant on CUDA).
            net_temp = max(0, summary["temp_bytes"] - ffi_ws)
            ratio = net_temp / float(qm_bytes)
            ratios[mu] = ratio
            assert ratio <= 1.25, f"mu={mu}: face_step net temp {ratio:.2f}*QM exceeds 1.25*QM ({summary})"

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"
    assert ratios[1024] <= ratios[512] + 0.05, (
        f"Expected face_step temp/QM to stay bounded or shrink as mu grows: {ratios}"
    )


def test_gate1b_zeta_face_step_1q_scan_and_matmul_has_c(mesh2x2):
    """1-q scanned ``_face_step_kernel`` keeps temp/QM shrinking as Q grows even under huge room,
    ``matmul.route_bytes`` charges ``C`` when ``has_c=True``, and parity holds to < 1e-13."""
    from distrib_la._panel_matmul import _PREPARED_WORKSPACE_BYTES
    from distrib_la.matmul import route_bytes
    from isdf import zeta_mubatch

    # 1. distrib_la.matmul.route_bytes accounts for whole C when beta != 0 (has_c=True).
    rb0 = route_bytes(mesh2x2, (4, 64, 16), (4, 64, 16), "complex128", "N", "T", has_c=False)
    rb1 = route_bytes(mesh2x2, (4, 64, 16), (4, 64, 16), "complex128", "N", "T", has_c=True)
    assert rb1 - rb0 == 64 * 64 * 16, f"Expected exact 1*m*n*16 C-buffer charge, got {rb1 - rb0}"

    # 2. AOT temp/QM drops cleanly as Q grows (1-q lax.scan, never batch_reshards whole V).
    mu, g_tile, n_keep = 512, 32, 4
    is_gpu = mesh2x2.devices.flat[0].platform != "cpu"
    ffi_ws = _PREPARED_WORKSPACE_BYTES if is_gpu else 0
    temp_over_qm: dict[int, float] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for Q in (1, 4, 16):
            step = zeta_mubatch._face_step_kernel(
                mesh2x2, Q=Q, g_tile=g_tile, with_v=True,
                inverse=False, direct_face=True, need_zt=False, room_hint=1 << 36,
            )
            args = (
                _sds(mesh2x2, (Q, mu, mu), P(None, "x", "y")),
                _sds(mesh2x2, (Q, mu, g_tile), P(None, "x", "y")),
                _sds(mesh2x2, (Q, g_tile), P()),
                _sds(mesh2x2, (Q,), P(), jnp.int32),
                _sds(mesh2x2, (Q, n_keep), P(), jnp.int32),
                _sds(mesh2x2, (), P(), jnp.int32),
                _sds(mesh2x2, (Q, mu, mu), P(None, "x", "y")),
                _sds(mesh2x2, (Q, mu, n_keep), P(None, ("x", "y"), None)),
            )
            comp = step.lower(*args).compile()
            summary = compiled_peak_summary(comp, name=f"face_step_1q_Q{Q}")
            qm_bytes = 16 * Q * mu * mu // 4
            s_bytes = 16 * Q * mu * n_keep // 4
            assert summary["alias_bytes"] == qm_bytes + s_bytes, summary
            net_temp = max(0, summary["temp_bytes"] - ffi_ws)
            temp_over_qm[Q] = net_temp / float(qm_bytes)

        # Also verify with_v=False, need_zt=True and direct_face=False compile cleanly with 0 warnings.
        step_nov = zeta_mubatch._face_step_kernel(
            mesh2x2, Q=4, g_tile=g_tile, with_v=False,
            inverse=False, direct_face=False, need_zt=True, room_hint=1 << 36,
        )
        comp_nov = step_nov.lower(
            _sds(mesh2x2, (4, mu, mu), P(None, "x", "y")),
            _sds(mesh2x2, (4, mu, g_tile), P(("x", "y"), None, None)),
            None,
            _sds(mesh2x2, (4,), P(), jnp.int32),
            _sds(mesh2x2, (4, n_keep), P(), jnp.int32),
            _sds(mesh2x2, (), P(), jnp.int32),
            None,
            _sds(mesh2x2, (4, mu, n_keep), P(None, ("x", "y"), None)),
        ).compile()
        assert compiled_peak_summary(comp_nov, name="face_step_1q_nov")["alias_bytes"] == 16 * 4 * mu * n_keep // 4

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"
    assert temp_over_qm[16] <= 0.35, f"Expected Q=16 net temp <= 0.35*QM (1-q scan), got {temp_over_qm}"
    assert temp_over_qm[16] < 0.55 * temp_over_qm[4], (
        f"Expected net temp/QM to shrink markedly with Q (1-q scan): {temp_over_qm}"
    )

    # 3. Numerical parity (< 1e-13) against explicit numpy reference for charge + inverse + need_zt.
    rng = np.random.default_rng(17)
    Q, mu_s, gt_s, nk_s = 5, 32, 16, 4
    B_np = rng.standard_normal((Q, mu_s, mu_s)) + 1j * rng.standard_normal((Q, mu_s, mu_s))
    Z_np = rng.standard_normal((Q, mu_s, gt_s)) + 1j * rng.standard_normal((Q, mu_s, gt_s))
    v_np = rng.standard_normal((Q, gt_s * 2)) + 0j
    ngk_np = np.array([12, 16, 8, 16, 10], dtype=np.int32)
    sl_np = np.array([[0, 3, 7, 11], [1, 2, 14, 15], [0, 1, 2, 3], [4, 5, 6, 7], [0, 5, 8, 9]], dtype=np.int32)
    V0_np = rng.standard_normal((Q, mu_s, mu_s)) + 1j * rng.standard_normal((Q, mu_s, mu_s))
    S0_np = rng.standard_normal((Q, mu_s, nk_s)) + 1j * rng.standard_normal((Q, mu_s, nk_s))
    from common.collectives import device_put_process_local, gather_to_host
    put = lambda a, sp: device_put_process_local(np.asarray(a), NamedSharding(mesh2x2, sp))
    mask = np.arange(gt_s)[None, :] < ngk_np[:, None]
    vt_ref = np.where(mask, v_np[:, :gt_s], 0.0)
    hit = (sl_np[:, None, :] == np.arange(gt_s)[None, :, None]).astype(np.complex128)
    for inverse in (False, True):
        zeta_ref = (np.einsum("qmk,qkg->qmg", B_np, Z_np) if inverse
                    else np.einsum("qmn,qkn,qkg->qmg", B_np, np.conj(B_np), Z_np))
        zeta_ref = np.where(mask[:, None, :], zeta_ref, 0.0)
        V_ref = V0_np + np.einsum("qmg,qg,qng->qmn", np.conj(zeta_ref), vt_ref, zeta_ref)
        S_ref = S0_np + np.einsum("qmg,qgs->qms", zeta_ref, hit)
        step = zeta_mubatch._face_step_kernel(
            mesh2x2, Q=Q, g_tile=gt_s, with_v=True,
            inverse=inverse, direct_face=True, need_zt=True, room_hint=1 << 36,
        )
        V_out, S_out, zt_out = step(
            put(B_np, P(None, "x", "y")), put(Z_np, P(None, "x", "y")),
            put(v_np, P()), put(ngk_np, P()), put(sl_np, P()), put(np.int32(0), P()),
            put(V0_np.copy(), P(None, "x", "y")), put(S0_np.copy(), P(None, ("x", "y"), None)),
        )
        np.testing.assert_allclose(np.asarray(gather_to_host(V_out)), V_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(gather_to_host(S_out)), S_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(gather_to_host(zt_out)), zeta_ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 2: gw_init._canonical_coulomb_stats_program (width=1, O(M) vs O(P) g0.T)
# ---------------------------------------------------------------------------


def _coulomb_operator_stub(mesh2x2: Mesh, n_mu: int):
    from symmetry_maps import QirrOperator

    n_q_ibz, n_q_full, n_sym = 2, 4, 2
    vals = _sds(mesh2x2, (n_q_ibz, n_mu, n_mu), P(None, "x", "y"))
    sym_perm = np.stack([np.arange(n_mu, dtype=np.int32)] * n_sym, axis=0)
    op = QirrOperator(
        values=vals,
        full_rows=np.arange(n_q_ibz, dtype=np.int32),
        irr_idx=np.arange(n_q_full, dtype=np.int32) % n_q_ibz,
        sym_idx=np.zeros(n_q_full, dtype=np.int32),
        sym_perm=sym_perm,
        L_table=np.zeros((n_sym, n_mu, 3), dtype=np.int32),
        q_irr_frac=np.zeros((n_q_ibz, 3), dtype=np.float64),
        n_sym_spatial=n_sym,
    )
    return op, vals


def test_gate2a_canonical_coulomb_stats_width1_scales_om(mesh2x2):
    """width=1 unfold stats (finite_check=False) stays O(M) with zero full (n_mu, n_mu) copies."""
    from gw import gw_init

    r0 = _sds(mesh2x2, (1,), P(), jnp.int32)
    v0 = _sds(mesh2x2, (1,), P(), jnp.bool_)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for n_mu in (64, 128):
            op, vals = _coulomb_operator_stub(mesh2x2, n_mu)
            prog = gw_init._canonical_coulomb_stats_program(
                op.wedge_key(), mesh2x2, 1, "complex128", False, False,
            )
            compiled = prog.lower(vals, r0, r0, v0).compile()
            summary = compiled_peak_summary(compiled, name=f"coulomb_stats_base_{n_mu}")
            m_bytes = 16 * n_mu * n_mu // 4
            assert summary["temp_bytes"] <= 3.0 * m_bytes + 4096, (
                f"n_mu={n_mu}: temp {summary['temp_bytes'] / m_bytes:.2f}*M > 3.0*M+4KiB ({summary})"
            )
            full_mat = re.findall(rf"c128\[(?:1,)?{n_mu},{n_mu}\]", compiled.as_text())
            assert not full_mat, f"n_mu={n_mu}: replicated full matrix in HLO: {full_mat[:4]}"

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"


@pytest.mark.xfail(
    condition=not STRICT_POST_W21,
    strict=False,
    reason=(
        "Catches open W21 bug at gw_init.py:2762 (`g0 - jnp.conj(g0.T)` all-gathers two full "
        "O(P) (n_mu, n_mu) matrices, 10.0*M temp on P=4); turns GREEN once Builder A merges"
    ),
)
def test_gate2b_canonical_coulomb_stats_no_g0_transpose_replication(mesh2x2):
    """width=1 with finite_check=True must stay O(M) and never all-gather full (n_mu, n_mu)."""
    from gw import gw_init

    n_mu = 128
    m_bytes = 16 * n_mu * n_mu // 4
    op, vals = _coulomb_operator_stub(mesh2x2, n_mu)
    r0 = _sds(mesh2x2, (1,), P(), jnp.int32)
    v0 = _sds(mesh2x2, (1,), P(), jnp.bool_)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prog = gw_init._canonical_coulomb_stats_program(
            op.wedge_key(), mesh2x2, 1, "complex128", True, True,
        )
        compiled = prog.lower(vals, r0, r0, v0).compile()
        summary = compiled_peak_summary(compiled, name="coulomb_stats_finite_check")
        hlo = compiled.as_text()

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"
    full_mat = re.findall(rf"c128\[(?:1,)?{n_mu},{n_mu}\]", hlo)
    assert not full_mat, (
        f"O(P) full-matrix replication in _canonical_coulomb_stats_program "
        f"(likely g0 - jnp.conj(g0.T)): {len(full_mat)} full c128[{n_mu},{n_mu}] HLO values"
    )
    assert summary["temp_bytes"] <= 5.0 * m_bytes, (
        f"temp {summary['temp_bytes'] / m_bytes:.2f}*M exceeds 5.0*M O(M) ceiling ({summary})"
    )


# ---------------------------------------------------------------------------
# Gate 3: w_isdf.dyson_q_chunk & distributed _solve_dist
# ---------------------------------------------------------------------------


def test_gate3_dyson_q_chunk_and_solve_dist_aliasing(mesh2x2):
    """dyson_q_chunk shrinks below 0.40 * room; _solve_dist aliases chi and scales with q_chunk."""
    import distrib_la
    from gw import w_isdf

    # 3a. Chunking law across tight vs roomy budgets/rooms
    n_big, stack, ranks = 4096, 16, 4
    tile = 16.0 * n_big * n_big / ranks  # 67.1 MB
    # Plenty of room: full stack
    assert w_isdf.dyson_q_chunk(n_big, stack, ranks, budget=40e9, allocator_room=30e9) == stack
    # Tight allocator_room: (2*stack + 2)*tile > 0.40 * room -> chunks so (2*qc + 2)*tile <= 0.40 * room
    tight_room = 4.0e9
    qc_tight = w_isdf.dyson_q_chunk(n_big, stack, ranks, budget=20e9, allocator_room=tight_room)
    assert 1 <= qc_tight < stack
    assert (2.0 * qc_tight + 2.0) * tile <= 0.40 * tight_room + 1.0, (qc_tight, tile, tight_room)
    # Extreme pressure floors cleanly at 1
    assert w_isdf.dyson_q_chunk(n_big, stack, ranks, budget=1e8, allocator_room=1e8) == 1

    # 3b. Distributed _solve_dist executables alias donated chi/W_acc and scale with q_chunk
    orig_plan = distrib_la.plan

    def _plan_with_cpu_fallback(op, m, **kw):
        if op == "solve_lu" and kw.get("backend") == "distributed":
            try:
                return orig_plan(op, m, **kw)
            except RuntimeError:
                if m.devices.flat[0].platform == "cpu":
                    return orig_plan(op, m, **{**kw, "backend": "native2d"})
                raise
        return orig_plan(op, m, **kw)

    n_d, q_d = 64, 4
    qm_bytes = 16 * q_d * n_d * n_d // 4
    V_s = _sds(mesh2x2, (q_d, n_d, n_d), P(None, "x", "y"))
    C_s = _sds(mesh2x2, (q_d, n_d, n_d), P(None, "x", "y"))
    p_s = _sds(mesh2x2, (), P(), jnp.complex128)
    q0_s = _sds(mesh2x2, (), P(), jnp.int32)

    with patch.object(distrib_la, "plan", side_effect=_plan_with_cpu_fallback), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w_isdf._w_solve_cache.clear()
        solve_dist = w_isdf._get_w_solve_fn(
            mesh2x2, q_d, n_d, n_d, mode="distributed", room=1 << 28, q_chunk=2,
        )
        closure = {
            name: cell.cell_contents
            for name, cell in zip(solve_dist.__code__.co_freevars, solve_dist.__closure__)
        }
        ex_prep = closure["_prepare_ab"].lower(V_s, C_s, p_s).compile()
        s_prep = compiled_peak_summary(ex_prep, name="dyson_prepare_ab")
        assert s_prep["alias_bytes"] == qm_bytes, f"_prepare_ab failed to alias chi: {s_prep}"

        from common import q_sweep
        ex_cw = q_sweep._update_face_q_program(mesh2x2, False).lower(
            C_s, _sds(mesh2x2, (2, n_d, n_d), P(None, "x", "y")), q0_s
        ).compile()
        s_cw = compiled_peak_summary(ex_cw, name="dyson_chunk_write")
        assert s_cw["alias_bytes"] == qm_bytes, f"_update_face_q_program failed to alias W_acc: {s_cw}"

        V1_s = _sds(mesh2x2, (1, n_d, n_d), P(None, "x", "y"))
        C1_s = _sds(mesh2x2, (1, n_d, n_d), P(None, "x", "y"))
        ex_c1 = closure["_chunk_prep"](1).lower(V1_s, C1_s, p_s).compile()
        ex_c4 = closure["_chunk_prep"](4).lower(V_s, C_s, p_s).compile()
        s_c1 = compiled_peak_summary(ex_c1, name="dyson_chunk_prep_1")
        s_c4 = compiled_peak_summary(ex_c4, name="dyson_chunk_prep_4")
        # Exact 4x reduction in (A, B) array output bytes (allowing <= 64 B XLA tuple table overhead).
        assert abs(s_c1["output_bytes"] - (2 * qm_bytes // 4)) <= 64, (s_c1, qm_bytes)
        assert abs(s_c4["output_bytes"] - 2 * qm_bytes) <= 64, (s_c4, qm_bytes)
        assert s_c1["temp_bytes"] < s_c4["temp_bytes"], (s_c1, s_c4)

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"


# ---------------------------------------------------------------------------
# Gate 4: subtile_stream.prepare_green_operands & ppm_tau_kernel._sigma_subtile_kernel
# ---------------------------------------------------------------------------


def _sigma_fixture(mesh2x2: Mesh, *, mu: int = 32, nb: int = 128, ns: int = 2, nb_sig: int = 8):
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from gw import ppm_tau_kernel
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from symmetry_maps import QirrOperator, SymMaps

    kgrid = (2, 2, 1)
    nk = int(np.prod(kgrid))
    fft_grid = (8, 8, 4)
    kf = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid)
    wfn_stub = SimpleNamespace(
        kgrid=kgrid, kpoints=kf, nrk=nk, nspinor=ns,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        sym_translations=np.zeros((1, 3)),
        bvec=np.eye(3) * 2.0 * np.pi,
        avec=np.eye(3),
        trs_holds=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(mu), fft_grid), axis=1).astype(np.int32)
    kplan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh2x2, nspinor=ns, parent_k_frac=kf)
    mun = _sds(mesh2x2, (nk, ns, mu, nb), PSI_MUN_SPEC)
    nmu = _sds(mesh2x2, (nk, nb, ns, mu), PSI_NMU_SPEC)
    proj_nmu = _sds(mesh2x2, (nk, nb_sig, ns, mu), PSI_NMU_SPEC)
    proj_mun = _sds(mesh2x2, (nk, ns, mu, nb_sig), PSI_MUN_SPEC)
    faces = (mun, nmu, proj_nmu, proj_mun)
    w_op = QirrOperator.of(
        jax.device_put(np.zeros((nk, mu, mu), np.complex128), NamedSharding(mesh2x2, P(None, "x", "y")))
    ).with_load(mesh2x2)
    g_load = ppm_tau_kernel.sigma_kconv_tables(mesh2x2, kplan)
    return dict(
        kgrid=kgrid, nk=nk, nb=nb, ns=ns, mu=mu, nb_sig=nb_sig,
        kplan=kplan, faces=faces, w_op=w_op, g_load=g_load,
    )


def _compile_sigma_brackets(mesh2x2: Mesh, fx: dict, n_br: int, layout: str = "face"):
    from gw import ppm_tau_kernel, subtile_stream

    place = subtile_stream.green_operand_program(mesh2x2, layout).lower(*fx["faces"]).compile()
    out_fmts = getattr(place, "output_formats", None)
    placed_abs = (
        jax.tree.map(lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f), place.out_info, out_fmts)
        if out_fmts is not None
        else jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
            place.out_info,
        )
    )
    abs_in = subtile_stream._with_borrowed_green_faces(layout, fx["faces"], placed_abs)
    brs = tuple((i * 16, min(fx["nb"], (i + 1) * 32)) for i in range(n_br))
    kern, price = ppm_tau_kernel._sigma_subtile_kernel(
        mesh_xy=mesh2x2, kgrid=fx["kgrid"], brackets=brs,
        face_shape=(fx["nk"], fx["nb"], fx["mu"], fx["ns"]),
        face_band_extent=fx["nb_sig"], energy_windows=None,
        k_unfold_plan=fx["kplan"], q_wedge=fx["w_op"], sum_layout=layout,
    )
    e_s = _sds(mesh2x2, (fx["nk"], fx["nb"]), P(), jnp.float64)
    m_s = _sds(mesh2x2, (fx["nk"], fx["nb"]), P(), jnp.float64)
    compiled = jax.jit(
        lambda prep, e, m, wv, wl, gl: kern(*prep, e, m, 0.0, 0.3 + 0.1j, wv, None, wl, gl)
    ).lower(abs_in, e_s, m_s, fx["w_op"].values, fx["w_op"].load, fx["g_load"]).compile()
    return compiled, price


def test_gate4a_sigma_face_lt_axis_and_multibracket_temp_invariant(mesh2x2):
    """prepare_green_operands face < axis & room fallback; _sigma_subtile_kernel O(1) across brackets."""
    from lxkit import memory
    from gw import subtile_stream

    fx = _sigma_fixture(mesh2x2)
    with _kconv_context(mesh2x2), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # 1. Placement footprint: face strictly cheaper than axis
        p_axis = compiled_peak_summary(
            subtile_stream.green_operand_program(mesh2x2, "axis").lower(*fx["faces"]).compile(),
            name="green_place_axis",
        )
        p_face = compiled_peak_summary(
            subtile_stream.green_operand_program(mesh2x2, "face").lower(*fx["faces"]).compile(),
            name="green_place_face",
        )
        assert p_face["new_bytes"] < p_axis["new_bytes"], (p_face, p_axis)
        assert p_face["output_bytes"] < p_axis["output_bytes"], (p_face, p_axis)

        # 2. prepare_green_operands selects face when room sits between face and axis
        def _build(layout, abstract):
            ex, pr = _compile_sigma_brackets(mesh2x2, fx, n_br=2, layout=layout)
            return ex, [ex], int(pr["scratch"])

        mid_room = (p_face["new_bytes"] + p_axis["new_bytes"]) // 2
        with patch.object(memory, "room", lambda **_: mid_room):
            chosen, prepared, _ = subtile_stream.prepare_green_operands(
                fx["faces"], mesh2x2, _build, label="gate4", compile_only=True,
            )
        assert chosen == "face" and prepared is None

        # 3. Multi-bracket spatial temp invariance (n_br=3 vs n_br=2 via shared lax.fori_loop)
        ex2, _ = _compile_sigma_brackets(mesh2x2, fx, n_br=2, layout="face")
        ex3, _ = _compile_sigma_brackets(mesh2x2, fx, n_br=3, layout="face")
        s2 = compiled_peak_summary(ex2, name="sigma_nbr2")
        s3 = compiled_peak_summary(ex3, name="sigma_nbr3")
        assert s3["temp_bytes"] <= 1.15 * s2["temp_bytes"], (
            f"n_br=3 temp ({s3['temp_bytes']}) > 1.15 * n_br=2 ({s2['temp_bytes']})"
        )

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"


def test_gate4b_sigma_nbr3_vs_nbr1_temp_ceiling(mesh2x2):
    """n_br=3 spatial temp <= 1.15 * n_br=1 on mathdx (fused W_R) and <= 1.05 * n_br=2 on all backends."""
    from ffi import fft as ffi_fft

    fx = _sigma_fixture(mesh2x2)
    with _kconv_context(mesh2x2), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backend = ffi_fft.kconv_backend(mesh2x2, fx["kgrid"])
        ex1, _ = _compile_sigma_brackets(mesh2x2, fx, n_br=1, layout="face")
        ex2, _ = _compile_sigma_brackets(mesh2x2, fx, n_br=2, layout="face")
        ex3, _ = _compile_sigma_brackets(mesh2x2, fx, n_br=3, layout="face")
        s1 = compiled_peak_summary(ex1, name="sigma_nbr1")
        s2 = compiled_peak_summary(ex2, name="sigma_nbr2")
        s3 = compiled_peak_summary(ex3, name="sigma_nbr3")

    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"
    ratio_32 = s3["temp_bytes"] / max(1.0, float(s2["temp_bytes"]))
    assert ratio_32 <= 1.05, (
        f"sigma n_br=3 temp ({s3['temp_bytes']}) > 1.05 * n_br=2 ({s2['temp_bytes']}), ratio={ratio_32:.3f}"
    )
    if backend == "mathdx":
        ratio = s3["temp_bytes"] / max(1.0, float(s1["temp_bytes"]))
        assert ratio <= 1.15, (
            f"sigma n_br=3 temp ({s3['temp_bytes']}) > 1.15 * n_br=1 ({s1['temp_bytes']}), ratio={ratio:.3f}"
        )


def test_gate4c_sigma_row_streamed_w_tau_ceiling(mesh2x2):
    """Row-streamed W(tau) eliminates full-face (W_t, W_pt, conj(B)) AOT temp on all backends."""
    import dataclasses
    from gw import ppm_tau_kernel, subtile_stream
    from runtime import tiles

    fx = _sigma_fixture(mesh2x2, mu=128, nb=32, ns=1, nb_sig=8)
    qm_bytes = 16 * fx["nk"] * fx["mu"] * fx["mu"] // 4
    old_tile = tiles.TILE_BYTES
    tiles.TILE_BYTES = 32 * 1024  # force multi-pass row scan
    try:
        with _kconv_context(mesh2x2), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            place = subtile_stream.green_operand_program(mesh2x2, "face").lower(*fx["faces"]).compile()
            placed_abs = jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                place.out_info,
            )
            abs_in = subtile_stream._with_borrowed_green_faces("face", fx["faces"], placed_abs)
            tau_fn = ppm_tau_kernel.get_shared_sigma_tau_kernel(
                mesh_xy=mesh2x2, kgrid=fx["kgrid"], brackets=None,
                face_shape=(fx["nk"], fx["nb"], fx["mu"], fx["ns"]),
                face_band_extent=fx["nb_sig"],
                k_unfold_plan=fx["kplan"], q_wedge=fx["w_op"], sum_layout="face",
            )
            e_s = _sds(mesh2x2, (fx["nk"], fx["nb"]), P(), jnp.float64)
            m_s = _sds(mesh2x2, (fx["nk"], fx["nb"]), P(), jnp.float64)
            B_op = dataclasses.replace(
                fx["w_op"],
                values=_sds(mesh2x2, (1, fx["nk"], fx["mu"], fx["mu"]), P(None, None, "x", "y")),
            )
            Om_s = _sds(mesh2x2, (1, fx["nk"], fx["mu"], fx["mu"]), P(None, None, "x", "y"), jnp.float64)
            pidx = _sds(mesh2x2, (1,), P(), jnp.int32)
            bnds = _sds(mesh2x2, (1, 6), P(), jnp.float64)
            preal = _sds(mesh2x2, (1,), P(), jnp.bool_)
            sc_f = _sds(mesh2x2, (), P(), jnp.float64)
            sc_c = _sds(mesh2x2, (), P(), jnp.complex128)
            compiled = tau_fn.lower(
                *abs_in, e_s, m_s, B_op, Om_s, pidx, bnds, preal, sc_f, sc_f, fx["g_load"], sc_c,
            ).compile()
            summary = compiled_peak_summary(compiled, name="sigma_row_streamed_w_tau")
        assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"
        # Pre-W21 materialized full-face W_t + conj(B) + W_pt (> 3x QM); streamed row passes stay < 1.8x QM.
        assert summary["temp_bytes"] <= 1.8 * qm_bytes, (
            f"Row-streamed W(tau) temp {summary['temp_bytes']} exceeded 1.8x QM ({1.8 * qm_bytes}): {summary}"
        )
    finally:
        tiles.TILE_BYTES = old_tile


# ---------------------------------------------------------------------------
# Gate 5: bse.bse_stack_matvec._blocked_w_term (3x3x1, ns=1, n_c=48, real f64 W_R)
# ---------------------------------------------------------------------------


def test_gate5_bse_blocked_w_term_real_f64_and_bounded_temp(mesh2x2):
    """3x3x1, ns=1, n_c=48: real float64 W_R halves W_R args cleanly; blocked temp scales sub-quadratically."""
    from bse import bse_stack_matvec as B
    from runtime import tiles

    kg = (3, 3, 1)
    nk, n_c, n_v, ns, n_trials = 9, 48, 12, 1, 2
    old_tile = tiles.TILE_BYTES
    tiles.TILE_BYTES = 2 << 20  # 2 MiB tile forces multi-block (mu, nu) scan at n_mu >= 256
    try:
        with _kconv_context(mesh2x2), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            def _compile(n_mu: int, w_dtype):
                args = (
                    _sds(mesh2x2, (n_trials, n_c, n_v, nk), P(None, "x", "y", None)),
                    _sds(mesh2x2, (nk, n_c, ns, n_mu), P(None, None, None, "x")),
                    _sds(mesh2x2, (nk, n_c, ns, n_mu), P(None, None, None, "y")),
                    _sds(mesh2x2, (nk, n_v, ns, n_mu), P(None, None, None, "x")),
                    _sds(mesh2x2, (nk, n_v, ns, n_mu), P(None, None, None, "y")),
                    _sds(mesh2x2, (nk, n_c), P(None, None), jnp.float64),
                    _sds(mesh2x2, (nk, n_v), P(None, None), jnp.float64),
                    _sds(mesh2x2, (n_mu, n_mu) + kg, P("x", "y", None, None, None), w_dtype),
                    _sds(mesh2x2, (n_mu, n_mu), P("x", "y")),
                    _sds(mesh2x2, (nk, n_c, n_v, n_mu), P(None, "x", "y", None)),
                )
                mv = B.build_bse_stack_matvec(mesh2x2, *kg, kernel="bse")
                return compiled_peak_summary(mv.lower(*args).compile(), name=f"bse_{n_mu}_{w_dtype}")

            s_f64_128 = _compile(128, jnp.float64)
            s_f64_256 = _compile(256, jnp.float64)
            s_c128_256 = _compile(256, jnp.complex128)
            s_f64_384 = _compile(384, jnp.float64)

        assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"

        # 1. Real float64 W_R saves exactly 50% of complex128 W_R operand bytes per rank.
        half_wr_256 = 8 * nk * (256 // 2) * (256 // 2)
        assert s_c128_256["argument_bytes"] - s_f64_256["argument_bytes"] == half_wr_256, (
            s_c128_256, s_f64_256, half_wr_256
        )
        # 2. Casting real W_R inside the block loop must not inflate temp above complex128.
        assert s_f64_256["temp_bytes"] <= 1.05 * s_c128_256["temp_bytes"], (s_f64_256, s_c128_256)
        # 3. Sub-quadratic temp growth under blocking: 4x W_R area (128->256) grows temp < 2.0x;
        #    9x W_R area (128->384) grows temp < 3.0x (far below O(n_mu^2)).
        assert s_f64_256["temp_bytes"] < 2.0 * s_f64_128["temp_bytes"], (s_f64_128, s_f64_256)
        assert s_f64_384["temp_bytes"] < 3.0 * s_f64_128["temp_bytes"], (s_f64_128, s_f64_384)
    finally:
        tiles.TILE_BYTES = old_tile


# ---------------------------------------------------------------------------
# Tier 1 live GPU P=4 CLI entry point
# ---------------------------------------------------------------------------


def main() -> int:
    stack = runtime.initialize_communicator_stack()
    mesh = stack.mesh
    if tuple(mesh.devices.shape) != (2, 2):
        print(f"SKIP: gate_aot_hbm_ceilings needs a 2x2 mesh, got {tuple(mesh.devices.shape)}", flush=True)
        runtime.finalize_process(0)
        return 0
    rc = pytest.main(["-q", __file__])
    runtime.finalize_process(int(rc))
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
