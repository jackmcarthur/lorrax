"""Wave 22 Builder 2 unit tests: IBZ-sliced minimax chi0, Stage 2 HBM hygiene,
cuSOLVERMp workspace release, Dyson 1-q transpose accounting, and CUDA second_context=0.

Runs fast on P=4 virtual CPU::

    JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" \\
        pytest -q tests/unit/test_unit_w22_stage2_chi0_dyson.py
"""
from __future__ import annotations

from types import SimpleNamespace

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires >= 4 devices (2x2 mesh), got {len(devs)}; "
            "set XLA_FLAGS='--xla_force_host_platform_device_count=4'"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _build_parent_face_fixture(mesh: Mesh, *, ns: int = 1, anti: bool = True, seed: int = 13):
    """Build a real 2x2 sharded parent-face ``Wavefunctions`` bundle on a (3, 2, 1) k-grid.

    On a (3, 2, 1) grid (nk=6), flat-q negation has BOTH self-negated points
    (q == -q: indices 0, 1) AND non-self-negated pairs (2 <-> 4, 3 <-> 5).
    """
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import q_negation_index

    rng = np.random.default_rng(seed)
    grid = (3, 2, 1)
    nk, parents, nb = 6, 3, 8
    labels = [i // 2 for i in range(18)] + [9]
    layout = build_square_grouped_shard_layout(labels, (int(mesh.shape["x"]), int(mesh.shape["y"])))
    mu = int(layout.axis.n_padded)

    canonical = np.tile(np.arange(19), (4, 1))
    for i in range(0, 18, 2):
        canonical[1:, i:i + 2] = [i + 1, i]
    perm = layout.axis.pack_permutations_host(canonical)
    wraps = rng.integers(-1, 2, (4, mu, 3)).astype(float)
    wraps[0] = 0.0
    wraps[:, ~layout.axis.active_mask] = 0.0

    irr = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    sym = np.array([0, 0, 0, 1, 2, 3], dtype=np.int32)
    spin = []
    for k in range(nk):
        a = rng.normal(size=(ns, ns)) + 1j * rng.normal(size=(ns, ns))
        spin.append(np.eye(ns, dtype=np.complex128) if k < 3 else np.linalg.qr(a)[0])

    plan = CentroidKUnfoldPlan(
        mesh, layout, irr, sym, perm, wraps,
        rng.random((parents, 3)), np.asarray(spin), 2 if anti else 4, ns,
    )

    psi = (
        rng.normal(size=(parents, ns, mu, nb))
        + 1j * rng.normal(size=(parents, ns, mu, nb))
    ) / 3.0
    psi[:, :, ~layout.axis.active_mask] = 0.0

    # Clean gapped valence [0..4) / conduction [4..8) energies.
    base_e = np.array([-1.4, -1.0, -0.7, -0.4, 0.5, 0.9, 1.3, 1.8], dtype=np.float64)
    enk_parent = base_e[None, :] + np.arange(parents, dtype=np.float64)[:, None] * 0.05
    occ_parent = np.zeros((parents, nb), dtype=np.float64)
    occ_parent[:, :4] = 1.0

    enk_full = enk_parent[irr]
    occ_full = occ_parent[irr]

    put = lambda a, sp: device_put_process_local(np.asarray(a), NamedSharding(mesh, sp))
    psi_mun = put(psi, P(None, None, "x", "y"))
    psi_nmu = put(psi.transpose(0, 3, 1, 2), P(None, "x", None, "y"))
    enk_p_dev = put(enk_parent, P())
    occ_p_dev = put(occ_parent, P())
    enk_f_dev = put(enk_full, P())
    occ_f_dev = put(occ_full, P())

    slices = BandSlices.from_band_edges(0, 0, 4, 8, 8)
    carrier = ParentGreenCarrier(
        psi_nmu=psi_nmu,
        psi_mun=psi_mun,
        enk=enk_p_dev,
        occ=occ_p_dev,
        plan=plan,
        layout="face",
    )
    wfns_fused = Wavefunctions(
        enk=enk_f_dev,
        occ=occ_f_dev,
        slices=slices,
        green_parent=carrier,
        layout="face",
    )

    # Also build a matching full-zone Wavefunctions bundle (green_parent=None)
    # to test the non-fused face fallback path.
    psi_full = np.empty((nk, ns, mu, nb), dtype=np.complex128)
    for k in range(nk):
        p = int(irr[k])
        op = int(sym[k])
        idx = plan.sym_perm[op]
        good = idx >= 0
        idx_safe = np.maximum(idx, 0)
        is_anti = op >= plan.n_sym_spatial
        src = np.conj(psi[p]) if is_anti else psi[p]
        val = src[:, idx_safe, :]
        phase = np.exp(2j * np.pi * (plan.L_table[op] @ plan.k_parent_frac[p]))
        if is_anti:
            phase = np.conj(phase)
        val = val * phase[None, :, None]
        val = np.where(good[None, :, None], val, 0.0)
        val = np.einsum("ab,bmn->amn", plan.spin_action_full[k], val)
        psi_full[k] = val

    wfns_full = Wavefunctions(
        enk=enk_f_dev,
        occ=occ_f_dev,
        slices=slices,
        psi_mun=put(psi_full, P(None, None, "x", "y")),
        psi_nmu=put(psi_full.transpose(0, 3, 1, 2), P(None, "x", None, "y")),
        green_parent=None,
        layout="face",
    )

    meta = SimpleNamespace(
        nkx=grid[0], nky=grid[1], nkz=grid[2],
        nk_tot=nk, kgrid=grid, n_rmu=mu, n_rmu_padded=mu,
        nspin=1, nspinor=ns, nspinor_wfnfile=ns,
    )
    q_neg = q_negation_index(grid)
    return grid, meta, wfns_fused, wfns_full, q_neg


# ---------------------------------------------------------------------------
# 1. Task 2A: IBZ-sliced compute_chi0 & compute_chi0_imag_ordered parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_bytes", [1 << 30, 8192])
def test_compute_chi0_ibz_selected_q_parity_fused_and_fallback(mesh2x2, monkeypatch, tile_bytes):
    """compute_chi0(..., selected_q=q_irr) matches slice_q_full_to_ibz(compute_chi0(...)) < 1e-12."""
    from common.collectives import gather_to_host
    from ffi import fft as ffi_fft
    from gw import w_isdf
    from runtime import tiles
    from symmetry_maps import slice_q_full_to_ibz

    monkeypatch.setattr(tiles, "TILE_BYTES", tile_bytes)
    grid, meta, wfns_fused, wfns_full, _ = _build_parent_face_fixture(mesh2x2, ns=1, anti=True, seed=21)
    quad = SimpleNamespace(
        tau=np.array([0.12, 0.45, 1.05], dtype=np.float64),
        alpha=np.array([0.28, 0.19, 0.07], dtype=np.float64),
    )
    # Mix q == -q (0, 1) and q != -q (2, 5) in non-trivial order.
    q_irr = np.array([0, 2, 1, 5], dtype=np.int32)
    nat = NamedSharding(mesh2x2, P(None, "x", "y"))

    with ffi_fft.xla_reference():
        # Fused parent-face path (both single-window and multi-window row passes).
        chi_full = w_isdf.compute_chi0(wfns_fused, quad, meta, mesh2x2, energy_reference=0.05)
        ref_ibz = slice_q_full_to_ibz(chi_full, q_irr, out_sharding=nat)

        w_isdf.precompile_chi0(
            wfns_fused, quad, meta, mesh2x2, energy_reference=0.05, selected_q=q_irr,
        )
        chi_ibz = w_isdf.compute_chi0(
            wfns_fused, quad, meta, mesh2x2, energy_reference=0.05, selected_q=q_irr,
        )
        assert chi_ibz.shape == (len(q_irr), meta.n_rmu, meta.n_rmu)
        assert chi_ibz.sharding.is_equivalent_to(nat, 3)
        np.testing.assert_allclose(
            np.asarray(gather_to_host(chi_ibz)),
            np.asarray(gather_to_host(ref_ibz)),
            rtol=1e-12, atol=1e-12,
        )

        # Verify fused kernel actually ran multi-window passes when TILE_BYTES is small
        # and that IBZ-sliced compiled output bytes shrink proportionally to len(q_irr)/nk.
        kernel_ibz = w_isdf._get_chi_minimax_kernel(
            mesh2x2, grid, n_out=1, complex_contour=False, real_times=True,
            selected_q=q_irr, **w_isdf._chi_parent_face_kwargs(wfns_fused),
        )
        assert hasattr(kernel_ibz, "row_plan")
        if tile_bytes == 8192:
            assert len(kernel_ibz.row_plan.windows) > 1
            kernel_full = w_isdf._get_chi_minimax_kernel(
                mesh2x2, grid, n_out=1, complex_contour=False, real_times=True,
                selected_q=None, **w_isdf._chi_parent_face_kwargs(wfns_fused),
            )
            args_k = w_isdf._laplace_chi_args(wfns_fused, quad, 0.05)
            out_full_b = kernel_full.lower(*args_k).compile().memory_analysis().output_size_in_bytes
            out_ibz_b = kernel_ibz.lower(*args_k).compile().memory_analysis().output_size_in_bytes
            m_bytes = 16 * meta.n_rmu * meta.n_rmu // 4
            assert out_full_b == meta.nk_tot * m_bytes
            assert out_ibz_b == len(q_irr) * m_bytes
        else:
            assert len(kernel_ibz.row_plan.windows) == 1

        # Non-fused face fallback path (wfns without green_parent).
        if tile_bytes == (1 << 30):
            chi_fb_full = w_isdf.compute_chi0(wfns_full, quad, meta, mesh2x2, energy_reference=0.05)
            ref_fb_ibz = slice_q_full_to_ibz(chi_fb_full, q_irr, out_sharding=nat)
            w_isdf.precompile_chi0(
                wfns_full, quad, meta, mesh2x2, energy_reference=0.05, selected_q=q_irr,
            )
            chi_fb_ibz = w_isdf.compute_chi0(
                wfns_full, quad, meta, mesh2x2, energy_reference=0.05, selected_q=q_irr,
            )
            assert chi_fb_ibz.shape == (len(q_irr), meta.n_rmu, meta.n_rmu)
            np.testing.assert_allclose(
                np.asarray(gather_to_host(chi_fb_ibz)),
                np.asarray(gather_to_host(ref_fb_ibz)),
                rtol=1e-12, atol=1e-12,
            )
            # Fused IBZ and non-fused face IBZ agree with each other too.
            np.testing.assert_allclose(
                np.asarray(gather_to_host(chi_ibz)),
                np.asarray(gather_to_host(chi_fb_ibz)),
                rtol=1e-11, atol=1e-11,
            )


@pytest.mark.parametrize("tile_bytes", [1 << 30, 8192])
def test_compute_chi0_imag_ordered_ibz_selected_q_parity(mesh2x2, monkeypatch, tile_bytes):
    """compute_chi0_imag_ordered(..., selected_q=q_irr) matches full-BZ + slice < 1e-12
    on a broken-TRS system with both q == -q and q != -q pairs, skipping _complete_ordered_self."""
    from common.collectives import gather_to_host
    from ffi import fft as ffi_fft
    from gw import w_isdf
    from runtime import tiles
    from symmetry_maps import slice_q_full_to_ibz

    monkeypatch.setattr(tiles, "TILE_BYTES", tile_bytes)
    # Non-TRS spinor system (anti=False, ns=2) with complex orbitals -> non-zero TR-odd channel.
    _, meta, wfns_fused, wfns_full, q_neg = _build_parent_face_fixture(
        mesh2x2, ns=2, anti=False, seed=37,
    )
    # Confirm our (3, 2, 1) q_neg has both self-negated (q == -q) and paired (q != -q) points.
    assert np.any(q_neg == np.arange(len(q_neg)))
    assert np.any(q_neg != np.arange(len(q_neg)))

    quad_ord = SimpleNamespace(
        tau=np.array([0.09, 0.37, 0.92], dtype=np.float64),
        alpha=np.array([0.24, 0.16, 0.06], dtype=np.float64),
        alpha_odd=np.array([0.13, -0.08, 0.04], dtype=np.float64),
    )
    # Include both self-negated (0, 1) and non-self-negated (2, 5 where -2=4, -5=3) rows.
    q_irr = np.array([0, 1, 2, 5], dtype=np.int32)
    nat = NamedSharding(mesh2x2, P(None, "x", "y"))

    with ffi_fft.xla_reference():
        chi_full = w_isdf.compute_chi0_imag_ordered(
            wfns_fused, quad_ord, meta, mesh2x2, q_neg_index=q_neg, energy_reference=0.02,
        )
        ref_ibz = slice_q_full_to_ibz(chi_full, q_irr, out_sharding=nat)
        ref_ibz_h = np.asarray(gather_to_host(ref_ibz))
        # Sanity check: TR-odd anti-Hermitian part is genuinely non-zero at Gamma (q == -q)!
        assert np.max(np.abs(ref_ibz_h[0] - ref_ibz_h[0].conj().T)) > 1e-6

        # When selected_q is provided, _complete_ordered_self must NOT be invoked.
        def _forbid_complete(*_a, **_k):
            raise AssertionError("_complete_ordered_self should be skipped when selected_q is given")

        monkeypatch.setattr(w_isdf, "_complete_ordered_self", _forbid_complete)

        # Both explicit q_neg_index and default q_neg_index=None in precompile work cleanly.
        w_isdf.precompile_chi0_imag_ordered(
            wfns_fused, quad_ord, meta, mesh2x2, q_neg_index=q_neg,
            energy_reference=0.02, selected_q=q_irr,
        )
        w_isdf.precompile_chi0_imag_ordered(
            wfns_fused, quad_ord, meta, mesh2x2, energy_reference=0.02, selected_q=q_irr,
        )
        chi_ibz = w_isdf.compute_chi0_imag_ordered(
            wfns_fused, quad_ord, meta, mesh2x2, q_neg_index=q_neg,
            energy_reference=0.02, selected_q=q_irr,
        )
        assert chi_ibz.shape == (len(q_irr), meta.n_rmu, meta.n_rmu)
        assert chi_ibz.sharding.is_equivalent_to(nat, 3)
        np.testing.assert_allclose(
            np.asarray(gather_to_host(chi_ibz)), ref_ibz_h, rtol=1e-12, atol=1e-12,
        )

        # Non-fused face fallback path (wfns without green_parent).
        if tile_bytes == (1 << 30):
            chi_fb_ibz = w_isdf.compute_chi0_imag_ordered(
                wfns_full, quad_ord, meta, mesh2x2, q_neg_index=q_neg,
                energy_reference=0.02, selected_q=q_irr,
            )
            assert chi_fb_ibz.shape == (len(q_irr), meta.n_rmu, meta.n_rmu)
            np.testing.assert_allclose(
                np.asarray(gather_to_host(chi_fb_ibz)), ref_ibz_h, rtol=1e-11, atol=1e-11,
            )


# ---------------------------------------------------------------------------
# 2. Task 2B: Explicit axis prepared release & screening role hygiene
# ---------------------------------------------------------------------------


def test_run_minimax_chi_deletes_axis_prepared_and_preserves_borrowed_faces(mesh2x2, monkeypatch):
    """When sum_layout=='axis', _run_minimax_chi deletes newly-placed axis banks immediately
    after output readiness while leaving canonical input faces intact."""
    from ffi import fft as ffi_fft
    from gw import subtile_stream, w_isdf
    from lxkit import memory

    _, meta, wfns_fused, _, _ = _build_parent_face_fixture(mesh2x2, ns=1, anti=False, seed=41)
    quad = SimpleNamespace(
        tau=np.array([0.15, 0.55], dtype=np.float64),
        alpha=np.array([0.30, 0.12], dtype=np.float64),
    )
    q_irr = np.array([0, 1, 2], dtype=np.int32)

    orig_prepare = subtile_stream.prepare_green_operands
    captured = {}

    def _spy_prepare(operands, mesh, build, *, label, compile_only=False, **kw):
        layout, prepared, ctx = orig_prepare(
            operands, mesh, build, label=label, compile_only=compile_only,
            _force_layout="axis", **kw,
        )
        captured["layout"] = layout
        captured["prepared"] = prepared
        return layout, prepared, ctx

    saved_run = dict(memory._RUN)
    try:
        memory.set_budget(4e9, limit_bytes=8e9)
        monkeypatch.setattr(subtile_stream, "prepare_green_operands", _spy_prepare)
        with ffi_fft.xla_reference():
            out = w_isdf.compute_chi0(
                wfns_fused, quad, meta, mesh2x2, energy_reference=0.0, selected_q=q_irr,
            )
        assert captured["layout"] == "axis"
        placed = [a for a in jax.tree.leaves(captured["prepared"]) if isinstance(a, jax.Array)]
        assert len(placed) == 2
        assert all(a.is_deleted() for a in placed), "axis prepared banks must be explicitly deleted"
        assert not wfns_fused.green_parent.psi_mun.is_deleted()
        assert not wfns_fused.green_parent.psi_nmu.is_deleted()
        assert out.shape == (len(q_irr), meta.n_rmu, meta.n_rmu)
        assert np.all(np.isfinite(np.asarray(jax.device_get(out))))
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)


def test_screening_releases_cusolvermp_workspace_between_roles_only(mesh2x2, monkeypatch):
    """compute_screening calls release_cusolvermp_workspace after non-final roles when spilling, never after the last."""
    from common import gpu_utils
    from common.collectives import device_put_process_local
    from gw import ppm_pipeline, screening
    from symmetry_maps import QirrOperator

    release_calls: list = []
    monkeypatch.setattr(
        ppm_pipeline, "release_cusolvermp_workspace",
        lambda mesh: release_calls.append(mesh),
    )

    sh = NamedSharding(mesh2x2, P(None, "x", "y"))

    def _fake_compute_static_w(*_a, **_k):
        val = device_put_process_local(np.ones((2, 4, 4), dtype=np.complex128), sh)
        return QirrOperator.whole_zone(val)

    monkeypatch.setattr(screening, "compute_static_w", _fake_compute_static_w)
    monkeypatch.setattr(screening, "_gate_w", lambda *_a, **_k: None)
    monkeypatch.setattr(screening, "_trs_verdict", lambda _sym: True)

    from gw import minimax_screening
    monkeypatch.setattr(
        minimax_screening, "build_imag_probe_response_rule",
        lambda *_a, **_k: SimpleNamespace(tau=np.array([0.1]), alpha=np.array([1.0]), n_odd_extra=0),
    )
    from gw import quadrature_log
    monkeypatch.setattr(quadrature_log, "record_minimax", lambda *_a, **_k: None)

    sym = SimpleNamespace(trs_allowed=True)
    meta = SimpleNamespace(kgrid=(2, 1, 1), nk_tot=2, n_rmu=4)
    cfg = SimpleNamespace(minimax_config=SimpleNamespace(target_error=1e-6))
    quad = SimpleNamespace(tau=np.array([0.1]), alpha=np.array([1.0]))

    # 1. Generous GPU budget (multi-role peak <= 0.85 * budget): keeps Tier-1 GPU residency,
    #    skipping unnecessary host spill and cuSOLVERMp workspace teardown.
    reqs_two = [
        screening.ScreeningRequest(role="static", omega_ry=0.0j),
        screening.ScreeningRequest(role="probe_imag", omega_ry=1.0j),
    ]
    out_fit = screening.compute_screening(
        None, None, reqs_two, quad=quad, e_ref=0.0, sym=sym,
        centroid_indices=None, config=cfg, meta=meta, mesh_xy=mesh2x2,
    )
    assert set(out_fit) == {"static", "probe_imag"}
    assert release_calls == []

    # 2. Tight GPU budget (forces inter-role host spill): release called once (after static, before probe).
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda *_a, **_k: 1.0)
    out_two = screening.compute_screening(
        None, None, reqs_two, quad=quad, e_ref=0.0, sym=sym,
        centroid_indices=None, config=cfg, meta=meta, mesh_xy=mesh2x2,
    )
    assert set(out_two) == {"static", "probe_imag"}
    assert len(release_calls) == 1
    assert release_calls[0] is mesh2x2

    # 3. Single role (e.g. COHSEX) even under tight budget: no spill and no intermediate release.
    release_calls.clear()
    reqs_one = [screening.ScreeningRequest(role="static", omega_ry=0.0j)]
    out_one = screening.compute_screening(
        None, None, reqs_one, quad=quad, e_ref=0.0, sym=sym,
        centroid_indices=None, config=cfg, meta=meta, mesh_xy=mesh2x2,
    )
    assert set(out_one) == {"static"}
    assert release_calls == []


def test_compute_static_w_ibz_passes_selected_q_and_skips_slice_q_full_to_ibz(mesh2x2, monkeypatch):
    """compute_static_w passes selected_q=sym.q_irr_full_idx to chi0 builders and skips slice_q_full_to_ibz."""
    import symmetry_maps
    from common.collectives import device_put_process_local
    from gw import screening, v_q_g_flat, w_isdf

    sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    q_irr = np.array([0, 2, 5], dtype=np.int32)
    tables = dict(
        full_rows=q_irr,
        irr_idx=np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
        sym_idx=np.zeros(6, dtype=np.int32),
        sym_perm=np.arange(4, dtype=np.int32)[None, :],
        L_table=np.zeros((1, 4, 3), dtype=np.int32),
        q_irr_frac=np.zeros((3, 3), dtype=np.float64),
        n_sym_spatial=1,
    )
    policy = SimpleNamespace(
        measure_covariance=lambda *_a, **_k: None,
        project_fixed_q=lambda w, _q: (w, 0),
    )
    monkeypatch.setattr(v_q_g_flat, "q_wedge", lambda **_k: (tables, policy))

    def _forbid_slice(*_a, **_k):
        raise AssertionError("slice_q_full_to_ibz must not be called for gapped minimax chi0 on IBZ")

    monkeypatch.setattr(symmetry_maps, "slice_q_full_to_ibz", _forbid_slice)

    seen: dict = {}

    def _fake_precompile_chi0(*_a, selected_q=None, **_k):
        seen["pre_std"] = tuple(int(v) for v in np.asarray(selected_q))

    def _fake_compute_chi0(*_a, selected_q=None, **_k):
        seen["run_std"] = tuple(int(v) for v in np.asarray(selected_q))
        return device_put_process_local(np.zeros((len(q_irr), 4, 4), dtype=np.complex128), sh)

    def _fake_precompile_ord(*_a, q_neg_index=None, selected_q=None, **_k):
        seen["pre_ord"] = (tuple(int(v) for v in np.asarray(selected_q)), q_neg_index is not None)

    def _fake_compute_ord(*_a, q_neg_index=None, selected_q=None, **_k):
        seen["run_ord"] = (tuple(int(v) for v in np.asarray(selected_q)), q_neg_index is not None)
        return device_put_process_local(np.zeros((len(q_irr), 4, 4), dtype=np.complex128), sh)

    monkeypatch.setattr(w_isdf, "precompile_chi0", _fake_precompile_chi0)
    monkeypatch.setattr(w_isdf, "compute_chi0", _fake_compute_chi0)
    monkeypatch.setattr(w_isdf, "precompile_chi0_imag_ordered", _fake_precompile_ord)
    monkeypatch.setattr(w_isdf, "compute_chi0_imag_ordered", _fake_compute_ord)
    monkeypatch.setattr(w_isdf, "precompile_solve_w", lambda *_a, **_k: None)
    monkeypatch.setattr(w_isdf, "solve_w", lambda v, *_a, **_k: v)

    V_op = symmetry_maps.QirrOperator(
        values=device_put_process_local(np.ones((len(q_irr), 4, 4), dtype=np.complex128), sh),
        **tables,
    )
    sym = SimpleNamespace(q_irr_full_idx=q_irr, sym_mats_k=np.eye(3)[None])
    meta = SimpleNamespace(nk_tot=6, kgrid=(3, 2, 1), n_rmu=4)
    cfg = SimpleNamespace(
        backend=SimpleNamespace(),
    )
    quad = SimpleNamespace(tau=np.array([0.1]), alpha=np.array([1.0]), n_odd_extra=0)

    W_std = screening.compute_static_w(
        None, V_op, quad, e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh2x2, role="probe_std",
        ordered_orientations=False,
    )
    W_ord = screening.compute_static_w(
        None, V_op, quad, e_ref=0.0, sym=sym, centroid_indices=None,
        config=cfg, meta=meta, mesh_xy=mesh2x2, role="probe_ord",
        ordered_orientations=True,
    )
    assert W_std.values.shape == (len(q_irr), 4, 4)
    assert W_ord.values.shape == (len(q_irr), 4, 4)
    assert seen["pre_std"] == (0, 2, 5)
    assert seen["run_std"] == (0, 2, 5)
    assert seen["pre_ord"] == ((0, 2, 5), True)
    assert seen["run_ord"] == ((0, 2, 5), True)


# ---------------------------------------------------------------------------
# 3. Task 2C: CUDA leg second_context == 0.0
# ---------------------------------------------------------------------------


def test_cuda_leg_second_context_is_zero_and_mechanism_intact(monkeypatch):
    """LEGS['CUDA'].second_context[0] == 0.0 while memory.resolve still honors synthetic second_context."""
    from lxkit import legs, memory

    cuda_leg = legs.LEGS["CUDA"]
    assert cuda_leg.second_context[0] == 0.0
    assert "col_major=False" in cuda_leg.second_context[1]

    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    try:
        # On the real CUDA leg, contexts(layouts=2) adds 0.0 for the second context.
        monkeypatch.setattr(memory, "_leg", lambda: cuda_leg)
        memory.set_budget(60e9, limit_bytes=75e9)
        memory.note_distributed_context_open()
        assert memory.contexts(layouts=2).fixed == 0.0

        # Synthetic non-zero second_context still works through memory.resolve / room().
        fake_leg = SimpleNamespace(
            accelerator=True,
            outside_allowance=3.6e9,
            distributed_context=(3.6e9, "ctx1"),
            second_context=(1.2e9, "synthetic second ctx"),
            memory_reserve=0.0,
            node_devices=4,
        )
        fake_dev = SimpleNamespace(
            platform="gpu",
            device_kind="NVIDIA A100-SXM4-80GB",
            memory_stats=lambda: {"bytes_in_use": 5_000_000_000},
        )
        monkeypatch.setattr(memory, "_leg", lambda: fake_leg)
        monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [fake_dev])
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        budget = memory.resolve(total=80e9, agree=lambda x: x)
        assert memory.run()["second_context"] == pytest.approx(1.2e9)
        assert abs(memory.room(bucketed=False) - (budget - 1.2e9 - 5e9)) <= 2
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)


# ---------------------------------------------------------------------------
# 4. Task 2B(3): Dyson 1-q transpose accounting & route/solve q_chunk consistency
# ---------------------------------------------------------------------------


def test_dyson_q_chunk_room_prices_and_resolve_consistency_mos2_8x8(mesh2x2, monkeypatch):
    """Verify 2*qc*M + 2*M Dyson accounting on MoS2 8x8 (mu=45120, nq=5, P=16)
    and exact q_chunk agreement between _dyson_route_plan and _resolve_w_solve_fn."""
    from gw import w_isdf
    from lxkit import memory

    mu, nq, ranks = 45120, 5, 16
    tile = 16.0 * mu * mu / ranks  # 2.0358144 GB

    # 1. Exact trigger & divisor consistency (2*qc*M + 2*M; no 4.0 vs 6.0 mismatch).
    #    Allocator room where (2*5 + 2)*M = 12*M > 0.40*room, so qc solves (2*qc + 2)*M <= 0.40*room.
    alloc_for_qc3 = (8.5 * tile) / 0.40  # 0.40*room = 8.5*M -> extra = 6.5*M -> qc = floor(6.5/2) = 3
    qc_alloc = w_isdf.dyson_q_chunk(mu, nq, ranks, budget=None, allocator_room=alloc_for_qc3)
    assert qc_alloc == 3
    assert (2 * qc_alloc + 2) * tile <= 0.40 * alloc_for_qc3 + 1.0
    assert (2 * (qc_alloc + 1) + 2) * tile > 0.40 * alloc_for_qc3

    #    MoS2 8x8 Perlmutter A100-80GB (budget=66.23 GB, contexts=0, alloc_room=33.4 GB):
    #    (4*5 + 2)*M = 22*M = 44.79 GB > 0.40*66.23 = 26.49 GB -> extra = 2.06 GB -> qc = 1.
    qc_mos2 = w_isdf.dyson_q_chunk(mu, nq, ranks, budget=66.23e9, contexts=0.0, allocator_room=33.4e9)
    assert qc_mos2 == 1

    #    Roomy budget/allocator -> full stack qc == 5.
    assert w_isdf.dyson_q_chunk(mu, nq, ranks, budget=120e9, allocator_room=80e9) == nq

    # 2. dyson_route_prices & dyson_room consistency for every qc in 1..nq.
    for qc in (1, 2, 3, 5):
        _, dist = w_isdf.dyson_route_prices(mu, nq, ranks, memory.Term(), q_chunk=qc)
        expected_lu_tiles = 2 * nq + 2 * qc + 2
        assert dist.operands.at(ranks) == pytest.approx(expected_lu_tiles * tile)

        budget_b, alloc_b = 70e9, 40e9
        room_b = w_isdf.dyson_room(mu, nq, ranks, budget_b, 0.0, alloc_b, q_chunk=qc)
        expected_room = min(
            max(0, int(budget_b - (2 * nq + 2 * qc) * tile)),
            max(0, int(alloc_b - (2 * qc) * tile)),
        )
        assert room_b == expected_room

    # 3. _resolve_w_solve_fn reuses exact q_chunk and room from _dyson_route_plan
    #    (single memory.room() snapshot, zero divergence on second_context).
    saved_run = dict(memory._RUN)
    room_calls = [0]
    captured_get_w = {}

    def _counting_room(**_kw):
        room_calls[0] += 1
        return 30_000_000_000

    def _spy_get_w(mesh, nq_arg, n_ext, n_log, *, mode, distrib_la_batched_route, room, q_chunk):
        captured_get_w.update(mode=mode, room=room, q_chunk=q_chunk)
        return lambda V, C, pref: V

    try:
        memory.set_budget(66.23e9, limit_bytes=75e9, second_context=1.5e9)
        monkeypatch.setattr(memory, "room", _counting_room)
        monkeypatch.setattr("gw.w_dyson._get_w_solve_fn", _spy_get_w)
        meta = SimpleNamespace(nk_tot=5, n_rmu=16, nspin=1, nspinor_wfnfile=1)

        route, room_exp, qc_exp = w_isdf._dyson_route_plan("distributed", 16, 5, mesh2x2)
        room_calls[0] = 0
        w_isdf._resolve_w_solve_fn(
            meta, mesh2x2, n_rmu=16, n_rmu_logical=16,
            dyson_solver="distributed", nq=5, stack=5,
        )
        assert room_calls[0] == 1, "_resolve_w_solve_fn should query memory.room() once via _dyson_route_plan"
        assert captured_get_w == {"mode": route, "room": room_exp, "q_chunk": qc_exp}
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
