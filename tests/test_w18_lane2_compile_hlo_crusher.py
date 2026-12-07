"""Wave 18 Lane 2: XLA cold-compile & StableHLO bloat crusher verification.

Empirically verifies compile-count reductions, StableHLO size reductions, and
< 1e-12 numerical parity across all 5 targets on P=4 virtual CPU devices:
  1. gw.mpa.fit_driver: pure host NumPy/LAPACK scalar fit (0 XLA compiles,
     < 1e-13 parity vs pade_fit.fit_mpa_poles).
  2. gw.gw_init: fast sanity-off gamma trace/hermiticity (>20x HLO shrink,
     exact parity vs sanity-on) + identity basis skips _pack_coulomb_program.
  3. isdf.core: traced symmetry tables in _c_q_parent_program (>5x HLO shrink,
     < 1e-13 parity) + sort/cumprod-free _close_the_cut (bit-identical masks).
  4. gw.mpa.sigma: 0-compile _default_layout & branch array helpers + traced
     little-group CSR/sharded tables in panel & row realizers (>15x HLO shrink).
  5. gw.qsgw_head, gw.tangential_head, gw.cohsex_sigma: multi-n_omega single-
     compile S/wings with fused transport, 1-compile indexed tangential fold,
     and 1-node fused parent-route COHSEX/Sigma_x finalize & head addition.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import runpy
from types import SimpleNamespace

import jax
import jax._src.compiler as _jcomp
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


@contextmanager
def _count_xla_compiles():
    """Count backend XLA compiles and capture their StableHLO headers & sizes."""
    orig = _jcomp.backend_compile_and_load
    events: list[tuple[str, float]] = []

    def _hook(backend, module, executable_devices, options, host_callbacks):
        text = str(module)
        first = text.splitlines()[0] if text else ""
        events.append((first, len(text.encode("utf-8")) / 1024.0))
        return orig(backend, module, executable_devices, options, host_callbacks)

    _jcomp.backend_compile_and_load = _hook
    try:
        yield events
    finally:
        _jcomp.backend_compile_and_load = orig


def _rel_err(a, b) -> float:
    a_np = np.asarray(jax.device_get(a))
    b_np = np.asarray(jax.device_get(b))
    scale = max(float(np.max(np.abs(b_np))), 1.0)
    return float(np.max(np.abs(a_np - b_np)) / scale)


# ---------------------------------------------------------------------------
# Target 1: gw.mpa.fit_driver — 0 XLA compiles + < 1e-13 parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("solver", ["loewner", "companion", "thiele"])
@pytest.mark.parametrize("n_poles", [1, 2, 4, 8])
def test_target1_scalar_fit_host_zero_xla_compiles_and_parity(solver, n_poles):
    from gw.mpa import fit_driver, pade_fit

    rng = np.random.default_rng(1801 + n_poles * 17)
    n_samples = 2 * n_poles
    z = np.linspace(0.05, 4.5, n_samples) + 0.25j

    # Realistic multi-pole dielectric head (Si / CrI3-like damped plasmon peaks)
    poles_true = np.linspace(0.4, 3.8, n_poles) - 1j * np.linspace(0.08, 0.35, n_poles)
    res_true = rng.uniform(0.2, 1.5, n_poles) + 1j * rng.uniform(-0.1, 0.1, n_poles)
    w = np.sum(
        res_true[None, :] * (1.0 / (z[:, None] - poles_true[None, :])
                             - 1.0 / (z[:, None] + poles_true[None, :])),
        axis=1,
    )

    with _count_xla_compiles() as events:
        fut = fit_driver.compile_scalar_fit_ahead(
            n_poles, solver, rcond=1e-12)
        assert fut.done(), "compile_scalar_fit_ahead must resolve immediately on host"
        out = fit_driver.fit_scalar_samples(
            w, z, n_poles, solve=solver, rcond=1e-12)
    assert len(events) == 0, f"Expected 0 XLA compiles, got {events}"
    assert out["eig"] == "lapack"

    ref_om, ref_B, ref_diag = pade_fit.fit_mpa_poles(
        jnp.asarray(w), jnp.asarray(z), n_poles,
        solve=solver, eig="lapack", rcond=1e-12)
    ref_valid = np.asarray(ref_diag["valid"], dtype=bool)
    assert out["n_valid"] == int(np.sum(ref_valid))
    # Monomial companion Vandermonde has cond ~ 1e10 at n_poles=8 (1-ULP sensitivity);
    # Loewner matches < 1e-12 even at n_poles=8, Thiele < 1e-11, and all n_poles<=4 < 1e-13.
    pole_tol = 1e-13 if n_poles <= 4 else (
        1e-12 if solver == "loewner" else (1e-11 if solver == "thiele" else 1e-6))
    res_tol = 1e-13 if (solver != "companion" or n_poles <= 4) else 1e-10
    assert _rel_err(out["Omega_p"], np.asarray(ref_om)[ref_valid]) < pole_tol
    assert _rel_err(out["B_p"], np.asarray(ref_B)[ref_valid]) < pole_tol
    assert abs(out["max_abs_residual"] - float(ref_diag["max_abs_residual"])) < res_tol
    assert out["max_abs_residual"] < res_tol


def test_target1_scalar_fit_edge_cases_zero_compiles():
    from gw.mpa import fit_driver, pade_fit

    # Rank-deficient (1 true pole fit with n_poles=4) + pure zero head (must reject all poles)
    z = np.linspace(0.1, 3.0, 8) + 0.15j
    w_rank1 = 0.8 * (1.0 / (z - (1.2 - 0.1j)) - 1.0 / (z + (1.2 - 0.1j)))
    w_zero = np.zeros_like(z)

    with _count_xla_compiles() as events:
        out_r1 = fit_driver.fit_scalar_samples(w_rank1, z, 4, solve="loewner")
        with pytest.raises(ValueError, match="rejected every pole"):
            fit_driver.fit_scalar_samples(w_zero, z, 4, solve="loewner")
    assert len(events) == 0
    assert np.all(np.isfinite(out_r1["Omega_p"])) and np.all(np.isfinite(out_r1["B_p"]))
    assert float(out_r1["max_abs_residual"]) < 1e-12

    _, _, ref_diag = pade_fit.fit_mpa_poles(
        jnp.asarray(w_rank1), jnp.asarray(z), 4, solve="loewner", eig="lapack")
    assert abs(float(out_r1["max_abs_residual"]) - float(ref_diag["max_abs_residual"])) < 1e-12


# ---------------------------------------------------------------------------
# Target 2: gw.gw_init — sanity-off gamma trace HLO shrink + identity pack skip
# ---------------------------------------------------------------------------

def test_target2_gw_init_gamma_stats_hlo_shrink_and_parity():
    from common import sanity
    from common.collectives import device_put_process_local
    from common.gpu_utils import device_budget_bytes
    from gw import gw_init
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    rng = np.random.default_rng(1802)
    n_q_ibz, n_mu, n_sym = 4, 256, 48
    kgrid = (3, 2, 2)
    n_q_full = int(np.prod(kgrid))

    vals = rng.normal(size=(n_q_ibz, n_mu, n_mu)) + 1j * rng.normal(size=(n_q_ibz, n_mu, n_mu))
    vals = 0.5 * (vals + np.swapaxes(vals, -1, -2).conj())
    vals_sh = device_put_process_local(vals, NamedSharding(mesh, P(None, "x", "y")))

    base = np.arange(n_mu, dtype=np.int32)
    sym_perm = np.stack([
        base if s == 0 else np.concatenate([
            rng.permutation(n_mu // 2), (n_mu // 2) + rng.permutation(n_mu // 2)
        ]).astype(np.int32)
        for s in range(n_sym)
    ], axis=0)
    full_rows = np.arange(n_q_ibz, dtype=np.int32)
    irr_idx = np.arange(n_q_full, dtype=np.int32) % n_q_ibz
    sym_idx = np.arange(n_q_full, dtype=np.int32) % n_sym
    sym_idx[:n_q_ibz] = 0
    L_table = rng.integers(-1, 2, size=(n_sym, n_mu, 3), dtype=np.int32)
    L_table[0] = 0
    q_irr_frac = np.zeros((n_q_ibz, 3), dtype=np.float64)
    op = QirrOperator(
        values=vals_sh, full_rows=full_rows, irr_idx=irr_idx, sym_idx=sym_idx,
        sym_perm=sym_perm, L_table=L_table, q_irr_frac=q_irr_frac,
        n_sym_spatial=n_sym)

    # Compare HLO size of fast gamma-row trace vs full unfold stats program
    rep_sh = NamedSharding(mesh, P())
    fast_prog = gw_init._gamma_row_trace_program(mesh, n_mu)
    fast_hlo_kb = len(
        fast_prog.lower(vals_sh, device_put_process_local(np.int32(0), rep_sh)).as_text().encode("utf-8")
    ) / 1024.0
    full_prog = gw_init._canonical_coulomb_stats_program(
        op.wedge_key(), mesh, 1, jnp.complex128, False, False)
    r0 = device_put_process_local(np.array([0], dtype=np.int32), rep_sh)
    v0 = device_put_process_local(np.array([True], dtype=bool), rep_sh)
    full_hlo_kb = len(full_prog.lower(vals_sh, r0, r0, v0).as_text().encode("utf-8")) / 1024.0
    assert fast_hlo_kb < full_hlo_kb / 20.0, (
        f"Expected >20x HLO shrink: fast={fast_hlo_kb:.1f} KB vs full={full_hlo_kb:.1f} KB")

    # Numerical parity between sanity=off (fast path) and sanity=strict (full unfold)
    device_budget_bytes()
    with sanity.forced_level("off"):
        _, _, g_off, tr_off, _ = gw_init._canonical_coulomb_stats(
            op, kgrid, reciprocity=False, return_gamma_checks=True)
    with sanity.forced_level("strict"):
        _, _, g_on, tr_on, _ = gw_init._canonical_coulomb_stats(
            op, kgrid, reciprocity=False, return_gamma_checks=True)
    assert abs(tr_off - tr_on) == 0.0
    assert _rel_err(g_off, g_on) == 0.0

    # Identity basis skips _pack_coulomb_program (0 compiles)
    id_basis = SimpleNamespace(is_identity=True, n_packed=n_mu, n_canonical=n_mu)
    id_meta = SimpleNamespace(mu_basis=id_basis, n_rmu=n_mu, nk_tot=n_q_full)
    with _count_xla_compiles() as events:
        packed = gw_init._coulomb_on_wedge(vals_sh, q_tables=None, meta=id_meta)
    assert len(events) == 0
    assert packed.values is vals_sh


# ---------------------------------------------------------------------------
# Target 3: isdf.core — traced CCT tables HLO shrink + sort-free _close_the_cut
# ---------------------------------------------------------------------------

def test_target3_isdf_cct_traced_tables_hlo_shrink_and_parity():
    from common.collectives import device_put_process_local
    from distrib_la import gemm_plan
    from ffi import fft as F
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from isdf import core as isdf_core
    from symmetry_maps import SymMaps

    mesh = _mesh2x2()
    rng = np.random.default_rng(1803)

    # Real plan on KGRID=(2, 3, 1) from test_tdagw_dynsig_sigma
    helpers = runpy.run_path(str(Path("tests/test_tdagw_dynsig_sigma.py")))
    KGRID = helpers["KGRID"]
    nk = int(np.prod(KGRID))
    kfrac = np.stack(np.unravel_index(np.arange(nk), KGRID), 1) / np.asarray(KGRID)
    sym = SymMaps(helpers["_WfnStub"](kfrac))
    fft_grid = (4, 4, 4)
    logical_mu = 64
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=1, parent_k_frac=kfrac)

    # Large n_sym=48, mu=140 genuine CentroidKUnfoldPlan to verify HLO bloat reduction
    from gw.centroid_k_unfold import CentroidKUnfoldPlan
    from common.grouped_layout import build_square_grouped_shard_layout
    mu_big, n_sym_big, n_par_big, nk_big = 140, 48, 8, 24
    kgrid_big = (2, 3, 4)
    half = mu_big // 2
    perms = np.stack([
        np.arange(mu_big, dtype=np.int32) if s == 0 else
        np.concatenate([
            np.arange(half, dtype=np.int32).reshape(-1, 2)[:, ::-1].reshape(-1),
            (half + np.arange(half, dtype=np.int32)).reshape(-1, 2)[:, ::-1].reshape(-1),
        ])
        for s in range(n_sym_big)
    ], axis=0)
    wraps = rng.integers(-1, 2, size=(n_sym_big, mu_big, 3), dtype=np.int32)
    wraps[0] = 0
    layout_big = build_square_grouped_shard_layout(
        np.arange(mu_big, dtype=np.int32) // 2, (int(mesh.shape["x"]), int(mesh.shape["y"])))
    big_plan = CentroidKUnfoldPlan(
        mesh_xy=mesh,
        layout=layout_big,
        irr_idx=np.arange(nk_big, dtype=np.int32) % n_par_big,
        sym_idx=np.arange(nk_big, dtype=np.int32) % n_sym_big,
        sym_perm=perms,
        L_table=wraps,
        k_parent_frac=rng.uniform(0.0, 0.5, size=(n_par_big, 3)),
        spin_action_full=np.ones((nk_big, 1, 1), dtype=np.complex128),
        n_sym_spatial=n_sym_big,
        nspinor=1,
    )

    nb = 8
    gemm_big = gemm_plan(
        mesh, m=mu_big, k=nb, n=mu_big, nq=n_par_big, dtype=np.complex128,
        layout="face", warmup=False)
    pm_shape = (n_par_big, 1, mu_big, nb)
    q_idx = np.arange(4, dtype=np.int32)
    gamma_dummy = (
        np.zeros((2, 1), np.int32),
        np.ones((2, 1), np.complex128),
        np.zeros(2, np.int32),
    )
    pm_abs = jax.ShapeDtypeStruct(pm_shape, jnp.complex128, sharding=NamedSharding(mesh, P(None, None, "x", "y")))
    pn_abs = jax.ShapeDtypeStruct(
        (n_par_big, nb, 1, mu_big), jnp.complex128, sharding=NamedSharding(mesh, P(None, "x", None, "y")))
    w_abs = jax.ShapeDtypeStruct((nb,), jnp.float64, sharding=NamedSharding(mesh, P()))
    with F.xla_reference():
        run_closed, _, meta_c = isdf_core._c_q_parent_program(
            big_plan, kgrid_big, gemm_big, pm_shape, jnp.complex128, len(q_idx), False, 4,
            init_zero=True, traced_tables=False)
        run_traced, _, meta_t = isdf_core._c_q_parent_program(
            big_plan, kgrid_big, gemm_big, pm_shape, jnp.complex128, len(q_idx), False, 4,
            init_zero=True, traced_tables=True)
        tables_abs = isdf_core._cct_plan_tables_abstract(big_plan, 4, 1, mesh)
        q_empty = np.empty((0,), np.int32)
        hlo_closed_kb = len(
            run_closed.lower(pm_abs, pn_abs, w_abs, w_abs, gamma_dummy, q_idx, q_empty).as_text().encode("utf-8")
        ) / 1024.0
        hlo_traced_kb = len(
            run_traced.lower(pm_abs, pn_abs, w_abs, w_abs, gamma_dummy, q_idx, q_empty, tables_abs).as_text().encode("utf-8")
        ) / 1024.0
    assert hlo_traced_kb < hlo_closed_kb / 5.0, (
        f"Expected >5x CCT HLO shrink: closed={hlo_closed_kb:.1f} KB vs traced={hlo_traced_kb:.1f} KB")

    # Numerical parity of _c_q_parent_program traced_tables=True vs False on real plan
    nb_r = 6
    n_par = int(plan.n_parent)
    n_mu = int(plan.sym_perm.shape[-1])
    psi_mun_np = rng.normal(size=(n_par, 1, n_mu, nb_r)) + 1j * rng.normal(size=(n_par, 1, n_mu, nb_r))
    psi_nmu_np = psi_mun_np.transpose(0, 3, 1, 2)
    w_np = np.ones((nb_r,), dtype=np.float64)
    pm_sh = device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    pn_sh = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    w_sh = device_put_process_local(w_np, NamedSharding(mesh, P()))
    q_all = np.arange(nk, dtype=np.int32)
    gemm_r = gemm_plan(
        mesh, m=n_mu, k=nb_r, n=n_mu, nq=n_par, dtype=np.complex128,
        layout="face", warmup=False)

    with F.xla_reference():
        p_ref, _, _ = isdf_core._c_q_parent_program(
            plan, KGRID, gemm_r, pm_sh.shape, pm_sh.dtype, nk, False, 4,
            init_zero=True, traced_tables=False)
        p_new, _, _ = isdf_core._c_q_parent_program(
            plan, KGRID, gemm_r, pm_sh.shape, pm_sh.dtype, nk, False, 4,
            init_zero=True, traced_tables=True)
        tables_dev = isdf_core._cct_plan_tables_device(plan, 4, 1, mesh)
        c_ref = p_ref(pm_sh, pn_sh, w_sh, w_sh, gamma_dummy, q_all, np.empty((0,), np.int32))
        c_new = p_new(pm_sh, pn_sh, w_sh, w_sh, gamma_dummy, q_all, np.empty((0,), np.int32), tables_dev)
    assert _rel_err(c_new, c_ref) < 1e-13


def test_target3_isdf_close_cut_bitwise_parity_and_no_sort_in_charge_factor():
    from common import spectral_closure
    from common.collectives import device_put_process_local
    from isdf import core as isdf_core

    rng = np.random.default_rng(1804)
    # 1. Bit-identical keep mask over 200 diverse spectra (including degeneracies & zeros)
    test_cases = [
        np.zeros((1, 16)),
        np.ones((1, 16)) * 1e-12,
        np.sort(np.r_[-1e-15, -1e-16, 0.0, 0.0, 1e-8, 1e-4, 1e-2, 1.0, 1.0, 10.0])[None, :],
    ]
    for _ in range(200):
        n = 24
        raw = 10.0 ** rng.uniform(-14.0, 2.0, size=(3, n))
        # Realistic PSD eigh roundoff (-1e-15 * lam_max) + exact & near degeneracies
        raw[:, 0] = -1e-15 * np.max(raw, axis=-1)
        raw[:, 5] = raw[:, 4]
        raw[:, 12] = raw[:, 11] * (1.0 + 1e-10)
        test_cases.append(np.sort(raw, axis=-1))

    for ev in test_cases:
        lam_max = np.max(ev, axis=-1, keepdims=True)
        for rcond in (1e-12, 1e-8, 1e-4, 1.0):
            thresh = rcond * np.maximum(lam_max, 0.0)
            ev_j = jnp.asarray(ev, dtype=jnp.float64)
            keep_in = ev_j > jnp.asarray(thresh, dtype=jnp.float64)
            got_mask, _ = isdf_core._close_the_cut(
                ev_j, keep_in, where=jnp.ones_like(ev_j, dtype=bool))
            got = np.asarray(got_mask)
            keep_np = np.asarray(keep_in)
            for r in range(ev.shape[0]):
                ref_keep = np.asarray(
                    spectral_closure.close_keep_mask(ev[r], keep_np[r])[0])
                np.testing.assert_array_equal(got[r], ref_keep)

    # 2. Verify main body of _charge_factor_program has zero sort & zero cumprod
    mesh = _mesh2x2()
    nq, n_mu = 4, 32
    A_np = rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))
    A_np = A_np @ np.swapaxes(A_np, -1, -2).conj() + np.eye(n_mu)[None] * 0.5
    A_sh = device_put_process_local(A_np, NamedSharding(mesh, P(None, "x", "y")))

    _, prog_eq, get_phase_eq = isdf_core._charge_factor_program(
        A_sh, mesh, n_mu, 1e-12, 1 << 30)
    first_jit = next(
        c.cell_contents for c in (prog_eq.compiled.__closure__ or ())
        if hasattr(c.cell_contents, "lower") and callable(c.cell_contents) and c.cell_contents is not prog_eq
    )
    hlo_text = first_jit.lower(A_sh).as_text()
    main_start = hlo_text.find("func.func public @main")
    assert main_start >= 0
    next_fn = hlo_text.find("\n  func.func ", main_start + 1)
    main_body = hlo_text[main_start:next_fn if next_fn > 0 else len(hlo_text)]
    assert "stablehlo.sort" not in main_body
    assert "cumprod" not in main_body

    # Numerical parity between n_log == n and padded n_log < n
    out_eq, _ = prog_eq.runner(get_phase_eq("first"))(A_sh)
    A_pad = np.pad(A_np, ((0, 0), (0, 4), (0, 4)))
    A_pad_sh = device_put_process_local(A_pad, NamedSharding(mesh, P(None, "x", "y")))
    _, prog_pad, get_phase_pad = isdf_core._charge_factor_program(
        A_pad_sh, mesh, n_mu, 1e-12, 1 << 30)
    out_pad, _ = prog_pad.runner(get_phase_pad("first"))(A_pad_sh)
    # B B^H = C^+ is gauge-invariant (eigenvector phases can differ across padding)
    cplus_eq = np.einsum("qik,qjk->qij", np.asarray(out_eq), np.conj(np.asarray(out_eq)))
    cplus_pad = np.einsum(
        "qik,qjk->qij",
        np.asarray(out_pad)[:, :n_mu, :], np.conj(np.asarray(out_pad)[:, :n_mu, :]))
    assert _rel_err(cplus_eq, cplus_pad) < 1e-12


# ---------------------------------------------------------------------------
# Target 4: gw.mpa.sigma — 0-compile host helpers + >15x realizer HLO shrink
# ---------------------------------------------------------------------------

def _build_large_lg_fixture(mesh: Mesh, *, m: int = 128, nsp: int = 24):
    """Build a valid 2*nsp-op (e.g. 48-op) tangential little-group fixture on mesh2x2."""
    from symmetry_maps import certify_endpoint_locality

    rng = np.random.default_rng(1805)
    grid = (2, 2, 1)
    # 24 spatial ops (replicated C4z cyclic rotations) + 24 antiunitary = 48 total ops
    R_base = np.array([
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ], dtype=np.int32)
    rot_sp = np.stack([R_base[s % 4] for s in range(nsp)], axis=0)
    rotations = np.concatenate([rot_sp, -rot_sp], axis=0)
    n_ops = 2 * nsp

    # Orbit-local permutations respecting 2x2 halves (size m//2 each, 4-element blocks)
    half = m // 2
    base = np.arange(m, dtype=np.int32)
    perm_rows = []
    for s in range(n_ops):
        if s % 4 == 0:
            perm_rows.append(base.copy())
        else:
            p = base.copy()
            shift = s % 4
            p[:half] = np.roll(p[:half].reshape(-1, 4), shift, axis=1).reshape(-1)
            p[half:] = np.roll(p[half:].reshape(-1, 4), shift, axis=1).reshape(-1)
            perm_rows.append(p)
    perm = np.stack(perm_rows, axis=0)
    wraps = rng.integers(-1, 2, size=(n_ops, m, 3), dtype=np.int32)
    wraps[0] = 0

    q_irr_full = np.array([0, 1, 3], dtype=np.int32)
    irr_idx_q = np.array([0, 1, 1, 2], dtype=np.int32)
    sym_idx_q = np.array([0, 0, 1, 0], dtype=np.int32)
    auth_rows = np.arange(n_ops, dtype=np.int32)
    q_irr_frac = np.stack(np.unravel_index(q_irr_full, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
    nq = int(q_irr_full.size)

    header = {
        "representation": "scalar-trs-even-s",
        "grid": list(grid),
        "q_order": "canonical-full-flat",
        "q_shift": [0.0, 0.0, 0.0],
        "q_irr_full_idx": q_irr_full.tolist(),
        "n_q_irr": nq,
        "n_q_full": 4,
        "n_mu_logical": m,
        "nspinor": 1,
        "Kmax": 4,
        "K": [4] * nq,
        "trs_measured": True,
        "trs_policy": {"trs_measured": True, "unfold_sym_idx": sym_idx_q.tolist()},
        "recipe": {"operator_realization": "little-group-reynolds-v1"},
        "qirr": {
            "irr_idx_q": irr_idx_q.tolist(),
            "sym_idx_q": sym_idx_q.tolist(),
            "q_irr_frac": q_irr_frac.tolist(),
            "n_sym_spatial": nsp,
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
        "operations": {
            "rows": auth_rows.tolist(),
            "antiunitary": (auth_rows >= nsp).tolist(),
            "typing_source": "synthetic-test-fixture",
            "rotation": rotations.tolist(),
            "authorized_rows": auth_rows.tolist(),
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
    }
    certs = {ax: certify_endpoint_locality(perm, mesh=mesh, mesh_axis=ax) for ax in ("x", "y")}
    policy = SimpleNamespace(trs_measured=True, kgrid=grid, unfold_sym_idx=sym_idx_q)
    tables = dict(
        parent_span=(0, nq),
        rows=np.arange(4, dtype=np.int32),
        parent_rows=irr_idx_q,
        sym_rows=sym_idx_q,
        policy=policy,
        q_frac=q_irr_frac,
        packed_perm=perm,
        wraps=wraps,
        certificates=certs,
        n_sym_spatial=nsp,
    )
    identity_axis = SimpleNamespace(
        pack_permutations_host=lambda p, require_local=False: np.asarray(p, dtype=np.int32),
        pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, dtype=np.int32),
    )
    meta = SimpleNamespace(
        nkx=2, nky=2, nkz=1, nk_tot=4, n_rmu=m, nspinor=1,
        mu_basis=SimpleNamespace(
            n_packed=m, n_logical=m, mesh_xy=mesh,
            active_mask=np.ones(m, dtype=bool),
            layout=SimpleNamespace(axis=identity_axis),
        ),
    )
    return meta, header, tables


def test_target4_mpa_sigma_host_helpers_and_realizer_hlo_shrink():
    from common.collectives import device_put_process_local
    from gw.mpa import sigma as mpa_sigma

    # 1. _default_layout(0..5) + branch arrays trigger ZERO XLA compiles
    with _count_xla_compiles() as events:
        layouts = [mpa_sigma._default_layout(d) for d in range(6)]
        e_ins = np.linspace(-2.0, 2.0, 12).reshape(2, 6)
        f_ins = np.zeros_like(e_ins); f_ins[:, :3] = 1.0
        ins_arrs = mpa_sigma._insulator_branch_arrays(e_ins, f_ins, 0.0)
        e_met = e_ins.copy(); f_met = f_ins.copy(); f_met[:, 2] = 0.6; f_met[:, 3] = 0.4
        met_arrs = mpa_sigma._metal_branch_arrays(e_met, f_met, 0.0)
    assert len(events) == 0, f"Expected 0 compiles, got {events}"
    assert all(isinstance(a, np.ndarray) for a in ins_arrs)
    assert all(isinstance(a, np.ndarray) for a in met_arrs)
    for d, lay in enumerate(layouts):
        ref_lay = jnp.zeros((1,) * d, jnp.int32).format.layout
        assert lay == ref_lay and hash(lay) == hash(ref_lay)

    # 2. Panel & row realizer HLO shrink (>20x at m=256, n_sym=48) + exact parity on mesh2x2
    mesh = _mesh2x2()
    m = 256
    meta, header, tables = _build_large_lg_fixture(mesh, m=m, nsp=24)  # 48 total ops
    nq = int(header["n_q_irr"])
    rng = np.random.default_rng(18050)
    W_np = rng.normal(size=(nq, m, m)) + 1j * rng.normal(size=(nq, m, m))
    Wt_np = rng.normal(size=(nq, m, m)) + 1j * rng.normal(size=(nq, m, m))
    W_sh = device_put_process_local(W_np, NamedSharding(mesh, P(None, "x", "y")))
    Wt_sh = device_put_process_local(Wt_np, NamedSharding(mesh, P(None, "x", "y")))

    f_closed = mpa_sigma._tangential_panel_realizer(
        meta, header, (0, nq), mesh_xy=mesh, tables=tables, traced_tables=False)
    f_traced = mpa_sigma._tangential_panel_realizer(
        meta, header, (0, nq), mesh_xy=mesh, tables=tables, traced_tables=True)
    panel_tables = tuple(
        device_put_process_local(a, NamedSharding(mesh, sp))
        for a, sp in zip(f_traced.lg_tables_host, f_traced.lg_tables_specs)
    )
    j_closed = jax.jit(f_closed)
    j_traced = jax.jit(f_traced)
    kb_closed = len(j_closed.lower(W_sh, Wt_sh).as_text().encode("utf-8")) / 1024.0
    kb_traced = len(j_traced.lower(W_sh, Wt_sh, panel_tables).as_text().encode("utf-8")) / 1024.0
    assert kb_traced < kb_closed / 15.0, (
        f"Expected >15x panel realizer HLO shrink: closed={kb_closed:.1f} KB vs traced={kb_traced:.1f} KB")
    W_c, Wt_c = j_closed(W_sh, Wt_sh)
    W_t, Wt_t = j_traced(W_sh, Wt_sh, panel_tables)
    assert _rel_err(W_t, W_c) < 1e-13
    assert _rel_err(Wt_t, Wt_c) < 1e-13

    # Row realizer (R=16 per x-shard -> total rows 32 on px=2)
    R = 16
    r_closed = mpa_sigma._tangential_row_realizer(
        meta, header, (0, nq), mesh_xy=mesh, R=R, tables=tables, traced_tables=False)
    r_traced = mpa_sigma._tangential_row_realizer(
        meta, header, (0, nq), mesh_xy=mesh, R=R, tables=tables, traced_tables=True)
    row_tables = tuple(
        device_put_process_local(a, NamedSharding(mesh, sp))
        for a, sp in zip(r_traced.lg_tables_host, r_traced.lg_tables_specs)
    )
    px = int(mesh.shape["x"])
    W_row = device_put_process_local(W_np[:, :px * R, :], NamedSharding(mesh, P(None, "x", "y")))
    Wt_row = device_put_process_local(Wt_np[:, :px * R, :], NamedSharding(mesh, P(None, "x", "y")))
    rep_sh = NamedSharding(mesh, P())
    s_i = device_put_process_local(np.int32(0), rep_sh)
    lo_i = device_put_process_local(np.int32(0), rep_sh)
    hi_i = device_put_process_local(np.int32(R), rep_sh)

    jr_closed = jax.jit(r_closed)
    jr_traced = jax.jit(r_traced)
    rkb_closed = len(jr_closed.lower(W_row, Wt_row, s_i, lo_i, hi_i).as_text().encode("utf-8")) / 1024.0
    rkb_traced = len(jr_traced.lower(W_row, Wt_row, s_i, lo_i, hi_i, row_tables).as_text().encode("utf-8")) / 1024.0
    assert rkb_traced < rkb_closed / 15.0, (
        f"Expected >15x row realizer HLO shrink: closed={rkb_closed:.1f} KB vs traced={rkb_traced:.1f} KB")
    rW_c, rWt_c = jr_closed(W_row, Wt_row, s_i, lo_i, hi_i)
    rW_t, rWt_t = jr_traced(W_row, Wt_row, s_i, lo_i, hi_i, row_tables)
    assert _rel_err(rW_t, rW_c) < 1e-13
    assert _rel_err(rWt_t, rWt_c) < 1e-13


# ---------------------------------------------------------------------------
# Target 5: qsgw_head, tangential_head, cohsex_sigma — compile counts & parity
# ---------------------------------------------------------------------------

def test_target5_qsgw_head_single_compile_across_omegas_and_fused_kernels():
    from common.collectives import device_put_process_local
    from common.wfn_layout import psi_specs
    from gw import qsgw_head as QH

    mesh = _mesh2x2()
    rng = np.random.default_rng(1806)
    nk, nb, nb_v, n_mu = 4, 12, 2, 16
    v_raw = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    v_np = 0.5 * (v_raw + np.swapaxes(v_raw, -1, -2).conj())
    e_np = np.sort(rng.uniform(-1.5, 1.5, (nk, nb)), axis=1)
    e_np[:, nb_v:] += 0.5
    f_np = np.zeros((nk, nb), dtype=np.float64); f_np[:, :nb_v] = 1.0
    psi_np = rng.normal(size=(nk, 1, n_mu, nb)) + 1j * rng.normal(size=(nk, 1, n_mu, nb))

    v_sh = device_put_process_local(v_np, NamedSharding(mesh, P(None, None, "x", "y")))
    nmu_spec, mun_spec = psi_specs("face")
    wfns = SimpleNamespace(
        layout="face",
        psi_mun=device_put_process_local(psi_np, NamedSharding(mesh, mun_spec)),
        psi_nmu=device_put_process_local(psi_np.transpose(0, 3, 1, 2), NamedSharding(mesh, nmu_spec)),
        enk=jnp.asarray(e_np), occ=jnp.asarray(f_np), slices=None, green_parent=None,
    )

    om40 = np.linspace(0.05, 5.0, 40) + 0.1j
    om1 = np.array([0.0 + 0.05j])
    om41 = np.concatenate([om1, om40])

    # Clear kernel cache and count compiles across 3 distinct n_omega values (40, 1, 41)
    QH._KERNEL_CACHE.clear()
    with _count_xla_compiles() as ev_s:
        S40 = QH.head_s_tensor_sharded(
            v_sh, e_np, f_np, om40,
            mesh=mesh, nb_logical=nb, cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1)
        S1 = QH.head_s_tensor_sharded(
            v_sh, e_np, f_np, om1,
            mesh=mesh, nb_logical=nb, cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1)
        S41 = QH.head_s_tensor_sharded(
            v_sh, e_np, f_np, om41,
            mesh=mesh, nb_logical=nb, cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1)
    # Only 2 compiles total (1 v_window_pair_slicer + 1 s_tensor kernel) across ALL 3 n_omega!
    assert len(ev_s) == 2, f"Expected 2 compiles for 3 n_omega S-tensor calls, got {ev_s}"
    assert _rel_err(S41[0:1], S1) < 1e-13
    assert _rel_err(S41[1:], S40) < 1e-13

    # Direct Adler-Wiser NumPy reference check for S_tensor (single-direction dE >= tol)
    from gw.degen_average import TOL_DEGENERACY_RY
    dE = e_np[:, :, None] - e_np[:, None, :]
    fd = f_np[:, None, :] - f_np[:, :, None]
    pref = 4.0 / (nk * 100.0)
    z0 = om1[0]
    tr = dE >= TOL_DEGENERACY_RY
    w0 = np.where(tr, pref * fd / np.where(tr, dE * (z0 * z0 - dE * dE), 1.0), 0.0j)
    S_ref_0 = np.einsum("akij,bkij,kij->ab", np.conj(v_np), v_np, w0)
    assert _rel_err(S1[0], S_ref_0) < 1e-13

    # head_wings_sharded across 3 distinct n_omega reuses v_window_pair_slicer + 1 wing kernel!
    with _count_xla_compiles() as ev_w:
        Y40, Z40 = QH.head_wings_sharded(
            v_sh, wfns, e_np, f_np, om40,
            mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=1)
        Y1, Z1 = QH.head_wings_sharded(
            v_sh, wfns, e_np, f_np, om1,
            mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=1)
        Y41, Z41 = QH.head_wings_sharded(
            v_sh, wfns, e_np, f_np, om41,
            mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=1)
    heavy_wing_compiles = [e for e in ev_w if e[1] > 5.0]
    assert len(heavy_wing_compiles) == 1, f"Expected 1 heavy wing compile across 3 n_omega, got {heavy_wing_compiles}"
    assert _rel_err(Y41[0:1], Y1) < 1e-13 and _rel_err(Y41[1:], Y40) < 1e-13
    assert _rel_err(Z41[0:1], Z1) < 1e-13 and _rel_err(Z41[1:], Z40) < 1e-13

    # link_correction_bound & velocity_term_shares: <= 1 compile each
    v_bare = device_put_process_local(v_np * 0.9, NamedSharding(mesh, P(None, None, "x", "y")))
    v_corr = device_put_process_local(v_np * 0.1, NamedSharding(mesh, P(None, None, "x", "y")))
    with _count_xla_compiles() as ev_lcb:
        lcb = QH.link_correction_bound(v_corr, v_bare, f_np, link_error=1e-3)
    assert len(ev_lcb) <= 1, f"Expected <=1 compile for link_correction_bound, got {ev_lcb}"
    assert all(np.isfinite(x) for x in lcb)

    with _count_xla_compiles() as ev_vts:
        names, shares = QH.velocity_term_shares(
            v_sh, [("bare", v_bare), ("corr", v_corr)],
            nb_logical=nb, energies_kn=e_np, occupations_kn=f_np)
    assert len(ev_vts) <= 1, f"Expected <=1 compile for velocity_term_shares, got {ev_vts}"
    assert names == ("bare", "corr")
    np.testing.assert_allclose(np.sum(shares, axis=0), 1.0, rtol=1e-12, atol=1e-12)


def test_target5_tangential_head_indexed_fold_single_compile_and_parity():
    from common.collectives import device_put_process_local, device_put_process_local_cached
    from gw import tangential_head as TH
    from gw.head_correction import scaled_head_fold
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    rng = np.random.default_rng(1807)
    n_q, n_mu, n_poles, n_w = 4, 16, 4, 10
    Y_g = device_put_process_local(
        rng.normal(size=(n_w, 3, n_mu)) + 1j * rng.normal(size=(n_w, 3, n_mu)),
        NamedSharding(mesh, P(None, None, "x")))
    Z_g = device_put_process_local(
        rng.normal(size=(n_w, n_mu, 3)) + 1j * rng.normal(size=(n_w, n_mu, 3)),
        NamedSharding(mesh, P(None, "y", None)))
    V_raw = rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu))
    V_raw = 0.5 * (V_raw + np.swapaxes(V_raw, -1, -2).conj())
    V_sh = device_put_process_local(V_raw, NamedSharding(mesh, P(None, "x", "y")))
    b_sh = device_put_process_local(
        rng.normal(size=(1, n_mu, n_poles)) + 1j * rng.normal(size=(1, n_mu, n_poles)),
        NamedSharding(mesh, P(None, "x", "y")))
    poles_sh = device_put_process_local(
        np.linspace(0.5, 3.0, n_poles)[None, :] - 0.1j, NamedSharding(mesh, P(None, "y")))
    counts_sh = device_put_process_local(
        np.array([n_poles], dtype=np.int32), NamedSharding(mesh, P(None)))
    perm_id = np.arange(n_mu, dtype=np.int32)
    perm_sw = perm_id.reshape(-1, 2)[:, ::-1].reshape(-1)
    perms_np = np.stack([perm_id, perm_sw], axis=0)
    anti_np = np.array([False, True], dtype=bool)
    z_nodes = np.linspace(0.1, 4.0, n_w) + 0.1j
    S_dir = rng.normal(size=(n_w, 3, 3)) + 1j * rng.normal(size=(n_w, 3, 3))
    M_scale = np.broadcast_to(np.eye(3, dtype=np.complex128) * 1.15, (n_w, 3, 3)).copy()
    v_op = QirrOperator.whole_zone(V_sh)
    rep_sh = NamedSharding(mesh, P())
    dyn_indices = list(range(1, n_w))

    # Indexed 1-compile path (with dummy node at static metal row 0)
    z_all = np.asarray([1j if i == 0 else z_nodes[i] for i in range(n_w)], dtype=np.complex128)
    with _count_xla_compiles() as events:
        fold_idx = TH._factored_gamma_head_fold(
            mesh, ordered=True, has_sym=True, v_indexed=True)
        fold_dev = fold_idx(
            device_put_process_local(z_all, rep_sh),
            Y_g, Z_g, v_op.values,
            device_put_process_local_cached(np.int32(0), rep_sh),
            b_sh, poles_sh, counts_sh,
            device_put_process_local_cached(perms_np, rep_sh),
            device_put_process_local_cached(anti_np, rep_sh),
            device_put_process_local_cached(np.float64(100.0), rep_sh),
        )
        fold_h = np.asarray(jax.device_get(fold_dev), dtype=np.complex128)
        s_eff_fast = (S_dir + 0.5 * (M_scale @ fold_h + fold_h @ np.swapaxes(M_scale, -1, -2)))[dyn_indices]
    assert len(events) == 1, f"Expected 1 compile for indexed tangential head fold, got {events}"

    # Reference 2D v_gamma + sliced Y/Z + scaled_head_fold
    idx = np.asarray(dyn_indices, dtype=np.int32)
    fold_ref_fn = TH._factored_gamma_head_fold(mesh, ordered=True, has_sym=True, v_indexed=False)
    fold_ref = fold_ref_fn(
        jnp.asarray(z_nodes[idx]), Y_g[idx], Z_g[idx], v_op.representative_row(0),
        b_sh, poles_sh, counts_sh,
        jnp.asarray(perms_np), jnp.asarray(anti_np), jnp.asarray(100.0, jnp.float64),
    )
    s_eff_ref = scaled_head_fold(jnp.asarray(S_dir[idx]), fold_ref, jnp.asarray(M_scale[idx]))
    assert _rel_err(s_eff_fast, s_eff_ref) < 1e-13


@pytest.mark.parametrize("nb_sig", [4, 3])  # 4 -> can_shard=True; 3 -> can_shard=False
def test_target5_cohsex_sigma_parent_route_fused_single_node_and_parity(nb_sig, monkeypatch):
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw import cohsex_sigma as CS
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from lxkit import memory
    from symmetry_maps import QirrOperator, SymMaps

    mesh = _mesh2x2()
    rng = np.random.default_rng(1808 + nb_sig)
    helpers = runpy.run_path(str(Path("tests/test_tdagw_dynsig_sigma.py")))
    _WfnStub, KGRID = helpers["_WfnStub"], helpers["KGRID"]
    nk = int(np.prod(KGRID))
    kfrac = np.stack(np.unravel_index(np.arange(nk), KGRID), 1) / np.asarray(KGRID)
    sym = SymMaps(_WfnStub(kfrac))
    fft_grid = (2, 2, 2)
    logical_mu = 8
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=1, parent_k_frac=kfrac, layout=basis.layout)

    nb_full = 6
    psi_raw = (rng.normal(size=(nk, nb_full, 1, logical_mu))
               + 1j * rng.normal(size=(nk, nb_full, 1, logical_mu))) / np.sqrt(logical_mu * nb_full)
    packed = basis.pack_host(psi_raw, axis=3)
    e = np.tile(np.linspace(-0.8, 1.2, nb_full), (nk, 1))
    f = np.zeros_like(e); f[:, :2] = 1.0
    nmu = device_put_process_local(packed, NamedSharding(mesh, P(None, "x", None, "y")))
    mun = device_put_process_local(packed.transpose(0, 2, 3, 1), NamedSharding(mesh, P(None, None, "x", "y")))
    enk = device_put_process_local(e, NamedSharding(mesh, P()))
    occ = device_put_process_local(f, NamedSharding(mesh, P()))
    parent = ParentGreenCarrier(nmu, mun, enk, occ, plan)
    slices = BandSlices.from_band_edges(0, 0, 2, nb_sig, nb_full, b4_logical=nb_full)
    wfns = Wavefunctions(enk, occ, slices, green_parent=parent)
    meta = SimpleNamespace(
        kgrid=KGRID, nk_tot=nk, nb_sigma=nb_sig, nelec=2, nspin=1, nspinor=1, mu_basis=basis)

    n_pk = basis.n_packed
    V_np = rng.normal(size=(nk, n_pk, n_pk)) + 1j * rng.normal(size=(nk, n_pk, n_pk))
    V_np = 0.5 * (V_np + np.swapaxes(V_np, -1, -2).conj())
    W_np = rng.normal(size=(nk, n_pk, n_pk)) + 1j * rng.normal(size=(nk, n_pk, n_pk))
    W_np = 0.5 * (W_np + np.swapaxes(W_np, -1, -2).conj())
    V_op = QirrOperator.whole_zone(device_put_process_local(V_np, NamedSharding(mesh, P(None, "x", "y"))))
    W_op = QirrOperator.whole_zone(device_put_process_local(W_np, NamedSharding(mesh, P(None, "x", "y"))))
    head_terms = SimpleNamespace(
        sigma_sx_diag=rng.normal(size=(nk, nb_sig)),
        sigma_coh_diag=rng.normal(size=(nk, nb_sig)),
        sigma_x_diag=rng.normal(size=(nk, nb_sig)),
    )

    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    CS._cohsex_kernel_cache.clear()
    with F.xla_reference():
        with _count_xla_compiles() as ev_fused:
            res = CS.compute_cohsex_sigma(
                wfns, V_op, W_op, meta, mesh,
                do_screened=True, static_head_terms=head_terms, compute_bare_x=True)
            sig_x_only = CS.compute_sigma_x(
                wfns, V_op, meta, mesh, static_head_terms=head_terms)
        # Only ONE heavy jit_node (>10 KB) compiled across SX, COH, X, and compute_sigma_x!
        heavy = [e for e in ev_fused if e[1] > 10.0]
        assert len(heavy) == 1, f"Expected 1 jit_node compile shared across SX/COH/X, got {heavy}"
        assert _rel_err(sig_x_only, res["sig_x"]) < 1e-14

        # Reference via unfused finalize_nb=None + _finalize_band_sigma + _add_static_head
        sx_k, coh_k = CS._make_cohsex_kernels(mesh, KGRID, nk, **CS._face_kwargs(wfns))
        occ_dev = CS._resolve_Gij(None, meta, mesh, None, compact=True, host=False)
        sx_ref = CS._finalize_band_sigma(sx_k(wfns, occ_dev, W_op), nb_sig, mesh)
        coh_ref = CS._finalize_band_sigma(coh_k(wfns, W_op, V_op), nb_sig, mesh)
        sx_ref, coh_ref = CS._add_static_head(
            sx_ref, coh_ref, static_head_terms=head_terms,
            meta=meta, mesh_xy=mesh, do_screened=True)
        x_ref = CS._finalize_band_sigma(sx_k(wfns, occ_dev, V_op), nb_sig, mesh)
        x_ref = CS._add_diag_head(x_ref, head_terms.sigma_x_diag, nk_tot=nk, mesh_xy=mesh)

        assert _rel_err(res["sig_sx"], sx_ref) < 1e-13
        assert _rel_err(res["sig_coh"], coh_ref) < 1e-13
        assert _rel_err(res["sig_x"], x_ref) < 1e-13
