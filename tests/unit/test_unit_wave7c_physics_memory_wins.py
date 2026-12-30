"""Wave 7C unit tests: Physics P0-A/B/D/G/K + P1 multiplet snap + Wall #3 Fix F3
+ Safe Levers 1, 3a, 3b + moment_tail macro-redundancy cleanup & Critic P2 fixes.
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding

jax.config.update("jax_enable_x64", True)

from distrib_la.matmul import summa_panel_bytes  # noqa: E402
from gw import band_tail_algebra as algebra  # noqa: E402
from gw.degen_average import TOL_DEGENERACY_RY  # noqa: E402
from gw.forces import bands, energies, matrices, planewaves as pw, quadrature  # noqa: E402
from gw.forces.kernel import Kernel  # noqa: E402
from solvers import moment_tail as mt  # noqa: E402
from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield
    jax.clear_caches()


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


def _herm(rng, *shape, is_complex: bool = True):
    a = rng.standard_normal(shape) + (1j * rng.standard_normal(shape) if is_complex else 0.0)
    return 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))


def _positive_moments(rng, n: int, *, n_lines: int = 120, edge: float = 2.0, is_complex: bool = True):
    """Build valid closure + stored moments whose remainder is strictly positive on [edge, inf)."""
    x_low = rng.uniform(0.2, 0.8 * edge, n_lines)
    x_hi = edge + rng.gamma(2.0, 0.6 * edge, n_lines)
    b_low = (rng.standard_normal((n_lines, n)) + (1j * rng.standard_normal((n_lines, n)) if is_complex else 0.0))
    b_hi = (rng.standard_normal((n_lines, n)) + (1j * rng.standard_normal((n_lines, n)) if is_complex else 0.0))
    b_low /= np.sqrt(n_lines)
    b_hi *= np.exp(-0.2 * (x_hi / edge))[:, None] / np.sqrt(n_lines)
    stored = [(b_low.conj().T * (x_low**k)) @ b_low for k in range(4)]
    tail = [(b_hi.conj().T * (x_hi**k)) @ b_hi for k in range(4)]
    closure = [s + t for s, t in zip(stored, tail)]
    return closure, stored


# ---------------------------------------------------------------------------
# 1. Physics P0-A & P0-G: kept_mask, skipped repair on dropped tail, masked carrier tail
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("whole", [False, True])
def test_omitted_moments_and_tail_stage_kept_mask_skips_repair_and_zeroes_dropped_q(
    cpu_mesh_2x2, monkeypatch, whole,
):
    """Dropped q-point (choice[0]==0) returns kept=0, skips consistent_third/confine_zeroth,
    and yields identically zero occupied[0..4] (immune to FMA residual) on both face and whole paths."""
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(701 + int(whole))
    n, edge, factor = 8, 2.0, 2.0

    # q=0: clean positive tail; q=1: corrupted negative remainder forcing choice[0] == 0.0.
    cl0, st0 = _positive_moments(rng, n, edge=edge, is_complex=True)
    cl1, st1 = _positive_moments(rng, n, edge=edge, is_complex=True)
    # Subtract a large PSD term from closure[0..3] at q=1 so all kept=1.0 choices have response < _LEAST_RESPONSE.
    cl1_bad = [0.1 * s for s in st1]
    h_np = np.stack([np.eye(n, dtype=np.complex128), np.eye(n, dtype=np.complex128)], axis=0)
    cl_np = [np.stack([cl0[k], cl1_bad[k]], axis=0) for k in range(4)]
    st_np = [np.stack([st0[k], st1[k]], axis=0) for k in range(4)]

    # Default omitted_moments return arities preserved (3-tuple / 4-tuple) on local_ops.
    lops = mt.local_ops()
    out3 = algebra.omitted_moments(
        lops, [jnp.asarray(a) for a in cl_np], [jnp.asarray(a) for a in st_np],
        jnp.asarray(h_np), edge, factor=factor,
    )
    out4 = algebra.omitted_moments(
        lops, [jnp.asarray(a) for a in cl_np], [jnp.asarray(a) for a in st_np],
        jnp.asarray(h_np), edge, factor=factor, return_static=True,
    )
    assert len(out3) == 3 and len(out4) == 4

    # return_kept=True gives exact kept=[1.0, 0.0] on local_ops.
    out5 = algebra.omitted_moments(
        lops, [jnp.asarray(a) for a in cl_np], [jnp.asarray(a) for a in st_np],
        jnp.asarray(h_np), edge, factor=factor, return_static=True, return_kept=True,
    )
    assert len(out5) == 5
    np.testing.assert_array_equal(np.asarray(out5[4]), np.array([1.0, 0.0]))

    # Eager face_ops on single dropped q-point MUST skip consistent_third and confine_zeroth when choice[0]==0!
    if not whole:
        calls = {"c3": 0, "c0": 0}
        orig_c3, orig_c0 = algebra.consistent_third, algebra.confine_zeroth

        def _spy_c3(*a, **kw):
            calls["c3"] += 1
            return orig_c3(*a, **kw)

        def _spy_c0(*a, **kw):
            calls["c0"] += 1
            return orig_c0(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(algebra, "consistent_third", _spy_c3)
            mp.setattr(algebra, "confine_zeroth", _spy_c0)
            # Only the dropped choice (0.0, 0.01, 1e-4) -> must make 0 calls to c3 and c0!
            mp.setattr(algebra, "_REGULAR_CHOICES", ((0.0, 0.01, 1.0e-4),))
            fops = algebra.face_ops(mesh)
            m_d, reg_d, resp_d, stat_d, kept_d = algebra.omitted_moments(
                fops, [_face(cl1_bad[k][None], mesh) for k in range(4)],
                [_face(st1[k][None], mesh) for k in range(4)],
                _face(h_np[1:2], mesh), edge, factor=factor, return_static=True, return_kept=True,
            )
        assert calls == {"c3": 0, "c0": 0}, calls
        assert float(np.asarray(kept_d)[0]) == 0.0
        np.testing.assert_array_equal(np.asarray(resp_d), np.zeros((1, n, n), dtype=np.complex128))
        # trial[3] equals pure regularizer (sum(c * x^3) * reg), ZERO spurious negative energy leak!
        reg_s3 = sum(c * x**3 for x, c in algebra._REGULAR)
        np.testing.assert_allclose(np.asarray(m_d[3]), reg_s3 * np.asarray(reg_d), atol=1e-14)

    # Full tail_stage via run_stage(whole=whole): kept=[1.0, 0.0], occupied[0..4][1] == 0.0 identically!
    cl_f = [_face(a, mesh) for a in cl_np]
    st_f = [_face(a, mesh) for a in st_np]
    h_f = _face(h_np, mesh)
    res = algebra.run_stage(
        matrices.tail_stage, mesh, [*cl_f, *st_f, h_f, algebra.face_ops(mesh).adj(h_f)],
        edge=edge, factor=factor, with_h_dag=True, whole=whole,
    )
    kept_got = np.asarray(jax.device_get(res["kept"]), dtype=np.float64)
    np.testing.assert_array_equal(kept_got, np.array([1.0, 0.0]))
    for k, occ_k in enumerate(res["occupied"]):
        occ_arr = np.asarray(occ_k)
        assert float(np.max(np.abs(occ_arr[1]))) == 0.0, f"occupied[{k}][1] non-zero: {np.max(np.abs(occ_arr[1]))}"
        assert float(np.max(np.abs(occ_arr[0]))) > 0.0


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("both", [False, True])
def test_screen_ignores_fma_noise_and_masks_carrier_tail_forward_and_backward(
    cpu_mesh_2x2, monkeypatch, whole, both,
):
    """_screen uses explicit tail['kept'] (immune to 1e-17 FMA noise in occupied[1]) and masks
    BOTH RPA (i==0) AND carrier tail mine (i==1) in forward energy and backward pulls."""
    from tests.unit.test_unit_forces import _make_synthetic_workspace

    mesh = cpu_mesh_2x2
    work, FakeCell, _, car_rule = _make_synthetic_workspace(
        mesh, with_cell=False, with_kernel=False, whole=whole, deep=False,
    )
    monkeypatch.setattr(energies, "Cell", FakeCell)
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: False)
    monkeypatch.setattr(algebra, "group_width", lambda n_q, n_m, m, *a, **kw: (2 if whole else 1))
    monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)

    # Corrupt q=1 closure moments so q=1 has kept=0.0 while q=0 keeps kept=1.0.
    for k in range(4):
        st_k = np.asarray(work.prep.stored.get(k, range(1, 2)))
        work.prep.closure.put(k, range(1, 2), _face(0.1 * st_k, mesh))

    # Inject deliberate 1e-17 FMA noise into occupied[1][q=1] via tail_stage wrapper to verify
    # _screen does NOT rely on max|diag(occupied[1])| > 0.0!
    orig_run = work.prep.run
    fma_eps = 1.0e-17

    def _run_with_fma_noise(stage, operands, *tables, **static):
        out = orig_run(stage, operands, *tables, **static)
        if stage is matrices.tail_stage:
            occ1 = np.asarray(out["occupied"][1]).copy()
            # Identify dropped rows via explicit kept == 0.0 and inject 1e-17 FMA residual on diagonal.
            kept_v = np.asarray(jax.device_get(out["kept"]), dtype=np.float64).reshape(-1)
            for idx, kv in enumerate(kept_v):
                if kv == 0.0:
                    occ1[idx] += fma_eps * np.eye(occ1.shape[-1], dtype=occ1.dtype)
            out["occupied"][1] = _face(occ1, mesh)
        return out

    work.prep.run = _run_with_fma_noise
    rule, waves, c, chi, near, terms, line, pairs, cell_car, p, depth, held = energies._prepare_carriers(
        work, 0.05, None,
    )
    dual_info: dict = {}
    z_rpa = pulls_rpa = z_chi = z_line = pulls_car = None
    z_rpa2 = pulls_rpa2 = z_chi2 = z_line2 = pulls_car2 = None
    try:
        if both:
            (e_rpa, z_rpa, pulls_rpa), (e_car, z_chi, z_line, pulls_car) = energies._screen(
                work, chi, c, line, rule.c, rule, pairs, cell_car, both=True, dual_info=dual_info,
            )
            np.testing.assert_array_equal(dual_info["kept"], np.array([1.0, 0.0]))
            for kappa in range(4):
                assert float(np.max(np.abs(np.asarray(pulls_rpa.get(kappa, range(1, 2)))))) == 0.0
                assert float(np.max(np.abs(np.asarray(pulls_car.get(kappa, range(1, 2)))))) == 0.0
                # P0-G: carrier tail pulls (i==1, channels 4..7) MUST be identically 0 at dropped q=1!
                assert float(np.max(np.abs(np.asarray(pulls_car.get(4 + kappa, range(1, 2)))))) == 0.0
                assert float(np.max(np.abs(np.asarray(pulls_car.get(4 + kappa, range(0, 1)))))) > 0.0
        else:
            e_car, z_chi, z_line, pulls_car = energies._screen(
                work, chi, c, line, rule.c, rule, pairs, cell_car, both=False, dual_info=dual_info,
            )
            np.testing.assert_array_equal(dual_info["kept"], np.array([1.0, 0.0]))
            for kappa in range(4):
                assert float(np.max(np.abs(np.asarray(pulls_car.get(kappa, range(1, 2)))))) == 0.0
                assert float(np.max(np.abs(np.asarray(pulls_car.get(4 + kappa, range(1, 2)))))) == 0.0
                assert float(np.max(np.abs(np.asarray(pulls_car.get(4 + kappa, range(0, 1)))))) > 0.0

        # Control check: zeroing carrier closure+stored moments at q=1 must leave e_car[0] IDENTICAL (< 1e-14),
        # proving carrier tail mine was strictly masked to 0 at dropped q=1 in forward Sigma_c too!
        for k in range(4, 8):
            z_np = np.zeros_like(np.asarray(work.prep.closure.get(k, range(1, 2))))
            work.prep.closure.put(k, range(1, 2), _face(z_np, mesh))
            work.prep.stored.put(k, range(1, 2), _face(z_np, mesh))
        if both:
            (e_rpa2, z_rpa2, pulls_rpa2), (e_car2, z_chi2, z_line2, pulls_car2) = energies._screen(
                work, chi, c, line, rule.c, rule, pairs, cell_car, both=True,
            )
            assert e_car[0] == pytest.approx(e_car2[0], abs=1e-14, rel=1e-14)
            assert e_rpa[0] == pytest.approx(e_rpa2[0], abs=1e-14, rel=1e-14)
        else:
            e_car2, z_chi2, z_line2, pulls_car2 = energies._screen(
                work, chi, c, line, rule.c, rule, pairs, cell_car, both=False,
            )
            assert e_car[0] == pytest.approx(e_car2[0], abs=1e-14, rel=1e-14)
    finally:
        for st in (z_rpa, pulls_rpa, z_chi, z_line, pulls_car,
                   z_rpa2, pulls_rpa2, z_chi2, z_line2, pulls_car2,
                   near, line, pairs, work.prep.frame, work.prep.closure, work.prep.stored, work.chi.parts[0]):
            if st is not None:
                st.release()


# ---------------------------------------------------------------------------
# 2. Physics P0-B: Occupation-resolved carrier head charge classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "weights, expected_charge",
    [
        # Conduction splitting E_{c2} - E_{c1}: neutral -> Cell skipped!
        (np.array([[0.0, 0.0, 0.0, 0.0, -1.0, +1.0]]), None),
        # Valence splitting E_{v1} - E_{v2}: neutral -> Cell skipped!
        (np.array([[0.0, 0.0, -1.0, +1.0, 0.0, 0.0]]), None),
        # Single positive valence band +E_v: (n_e=0.0, n_h=-1.0)!
        (np.array([[0.0, 0.0, 0.0, +1.0, 0.0, 0.0]]), (0.0, -1.0)),
        # Single hole -E_v: (n_e=0.0, n_h=+1.0)!
        (np.array([[0.0, 0.0, 0.0, -1.0, 0.0, 0.0]]), (0.0, +1.0)),
        # Electron-hole gap E_c - E_v: (n_e=+1.0, n_h=+1.0)!
        (np.array([[0.0, 0.0, 0.0, -1.0, +1.0, 0.0]]), (+1.0, +1.0)),
        # Multi-k (n_k = 2) partial occupations (prep.carriers stores N_k * p_user)
        (np.array([[0.0, 0.0, 0.0, -0.6, +0.4, 0.0],
                   [0.0, 0.0, -0.4, 0.0, +0.6, 0.0]]), (0.5, 0.5)),
    ],
)
def test_prepare_carriers_head_charge_classification(monkeypatch, weights, expected_charge):
    """P0-B: occupation-resolved (n_e, n_h) classifies conduction/valence splittings and +E_v exactly."""
    n_k, n_occ = weights.shape[0], 4
    e_row = np.array([-2.0, -1.4, -0.8, -0.2, 0.5, 1.1])
    energy = np.tile(e_row, (n_k, 1))
    captured = []

    class _SpyCell:
        def __init__(self, work, nu, share, *, charge=None):
            captured.append(charge)

    class _DummyStack:
        def __init__(self, n=1):
            self.n = n

        def release(self):
            pass

    fake_rule = NS(
        response_times=np.array([]),
        response_c=np.zeros((0, 0)),
        c=np.ones((1, 1)),
        points=(),
        windows=(),
        error=0.0,
    )
    chi_rule = NS(nu=np.array([0.5]), c=np.ones((1, 1)))
    prep = NS(
        energy=energy,
        n_occ=n_occ,
        gap=0.5,
        carriers=weights,
        states=None,
        shift=0.0,
        levels=NS(edge_ry=3.0),
        config={},
        band_sums=lambda terms, n: _DummyStack(n),
        lap=lambda *a, **kw: None,
    )
    work = NS(prep=prep, rule=chi_rule, chi=_DummyStack(1))
    monkeypatch.setattr(energies, "Cell", _SpyCell)
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: True)
    monkeypatch.setattr(quadrature, "carrier_rule", lambda *a, **kw: fake_rule)

    _, _, _, _, _, _, _, _, cell, _, _, _ = energies._prepare_carriers(work, 0.05, None)
    if expected_charge is None:
        assert cell is None and captured == []
    else:
        assert cell is not None and len(captured) == 1
        assert captured[0] == pytest.approx(expected_charge, abs=1e-14)


# ---------------------------------------------------------------------------
# 3. Physics P0-D, P0-K & P1 Multiplet Snap
# ---------------------------------------------------------------------------

def test_real_gamma_gauge_compat_with_carriers_and_kernel_and_finish_fallback(cpu_mesh_2x2):
    """P0-D & P0-K: RealGammaGauge stays active when carriers/kernel respect Gamma multiplets,
    and disables cleanly (exact fallback to unrotated complex path) when broken."""
    from tests.unit.test_unit_wave4e_bands_hbm import _make_gamma_system

    mesh, rng = cpu_mesh_2x2, np.random.default_rng(703)
    n_occ, n_b = 4, 8
    spheres, c_all, _, meta, n_mu = _make_gamma_system(rng, n_b, n_occ, real_gamma=True, n_k=1)
    # Degenerate valence doublet [2, 4) and degenerate conduction doublet [4, 6) at Gamma.
    energy = np.array([[-1.5, -0.9, -0.3, -0.3 + 2.0e-7, 0.5, 0.5 + 3.0e-7, 1.4, 2.2]])
    # Apply an arbitrary complex unitary rotation within each degenerate doublet so the raw WFN is NOT real!
    u_rot = np.array([[np.exp(0.3j) / np.sqrt(2), np.exp(-0.4j) / np.sqrt(2)],
                      [np.exp(1.1j) / np.sqrt(2), -np.exp(0.4j) / np.sqrt(2)]], dtype=np.complex128)
    c_rot = c_all.copy()
    c_rot[0, 2:4] = u_rot @ c_all[0, 2:4]
    c_rot[0, 4:6] = u_rot @ c_all[0, 4:6]

    f_raw = rng.standard_normal((1, n_mu, spheres.g.shape[1])) + 1j * rng.standard_normal((1, n_mu, spheres.g.shape[1]))
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, spheres.partner[0]]))
    fields_dev = _rows(f_even.real - f_even.imag, mesh)
    frame_dev = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    wfn = NS(
        trs_holds=True, nspinor=1,
        kvecs=lambda k="full_bz": spheres.k_crys,
        gvecs=lambda k="full_bz": spheres.g,
        ngk_valid=lambda k="full_bz": np.array([spheres.g.shape[1]]),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_rot[:, bands[0]:bands[1], None, :],
    )

    def _make_prep(carriers=None):
        return NS(
            mesh=mesh, wfn=wfn, meta=meta, energy=energy, n_occ=n_occ, n_mu=n_mu, n_q=1,
            g_s=2.0, q_weight=np.array([1.0]), levels=NS(n_stored=n_b), even=True,
            device_budget=1e9, fields=fields_dev, frame=NS(all_q=lambda row: frame_dev),
            potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
            carriers=carriers, states=None, shift=0.0, lap=lambda *_a, **_kw: None,
        )

    # A. RPA-only (carriers=None): RealGammaGauge active!
    sb_rpa = bands.StoredBands(_make_prep(None))
    assert sb_rpa.real_gamma is True and sb_rpa.gauge is not None

    # B. Constant carriers on degenerate multiplets: RealGammaGauge stays active!
    c_const = np.array([[0.0, 0.0, -0.5, -0.5, 0.5, 0.5, 0.0, 0.0]])
    sb_const = bands.StoredBands(_make_prep(c_const))
    assert sb_const.real_gamma is True and sb_const.gauge is not None

    # C. Non-constant carriers on degenerate doublet [2, 4): RealGammaGauge disabled!
    c_asym = np.array([[0.0, 0.0, -1.0, 0.0, 0.5, 0.5, 0.0, 0.0]])
    sb_asym = bands.StoredBands(_make_prep(c_asym))
    assert sb_asym.real_gamma is False and sb_asym.gauge is None

    # D. Kernel whose density_matrix[0] is scalar*I on every degenerate multiplet (even with inter-multiplet coherence):
    dm_ok = np.zeros((1, 4, 4), dtype=np.complex128)  # bands [2, 6): valence doublet [0:2], conduction doublet [2:4]
    dm_ok[0, 0, 0] = dm_ok[0, 1, 1] = -0.5
    dm_ok[0, 2, 2] = dm_ok[0, 3, 3] = +0.5
    dm_ok[0, 0, 2] = 0.2 + 0.1j
    dm_ok[0, 2, 0] = 0.2 - 0.1j
    k_ok = Kernel("ok.h5", 2, 0.0, 0.0, 0.0, 0.0, (1, 1, 1), dm_ok, np.zeros((1, 4, n_mu)), np.zeros((1, 4)))
    assert bands._real_gamma_gauge_compatible(energy, n_b, n_occ, carriers=c_const, kernel=k_ok) is True
    sb_kok = bands.StoredBands(_make_prep(c_const), kernel=k_ok)
    assert sb_kok.real_gamma is True and sb_kok.gauge is not None

    # E. Kernel with off-diagonal coherence INSIDE degenerate doublet [2, 4) (even though diag is constant!):
    dm_bad = dm_ok.copy()
    dm_bad[0, 0, 1] = 0.15 + 0.05j
    dm_bad[0, 1, 0] = 0.15 - 0.05j
    k_bad = Kernel("bad.h5", 2, 0.0, 0.0, 0.0, 0.0, (1, 1, 1), dm_bad, np.zeros((1, 4, n_mu)), np.zeros((1, 4)))
    assert bands._real_gamma_gauge_compatible(energy, n_b, n_occ, carriers=c_const, kernel=k_bad) is False
    sb_kbad = bands.StoredBands(_make_prep(c_const), kernel=k_bad)
    assert sb_kbad.real_gamma is False and sb_kbad.gauge is None

    # Verify StoredBands.load(..., use_gauge=False) on a real-gauge StoredBands loads unrotated complex orbitals
    # matching the non-gauged StoredBands identically!
    orb_unrot = sb_const.load(2, 6, use_gauge=False)
    orb_ref = sb_kbad.load(2, 6)
    assert orb_unrot.real_gamma is False
    np.testing.assert_allclose(np.asarray(orb_unrot.rows), np.asarray(orb_ref.rows), atol=1e-14)

    # F. _finish_carriers defense-in-depth: when StoredBands(prep) was created with gauge != None before
    #    kernel=k_bad was supplied, _finish_carriers disables gauge, skips kernel.rotated, and calls
    #    stored.load(..., use_gauge=False)!
    class _SpyLoad:
        def __init__(self, inner):
            self._inner = inner
            self.calls = []
            self.gauge = inner.gauge
            self.mesh = inner.mesh
            self.bands = inner.bands
            self.occupied = inner.occupied

        def load(self, first, stop, *, use_gauge=True):
            self.calls.append((first, stop, use_gauge))
            raise StopIteration("loaded_orbitals")

    class _NoopStack:
        def put(self, *a, **kw):
            pass

        def get(self, *a, **kw):
            return _face(np.zeros((1, n_mu, n_mu)), mesh)

        def release(self):
            pass

    spy_sb = _SpyLoad(sb_const)
    prep_fc = _make_prep(c_const)
    prep_fc.groups = []
    prep_fc.receipt = {}
    prep_fc.frame = NS(get=lambda *a, **kw: frame_dev)
    work_fc = NS(prep=prep_fc, stored=spy_sb, field=NS())
    orig_resp = energies._response_slope
    orig_sub = energies._subtract
    try:
        energies._response_slope = lambda *a, **kw: energies.Slope(rhs=jnp.zeros_like(sb_const.occupied.rows))
        energies._subtract = lambda *a, **kw: None
        with pytest.raises(StopIteration, match="loaded_orbitals"):
            energies._finish_carriers(
                work_fc, (0.0, 0.0, 0.0), _NoopStack(), _NoopStack(), _NoopStack(),
                rule=NS(c=np.zeros((1, 1)), points=(), error=0.0), waves=(), terms=[],
                p=c_const, depth=(0.0, 0.0), held=(c_const != 0.0), kernel=k_bad, cell=None,
            )
        assert spy_sb.calls == [(2, 6, False)], spy_sb.calls
    finally:
        energies._response_slope = orig_resp
        energies._subtract = orig_sub


def test_internal_bands_multiplet_snap_hybrid_layout(cpu_mesh_2x2, monkeypatch):
    """P1: _internal_bands never splits a degenerate empty multiplet straddling e_border,
    including on hybrid cyclic-empty band layouts across 4 ranks."""
    from lxkit import memory as lx_mem

    mesh, rng = cpu_mesh_2x2, np.random.default_rng(704)
    ranks = int(mesh.size)
    n_occ, n_b, n_g = 4, 16, 25
    # e_max = 3.0 => e_border = 3.0 - 1.0 = 2.0.
    # Bands 4,5: clean doublet at 0.8 (both < 2.0).
    # Bands 6,7: degenerate doublet straddling e_border (2.0 - 3e-7 and 2.0 + 3e-7, diff = 6e-7 <= TOL_DEGENERACY_RY)!
    # Bands 8..15: above border up to 3.0.
    e_phys = np.array([
        -1.5, -1.0, -0.6, -0.2,
        0.8, 0.8 + 2.0e-7,
        2.0 - 3.0e-7, 2.0 + 3.0e-7,
        2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0,
    ], dtype=np.float64)[None]
    assert abs(e_phys[0, 7] - e_phys[0, 6]) <= TOL_DEGENERACY_RY
    assert e_phys[0, 6] < 2.0 < e_phys[0, 7]

    # Build hybrid contiguous-occ + cyclic-empty layout (matches StoredBands.__init__)!
    l_occ, l_emp = n_occ // ranks, (n_b - n_occ) // ranks
    l_tot = l_occ + l_emp
    order = np.full((ranks, l_tot), -1, dtype=np.int32)
    r_arr = np.arange(ranks, dtype=np.int32)[:, None]
    order[:, :l_occ] = r_arr * l_occ + np.arange(l_occ, dtype=np.int32)[None, :]
    order[:, l_occ:] = n_occ + np.arange(l_emp, dtype=np.int32)[None, :] * ranks + r_arr
    order = order.reshape(-1)
    e_hyb = e_phys[:, order]

    q_orth, _ = np.linalg.qr(rng.standard_normal((n_g, n_b)) + 1j * rng.standard_normal((n_g, n_b)))
    c_hyb = q_orth.T[order][None]
    c_occ = q_orth.T[:n_occ][None]

    orb_b = pw.Orbitals(_rows(c_hyb, mesh), None, e_hyb, 0, n_b, order=order)
    orb_o = pw.Orbitals(_rows(c_occ, mesh), None, e_phys[:, :n_occ], 0, n_occ, order=None)
    h_diag = np.linspace(5.0, 12.0, n_g)
    field = NS(
        short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
        shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
    )
    sb = NS(mesh=mesh, bands=orb_b, occupied=orb_o)
    prep = NS(mesh=mesh, n_occ=n_occ, device_budget=1e9, receipt={})
    work = NS(prep=prep, stored=sb, field=field)
    back = bands.Backward(sb)
    back.open = _rows(rng.standard_normal((1, n_b, n_g)) + 1j * rng.standard_normal((1, n_b, n_g)), mesh)
    back.final = _rows(rng.standard_normal((1, n_occ, n_g)) + 1j * rng.standard_normal((1, n_occ, n_g)), mesh)
    back.mixing = _face(_herm(rng, 1, n_b, n_b), mesh)

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64)
        sl = energies.Slope(rhs=jnp.zeros_like(orb_o.rows))
        energies._internal_bands(work, back, sl)

    chi = np.asarray(sl.pairs[-1][1])[0]  # (n_b, n_g) in hybrid slot order
    slot_of = {int(b): slot for slot, b in enumerate(order)}
    # Clean doublet [4, 5] wholly below border -> non-zero chi on both!
    assert float(np.linalg.norm(chi[slot_of[4]])) > 1e-4
    assert float(np.linalg.norm(chi[slot_of[5]])) > 1e-4
    # Straddling doublet [6, 7] snapped together -> BOTH identically zero!
    assert float(np.linalg.norm(chi[slot_of[6]])) == 0.0
    assert float(np.linalg.norm(chi[slot_of[7]])) == 0.0


# ---------------------------------------------------------------------------
# 4. Macro-Redundancy Cleanup & Wave 6 Critic P2-1 / P2-2 / P2-3 / P2-6
# ---------------------------------------------------------------------------

def test_moment_tail_cleanup_and_wave6_critic_p2_fixes(cpu_mesh_2x2, monkeypatch):
    """Verify deleted legacy functions, required DenseOps fields, P2-1 logdet TypeError fallback,
    P2-2 static hermitian_moments=True, P2-3 docstring, and P2-6 rg_partner cleanup."""
    from tests.unit.test_unit_wave4e_bands_hbm import _make_gamma_system

    # 1. Dead helpers removed from moment_tail and required fields enforced on DenseOps.
    for dead in ("shifted_sum", "dynamic_sum", "_ritz_value"):
        assert not hasattr(mt, dead), f"{dead} should have been deleted from solvers.moment_tail"
    fmap = {f.name: f for f in dataclasses.fields(mt.DenseOps)}
    for req in ("top", "norm_bound", "col_scale", "conj_mul_add", "tri_solve",
                "cho_solve", "cho_solve_fwd", "hpd_check", "adj"):
        assert fmap[req].default is dataclasses.MISSING, f"DenseOps.{req} should be required"

    # 2. P2-3: matrices.py docstring correctly states 2nd-order in energy and 1st-order in force.
    doc_l = (matrices.__doc__ or "").lower()
    assert "second order" in doc_l and "first order" in doc_l and "force" in doc_l

    # 3. P2-1: ops.cho_solve without return_logdet kwarg triggers TypeError fallback matching native < 1e-13.
    rng = np.random.default_rng(705)
    n, edge, factor = 8, 2.0, 2.0
    cl, st = _positive_moments(rng, n, edge=edge, is_complex=True)
    h = jnp.asarray(np.eye(n, dtype=np.complex128)[None])
    lops = mt.local_ops()
    tail = matrices.tail_stage(
        lops, [*(jnp.asarray(a[None]) for a in cl), *(jnp.asarray(a[None]) for a in st), h],
        edge=edge, factor=factor,
    )
    x_mat = jnp.asarray(_herm(rng, 1, n, n) * 0.05)
    x_mat = jnp.matmul(x_mat, jnp.conj(jnp.swapaxes(x_mat, 1, 2)))  # PSD so 1 + K > 0

    def _no_logdet_cho_solve(a, b, *, assume_hermitian: bool = False):
        return lops.cho_solve(a, b, assume_hermitian=assume_hermitian)

    legacy_cho_ops = dataclasses.replace(lops, cho_solve=_no_logdet_cho_solve)
    ref_rpa = matrices.frequency_stage(
        lops, [x_mat, h, *tail["trial"], *tail["occupied"]],
        nu=0.7, weight=0.4, edge=edge, factor=factor, g_s=2.0, hermitian_moments=True,
    )
    got_rpa = matrices.frequency_stage(
        legacy_cho_ops, [x_mat, h, *tail["trial"], *tail["occupied"]],
        nu=0.7, weight=0.4, edge=edge, factor=factor, g_s=2.0, hermitian_moments=True,
    )
    np.testing.assert_allclose(
        np.trace(np.asarray(got_rpa["value"]), axis1=1, axis2=2).real,
        np.trace(np.asarray(ref_rpa["value"]), axis1=1, axis2=2).real,
        atol=1e-13,
    )
    np.testing.assert_allclose(np.asarray(got_rpa["k_bar"]), np.asarray(ref_rpa["k_bar"]), atol=1e-13)

    # 4. P2-2: static nu=0.0 call inside _screen passes hermitian_moments=True!
    from tests.unit.test_unit_forces import _make_synthetic_workspace

    mesh = cpu_mesh_2x2
    work, FakeCell, kernel, car_rule = _make_synthetic_workspace(
        mesh, with_cell=False, with_kernel=True, whole=False, deep=False,
    )
    monkeypatch.setattr(energies, "Cell", FakeCell)
    monkeypatch.setattr(energies, "head_wanted", lambda cfg: False)
    monkeypatch.setattr(algebra, "group_width", lambda n_q, n_m, m, *a, **kw: 1)
    monkeypatch.setattr(quadrature, "carrier_rule", lambda *_a, **_kw: car_rule)
    static_hm_flags = []
    orig_run = work.prep.run

    def _spy_static_run(stage, operands, *tables, **static):
        if stage is matrices.frequency_stage and static.get("nu") == 0.0:
            static_hm_flags.append(static.get("hermitian_moments", False))
        return orig_run(stage, operands, *tables, **static)

    work.prep.run = _spy_static_run
    rule, waves, c, chi, near, terms, line, pairs, cell_car, p, depth, held = energies._prepare_carriers(
        work, 0.05, kernel,
    )
    try:
        _, z_chi, z_line, pulls_car = energies._screen(
            work, chi, c, line, rule.c, rule, pairs, cell_car, both=False,
        )
        assert static_hm_flags and all(flag is True for flag in static_hm_flags), static_hm_flags
        for st_r in (z_chi, z_line, pulls_car):
            st_r.release()
    finally:
        for st_r in (near, line, pairs, work.prep.frame, work.prep.closure, work.prep.stored, work.chi.parts[0]):
            if st_r is not None:
                st_r.release()

    # 5. P2-6: _real_gamma_cg_partner frees owned partner (when stored.opposite is None) on failure & after CG,
    #    and NEVER deletes stored.opposite[0] when opposite is present!
    n_occ_g, n_b_g = 4, 8
    spheres, c_all, e_g, meta, n_mu = _make_gamma_system(rng, n_b_g, n_occ_g, real_gamma=True, n_k=1)
    e_g = np.concatenate([np.linspace(-1.5, -0.3, n_occ_g), np.linspace(0.3, 3.5, n_b_g - n_occ_g)])[None]
    f_cplx = _rows(rng.standard_normal((1, n_mu, spheres.g.shape[1]))
                   + 1j * rng.standard_normal((1, n_mu, spheres.g.shape[1])), mesh)
    frame_dev = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    wfn = NS(
        trs_holds=True, nspinor=1,
        kvecs=lambda k="full_bz": spheres.k_crys,
        gvecs=lambda k="full_bz": spheres.g,
        ngk_valid=lambda k="full_bz": np.array([spheres.g.shape[1]]),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_all[:, bands[0]:bands[1], None, :],
    )
    prep_g = NS(
        mesh=mesh, wfn=wfn, meta=meta, energy=e_g, n_occ=n_occ_g, n_mu=n_mu, n_q=1,
        g_s=2.0, q_weight=np.array([1.0]), levels=NS(n_stored=n_b_g), even=True,
        device_budget=1e9, fields=f_cplx, frame=NS(all_q=lambda row: frame_dev),
        potentials=NS(q=spheres.k_crys, g=np.moveaxis(spheres.g, 1, 2), live=spheres.live),
        lap=lambda *_a, **_kw: None, receipt={},
    )
    sb_g = bands.StoredBands(prep_g)
    assert sb_g.real_gamma is True and sb_g.opposite is None  # complex fields => opposite is None!
    n_g = spheres.g.shape[1]
    partner = spheres.partner[0]
    g_raw = np.linspace(5.0, 12.0, n_g)
    h_diag = 0.5 * (g_raw + g_raw[partner])
    field_rg = NS(
        _real_gamma=True,
        v_ks=jnp.zeros((4, 4, 4), dtype=jnp.float64),
        short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
        shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
    )
    work_g = NS(prep=prep_g, stored=sb_g, field=field_rg)
    raw_ok = rng.standard_normal((1, n_b_g, n_g)) + 1j * rng.standard_normal((1, n_b_g, n_g))
    rg_rows = _rows(0.5 * (raw_ok + np.conj(raw_ok[:, :, partner])), mesh)
    bad_rows = _rows(raw_ok, mesh)

    # Probe failure deletes newly created partner cleanly!
    created_partners = []
    orig_everywhere = energies.everywhere

    def _spy_ew(x, m):
        arr = orig_everywhere(x, m)
        if isinstance(x, np.ndarray) and x.shape == spheres.partner.shape and x.dtype == spheres.partner.dtype:
            created_partners.append(arr)
        return arr

    with monkeypatch.context() as mp:
        mp.setattr(energies, "everywhere", _spy_ew)
        assert energies._real_gamma_cg_partner(work_g, bad_rows) is None
        assert len(created_partners) == 1 and created_partners[0].is_deleted()

        created_partners.clear()
        bk_g = bands.Backward(sb_g)
        bk_g.open = rg_rows
        bk_g.final = _rows(np.asarray(rg_rows)[:, :n_occ_g], mesh)
        bk_g.mixing = _face(np.zeros((1, n_b_g, n_b_g), dtype=np.float64), mesh)
        energies._internal_bands(work_g, bk_g, energies.Slope(rhs=jnp.zeros_like(sb_g.occupied.rows)))
        assert len(created_partners) == 1 and created_partners[0].is_deleted()

        created_partners.clear()
        outer_g = NS(orbitals=sb_g.occupied, open=_rows(np.asarray(rg_rows)[:, :n_occ_g], mesh))
        _ = energies._following(work_g, outer_g, bk_g)
        assert len(created_partners) == 1 and created_partners[0].is_deleted()

        # When stored.opposite IS present, stored.opposite[0] MUST NOT be deleted!
        opp0 = orig_everywhere(spheres.partner, mesh)
        sb_g.opposite = (opp0, opp0)
        energies._internal_bands(work_g, bk_g, energies.Slope(rhs=jnp.zeros_like(sb_g.occupied.rows)))
        assert not opp0.is_deleted()


# ---------------------------------------------------------------------------
# 5. Wall #3 Fix F3 + Safe Levers 1, 3a, 3b
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pack_mm", [False, True])
def test_wall3_f3_streaming_frequency_stage_both_parity_and_sequential_sinks(cpu_mesh_2x2, pack_mm):
    """Wall #3 F3: frequency_stage_both with pull_sink/value_sink/skip_k_bar_rpa matches dict return
    to < 1e-13 and emits pull_car before carrier_pull when pack_mm=False."""
    mesh = cpu_mesh_2x2
    fops = algebra.face_ops(mesh)
    rng = np.random.default_rng(706 + int(pack_mm))
    n, edge, factor = 8, 2.0, 2.0

    cl0, st0 = _positive_moments(rng, n, edge=edge, is_complex=True)
    cl1, st1 = _positive_moments(rng, n, edge=edge, is_complex=True)
    h_f = _face(np.eye(n, dtype=np.complex128)[None], mesh)
    h_dag = fops.adj(h_f)
    tail = matrices.tail_stage(
        fops, [*(_face(a[None], mesh) for a in cl0), *(_face(a[None], mesh) for a in st0), h_f, h_dag],
        edge=edge, factor=factor, with_h_dag=True,
    )
    mine = matrices.carrier_stage(
        fops, [*(_face(a[None], mesh) for a in cl1), *(_face(a[None], mesh) for a in st1), h_f, h_dag, *tail["t"]],
        edge=edge, with_h_dag=True,
    )
    x_raw = _herm(rng, 1, n, n) * 0.05
    x_f = _face(np.matmul(x_raw, np.conj(np.swapaxes(x_raw, 1, 2))), mesh)
    line_f = _face(_herm(rng, 1, n, n) * 0.1, mesh)

    operands_ref = [x_f, h_f, h_dag, *tail["trial"], *tail["occupied"], line_f, *mine]
    ref = matrices.frequency_stage_both(
        fops, list(operands_ref), nu=0.9, weight=0.35, edge=edge, factor=factor, g_s=2.0,
        with_h_dag=True, symmetrize_pull=False, hermitian_moments=True, pack_mm=False,
    )

    events = []
    sink_pulls = {}
    sink_vals = {}

    def _pull_sink(kind, parts):
        events.append(kind)
        sink_pulls[kind] = [np.asarray(p).copy() for p in parts]

    def _val_sink(cv, rv):
        events.append("value")
        sink_vals["car"] = np.asarray(cv).copy()
        sink_vals["rpa"] = np.asarray(rv).copy()

    got = matrices.frequency_stage_both(
        fops, list(operands_ref), nu=0.9, weight=0.35, edge=edge, factor=factor, g_s=2.0,
        with_h_dag=True, symmetrize_pull=False, hermitian_moments=True,
        pack_mm=pack_mm, pull_sink=_pull_sink, value_sink=_val_sink, skip_k_bar_rpa=True,
    )
    assert "k_bar_rpa" not in got
    assert "pull_car" not in got and "carrier_pull" not in got
    assert "rpa_value" not in got and "car_value" not in got
    assert events == ["value", "pull_car", "carrier_pull"], events
    np.testing.assert_allclose(sink_vals["car"], np.asarray(ref["car_value"]), atol=1e-13)
    np.testing.assert_allclose(sink_vals["rpa"], np.asarray(ref["rpa_value"]), atol=1e-13)
    np.testing.assert_allclose(np.asarray(got["k_bar_car"]), np.asarray(ref["k_bar_car"]), atol=1e-13)
    np.testing.assert_allclose(np.asarray(got["s"]), np.asarray(ref["s"]), atol=1e-13)
    # Without cell, k_bar_rpa == -weight * s!
    np.testing.assert_allclose(-0.35 * np.asarray(got["s"]), np.asarray(ref["k_bar_rpa"]), atol=1e-13)
    for k in range(5):
        np.testing.assert_allclose(sink_pulls["pull_car"][k], np.asarray(ref["pull_car"][k]), atol=1e-13)
        np.testing.assert_allclose(sink_pulls["carrier_pull"][k], np.asarray(ref["carrier_pull"][k]), atol=1e-13)


def test_safe_lever1_mirrored_fields_budget_floor_and_bands_imports(cpu_mesh_2x2, monkeypatch):
    """Safe Lever 1: 0.25 * room threshold + max(0.35 * device_budget, 8 GiB) safety floor,
    and bands.py uses _part_program directly without importing legacy _slice_face_*_local_program."""
    from lxkit import memory as lx_mem

    assert bands._MIRRORED_FIELDS_ROOM_FRAC == pytest.approx(0.25)
    assert bands._MIRRORED_FIELDS_SAFETY_FLOOR_FRAC == pytest.approx(0.35)
    assert bands._MIRRORED_FIELDS_SAFETY_FLOOR_BYTES == (8 << 30)

    # AST import check: bands.py does NOT import _slice_face_{rows,cols}_local_program from planewaves.
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "src/gw/forces/bands.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "planewaves":
            imported.update(alias.name for alias in node.names)
    assert "_part_program" in imported
    assert "_slice_face_rows_local_program" not in imported
    assert "_slice_face_cols_local_program" not in imported

    # Budget / safety-floor gating checks on a fake StoredBands with large virtual fields.nbytes.
    mesh = cpu_mesh_2x2  # p = px = 2, mesh.size = 4 => need = p * (nbytes / 4) = 0.5 * nbytes
    gib = float(1 << 30)

    class _FakeFields:
        def __init__(self, nbytes: int):
            self.nbytes = int(nbytes)

    sb = object.__new__(bands.StoredBands)
    sb.mesh = mesh
    sb._mirrored_fields = None
    sb._mirrored_fields_src = None
    mir_calls = []

    class _FakeMir:
        def is_deleted(self):
            return False

        def delete(self):
            pass

    monkeypatch.setattr(bands, "mirror_rows", lambda f, m: (mir_calls.append(f.nbytes), _FakeMir())[1])

    # Case 1: need = 4 GiB, room = 20 GiB (20% <= 25%), budget = 32 GiB (floor = max(11.2, 8) = 11.2 GiB).
    # room - need = 16 GiB >= 11.2 GiB => ALLOWED (previously rejected by old 0.10 cap!).
    sb.prep = NS(fields=_FakeFields(int(8 * gib)), device_budget=32 * gib)
    monkeypatch.setattr(lx_mem, "room_or_none", lambda **kw: 20 * gib)
    assert sb.acquire_mirrored_fields() is True and len(mir_calls) == 1
    sb.release_mirrored_fields()

    # Case 2: need = 5.5 GiB, room = 20 GiB (27.5% > 25%) => REJECTED.
    sb.prep = NS(fields=_FakeFields(int(11 * gib)), device_budget=32 * gib)
    assert sb.acquire_mirrored_fields() is False

    # Case 3: need = 2 GiB, room = 9.5 GiB (21% <= 25%), budget = 16 GiB (floor = max(5.6, 8) = 8 GiB).
    # room - need = 7.5 GiB < 8 GiB safety floor => REJECTED!
    sb.prep = NS(fields=_FakeFields(int(4 * gib)), device_budget=16 * gib)
    monkeypatch.setattr(lx_mem, "room_or_none", lambda **kw: 9.5 * gib)
    assert sb.acquire_mirrored_fields() is False

    # Case 4: need = 4 GiB, room = 24 GiB (16.7% <= 25%), budget = 64 GiB (floor = 0.35*64 = 22.4 GiB).
    # room - need = 20 GiB < 22.4 GiB (0.35 * budget floor) => REJECTED!
    sb.prep = NS(fields=_FakeFields(int(8 * gib)), device_budget=64 * gib)
    monkeypatch.setattr(lx_mem, "room_or_none", lambda **kw: 24 * gib)
    assert sb.acquire_mirrored_fields() is False


def test_safe_lever3a_summa_panel_bytes_unclamp_and_mos2_108_panels(monkeypatch):
    """Safe Lever 3a: summa_panel_bytes unclamps to 4 * out_tile when room >= 8 GiB (MoS2-108 P=16
    n_panel drops from 17 -> 4) while keeping tight rooms (< 8 GiB) safely clamped at 1 * out_tile."""
    from lxkit import memory as lx_mem

    gib = 1 << 30
    # MoS2-108 P=16 (4x4): m=n=k=8640, nb=1, complex128 (16 B) -> m_loc=n_loc=2160, out_tile ~ 74.6 MB.
    m = n = k = 8640
    px = py = 4
    item, nb = 16, 1
    out_tile = item * nb * (m // px) * (n // py)
    panel_ample = summa_panel_bytes(item, nb, (1, m, k), (1, k, n), m, n, px, py, room=40 * gib)
    assert panel_ample == 4 * out_tile
    # Panel width kb = panel_bytes // (2 * item * nb * (m_loc + n_loc)) -> n_panel drops from 16..17 -> 4!
    per_col_2x = 2 * item * nb * ((m // px) + (n // py))
    kb_ample = panel_ample // per_col_2x
    n_panel_ample = -(-k // kb_ample)
    assert n_panel_ample == 4, f"expected 4 panels on MoS2-108 P=16, got {n_panel_ample}"

    # Tight room (< 8 GiB): stays clamped to 1 * out_tile (zero OOM risk).
    panel_tight = summa_panel_bytes(item, nb, (1, m, k), (1, k, n), m, n, px, py, room=4 * gib)
    assert panel_tight == 1 * out_tile
    assert -(-k // (panel_tight // per_col_2x)) == 16

    # room=None with empty memory.run() stays clamped to 1 * out_tile; with budget >= 8 GiB uses 4 * out_tile.
    monkeypatch.setattr(lx_mem, "run", lambda: {})
    assert summa_panel_bytes(item, nb, (1, m, k), (1, k, n), m, n, px, py, room=None) == 1 * out_tile
    monkeypatch.setattr(lx_mem, "run", lambda: {"budget": 40 * gib})
    assert summa_panel_bytes(item, nb, (1, m, k), (1, k, n), m, n, px, py, room=None) == 4 * out_tile


def test_safe_lever3b_packed_functional_pull_pull_dual_parity_and_zero_comm_vcat(cpu_mesh_2x2, monkeypatch):
    """Safe Lever 3b: face_ops.vcat/vsplit emit 0 collectives in HLO; packed functional/pull/pull_dual
    match unpacked to < 1e-13, reduce ops.mm counts (5->4, 5->3, 10->3), and gate cleanly on room."""
    from lxkit import memory as lx_mem

    mesh = cpu_mesh_2x2
    fops = algebra.face_ops(mesh)
    rng = np.random.default_rng(707)
    b_sz, n = 2, 8

    a_np = rng.standard_normal((b_sz, n, n)) + 1j * rng.standard_normal((b_sz, n, n))
    b_np = rng.standard_normal((b_sz, n, n)) + 1j * rng.standard_normal((b_sz, n, n))
    a_f, b_f = _face(a_np, mesh), _face(b_np, mesh)

    # 1. Verify vcat / vsplit emit ZERO collectives in lowered HLO and invert each other exactly.
    vcat_prog = algebra._vcat_face_program(mesh)
    vsplit_prog = algebra._vsplit_face_program(mesh)
    ab_v = vcat_prog(a_f, b_f)
    a_rt, b_rt = vsplit_prog(ab_v)
    np.testing.assert_allclose(np.asarray(a_rt), a_np, atol=1e-15)
    np.testing.assert_allclose(np.asarray(b_rt), b_np, atol=1e-15)
    for prog, args in ((vcat_prog, (a_f, b_f)), (vsplit_prog, (ab_v,))):
        hlo = prog.lower(*args).as_text().lower()
        for bad in ("all-gather", "all-reduce", "collective-permute", "all-to-all", "reduce-scatter"):
            assert bad not in hlo, f"unexpected collective {bad!r} in vcat/vsplit HLO"

    # 2. Parity & ops.mm call count reductions on functional, pull, and pull_dual.
    m_raw = [_face(_herm(rng, b_sz, n, n), mesh) for _ in range(4)]
    s_raw = _face(_herm(rng, b_sz, n, n), mesh)
    t_pair = (a_f, b_f)
    t_dag = (fops.adj(a_f), fops.adj(b_f))
    w1 = _face(_herm(rng, b_sz, n, n), mesh)
    w2 = _face(_herm(rng, b_sz, n, n), mesh)
    nu2 = 1.45

    mm_count = [0]

    def _cnt_mm(*args, **kwargs):
        mm_count[0] += 1
        return fops.mm(*args, **kwargs)

    cnt_ops = dataclasses.replace(fops, mm=_cnt_mm)

    # functional: 5 -> 4 ops.mm
    mm_count[0] = 0
    f_unp = mt.functional(cnt_ops, m_raw, t_pair, nu2, s_raw, t_dag=t_dag, pack_mm=False)
    n_mm_f_unp = mm_count[0]
    mm_count[0] = 0
    f_pck = mt.functional(cnt_ops, m_raw, t_pair, nu2, s_raw, t_dag=t_dag, pack_mm=True)
    n_mm_f_pck = mm_count[0]
    assert n_mm_f_unp == 5 and n_mm_f_pck == 4, (n_mm_f_unp, n_mm_f_pck)
    np.testing.assert_allclose(np.asarray(f_pck), np.asarray(f_unp), atol=1e-13, rtol=1e-13)

    # pull: 5 -> 3 ops.mm
    mm_count[0] = 0
    p_unp = mt.pull(cnt_ops, w1, t_pair, nu2, t_dag=t_dag, pack_mm=False)
    n_mm_p_unp = mm_count[0]
    mm_count[0] = 0
    p_pck = mt.pull(cnt_ops, w1, t_pair, nu2, t_dag=t_dag, pack_mm=True)
    n_mm_p_pck = mm_count[0]
    assert n_mm_p_unp == 5 and n_mm_p_pck == 3, (n_mm_p_unp, n_mm_p_pck)
    for g, r in zip(p_pck, p_unp, strict=True):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)

    # pull_dual: 10 -> 3 ops.mm!
    p2_unp = mt.pull(fops, w2, t_pair, nu2, t_dag=t_dag, pack_mm=False)
    mm_count[0] = 0
    pd1, pd2 = mt.pull_dual(cnt_ops, w1, w2, t_pair, nu2, t_dag=t_dag, pack_mm=True)
    assert mm_count[0] == 3, mm_count[0]
    for g, r in zip(pd1, p_unp, strict=True):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)
    for g, r in zip(pd2, p2_unp, strict=True):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)

    # 3. Budget gating in _can_pack_mm: 6*M_eff for single pull, 14*M_eff for pull_dual (Wave 7 Critic P1-2).
    gib = float(1 << 30)
    monkeypatch.setattr(lx_mem, "room_or_none", lambda **kw: 4 * gib)
    assert mt._can_pack_mm(fops, w1, need_vcat=True, need_hcat=True) is False
    monkeypatch.setattr(lx_mem, "room_or_none", lambda **kw: 8 * gib)
    assert mt._can_pack_mm(fops, w1, need_vcat=True, need_hcat=True) is True
    monkeypatch.setattr(lx_mem, "room_or_none", lambda **kw: None)
    assert mt._can_pack_mm(fops, w1, need_vcat=True, need_hcat=True) is False

    # Distinguish 6*M_eff (single) vs 14*M_eff (dual) directly via m_eff scaling:
    m_eff = float(w1.nbytes) / float(mesh.size)
    with monkeypatch.context() as mp:
        mp.setattr(mt, "_PACK_MM_MIN_ROOM_BYTES", 0)
        mp.setattr(lx_mem, "room_or_none", lambda **kw: int(10.0 * m_eff))
        assert mt._can_pack_mm(fops, w1, need_vcat=True, need_hcat=True) is True
        assert mt._can_pack_mm(
            fops, w1, need_vcat=True, need_hcat=True, min_matrices=mt._PACK_MM_DUAL_MIN_MATRICES
        ) is False
        mm_count[0] = 0
        pd1_fb, pd2_fb = mt.pull_dual(cnt_ops, w1, w2, t_pair, nu2, t_dag=t_dag, pack_mm=None)
        assert mm_count[0] == 10, f"expected unpacked fallback (10 mm) at 10*M_eff, got {mm_count[0]}"
        for g, r in zip(pd1_fb, p_unp, strict=True):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)
        for g, r in zip(pd2_fb, p2_unp, strict=True):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)

        mp.setattr(lx_mem, "room_or_none", lambda **kw: int(15.0 * m_eff))
        mm_count[0] = 0
        pd1_pk, pd2_pk = mt.pull_dual(cnt_ops, w1, w2, t_pair, nu2, t_dag=t_dag, pack_mm=None)
        assert mm_count[0] == 3, f"expected packed pull_dual (3 mm) at 15*M_eff, got {mm_count[0]}"
        for g, r in zip(pd1_pk, p_unp, strict=True):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)
        for g, r in zip(pd2_pk, p2_unp, strict=True):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-13, rtol=1e-13)
