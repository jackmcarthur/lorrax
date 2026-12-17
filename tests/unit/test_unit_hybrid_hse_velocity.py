"""CPU unit tests for hybrid/HSE06 metadata resolution, short-range HSE Coulomb,
and exact-exchange velocity commutator ``v^hyb = v^DFT + D_k(alpha * Sigma^x_hyb)``.

Covers:
1. Single-source-of-truth hybrid metadata (``file_io.hybrid_metadata``, ``qe2wfn``,
   ``WfnLoader.hybrid_metadata``, ``production_report.wavefunction_lines``,
   ``gw_init_vcoul.hybrid_sr_screening_parameter``):
   - ``WFN.h5``-only resolution (and end-to-end ``qe_save_to_wfn_h5`` -> ``WfnLoader``),
   - XML-only resolution (stock BGW ``WFN.h5`` with no root hybrid attrs + QE XML),
   - XML overriding ``WFN.h5`` with explicit mismatch warning logged and recorded,
   - Agreeing ``WFN.h5`` + XML with zero mismatch warnings,
   - PBE (``exx_fraction = 0``) exact no-op across resolver, report, and SR Coulomb gate.
2. Short-range HSE erfc-screened Coulomb kernel (``vcoul.hse_sr`` & ``compute_v_q_per_G``):
   - Exact ``q -> 0`` limit ``2 pi / mu^2`` in Rydberg atomic units (``Ry * bohr^3``),
     including ``q = 0`` and tiny ``q = 1e-8 * mu`` without cancellation,
   - Exact large-``q`` limit ``8 pi / q^2`` for ``q >> mu``,
   - Exact ``mu = 0`` recovery of bare 3D Coulomb ``Bulk3D`` across a full ``v_qG_table``,
   - ``zero_q0=True`` vs ``zero_q0=False`` and ``compute_v_q_per_G(..., screening_parameter=mu)``.
3. Hybrid exact-exchange velocity commutator (``gw.qsgw_head.hybrid_exchange_velocity``):
   - Analytic periodic 2-band Bloch model with non-trivial Berry connection ``A(k)``
     and TRS ``H(-k) = H(k)^*``: verifies exact **sign** against analytic
     ``v^hyb = U^H (d_k H^hyb) U = v^DFT + d_k(alpha Sigma^x) - i[A, alpha Sigma^x]``
     (both diagonal group velocity and off-diagonal interband transition enhancement),
   - Exact nonzero Berry commutator of the band-diagonal ``q = 0, G = 0`` head
     ``Sigma^{x,head} = -(v0 / (N_k Omega)) f_{nk} delta_{mn}``,
   - Exact Hermiticity ``v^hyb = (v^hyb)^H`` and ``dv = dv^H``,
   - Exact TRS-odd parity ``v^hyb(-k) = -(v^hyb(k))^*``,
   - Exact local ``k``-gauge covariance under random unitary rotations ``W(k)``,
   - Exact zero correction / no-op when ``exx_fraction == 0.0``.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from ffi import _services

_services.ensure_on_path()

from common.parallel_transport import (
    build_neighbor_table,
    link_stencil,
)
from file_io.hybrid_metadata import (
    WFN_ATTR_DFT_FUNCTIONAL,
    WFN_ATTR_EXX_FRACTION,
    WFN_ATTR_SCREENING_PARAMETER,
    read_qe_xml_hybrid_attrs,
    read_wfn_hybrid_attrs,
    resolve_hybrid_metadata,
    resolve_wfn_hybrid_metadata,
    write_wfn_hybrid_attrs,
)
from gw.compute_vcoul import compute_v_q_per_G
from gw.gw_init_vcoul import hybrid_sr_screening_parameter
from gw.production_report import wavefunction_lines
from gw.qsgw_head import (
    compute_hybrid_head_velocity,
    hybrid_exchange_velocity,
    trs_velocity_parity_residual,
)
from vcoul import (
    Bulk3D,
    CoulombGeometry,
    ShortRangeHSE,
    hse_sr_coulomb_ry,
    hse_sr_q0_value_ry,
    v_qG_table,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_qe_xml(
    path: Path,
    *,
    functional: str,
    exx_fraction: float | None = None,
    screening_parameter: float | None = None,
    fortran_exponent: bool = False,
) -> Path:
    hybrid_block = ""
    if exx_fraction is not None or screening_parameter is not None:
        lines = ["      <hybrid>"]
        if exx_fraction is not None:
            exx_s = f"{exx_fraction:.12e}".replace("e", "D") if fortran_exponent else f"{exx_fraction:.12g}"
            lines.append(f"        <exx_fraction>{exx_s}</exx_fraction>")
        if screening_parameter is not None:
            scr_s = (
                f"{screening_parameter:.12e}".replace("e", "D")
                if fortran_exponent
                else f"{screening_parameter:.12g}"
            )
            lines.append(f"        <screening_parameter>{scr_s}</screening_parameter>")
        lines.append("      </hybrid>")
        hybrid_block = "\n".join(lines) + "\n"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<qes:espresso xmlns:qes=\"http://www.quantum-espresso.org/ns/qes/qes-1.0\">\n"
        "  <output>\n"
        "    <dft>\n"
        f"      <functional>{functional}</functional>\n"
        f"{hybrid_block}"
        "    </dft>\n"
        "  </output>\n"
        "</qes:espresso>\n"
    )
    path.write_text(xml, encoding="utf-8")
    return path


def _write_stub_wfn_h5(
    path: Path,
    *,
    stamp_hybrid: bool,
    dft_functional: str = "",
    exx_fraction: float = 0.0,
    screening_parameter: float = 0.0,
) -> Path:
    with h5py.File(path, "w") as h5f:
        h5f.create_group("mf_header")
        if stamp_hybrid:
            write_wfn_hybrid_attrs(
                h5f,
                dft_functional=dft_functional,
                exx_fraction=exx_fraction,
                screening_parameter=screening_parameter,
            )
    return path


def _cpu_mesh_1x1() -> Mesh:
    devs = np.asarray([jax.devices()[0]]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


# ---------------------------------------------------------------------------
# (a) Single-source-of-truth hybrid metadata tests
# ---------------------------------------------------------------------------

def test_resolve_hybrid_metadata_wfn_only(tmp_path: Path):
    wfn_h5 = _write_stub_wfn_h5(
        tmp_path / "WFN.h5",
        stamp_hybrid=True,
        dft_functional="HSE",
        exx_fraction=0.25,
        screening_parameter=0.106,
    )
    raw = read_wfn_hybrid_attrs(wfn_h5)
    assert raw is not None
    assert raw[WFN_ATTR_DFT_FUNCTIONAL] == "HSE"
    assert math.isclose(raw[WFN_ATTR_EXX_FRACTION], 0.25, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(raw[WFN_ATTR_SCREENING_PARAMETER], 0.106, rel_tol=0.0, abs_tol=1e-15)

    res = resolve_hybrid_metadata(wfn_h5, None)
    assert res.is_hybrid is True
    assert res.is_range_separated is True
    assert res.dft_functional == "HSE"
    assert math.isclose(res.exx_fraction, 0.25, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(res.screening_parameter, 0.106, rel_tol=0.0, abs_tol=1e-15)
    assert res.source == "wfn_h5"
    assert res.mismatch_warnings == ()
    assert "exx_fraction = 0.25" in res.summary_line()
    assert "0.106 bohr^-1" in res.summary_line()


def test_resolve_hybrid_metadata_xml_only_and_fortran_exponent(tmp_path: Path):
    # Stock BGW WFN.h5 has no hybrid root attrs; XML supplies HSE06 metadata.
    wfn_h5 = _write_stub_wfn_h5(tmp_path / "WFN_bgw.h5", stamp_hybrid=False)
    assert read_wfn_hybrid_attrs(wfn_h5) is None

    xml_p = _write_qe_xml(
        tmp_path / "data-file-schema.xml",
        functional="HSE",
        exx_fraction=0.25,
        screening_parameter=0.106,
        fortran_exponent=True,
    )
    parsed = read_qe_xml_hybrid_attrs(xml_p)
    assert math.isclose(parsed[WFN_ATTR_EXX_FRACTION], 0.25, rel_tol=1e-12)
    assert math.isclose(parsed[WFN_ATTR_SCREENING_PARAMETER], 0.106, rel_tol=1e-12)

    res_both = resolve_hybrid_metadata(wfn_h5, xml_p)
    assert res_both.is_hybrid is True
    assert res_both.is_range_separated is True
    assert res_both.dft_functional == "HSE"
    assert math.isclose(res_both.exx_fraction, 0.25, rel_tol=1e-12)
    assert math.isclose(res_both.screening_parameter, 0.106, rel_tol=1e-12)
    assert res_both.source == "xml"
    assert res_both.mismatch_warnings == ()

    res_xml_only = resolve_hybrid_metadata(None, xml_p)
    assert res_xml_only.source == "xml"
    assert math.isclose(res_xml_only.exx_fraction, 0.25, rel_tol=1e-12)
    assert math.isclose(res_xml_only.screening_parameter, 0.106, rel_tol=1e-12)


def test_resolve_hybrid_metadata_xml_overrides_wfn_with_mismatch_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
):
    wfn_h5 = _write_stub_wfn_h5(
        tmp_path / "WFN.h5",
        stamp_hybrid=True,
        dft_functional="PBE0",
        exx_fraction=0.25,
        screening_parameter=0.0,
    )
    xml_p = _write_qe_xml(
        tmp_path / "data-file-schema.xml",
        functional="HSE",
        exx_fraction=0.30,
        screening_parameter=0.106,
    )
    with caplog.at_level(logging.WARNING, logger="lorrax.file_io.hybrid_metadata"):
        res = resolve_hybrid_metadata(wfn_h5, xml_p, warn=True)

    # XML overrides WFN.h5
    assert res.dft_functional == "HSE"
    assert math.isclose(res.exx_fraction, 0.30, rel_tol=1e-12)
    assert math.isclose(res.screening_parameter, 0.106, rel_tol=1e-12)
    assert res.source == "wfn_h5+xml"
    # Cross-check populates mismatch warnings for all three disagreeing fields
    assert len(res.mismatch_warnings) == 3
    joined = " | ".join(res.mismatch_warnings)
    assert "exx_fraction" in joined
    assert "screening_parameter" in joined
    assert "dft_functional" in joined
    assert any("mismatch" in rec.message.lower() for rec in caplog.records)


def test_resolve_hybrid_metadata_agreement_has_zero_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
):
    wfn_h5 = _write_stub_wfn_h5(
        tmp_path / "WFN.h5",
        stamp_hybrid=True,
        dft_functional="HSE",
        exx_fraction=0.25,
        screening_parameter=0.106,
    )
    xml_p = _write_qe_xml(
        tmp_path / "data-file-schema.xml",
        functional="HSE",
        exx_fraction=0.25,
        screening_parameter=0.106,
    )
    with caplog.at_level(logging.WARNING, logger="lorrax.file_io.hybrid_metadata"):
        res = resolve_hybrid_metadata(wfn_h5, xml_p, warn=True)
    assert res.source == "wfn_h5+xml"
    assert res.mismatch_warnings == ()
    assert caplog.records == []


def test_resolve_hybrid_metadata_pbe_noop_and_report_and_sr_gate(tmp_path: Path):
    wfn_pbe = _write_stub_wfn_h5(
        tmp_path / "WFN_pbe.h5",
        stamp_hybrid=True,
        dft_functional="PBE",
        exx_fraction=0.0,
        screening_parameter=0.0,
    )
    res_pbe = resolve_hybrid_metadata(wfn_pbe, None)
    assert res_pbe.is_hybrid is False
    assert res_pbe.is_range_separated is False
    assert res_pbe.exx_fraction == 0.0
    assert res_pbe.screening_parameter == 0.0

    # Dummy WFN/Sym stubs to test wavefunction_lines and hybrid_sr_screening_parameter
    def _stub_wfn(path: Path):
        return SimpleNamespace(
            filepath=str(path),
            kgrid=np.asarray([4, 4, 4]),
            shift=np.asarray([0.0, 0.0, 0.0]),
            nspinor=1,
            nspin=1,
            fft_grid=np.asarray([12, 12, 12]),
            ngkmax=100,
            num_electrons=8.0,
            energies=np.zeros((1, 8, 8)),
            backend="stub",
        )

    sym_stub = SimpleNamespace(nk_tot=64, nk_red=8, trs_allowed=True)
    cfg_stub = SimpleNamespace(
        sys_dim=3,
        compute_mode=SimpleNamespace(needs_screening=True),
        head=SimpleNamespace(correction=SimpleNamespace(value="full")),
        screening=SimpleNamespace(source="compute"),
    )

    # PBE: exact no-op in wavefunction_lines and SR gate
    w_pbe = _stub_wfn(wfn_pbe)
    lines_pbe = "\n".join(wavefunction_lines(wfn=w_pbe, sym=sym_stub, n_bands=8, sys_dim=3))
    assert "hybrid DFT" not in lines_pbe
    assert hybrid_sr_screening_parameter(cfg_stub, w_pbe) == 0.0

    # PBE0 (global hybrid, mu=0): logs hybrid DFT, SR gate returns 0.0 (reuses bare V_q)
    wfn_pbe0 = _write_stub_wfn_h5(
        tmp_path / "WFN_pbe0.h5",
        stamp_hybrid=True,
        dft_functional="PBE0",
        exx_fraction=0.25,
        screening_parameter=0.0,
    )
    w_pbe0 = _stub_wfn(wfn_pbe0)
    lines_pbe0 = "\n".join(wavefunction_lines(wfn=w_pbe0, sym=sym_stub, n_bands=8, sys_dim=3))
    assert "hybrid DFT" in lines_pbe0
    assert "PBE0" in lines_pbe0
    assert "mu = 0" in lines_pbe0
    assert hybrid_sr_screening_parameter(cfg_stub, w_pbe0) == 0.0

    # HSE06 (range-separated, mu=0.106): logs hybrid DFT, SR gate returns 0.106
    wfn_hse = _write_stub_wfn_h5(
        tmp_path / "WFN_hse.h5",
        stamp_hybrid=True,
        dft_functional="HSE",
        exx_fraction=0.25,
        screening_parameter=0.106,
    )
    w_hse = _stub_wfn(wfn_hse)
    lines_hse = "\n".join(wavefunction_lines(wfn=w_hse, sym=sym_stub, n_bands=8, sys_dim=3))
    assert "hybrid DFT" in lines_hse
    assert "HSE" in lines_hse
    assert "0.106 bohr^-1" in lines_hse
    assert math.isclose(hybrid_sr_screening_parameter(cfg_stub, w_hse), 0.106, rel_tol=0.0, abs_tol=1e-15)

    # Head off -> SR gate returns 0.0 even for HSE06
    cfg_head_off = SimpleNamespace(
        sys_dim=3,
        compute_mode=SimpleNamespace(needs_screening=True),
        head=SimpleNamespace(correction=SimpleNamespace(value="off")),
        screening=SimpleNamespace(source="compute"),
    )
    assert hybrid_sr_screening_parameter(cfg_head_off, w_hse) == 0.0


def test_qe2wfn_roundtrip_writes_and_wfn_loader_resolves_hse(tmp_path: Path):
    """End-to-end check: ``qe_save_to_wfn_h5`` stamps WFN.h5 and ``WfnLoader`` reads it."""
    from tests.unit.test_unit_qe2wfn import _write_synthetic_qe_save
    from file_io.qe2wfn import qe_save_to_wfn_h5
    from wfn_loader import WfnLoader

    save_dir = tmp_path / "si_hse.save"
    _write_synthetic_qe_save(save_dir, hybrid=True)
    wfn_out = tmp_path / "WFN_hse.h5"
    qe_save_to_wfn_h5(save_dir, wfn_out)

    raw = read_wfn_hybrid_attrs(wfn_out)
    assert raw is not None
    assert raw[WFN_ATTR_DFT_FUNCTIONAL] == "HSE"
    assert math.isclose(raw[WFN_ATTR_EXX_FRACTION], 0.25, rel_tol=1e-12)
    assert math.isclose(raw[WFN_ATTR_SCREENING_PARAMETER], 0.106, rel_tol=1e-12)

    with WfnLoader(str(wfn_out)) as wfn:
        hyb = resolve_wfn_hybrid_metadata(wfn, warn=False)
        assert hyb.is_hybrid is True
        assert hyb.is_range_separated is True
        assert hyb.dft_functional == "HSE"
        assert math.isclose(hyb.exx_fraction, 0.25, rel_tol=1e-12)
        assert math.isclose(hyb.screening_parameter, 0.106, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# (b) Short-range HSE Coulomb kernel tests (Rydberg atomic units: 8 pi / q^2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mu", [0.106, 0.15, 0.25, 0.5])
def test_hse_sr_exact_q0_limit_and_no_cancellation_ry(mu: float):
    expected_v0 = 2.0 * np.pi / (mu * mu)  # Ry * bohr^3 (vs pi/mu^2 in Hartree)
    assert math.isclose(hse_sr_q0_value_ry(mu), expected_v0, rel_tol=0.0, abs_tol=1e-15)

    # Exact q = 0
    v_at_zero = hse_sr_coulomb_ry(np.array([0.0]), mu)[0]
    assert math.isclose(v_at_zero, expected_v0, rel_tol=1e-15, abs_tol=0.0)

    # Tiny q across the Taylor / expm1 boundary (x = q^2 / (4 mu^2) from 1e-16 to 1e-4)
    q_tiny = mu * np.array([1e-8, 1e-6, 1e-5, 1e-4, 1e-2])
    q2 = q_tiny * q_tiny
    x = q2 / (4.0 * mu * mu)
    taylor_ref = expected_v0 * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)
    got = hse_sr_coulomb_ry(q2, mu)
    np.testing.assert_allclose(got, taylor_ref, rtol=1e-13, atol=0.0)
    # Strictly decreasing in q^2 and strictly bounded above by 2 pi / mu^2
    assert np.all(got <= expected_v0)
    assert np.all(np.diff(got) <= 0.0)


@pytest.mark.parametrize("mu", [0.106, 0.2])
def test_hse_sr_large_q_limit_matches_bare_8pi_over_q2(mu: float):
    q_large = mu * np.array([15.0, 20.0, 50.0, 100.0])
    q2 = q_large * q_large
    bare = 8.0 * np.pi / q2
    got = hse_sr_coulomb_ry(q2, mu)
    # exp(-15^2 / 4) = exp(-56.25) ~ 3.7e-25 < float64 eps
    np.testing.assert_allclose(got, bare, rtol=1e-15, atol=0.0)


def test_hse_sr_mu_zero_recovers_bare_bulk3d():
    bvec = np.eye(3, dtype=np.float64) * (2.0 * np.pi / 10.26)
    cell_volume = 10.26 ** 3
    geom = CoulombGeometry(bvec=bvec, cell_volume=cell_volume)

    q_irr_frac = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.25, 0.25, 0.25],
    ], dtype=np.float64)
    miller = np.array([
        [0, 1, -1, 0, 2, 1],
        [0, 0,  0, 1, 1, -1],
        [0, 0,  0, 0, 0,  2],
    ], dtype=np.int32)
    gvec = np.broadcast_to(miller[None, :, :], (3, 3, 6)).copy()

    v_bulk = v_qG_table(Bulk3D(), q_irr_frac, gvec, geometry=geom, vcoul_cutoff_ry=10.0)
    v_hse0 = v_qG_table(
        ShortRangeHSE(0.0, zero_q0=True), q_irr_frac, gvec, geometry=geom, vcoul_cutoff_ry=10.0,
    )
    np.testing.assert_allclose(v_hse0, v_bulk, rtol=0.0, atol=1e-15)
    assert v_hse0[0, 0] == 0.0

    # Also via compute_v_q_per_G with screening_parameter=0.0
    v_disp0 = compute_v_q_per_G(
        q_irr_frac, gvec, bvec=bvec, cell_volume=cell_volume, sys_dim=3,
        vcoul_cutoff_ry=10.0, screening_parameter=0.0,
    )
    np.testing.assert_allclose(v_disp0, v_bulk, rtol=0.0, atol=1e-15)


def test_short_range_hse_zero_q0_and_compute_v_q_per_G():
    mu = 0.106
    bvec = np.eye(3, dtype=np.float64) * (2.0 * np.pi / 10.26)
    cell_volume = 10.26 ** 3
    geom = CoulombGeometry(bvec=bvec, cell_volume=cell_volume)

    q_irr_frac = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
    ], dtype=np.float64)
    miller = np.array([
        [0, 1, -1, 2],
        [0, 0,  1, 1],
        [0, 0,  0, 2],
    ], dtype=np.int32)
    gvec = np.broadcast_to(miller[None, :, :], (2, 3, 4)).copy()

    v_with_q0 = v_qG_table(ShortRangeHSE(mu, zero_q0=False), q_irr_frac, gvec, geometry=geom)
    v_zero_q0 = v_qG_table(ShortRangeHSE(mu, zero_q0=True), q_irr_frac, gvec, geometry=geom)

    # At q=0, G=0: zero_q0=False gives (2 pi / mu^2) / cell_volume; zero_q0=True gives 0.0
    assert math.isclose(v_with_q0[0, 0], (2.0 * np.pi / (mu * mu)) / cell_volume, rel_tol=1e-15)
    assert v_zero_q0[0, 0] == 0.0
    # Every other (q, G) matches identically
    np.testing.assert_allclose(v_with_q0[0, 1:], v_zero_q0[0, 1:], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(v_with_q0[1, :], v_zero_q0[1, :], rtol=0.0, atol=0.0)

    # compute_v_q_per_G with screening_parameter > 0 ignores v_head_fn and matches zero_q0=True
    v_disp = compute_v_q_per_G(
        q_irr_frac, gvec, bvec=bvec, cell_volume=cell_volume, sys_dim=3,
        v_head_fn=lambda k: np.full(k.shape[0], 999.0),
        screening_parameter=mu,
    )
    np.testing.assert_allclose(v_disp, v_zero_q0, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# (c) Sign, Hermiticity, TRS parity, gauge covariance, and zero-alpha tests
# ---------------------------------------------------------------------------

def _polar_unitary_np(mats: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(mats)
    return u @ vh


def _synthetic_periodic_hybrid_model(
    kgrid: tuple[int, int, int] = (8, 8, 8),
    alpha: float = 0.25,
    head_delta_ry: float = 0.6,
):
    """Build an exact periodic 2-band Bloch model with TRS and non-trivial Berry connection.

    Orbital-basis Hamiltonian (Ry):
        H_hyb(k) = H_0(k) + alpha * Sigma_x_orb(k),
    where Sigma_x_orb(k) is Hermitian, TRS-even, and NEGATIVE on the occupied
    band (matching LORRAX's negative Sigma^x sign), including a band-diagonal
    q=0 head ``-head_delta_ry * P_occ(k)``.
    """
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    # Simple cubic lattice a = 1 bohr => b = 2 pi I_3 bohr^-1
    bvec_cart = (2.0 * np.pi) * np.eye(3, dtype=np.float64)

    # Grid ordering matching common.parallel_transport.neighbor_table_for_steps:
    # row-major (ix, iy, iz) -> ix * nky * nkz + iy * nkz + iz
    ix, iy, iz = np.meshgrid(
        np.arange(nkx), np.arange(nky), np.arange(nkz), indexing="ij",
    )
    kvecs_asints = np.stack([ix, iy, iz], axis=-1).reshape(nk, 3)
    k_frac = kvecs_asints / np.asarray(kgrid, dtype=np.float64)[None, :]
    k_cart = k_frac @ bvec_cart  # in [0, 2 pi)^3
    kx, ky, kz = k_cart[:, 0], k_cart[:, 1], k_cart[:, 2]

    # H_0(k) and exact dH_0 / dk_a
    e0 = 0.20 * (np.cos(kx) + np.cos(ky) + np.cos(kz))
    de0 = np.stack([-0.20 * np.sin(kx), -0.20 * np.sin(ky), -0.20 * np.sin(kz)], axis=0)

    m = 1.50 + 0.30 * (np.cos(kx) + np.cos(ky) + np.cos(kz))
    dm = np.stack([-0.30 * np.sin(kx), -0.30 * np.sin(ky), -0.30 * np.sin(kz)], axis=0)

    # t(-k) = conj(t(k)) -> H_0(-k) = conj(H_0(k)) (exact TRS!)
    t = 0.40 * (np.cos(kx) + 0.5 * np.cos(ky)) + 0.35j * (
        np.sin(kx) + 0.7 * np.sin(ky) + 0.4 * np.sin(kz)
    )
    dt = np.stack([
        -0.40 * np.sin(kx) + 0.35j * np.cos(kx),
        -0.20 * np.sin(ky) + 0.35j * 0.7 * np.cos(ky),
        0.35j * 0.4 * np.cos(kz),
    ], axis=0)

    H0 = np.zeros((nk, 2, 2), dtype=np.complex128)
    H0[:, 0, 0] = e0 - m
    H0[:, 1, 1] = e0 + m
    H0[:, 0, 1] = t
    H0[:, 1, 0] = np.conj(t)

    dH0 = np.zeros((3, nk, 2, 2), dtype=np.complex128)
    dH0[:, :, 0, 0] = de0 - dm
    dH0[:, :, 1, 1] = de0 + dm
    dH0[:, :, 0, 1] = dt
    dH0[:, :, 1, 0] = np.conj(dt)

    # Smooth orbital-basis Fock exchange body (negative on valence, TRS-even: S(-k)=conj(S(k)))
    sx00 = -0.90 - 0.18 * np.cos(kx) - 0.10 * np.cos(ky)
    sx11 = -0.10 - 0.06 * np.cos(kx) - 0.04 * np.cos(kz)
    sx01 = 0.14 * np.cos(ky) + 0.11j * (np.sin(kz) + 0.5 * np.sin(kx))

    dsx00 = np.stack([0.18 * np.sin(kx), 0.10 * np.sin(ky), np.zeros(nk)], axis=0)
    dsx11 = np.stack([0.06 * np.sin(kx), np.zeros(nk), 0.04 * np.sin(kz)], axis=0)
    dsx01 = np.stack([
        0.11j * 0.5 * np.cos(kx),
        -0.14 * np.sin(ky),
        0.11j * np.cos(kz),
    ], axis=0)

    Sx_body = np.zeros((nk, 2, 2), dtype=np.complex128)
    Sx_body[:, 0, 0] = sx00
    Sx_body[:, 1, 1] = sx11
    Sx_body[:, 0, 1] = sx01
    Sx_body[:, 1, 0] = np.conj(sx01)

    dSx_body = np.zeros((3, nk, 2, 2), dtype=np.complex128)
    dSx_body[:, :, 0, 0] = dsx00
    dSx_body[:, :, 1, 1] = dsx11
    dSx_body[:, :, 0, 1] = dsx01
    dSx_body[:, :, 1, 0] = np.conj(dsx01)

    # First solve H_base = H0 + alpha * Sx_body to obtain smooth eigenstates |u_n(k)>.
    # Note: Adding a band-diagonal head -alpha * head_delta_ry * P_occ(k) commutes with
    # H_base so it preserves the exact same eigenstates U(k), while shifting valence
    # energy by -alpha * head_delta_ry and adding the exact Berry commutator
    # -i[A(k), -alpha * head_delta_ry * P_occ] to v^hyb!
    H_base = H0 + alpha * Sx_body
    evals_base, U = np.linalg.eigh(H_base)
    # Fix a smooth TRS-compatible gauge: make U[0, 0] real positive, U[1, 1] real positive.
    for n, row in ((0, 0), (1, 1)):
        ph = U[:, row, n] / np.maximum(np.abs(U[:, row, n]), 1e-30)
        U[:, :, n] *= np.conj(ph)[:, None]

    # Exact eigenvalues of H_hyb = H0 + alpha * (Sx_body - head_delta_ry * P_occ)
    evals_hyb = evals_base.copy()
    evals_hyb[:, 0] -= alpha * head_delta_ry

    # Exact band-basis Sigma^x_hyb (negative on occupied band 0)
    sigma_x_band = np.einsum("kji,kjl,klm->kim", np.conj(U), Sx_body, U)
    sigma_x_band[:, 0, 0] -= head_delta_ry

    # Exact analytic derivative of P_occ(k) = |u_0><u_0| via Hellmann-Feynman for H_base:
    # <u_0| d_k P_occ |u_0> = 0, <u_1| d_k P_occ |u_1> = 0,
    # <u_0| d_k P_occ |u_1> = -<u_0| d_k H_base |u_1> / (E_1^base - E_0^base)
    # Wait: let's verify sign! d_k |u_0> = |u_1> <u_1| d_k H_base |u_0> / (E_0 - E_1)
    # => <u_0| (d_k |u_0>)<u_0| + |u_0>(d_k <u_0|) |u_1> = <u_0|u_0> (d_k <u_0|)|u_1>
    # = <u_0| d_k H_base |u_1> / (E_0^base - E_1^base) = -<u_0| d_k H_base |u_1> / (E_1^base - E_0^base).
    # Equivalently, in band basis, D_k(-alpha * head_delta * P_occ)_{01}
    # = -i A_{01} (0 - (-alpha * head_delta)) = -i alpha * head_delta * A_{01},
    # and v_base_{01} = -i (E_1^base - E_0^base) A_{01} => -i A_{01} = v_base_{01} / (E_1^base - E_0^base)!
    # Therefore D_k(-alpha * head_delta * P_occ)_{01} = +alpha * head_delta * v_base_{01} / (E_1^base - E_0^base)!
    # Check: v_hyb_{01} = v_base_{01} + alpha * head_delta * v_base_{01} / (E_1^base - E_0^base)
    # = v_base_{01} * (E_1^hyb - E_0^hyb) / (E_1^base - E_0^base) = -i (E_1^hyb - E_0^hyb) A_{01}! EXACT!
    dH_base = dH0 + alpha * dSx_body
    v_dft_exact = np.einsum("kji,akjl,klm->akim", np.conj(U), dH0, U)
    v_base_exact = np.einsum("kji,akjl,klm->akim", np.conj(U), dH_base, U)
    gap_base = evals_base[:, 1] - evals_base[:, 0]

    dv_head_exact = np.zeros_like(v_dft_exact)
    dv_head_exact[:, :, 0, 1] = (alpha * head_delta_ry / gap_base[None, :]) * v_base_exact[:, :, 0, 1]
    dv_head_exact[:, :, 1, 0] = np.conj(dv_head_exact[:, :, 0, 1])

    v_hyb_exact = v_base_exact + dv_head_exact
    dv_exact = v_hyb_exact - v_dft_exact

    # Build exact discrete Berry links L_s(k) = polar(U(k)^H U(k + b_s)) on the link_stencil
    stencil = link_stencil(kgrid, bvec_cart)
    neighbors = build_neighbor_table(kvecs_asints, kgrid, stencil.steps)  # (nk, n_steps)
    n_steps = int(stencil.steps.shape[0])
    links = np.zeros((n_steps, nk, 2, 2), dtype=np.complex128)
    for s in range(n_steps):
        u_nb = U[neighbors[:, s]]  # (nk, 2, 2)
        ovlp = np.einsum("kji,kjl->kil", np.conj(U), u_nb)
        links[s] = _polar_unitary_np(ovlp)

    return SimpleNamespace(
        kgrid=kgrid,
        bvec_cart=bvec_cart,
        U=U,
        evals_hyb=evals_hyb,
        sigma_x_band=sigma_x_band,
        v_dft_exact=v_dft_exact,
        v_hyb_exact=v_hyb_exact,
        dv_exact=dv_exact,
        dv_head_exact=dv_head_exact,
        links=links,
        neighbors=neighbors,
        alpha=alpha,
        head_delta_ry=head_delta_ry,
    )


def test_hybrid_exchange_velocity_sign_hermiticity_trs_and_zero_alpha():
    mesh = _cpu_mesh_1x1()
    m_coarse = _synthetic_periodic_hybrid_model(kgrid=(6, 6, 6), alpha=0.25, head_delta_ry=0.6)
    m = _synthetic_periodic_hybrid_model(kgrid=(12, 12, 12), alpha=0.25, head_delta_ry=0.6)

    # 1. Compute v_hyb = v_dft + D_k(alpha * Sigma^x_hyb) on 6^3 and 12^3
    v_coarse, _ = hybrid_exchange_velocity(
        m_coarse.v_dft_exact,
        m_coarse.sigma_x_band,
        exx_fraction=m_coarse.alpha,
        forward_links=m_coarse.links,
        forward_neighbors=m_coarse.neighbors,
        mesh=mesh,
        kgrid=m_coarse.kgrid,
        bvec_cart=m_coarse.bvec_cart,
        nb_logical=2,
    )
    v_hyb, dv_hyb = hybrid_exchange_velocity(
        m.v_dft_exact,
        m.sigma_x_band,
        exx_fraction=m.alpha,
        forward_links=m.links,
        forward_neighbors=m.neighbors,
        mesh=mesh,
        kgrid=m.kgrid,
        bvec_cart=m.bvec_cart,
        nb_logical=2,
    )
    v_hyb_np = np.asarray(v_hyb)
    dv_hyb_np = np.asarray(dv_hyb)

    # 2. Exact SIGN, magnitude, and k-grid convergence verification against analytic v_hyb_exact
    dv_norm = float(np.linalg.norm(m.dv_exact))
    assert dv_norm > 1.0  # non-trivial correction
    rel_err_coarse = (
        float(np.linalg.norm(np.asarray(v_coarse) - m_coarse.v_hyb_exact))
        / float(np.linalg.norm(m_coarse.dv_exact))
    )
    rel_err_plus = float(np.linalg.norm(v_hyb_np - m.v_hyb_exact)) / dv_norm
    rel_err_minus = float(np.linalg.norm((m.v_dft_exact - dv_hyb_np) - m.v_hyb_exact)) / dv_norm
    # Finite-link stencil converges monotonically with k-mesh refinement (12^3 < 6^3 / 4),
    # whereas flipping the sign gives ~200% relative error!
    assert rel_err_plus < 5.0e-3, f"expected <5e-3 on 12^3, got {rel_err_plus:.3e}"
    assert rel_err_plus < rel_err_coarse / 4.0, (
        f"expected >=4x convergence 6^3->12^3: coarse={rel_err_coarse:.3e}, fine={rel_err_plus:.3e}"
    )
    assert rel_err_minus > 1.9, f"flipped-sign check should be ~2.0, got {rel_err_minus:.3e}"

    # Verify BOTH diagonal group velocity and off-diagonal interband velocity independently
    diag_err = float(np.linalg.norm(
        np.diagonal(dv_hyb_np, axis1=-2, axis2=-1) - np.diagonal(m.dv_exact, axis1=-2, axis2=-1)
    )) / float(np.linalg.norm(np.diagonal(m.dv_exact, axis1=-2, axis2=-1)))
    offdiag_err = float(np.linalg.norm(
        dv_hyb_np[:, :, 0, 1] - m.dv_exact[:, :, 0, 1]
    )) / float(np.linalg.norm(m.dv_exact[:, :, 0, 1]))
    assert diag_err < 5.0e-3
    assert offdiag_err < 1.0e-2

    # 3. Exact Hermiticity of both dv_hyb and v_hyb
    dv_herm = float(np.max(np.abs(dv_hyb_np - np.swapaxes(np.conj(dv_hyb_np), -1, -2))))
    v_herm = float(np.max(np.abs(v_hyb_np - np.swapaxes(np.conj(v_hyb_np), -1, -2))))
    assert dv_herm < 1.0e-14
    assert v_herm < 1.0e-14

    # 4. Exact TRS-odd parity v(-k) = -conj(v(k)) (both trace AND elementwise!)
    trs_res = trs_velocity_parity_residual(v_hyb, kgrid=m.kgrid, trs_measured=True)
    assert trs_res["verdict"] == 1.0
    assert trs_res["trace_rel"] < 1.0e-13
    assert trs_res["elementwise_rel"] < 1.0e-13

    # 5. Exact zero correction / no-op when exx_fraction == 0.0
    v_zero, dv_zero = hybrid_exchange_velocity(
        m.v_dft_exact,
        m.sigma_x_band,
        exx_fraction=0.0,
        forward_links=m.links,
        forward_neighbors=m.neighbors,
        mesh=mesh,
        kgrid=m.kgrid,
        bvec_cart=m.bvec_cart,
        nb_logical=2,
    )
    assert dv_zero is None
    np.testing.assert_array_equal(np.asarray(v_zero), m.v_dft_exact)


def test_hybrid_exchange_velocity_q0_head_commutator_enhances_interband_velocity():
    """Verify the pure band-diagonal q=0, G=0 head ``-Delta_0 * f_n`` produces a
    nonzero interband Berry commutator ``-i alpha Delta_0 A_{vc}`` with the
    exact same sign as ``v^DFT_{vc}`` (enhancing ``|v_{vc}|`` as the gap opens)."""
    mesh = _cpu_mesh_1x1()
    m = _synthetic_periodic_hybrid_model(kgrid=(12, 12, 12), alpha=0.25, head_delta_ry=0.8)

    # Pure band-diagonal head operator: Sigma^{x,head} = diag(-head_delta_ry, 0)
    sigma_head_only = np.zeros_like(m.sigma_x_band)
    sigma_head_only[:, 0, 0] = -m.head_delta_ry

    _, dv_head = hybrid_exchange_velocity(
        m.v_dft_exact,
        sigma_head_only,
        exx_fraction=m.alpha,
        forward_links=m.links,
        forward_neighbors=m.neighbors,
        mesh=mesh,
        kgrid=m.kgrid,
        bvec_cart=m.bvec_cart,
        nb_logical=2,
    )
    dv_head_np = np.asarray(dv_head)
    # Off-diagonal commutator matches analytic dv_head_exact with positive overlap!
    rel_err = float(np.linalg.norm(dv_head_np - m.dv_head_exact)) / float(np.linalg.norm(m.dv_head_exact))
    assert rel_err < 1.0e-2
    # Positive alignment with v_dft_exact_{01}: head exchange ENHANCES interband |v_01|
    overlap = float(np.real(np.vdot(m.v_dft_exact[:, :, 0, 1], dv_head_np[:, :, 0, 1])))
    assert overlap > 0.0
    # Diagonal part of D_k(-Delta_0 P_occ) vanishes identically in the continuum limit
    diag_max = float(np.max(np.abs(np.diagonal(dv_head_np, axis1=-2, axis2=-1))))
    assert diag_max < 5.0e-3


def test_hybrid_exchange_velocity_local_gauge_covariance():
    """Applying random k-dependent unitary rotations W(k) to the Bloch basis
    must transform v^hyb covariantly: v^hyb' = W(k)^H v^hyb W(k)."""
    mesh = _cpu_mesh_1x1()
    m = _synthetic_periodic_hybrid_model(kgrid=(6, 6, 6), alpha=0.25, head_delta_ry=0.5)
    nk = m.U.shape[0]

    v_hyb_ref, dv_ref = hybrid_exchange_velocity(
        m.v_dft_exact,
        m.sigma_x_band,
        exx_fraction=m.alpha,
        forward_links=m.links,
        forward_neighbors=m.neighbors,
        mesh=mesh,
        kgrid=m.kgrid,
        bvec_cart=m.bvec_cart,
        nb_logical=2,
    )

    # Random k-dependent 2x2 unitaries W(k)
    rng = np.random.default_rng(20261217)
    raw = rng.standard_normal((nk, 2, 2)) + 1j * rng.standard_normal((nk, 2, 2))
    W = _polar_unitary_np(raw)  # (nk, 2, 2) unitary
    Wh = np.swapaxes(np.conj(W), -1, -2)

    # Transform v_dft, sigma_x, and links covariantly:
    # L_s'(k) = W(k)^H L_s(k) W(k + b_s)
    v_dft_rot = np.einsum("kij,akjl,klm->akim", Wh, m.v_dft_exact, W)
    sigma_x_rot = np.einsum("kij,kjl,klm->kim", Wh, m.sigma_x_band, W)
    links_rot = np.empty_like(m.links)
    for s in range(m.links.shape[0]):
        links_rot[s] = np.einsum("kij,kjl,klm->kim", Wh, m.links[s], W[m.neighbors[:, s]])

    v_hyb_rot, dv_rot = hybrid_exchange_velocity(
        v_dft_rot,
        sigma_x_rot,
        exx_fraction=m.alpha,
        forward_links=links_rot,
        forward_neighbors=m.neighbors,
        mesh=mesh,
        kgrid=m.kgrid,
        bvec_cart=m.bvec_cart,
        nb_logical=2,
    )

    v_expected = np.einsum("kij,akjl,klm->akim", Wh, np.asarray(v_hyb_ref), W)
    dv_expected = np.einsum("kij,akjl,klm->akim", Wh, np.asarray(dv_ref), W)
    np.testing.assert_allclose(np.asarray(v_hyb_rot), v_expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dv_rot), dv_expected, rtol=1e-13, atol=1e-13)


def test_compute_hybrid_head_velocity_pbe_noop_and_missing_sr_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
):
    mesh = _cpu_mesh_1x1()
    meta_stub = SimpleNamespace(b_id_0=0, cell_volume=100.0, nk_tot=8, sys_dim=3)
    cfg_stub = SimpleNamespace(paths=SimpleNamespace(parallel_transport_file="", onebody_file=""))

    # PBE (exx_fraction=0): exact no-op returning (None, None, hyb) with zero warnings
    wfn_pbe = _write_stub_wfn_h5(
        tmp_path / "WFN_pbe.h5",
        stamp_hybrid=True,
        dft_functional="PBE",
        exx_fraction=0.0,
        screening_parameter=0.0,
    )
    w_pbe = SimpleNamespace(filepath=str(wfn_pbe))
    with caplog.at_level(logging.WARNING):
        v_hyb, dv_hyb, hyb = compute_hybrid_head_velocity(
            wfns=None, V_q_bare=None, V_q_hyb_sr=None,
            wfn=w_pbe, sym=None, meta=meta_stub, mesh=mesh,
            config=cfg_stub, input_dir=str(tmp_path),
        )
    assert v_hyb is None
    assert dv_hyb is None
    assert hyb.is_hybrid is False

    # HSE06 with pt_source present but V_q_hyb_sr=None: warns loudly and falls back cleanly
    wfn_hse = _write_stub_wfn_h5(
        tmp_path / "WFN_hse.h5",
        stamp_hybrid=True,
        dft_functional="HSE",
        exx_fraction=0.25,
        screening_parameter=0.106,
    )
    w_hse = SimpleNamespace(filepath=str(wfn_hse), kgrid=np.asarray([4, 4, 4]))
    pt_stub = SimpleNamespace(
        forward_links=np.zeros((1, 8, 2, 2), dtype=np.complex128),
        forward_neighbors=np.zeros((8, 1), dtype=np.int64),
        nb_links=2,
        nb_logical=2,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        v_hyb2, dv_hyb2, hyb2 = compute_hybrid_head_velocity(
            wfns=None, V_q_bare=None, V_q_hyb_sr=None,
            wfn=w_hse, sym=None, meta=meta_stub, mesh=mesh,
            config=cfg_stub, input_dir=str(tmp_path),
            pt_source=pt_stub,
        )
    assert v_hyb2 is None
    assert dv_hyb2 is None
    assert hyb2.is_range_separated is True
    assert any("V_q_hyb_sr" in rec.message for rec in caplog.records)

