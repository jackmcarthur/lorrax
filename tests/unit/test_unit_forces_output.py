"""Unit tests for Lane 8C: ``forces.h5`` Schema v1, 92-col report cards, ``ForceSession``,
multi-state INI/TOML/HDF5 config, ``MeanField.force(..., return_parts=True)``, CG residual stats,
tail-group ``whole=False`` routing, and bare-config ``restart_state`` probe.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402
from common.units import BOHR_TO_ANG, RYD_TO_EV  # noqa: E402
from file_io import (  # noqa: E402
    FORCES_H5_FILENAME,
    merge_forces_h5,
    read_forces_h5,
    write_forces_h5,
)
from file_io.commit_state import read_commit_state, set_commit_state  # noqa: E402
from file_io.forces_output import (  # noqa: E402
    FORCES_SCHEMA_VERSION,
    RY_PER_BOHR_TO_EV_PER_ANG,
    ForceRunMetadata,
    ForceStateRecord,
    ForceSystem,
    compute_force_diagnostics,
    format_forces_state_card,
    sanitize_state_name,
    system_basis_fingerprint,
)

FIXTURES = Path(__file__).resolve().parents[1] / "hsuite"


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


def _sample_system(nat: int = 4) -> ForceSystem:
    cell = np.array([[10.2, 0.0, 0.0], [0.0, 10.2, 0.0], [0.0, 0.0, 10.2]], dtype=np.float64)
    rng = np.random.default_rng(801 + nat)
    pos = rng.uniform(0.0, 1.0, size=(nat, 3))
    z = np.array([14 if i % 2 == 0 else 8 for i in range(nat)], dtype=np.int32)
    return ForceSystem(
        cell_bohr=cell,
        atom_positions_crys=pos,
        atom_z=z,
        sys_dim=3,
        nspin=1,
        nspinor=1,
        g_s=2.0,
        ntran=1,
        trs_holds=True,
        alat_bohr=10.2,
    )


def _sample_meta(n_q: int = 4) -> ForceRunMetadata:
    return ForceRunMetadata(
        n_k=8,
        n_q=n_q,
        n_occ=4,
        n_stored=32,
        n_mu=128,
        n_nu=10,
        n_tau=12,
        kgrid=(2, 2, 2),
        fft_grid=(12, 12, 12),
        force_frequencies_requested=0,
        head_correction="full",
        gap_ry=0.12,
        vbm_ry=0.35,
        stored_band_edge_ev=56.4,
        frequency_error=4.0e-4,
        time_fit_error=6.0e-4,
        sigma_regularization_ev=0.25,
        nlcc=True,
        level_shift="",
        energy_pseudo_dir="",
        start_potential_active=False,
        wfn_file="WFN.h5",
        centroids_file="interp_points.dat",
        host_gb_per_rank=0.42,
        q_ids=np.arange(n_q, dtype=np.int64),
        q_weights=np.full(n_q, 1.0 / n_q, dtype=np.float64),
        q_is_real=np.array([i == 0 for i in range(n_q)], dtype=bool),
        nu_ry=np.linspace(0.05, 5.0, 10),
        nu_weights_ry=np.full(10, 0.1),
        tau_ry_inv=np.geomspace(0.05, 20.0, 12),
        edge_ry=4.2,
        tail_kept_mask=np.array([True, True, False, True][:n_q], dtype=bool),
        band_tail_receipt={"orbital_remainder_ry": 0.08, "sphere_rank": 16},
        timings_s={"orbital tables": 1.25, "determinants": 3.4},
        git_sha="deadbeef0",
        lorrax_version="1.0.0-test",
        timestamp_utc="2026-12-30T12:00:00Z",
    )


def _zero_sum_force(seed: int, nat: int = 4, scale: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = rng.normal(scale=scale, size=(nat, 3))
    f -= f.mean(axis=0, keepdims=True)
    return f


# ---------------------------------------------------------------------------
# 1. Schema v1 round-trip, additive closure, sign/unit, non-finite & name gates
# ---------------------------------------------------------------------------

def test_forces_h5_schema_v1_round_trip_and_identities(tmp_path, cpu_mesh_2x2):
    system = _sample_system(nat=4)
    meta = _sample_meta(n_q=4)

    f_ex = _zero_sum_force(1, 4, 0.03)
    f_corr = _zero_sum_force(2, 4, 0.02)
    f_rpa = f_ex + f_corr
    f_loc = _zero_sum_force(3, 4, 0.025)
    f_nl = f_rpa - f_loc
    f_nlexp = 0.2 * f_nl

    rec_rpa = ForceStateRecord(
        name="rpa",
        kind="rpa",
        total_force_ry_bohr=f_rpa,
        description="RPA ground state",
        includes_dft_forces=False,
        includes_ground_state=True,
        symmetrized=True,
        head_included=True,
        components_ry_bohr={
            "exchange_minus_xc": f_ex,
            "rpa_correlation": f_corr,
            "local_ionic_nlcc": f_loc,
            "nonlocal": f_nl,
            "nonlocal_explicit": f_nlexp,
        },
        decomposition_identities=(
            "total_force == exchange_minus_xc + rpa_correlation",
            "total_force == local_ionic_nlcc + nonlocal",
        ),
        energies_ry={"e_c": -0.85, "e_x": -1.42, "e_total": -2.27, "cell": -0.04},
        diagnostics={
            "cg_response_steps": 14,
            "cg_response_residual": 3.2e-7,
            "cg_border_steps": 7,
            "cg_border_residual": 5.1e-7,
            "closure_error": 1.4e-8,
            "wall_s": 12.5,
        },
    )
    f_ex1 = _zero_sum_force(4, 4, 0.015)
    rec_ex1 = ForceStateRecord(
        name="exciton_1",
        kind="exciton",
        total_force_ry_bohr=f_ex1,
        description="exciton 1",
        components_ry_bohr={"local_ionic_nlcc": 0.6 * f_ex1, "nonlocal": 0.4 * f_ex1},
        decomposition_identities=("total_force == local_ionic_nlcc + nonlocal",),
        energies_ry={"total": 0.21, "bse_omega": 0.209},
        attrs={"exciton_weights": np.array([1.0]), "density_state": 1, "has_kernel": True},
        diagnostics={"cg_response_steps": 11, "cg_above_steps": 6, "wall_s": 9.3},
    )
    f_car = _zero_sum_force(5, 4, 0.01)
    rec_car = ForceStateRecord(
        name="carriers",
        kind="carriers",
        total_force_ry_bohr=f_car,
        description="carrier weights",
        energies_ry={"total": 0.18},
    )

    h5_path = tmp_path / FORCES_H5_FILENAME
    out_p = write_forces_h5(h5_path, system, meta, [rec_rpa, rec_ex1, rec_car], mesh=cpu_mesh_2x2)
    assert out_p == h5_path
    assert read_commit_state(h5_path) == 1

    # Round-trip both single-rank (mesh=None) and rank-0 broadcast (mesh=cpu_mesh_2x2)
    for m_arg in (None, cpu_mesh_2x2):
        data = read_forces_h5(h5_path, mesh=m_arg)
        assert data["schema_name"] == "lorrax.forces"
        assert data["schema_version"] == FORCES_SCHEMA_VERSION
        assert data["attrs"]["sign_convention"] == "force = -dE/dR"
        assert data["attrs"]["force_units_canonical"] == "Ry/bohr"
        assert len(data["attrs"]["system_basis_fingerprint"]) == 64
        assert data["attrs"]["state_names"] == ["rpa", "exciton_1", "carriers"]

        # /system identities
        sys_d = data["system"]
        assert sys_d["attrs"]["nat"] == 4
        assert sys_d["atom_symbols"] == ["Si", "O", "Si", "O"]
        np.testing.assert_allclose(sys_d["cell_ang"], sys_d["cell_bohr"] * BOHR_TO_ANG, rtol=1e-14)
        np.testing.assert_allclose(sys_d["cell_bohr"] @ sys_d["recip_bohr_inv"].T, 2.0 * np.pi * np.eye(3), atol=1e-13)
        np.testing.assert_allclose(sys_d["atom_positions_bohr"], sys_d["atom_positions_crys"] @ sys_d["cell_bohr"], rtol=1e-14)
        np.testing.assert_allclose(sys_d["atom_positions_ang"], sys_d["atom_positions_bohr"] * BOHR_TO_ANG, rtol=1e-14)

        # /calculation + band_tail mask + timings
        calc_d = data["calculation"]
        assert calc_d["attrs"]["n_stored"] == 32 and calc_d["attrs"]["n_mu"] == 128
        bt_d = calc_d["band_tail"]
        np.testing.assert_array_equal(bt_d["tail_kept_mask"], np.array([True, True, False, True]))
        assert bt_d["attrs"]["n_q_tail_kept"] == 3
        assert bt_d["attrs"]["n_q_tail_dropped"] == 1
        assert calc_d["timings_s"]["determinants"] == pytest.approx(3.4)

        # /states additive closure and unit conversion
        rpa_s = data["states"]["rpa"]
        np.testing.assert_allclose(rpa_s["total_force"], f_rpa, atol=1e-15)
        np.testing.assert_allclose(rpa_s["total_force_ev_a"], f_rpa * RY_PER_BOHR_TO_EV_PER_ANG, atol=1e-14)
        np.testing.assert_allclose(
            rpa_s["components"]["exchange_minus_xc"] + rpa_s["components"]["rpa_correlation"],
            rpa_s["total_force"], atol=1e-15,
        )
        np.testing.assert_allclose(
            rpa_s["components"]["local_ionic_nlcc"] + rpa_s["components"]["nonlocal"],
            rpa_s["total_force"], atol=1e-15,
        )
        assert rpa_s["energies"]["e_c_ev"] == pytest.approx(-0.85 * RYD_TO_EV)
        assert rpa_s["diagnostics"]["cg_response_steps"] == 14
        assert rpa_s["diagnostics"]["cg_response_residual"] == pytest.approx(3.2e-7)
        assert "asr_exchange_rel_rms_pct" in rpa_s["diagnostics"]
        assert "asr_correlation_rel_rms_pct" in rpa_s["diagnostics"]
        assert set(data["states"]) == {"rpa", "exciton_1", "carriers"}
        np.testing.assert_allclose(data["states"]["exciton_1"]["attrs"]["exciton_weights"], [1.0])


def test_forces_h5_refusals_nonfinite_names_uncommitted_atomic_and_merge(tmp_path, monkeypatch):
    system = _sample_system(nat=4)
    meta = _sample_meta(n_q=4)
    f1 = _zero_sum_force(10, 4)
    f2 = _zero_sum_force(11, 4)
    rec_rpa = ForceStateRecord(name="rpa", kind="rpa", total_force_ry_bohr=f1)
    rec_ex1 = ForceStateRecord(name="exciton_1", kind="exciton", total_force_ry_bohr=f2)

    # 1. State name gates
    assert sanitize_state_name("ex_1.a-b") == "ex_1.a-b"
    assert sanitize_state_name("rpa", allow_rpa=True) == "rpa"
    for bad in ("", "   ", "bad name", "a/b", "..", "rpa"):
        with pytest.raises(ValueError, match="GATE forces_state_name"):
            sanitize_state_name(bad, allow_rpa=False)
    with pytest.raises(ValueError, match="GATE forces_state_name"):
        sanitize_state_name("exciton_1", existing=("exciton_1",))

    # 2. Non-finite refusal (force, component, energy)
    bad_f = f1.copy()
    bad_f[0, 1] = np.nan
    with pytest.raises(ValueError, match="GATE forces_nonfinite"):
        write_forces_h5(tmp_path / "nan.h5", system, meta, [ForceStateRecord(name="rpa", kind="rpa", total_force_ry_bohr=bad_f)])
    with pytest.raises(ValueError, match="GATE forces_nonfinite"):
        write_forces_h5(
            tmp_path / "inf_e.h5", system, meta,
            [ForceStateRecord(name="rpa", kind="rpa", total_force_ry_bohr=f1, energies_ry={"e_c": np.inf})],
        )

    # 3. Atomic crash safety: previous file stays intact if staging write fails
    p = tmp_path / "forces.h5"
    write_forces_h5(p, system, meta, [rec_rpa])
    before_bytes = p.read_bytes()
    import file_io.commit_state as cs
    orig_create = cs.create_aligned_h5

    def _boom_create(*a, **kw):
        raise OSError("simulated disk full during staging")

    with monkeypatch.context() as mp:
        mp.setattr(cs, "create_aligned_h5", _boom_create)
        with pytest.raises(RuntimeError, match="simulated disk full"):
            write_forces_h5(p, system, meta, [rec_ex1])
    assert p.read_bytes() == before_bytes
    assert list(tmp_path.glob("*.tmp*")) == []
    assert orig_create is cs.create_aligned_h5

    # 4. Uncommitted file refusal (GATE io_global_commit)
    bad_commit = tmp_path / "uncommitted.h5"
    write_forces_h5(bad_commit, system, meta, [rec_rpa])
    with h5py.File(bad_commit, "r+") as h5:
        set_commit_state(h5, False)
    assert read_commit_state(bad_commit) == 0
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        read_forces_h5(bad_commit)
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        write_forces_h5(bad_commit, system, meta, [rec_ex1], mode="merge")

    # 5. mode="merge" + merge_forces_h5 + GATE forces_h5_mismatch
    write_forces_h5(p, system, meta, [rec_ex1], mode="merge")
    merged = read_forces_h5(p)
    assert merged["attrs"]["state_names"] == ["rpa", "exciton_1"]
    np.testing.assert_allclose(merged["states"]["rpa"]["total_force"], f1, atol=1e-15)
    np.testing.assert_allclose(merged["states"]["exciton_1"]["total_force"], f2, atol=1e-15)

    # Incompatible fingerprint refuses both mode="merge" and merge_forces_h5
    meta_diff = replace(meta, n_stored=meta.n_stored + 4)
    assert system_basis_fingerprint(system, meta_diff) != system_basis_fingerprint(system, meta)
    with pytest.raises(ValueError, match="GATE forces_h5_mismatch"):
        write_forces_h5(p, system, meta_diff, [rec_ex1], mode="merge")

    p_a = tmp_path / "part_a.h5"
    p_b = tmp_path / "part_b.h5"
    p_bad = tmp_path / "part_bad.h5"
    p_out = tmp_path / "merged.h5"
    write_forces_h5(p_a, system, meta, [rec_rpa])
    write_forces_h5(p_b, system, meta, [rec_ex1])
    write_forces_h5(p_bad, system, meta_diff, [rec_ex1])
    merge_forces_h5(p_out, [p_a, p_b])
    d_m = read_forces_h5(p_out)
    assert set(d_m["states"]) == {"rpa", "exciton_1"}
    assert read_commit_state(p_out) == 1
    with pytest.raises(ValueError, match="GATE forces_h5_mismatch"):
        merge_forces_h5(tmp_path / "merged_fail.h5", [p_a, p_bad])


# ---------------------------------------------------------------------------
# 2. ASR diagnostics, CG stats residuals, and MeanField.force(return_parts=True)
# ---------------------------------------------------------------------------

def test_asr_diagnostics_and_cg_stats_residual_accuracy(cpu_mesh_2x2):
    from gw.forces import meanfield, planewaves as pw

    f = np.array([[0.10, -0.05, 0.02], [-0.08, 0.06, -0.01], [-0.01, -0.02, -0.01]], dtype=np.float64)
    diag = compute_force_diagnostics(f)
    net = f.sum(axis=0)
    rms = float(np.sqrt(np.mean(f ** 2)))
    np.testing.assert_allclose(diag["net_force_ry_bohr"], net, atol=1e-15)
    np.testing.assert_allclose(diag["net_force_ev_a"], net * RY_PER_BOHR_TO_EV_PER_ANG, atol=1e-14)
    assert diag["asr_sqrt_n_rel_rms_pct"] == pytest.approx(100.0 * float(np.sqrt(np.mean(net ** 2) / 3.0)) / rms)
    assert diag["asr_per_atom_max_ev_a"] == pytest.approx(float(np.max(np.abs(net))) / 3.0 * RY_PER_BOHR_TO_EV_PER_ANG)

    # CG stats residual matches explicit ||b - A x|| / ||b||
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(802)
    raw = rng.normal(size=(1, 4, 6)) + 1j * rng.normal(size=(1, 4, 6))
    diag_op = jnp.asarray(np.linspace(1.5, 4.0, 6))[None, None, :]
    rhs = jax.device_put(jnp.asarray(raw), NamedSharding(mesh, pw.ROWS))
    stats: dict = {}
    x, steps = meanfield.conjugate_gradients(
        lambda v: v * diag_op, rhs, lambda v: v / diag_op, mesh, what="test diag", tol=1e-9, stats=stats,
    )
    assert steps >= 1 and stats["steps"] == steps
    res_true = float(np.linalg.norm(np.asarray(rhs - x * diag_op)) / np.linalg.norm(np.asarray(rhs)))
    assert stats["final_rel_residual"] == pytest.approx(res_true, rel=1e-6, abs=1e-13)
    assert stats["final_rel_residual"] <= 1e-9


@pytest.mark.parametrize("symmetrize", [False, True])
def test_meanfield_force_return_parts_additive_closure_zero_extra_ionic_calls(tmp_path, monkeypatch, symmetrize):
    """MeanField.force(..., return_parts=True) matches plain force < 1e-15, closes additively,
    and calls ionic_gradient only ONCE."""
    import psp.ionic_gspace as ionic_gspace
    import psp.vnl_ops as vnl_ops
    from gw.forces.meanfield import MeanField, Slope
    from gw.forces.planewaves import Orbitals, ROWS

    mesh = Mesh(np.array(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    n_at, grid = 2, (4, 4, 4)
    n_r = int(np.prod(grid))
    rng = np.random.default_rng(803 + int(symmetrize))

    swap_xy = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    wfn = NS(
        ntran=(2 if symmetrize else 1),
        atom_types=np.array([14, 14], dtype=np.int32),
        atom_crys=np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64),
    )
    sym = NS(
        cartesian_action=lambda idxs, axial=False, time_odd=False: np.stack([np.eye(3), swap_xy], axis=0),
    )
    orb_rows = jax.device_put(jnp.zeros((1, 2, 4), dtype=jnp.complex128), NamedSharding(mesh, ROWS))
    occ = Orbitals(orb_rows, None, np.zeros((1, 2)), 0, 2, None)

    mf = object.__new__(MeanField)
    mf.prep = NS(wfn=wfn, sym=sym, receipt={}, levels=NS(top_ry=0.0))
    mf.mesh = mesh
    mf.grid = grid
    mf.occupied = occ
    mf.species = []
    mf.slab = False
    mf.other = None
    mf.nlcc = False
    mf.setup = NS(atom_tau=wfn.atom_crys, atom_z=np.array([14, 14], dtype=np.int32))
    mf.g = jnp.zeros((1, 4, 3), dtype=jnp.int32)
    mf.k_crys = jnp.zeros((1, 3), dtype=np.float64)
    mf.live = jnp.ones((1, 4), dtype=bool)
    mf.vnl_pack = None
    mf._z_dense_cache = None
    mf._dense_z_cap_bytes = None
    mf._vnl_stage_plan = (None, False, 1 << 20)
    mf.density = lambda _o, _c: np.zeros(n_r)
    mf.relax = lambda rhs, local, xc, *, stats=None: (
        (stats.update(steps=3, final_rel_residual=1e-8) if stats is not None else None) or jnp.zeros_like(orb_rows)
    )
    mf.kernel = lambda _w, _g=None: (np.zeros(grid), np.zeros(grid))
    mf.rest = lambda: None

    fake_ionic = rng.normal(scale=0.1, size=(n_at, 3))
    fake_vnl_orb = rng.normal(scale=0.05, size=(n_at, 3))
    fake_proj_exp = rng.normal(scale=0.03, size=(n_at, 3))

    ionic_calls = [0]

    def _spy_ionic(*_a, **_kw):
        ionic_calls[0] += 1
        return fake_ionic.copy()

    def _fake_vnl_prog(*_a, **_kw):
        return lambda *_args: jnp.asarray(fake_vnl_orb)

    import symmetry_maps
    with monkeypatch.context() as mp:
        mp.setattr(ionic_gspace, "ionic_gradient", _spy_ionic)
        mp.setattr(vnl_ops, "vnl_projector_gradient_streamed_program", _fake_vnl_prog)
        mp.setattr(
            symmetry_maps, "build_wyckoff_atom_orbits",
            lambda *_a, **_k: NS(atom_map=np.array([[0, 1], [0, 1]], dtype=np.int32)),
        )
        slope = Slope(local=np.zeros(n_r), projector=fake_proj_exp.copy())
        grad_plain = mf.force(slope, symmetrize=symmetrize, return_parts=False)
        ionic_calls[0] = 0
        cg_stats: dict = {}
        grad_with, parts = mf.force(slope, symmetrize=symmetrize, return_parts=True, stats=cg_stats)

    assert ionic_calls[0] == 1, f"expected 1 ionic_gradient call, got {ionic_calls[0]}"
    assert cg_stats["steps"] == 3 and cg_stats["final_rel_residual"] == pytest.approx(1e-8)
    np.testing.assert_allclose(grad_with, grad_plain, atol=1e-15)
    np.testing.assert_allclose(parts["local_ionic_nlcc"] + parts["nonlocal"], grad_with, atol=1e-14)
    if not symmetrize:
        np.testing.assert_allclose(parts["nonlocal_explicit"], fake_proj_exp, atol=1e-15)
        np.testing.assert_allclose(parts["nonlocal"], fake_proj_exp + fake_vnl_orb, atol=1e-15)


# ---------------------------------------------------------------------------
# 3. 92-col report card formatting (ASCII + ·/†, n_at <= 32 vs n_at = 64)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nat", [6, 64])
def test_format_forces_state_card_width_ascii_and_truncation(nat):
    from common.report_blocks import WIDTH, milestone_card

    system = _sample_system(nat=nat)
    meta = _sample_meta(n_q=4)
    f_ex = _zero_sum_force(20 + nat, nat, 0.04)
    f_corr = _zero_sum_force(30 + nat, nat, 0.02)
    f_tot = f_ex + f_corr
    rec = ForceStateRecord(
        name="rpa",
        kind="rpa",
        total_force_ry_bohr=f_tot,
        symmetrized=True,
        head_included=True,
        components_ry_bohr={
            "exchange_minus_xc": f_ex,
            "rpa_correlation": f_corr,
            "local_ionic_nlcc": 0.7 * f_tot,
            "nonlocal": 0.3 * f_tot,
        },
        energies_ry={"e_c": -0.5, "e_x": -1.2, "e_total": -1.7},
        diagnostics={"cg_response_steps": 12, "cg_response_residual": 2.4e-7, "cg_border_steps": 5},
    )
    title, details, raw_lines = format_forces_state_card("rpa", rec, system, meta)
    rendered = milestone_card(title, elapsed_s=18.4, details=details, raw_lines=raw_lines, clock="12:34:56")
    for line in rendered:
        assert len(line) <= WIDTH, f"line exceeds {WIDTH} cols ({len(line)}): {line!r}"
        for ch in line:
            assert ord(ch) < 128 or ch in ("·", "†"), f"unexpected non-ASCII char {ch!r} in {line!r}"
    joined = "\n".join(rendered)
    assert "†" in joined and "·" in joined
    if nat <= 32:
        assert "Top 16 of" not in joined
        # Every atom index 1..nat appears
        assert f"  {nat} " in joined or f" {nat} " in joined
    else:
        assert "Top 16 of 64 atoms by |F|; full table in forces.h5 (/states/rpa)" in joined


# ---------------------------------------------------------------------------
# 4. Multi-state INI / TOML config parsing and /states/<label>/density specs
# ---------------------------------------------------------------------------

def test_multistate_ini_toml_config_and_states_h5_specs(tmp_path):
    from gw.forces.driver import resolve_state_specs
    from gw.gw_config import LorraxConfig

    # INI comma-separated files & states + range syntax
    ini = tmp_path / "gw.in"
    ini.write_text(
        "[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\nnumber_bands = 20\nnval = 4\nncond = 4\n"
        "compute_mode = tangential\nw_band_tail = true\n"
        "gw_density_file = a.h5, b.h5\ngw_density_state = 1-3\n"
    )
    cfg_ini = LorraxConfig.from_input_file(
        str(ini), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None,
    )
    assert cfg_ini.forces.density_files == ("a.h5", "b.h5")
    assert cfg_ini.forces.density_states == (1, 2, 3)
    assert cfg_ini.forces.density_state == 1

    # TOML lists
    toml_p = tmp_path / "lorrax.in"
    toml_p.write_text(
        "[system]\ncoulomb_truncation = \"none\"\nwfn_file = \"WFN.h5\"\n"
        "[gw]\ncalculation = \"g0w0\"\nfrequency_dependence = \"tangential\"\n"
        "number_bands = 20\nnval = 4\nncond = 4\nw_band_tail = true\n"
        "gw_density_file = [\"ex1.h5\", \"ex2.h5\"]\ngw_density_state = [2, 4, 5]\n"
    )
    cfg_toml = LorraxConfig.from_input_file(
        str(toml_p), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None,
    )
    assert cfg_toml.forces.density_files == ("ex1.h5", "ex2.h5")
    assert cfg_toml.forces.density_states == (2, 4, 5)
    assert cfg_toml.forces.density_state == 2

    # Negative controls: 0 in state list, reversed range, boolean in TOML list
    for bad_state in ("1, 0, 2", "3-1", "abc"):
        ini_bad = tmp_path / "bad.in"
        ini_bad.write_text(
            "[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\nnumber_bands = 20\nnval = 4\nncond = 4\n"
            f"compute_mode = tangential\nw_band_tail = true\ngw_density_file = a.h5\ngw_density_state = {bad_state}\n"
        )
        with pytest.raises(ValueError, match="GATE forces_values"):
            LorraxConfig.from_input_file(
                str(ini_bad), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None,
            )

    toml_bad = tmp_path / "bad.toml"
    toml_bad.write_text(
        "[system]\ncoulomb_truncation = \"none\"\nwfn_file = \"WFN.h5\"\n"
        "[gw]\ncalculation = \"g0w0\"\nfrequency_dependence = \"tangential\"\n"
        "number_bands = 20\nnval = 4\nncond = 4\nw_band_tail = true\n"
        "gw_density_file = \"a.h5\"\ngw_density_state = [true]\n"
    )
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        LorraxConfig.from_input_file(
            str(toml_bad), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None,
        )

    # /states/<label>/density HDF5 resolution + negative control GATE forces_state_name
    multi_h5 = tmp_path / "multi_states.h5"
    kpts = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    p_a = np.array([[-1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    p_b = np.array([[-1.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    with h5py.File(multi_h5, "w") as h5:
        h5["kpts"] = kpts
        g = h5.create_group("states")
        g.create_group("s1")["density"] = p_a
        g.create_group("s2")["density"] = p_b

    wfn_stub = NS(kvecs=lambda k="full_bz": kpts, ntran=1)
    sym_stub = NS(nk_tot=1, q_irr_full_idx=np.array([0]))
    meta_stub = NS(b_id_3=4, b_id_4=4)
    e_stub = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float64)
    f_stub = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    wfns_stub = NS(enk=e_stub, occ=f_stub, slices=NS(b4_logical=4, b0=0, b4=4))
    cfg_stub = NS(
        input_dir=str(tmp_path),
        forces=NS(rpa=False, density_file="multi_states.h5", density_files=("multi_states.h5",),
                  density_state=1, density_states=(1,)),
    )
    import gw._bank_quadrature as bq
    orig_rw = bq.response_weights
    try:
        bq.response_weights = lambda _wfns, _meta: (e_stub, f_stub, None, None, {"band_stop": 4})
        specs = resolve_state_specs(cfg_stub, wfns_stub, wfn_stub, meta_stub, sym_stub, mesh_xy=None)
        assert [s.name for s in specs] == ["s1", "s2"]
        np.testing.assert_allclose(specs[0].carriers, p_a)
        np.testing.assert_allclose(specs[1].carriers, p_b)

        # Reserved "rpa" inside /states/<label> refuses with GATE forces_state_name
        bad_h5 = tmp_path / "bad_states.h5"
        with h5py.File(bad_h5, "w") as h5:
            h5["kpts"] = kpts
            h5.create_group("states").create_group("rpa")["density"] = p_a
        cfg_bad = NS(
            input_dir=str(tmp_path),
            forces=NS(rpa=False, density_file="bad_states.h5", density_files=("bad_states.h5",),
                      density_state=1, density_states=(1,)),
        )
        with pytest.raises(ValueError, match="GATE forces_state_name"):
            resolve_state_specs(cfg_bad, wfns_stub, wfn_stub, meta_stub, sym_stub, mesh_xy=None)
    finally:
        bq.response_weights = orig_rw


# ---------------------------------------------------------------------------
# 5. Multi-state ForceSession parity (< 1e-12 Ry/bohr) on synthetic CPU crystal
# ---------------------------------------------------------------------------

def test_force_session_multistate_parity_and_amortization_on_synthetic_crystal(
    tmp_path, cpu_mesh_2x2, monkeypatch,
):
    """Multi-state ForceSession([state_A, state_B]) matches two independent single-state runs
    to < 1e-12 Ry/bohr on a real exact-eigenstate CPU crystal, builds Preparation/Workspace ONCE,
    and writes a valid Schema v1 forces.h5."""
    from tests.unit.test_unit_band_tail_forces_handoff import (
        _build_exact_insulator_bundle,
        _make_config,
        _patch_local_dft_for_exact_bundle,
    )
    import psp.ionic_gspace as ionic_gspace
    import psp.vnl_ops as vnl_ops
    from gw.forces import driver as forces_driver, energies as forces_energies, meanfield as mf_mod
    from gw.forces import preparation as forces_prep
    from gw.forces.driver import ForceSession, ForceStateSpec

    mesh = cpu_mesh_2x2
    fx = _build_exact_insulator_bundle(
        mesh, kgrid=(1, 1, 1), grid=(6, 6, 6), n_mu=8, n_occ=1, nb_sigma=4, n_stored=10, seed=20261230,
    )
    # Give _ExactWfn two synthetic Si atoms + gvecs/ngk_valid so ForceSystem & StoredBands run cleanly.
    fx.wfn.atom_types = np.array([14, 14], dtype=np.int32)
    fx.wfn.atom_crys = np.array([[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]], dtype=np.float64)
    fx.wfn.gvecs = lambda k="full_bz": np.broadcast_to(
        fx.wfn._g_int[None, :, :], (fx.wfn.nkpts, *fx.wfn._g_int.shape),
    ).copy()
    fx.wfn.ngk_valid = lambda k="full_bz": np.full(fx.wfn.nkpts, fx.wfn._g_int.shape[0], dtype=np.int32)
    fx.wfn.load = lambda bands, k="full_bz", **_kw: fx.wfn._coeff[:, slice(*bands)]
    packed = np.asarray(
        fx.wfns.green_parent.plan.layout.axis.pack_host(np.arange(fx.n_mu)[None], axis=1)
    )[0]
    fx.meta.mu_basis.packed_indices = fx.meta.mu_basis.canonical_indices[packed]
    _patch_local_dft_for_exact_bundle(monkeypatch, fx.v_scf)

    cfg = _make_config(sigma_band_tail=False, rpa_forces=False, forces_only=True)
    cfg.input_dir = str(tmp_path)
    cfg.nlcc = False
    cfg.level_shift = ""
    cfg.forces.frequencies = 6
    cfg.forces.density_files = ()
    cfg.forces.density_states = ()
    # Build deterministic linear mock for MeanField (exact local crystal has 0 real UPF projectors;
    # deterministic linear functional of slope.local + slope.rhs + slope.xc + slope.pairs exercises
    # real Preparation, Workspace, _screen, carrier_energy, update_carriers, and ForceSession end-to-end!).
    n_r = int(np.prod(fx.wfn.fft_grid))
    rng_w = np.random.default_rng(804)
    w_loc = rng_w.normal(size=(2, 3, n_r))
    w_xc = rng_w.normal(size=(2, 3, n_r))

    class _ExactLinearField:
        other = None

        def __init__(self, prep, stored):
            self.prep, self.stored, self.mesh = prep, stored, prep.mesh
            self.setup = NS(atom_tau=fx.wfn.atom_crys, atom_z=fx.wfn.atom_types, total_R=1)
            self.grid = prep.crystal.grid
            self.plan = None
            self.index = None
            self.k_crys = None
            self._partner = None
            self.short_waves = jnp.ones((1, 1, 1))
            self.ground = (np.ones(n_r, dtype=np.float64) / float(n_r),)
            self.volume_element = float(fx.wfn.cell_volume) / float(n_r)
            self.missing = np.zeros(n_r, dtype=np.float64)
            self.nlcc = False

        def v_xc(self):
            return np.zeros(n_r, dtype=np.float64)

        def replaced(self):
            return np.zeros(n_r, dtype=np.float64)

        def on(self, v, orbitals):
            return jnp.zeros_like(orbitals.rows)

        def density(self, orbitals, chi):
            # Deterministic real-space projection of <orbitals | chi>
            dot_v = float(np.real(np.vdot(np.asarray(orbitals.rows), np.asarray(chi))))
            out = np.zeros(n_r, dtype=np.float64)
            out[0] = dot_v
            return out

        def shifted(self, x, orbitals, **_kw):
            return x * 2.0

        def rest(self):
            pass

        def release(self):
            pass

        def force(self, slope, *, symmetrize=True, return_parts=False, stats=None):
            loc = np.zeros(n_r) + slope.local
            for orb, chi in slope.pairs:
                loc = loc + self.density(orb, chi)
            xc = np.zeros(n_r) + slope.xc
            rhs_val = float(np.real(np.vdot(np.asarray(slope.rhs), np.asarray(slope.rhs)))) if slope.rhs is not None else 0.0
            g_loc = np.einsum("acr,r->ac", w_loc, loc) + np.einsum("acr,r->ac", w_xc, xc)
            g_nl = np.full((2, 3), 1e-3 * rhs_val, dtype=np.float64) + np.asarray(slope.projector)
            g_tot = g_loc + g_nl
            if stats is not None:
                stats["steps"] = 2
                stats["final_rel_residual"] = 1.0e-8
            self.prep.receipt.setdefault("response_steps", []).append(2)
            self.prep.receipt.setdefault("response_residuals", []).append(1.0e-8)
            if return_parts:
                return g_tot, {"local_ionic_nlcc": g_loc, "nonlocal": g_nl, "nonlocal_explicit": np.zeros((2, 3))}
            return g_tot

    class _StubClosure:
        def __init__(self, prep, setup, spheres, *, field=None):
            self.prep = prep

        def __call__(self, pulls, row, orbitals, weight):
            # Pull exact closure moments so update_carriers changes closure[4..7] and enters the force!
            acc = 0.0
            for rows_g in self.prep.groups:
                for k in range(4):
                    s_k = np.asarray(pulls.get(row + k, rows_g))
                    m_k = np.asarray(self.prep.closure.get(row + k, rows_g))
                    acc += float(np.real(np.sum(np.conj(s_k) * m_k)))
            loc = np.zeros(n_r, dtype=np.float64)
            loc[1] = acc
            opened = jnp.zeros_like(orbitals.rows)
            slope = jnp.zeros_like(orbitals.rows)
            self.prep.receipt.setdefault("closure_error", []).append(0.0)
            return opened, slope, loc, np.zeros((2, 3), dtype=np.float64)

        def release(self):
            pass

    # Two distinct carrier states (different empty bands 1 vs 2)
    p_a = np.zeros((1, 4), dtype=np.float64)
    p_a[0, 0], p_a[0, 1] = -1.0, 1.0
    p_b = np.zeros((1, 4), dtype=np.float64)
    p_b[0, 0], p_b[0, 2] = -1.0, 1.0

    spec_a = ForceStateSpec(name="state_A", carriers=p_a, kind="carriers", description="A", source_file="a.h5")
    spec_b = ForceStateSpec(name="state_B", carriers=p_b, kind="carriers", description="B", source_file="b.h5")

    with monkeypatch.context() as mp:
        mp.setattr(forces_energies, "MeanField", _ExactLinearField)
        mp.setattr(forces_energies, "Closure", _StubClosure)
        mp.setattr(ionic_gspace, "ionic_gradient", lambda *_a, **_k: np.zeros((2, 3)))
        mp.setattr(vnl_ops, "build_vnl_setup", lambda *_a, **_k: NS(total_R=0))
        mp.setattr(mf_mod, "head_wanted", lambda _c: False)
        mp.setattr(forces_energies, "head_wanted", lambda _c: False)

        # Single-state reference A
        with ForceSession(
            fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op, zeta_source=fx.zeta_source,
            mesh_xy=mesh, specs=[spec_a], rpa=False, frequencies=6,
        ) as sess_a:
            res_a_ref = sess_a.run_state(spec_a, broadening=0.02, is_first=True)

        # Single-state reference B
        with ForceSession(
            fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op, zeta_source=fx.zeta_source,
            mesh_xy=mesh, specs=[spec_b], rpa=False, frequencies=6,
        ) as sess_b:
            res_b_ref = sess_b.run_state(spec_b, broadening=0.02, is_first=True)

        # Sanity: state A and state B produce distinct forces
        assert not np.allclose(res_a_ref["grad"], res_b_ref["grad"], atol=1e-6)

        # Multi-state ForceSession([state_A, state_B]): verify 1x Preparation, 1x Workspace, 1x update_carriers
        prep_inits = [0]
        work_inits = [0]
        update_calls = [0]
        orig_prep_cls = forces_prep.Preparation
        orig_work_of = forces_energies.Workspace.of
        orig_update = orig_prep_cls.update_carriers

        def _spy_prep(*a, **kw):
            prep_inits[0] += 1
            return orig_prep_cls(*a, **kw)

        def _spy_work_of(*a, **kw):
            work_inits[0] += 1
            return orig_work_of(*a, **kw)

        def _spy_update(self, *a, **kw):
            update_calls[0] += 1
            return orig_update(self, *a, **kw)

        mp.setattr(forces_prep, "Preparation", _spy_prep)
        mp.setattr(forces_energies.Workspace, "of", classmethod(lambda cls, *a, **kw: _spy_work_of(*a, **kw)))
        mp.setattr(orig_prep_cls, "update_carriers", _spy_update)

        multi_h5 = tmp_path / "carriers_multi.h5"
        with h5py.File(multi_h5, "w") as h5:
            h5["kpts"] = fx.wfn.kvecs("full_bz")
            sg = h5.create_group("states")
            sg.create_group("state_A")["density"] = p_a
            sg.create_group("state_B")["density"] = p_b

        cfg_multi = _make_config(sigma_band_tail=False, rpa_forces=True, forces_only=True)
        cfg_multi.input_dir = str(tmp_path)
        cfg_multi.nlcc = False
        cfg_multi.level_shift = ""
        cfg_multi.forces.density_file = "carriers_multi.h5"
        cfg_multi.forces.density_files = ("carriers_multi.h5",)
        cfg_multi.forces.density_state = 1
        cfg_multi.forces.density_states = (1,)
        cfg_multi.forces.frequencies = 6
        out = forces_driver.run_forces(
            fx.wfns, fx.wfn, fx.meta, cfg_multi,
            sym=fx.sym, V_q=fx.v_op, zeta_source=fx.zeta_source, mesh_xy=mesh,
        )

    assert prep_inits[0] == 1
    assert work_inits[0] == 1
    assert update_calls[0] == 1
    np.testing.assert_allclose(out["states"]["state_A"], res_a_ref["grad"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(out["states"]["state_B"], res_b_ref["grad"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(out["carriers"], res_a_ref["grad"], atol=1e-12, rtol=1e-12)
    assert out["forces_h5"] == str(tmp_path / FORCES_H5_FILENAME)
    assert (tmp_path / "rpa_forces.dat").is_file()
    assert (tmp_path / "gw_density_forces.dat").is_file()
    assert (tmp_path / "gw_density_forces_state_A.dat").is_file()
    assert (tmp_path / "gw_density_forces_state_B.dat").is_file()

    d_h5 = read_forces_h5(out["forces_h5"], mesh=mesh)
    assert d_h5["attrs"]["state_names"] == ["rpa", "state_A", "state_B"]
    assert "tail_kept_mask" in d_h5["calculation"]["band_tail"]
    np.testing.assert_allclose(d_h5["states"]["state_A"]["total_force"], -res_a_ref["grad"], atol=1e-12)
    np.testing.assert_allclose(d_h5["states"]["state_B"]["total_force"], -res_b_ref["grad"], atol=1e-12)
    fx.v_op.values.delete()


# ---------------------------------------------------------------------------
# 6. Tail-group whole=False routing on P=4 when len(rows) == 1 (Antipattern A)
# ---------------------------------------------------------------------------

def test_tail_group_whole_false_on_p4_preparation_and_band_tail(cpu_mesh_2x2, monkeypatch):
    """When n_q = 5 on P = 4 (width = 4), group 0 (len=4) runs whole=True while tail group 1
    (len=1) MUST run whole=False (distributed face) in both Preparation.run and band_tail."""
    from gw import band_tail as bt, band_tail_algebra as algebra
    from gw.forces.preparation import Preparation
    from lxkit import memory as lx_mem

    mesh = cpu_mesh_2x2
    assert int(mesh.size) == 4
    face = NamedSharding(mesh, P(None, "x", "y"))

    # 1. Preparation.run routes group len=4 -> whole=True and tail len=1 -> whole=False
    prep = object.__new__(Preparation)
    prep.mesh = mesh
    prep.n_q = 5
    prep.n_mu = 8

    seen_whole: list[tuple[int, bool]] = []

    def _spy_run_stage(stage, m, operands, *tables, whole: bool, **static):
        seen_whole.append((int(operands[0].shape[0]), bool(whole)))
        return {"ok": True}

    with monkeypatch.context() as mp:
        mp.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        mp.setattr(lx_mem, "run", lambda: {"budget": 4 << 30})
        mp.setattr(algebra, "run_stage", _spy_run_stage)
        groups = prep.groups
        assert [len(g) for g in groups] == [4, 1], f"expected [4, 1] groups for n_q=5, P=4; got {groups}"
        for g in groups:
            op_arr = jax.device_put(jnp.zeros((len(g), 8, 8), dtype=jnp.complex128), face)
            prep.run(algebra.frame_stage, [op_arr])
    assert seen_whole == [(4, True), (1, False)]

    # 2. band_tail._group_whole and build_band_tail route len=4 -> whole=True, tail len=1 -> whole=False
    tail_stub = bt.BandTail(edge_ry=2.0, wedge=None, receipt={"q_per_group": 4})
    g_full = bt._Group(range(0, 4))
    g_tail = bt._Group(range(4, 5))
    with monkeypatch.context() as mp:
        mp.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        mp.setattr(lx_mem, "run", lambda: {"budget": 4 << 30})
        assert bt._group_whole(tail_stub, g_full, 8, mesh) is True
        assert bt._group_whole(tail_stub, g_tail, 8, mesh) is False
        # Even for n_q=6 tail group len=2 < P=4, choose_q_batch_width(2, ..., P=4) == 1 -> whole=False!
        g_tail2 = bt._Group(range(4, 6))
        assert bt._group_whole(tail_stub, g_tail2, 8, mesh) is False


# ---------------------------------------------------------------------------
# 7. restart_state.probe_preprocessing_state on bare config without nlcc/raw_input_keys
# ---------------------------------------------------------------------------

def test_restart_state_probe_bare_config_without_nlcc(tmp_path):
    from gw.restart_state import probe_preprocessing_state

    wfn = NS(kgrid=(2, 2, 2), nbands=16, nelec=8, ecutwfc=20.0)
    sym = NS(nk_ibz=3)
    # Deliberately omit both ``nlcc`` and ``raw_input_keys`` attributes (matches a778feb8d).
    bare_cfg = NS(
        input_dir=str(tmp_path),
        bispinor=False,
        ncond=4,
        number_bands=16,
        compute_mode="tangential",
        qp_solver="one_shot_dft",
        head=NS(head_correction="full"),
        paths=NS(
            wfn_file=str(tmp_path / "WFN.h5"),
            centroids_file=str(tmp_path / "interp_points.dat"),
            kin_ion_file=str(tmp_path / "kin_ion.h5"),
            dipole_file=str(tmp_path / "dipole.h5"),
            parallel_transport_file=str(tmp_path / "parallel_transport.h5"),
        ),
    )
    assert not hasattr(bare_cfg, "nlcc") and not hasattr(bare_cfg, "raw_input_keys")
    plan = probe_preprocessing_state(bare_cfg, wfn=wfn, sym=sym)
    assert "kin_ion" in plan.need_onebody_groups
