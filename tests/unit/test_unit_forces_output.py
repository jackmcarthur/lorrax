"""Unit tests for Lane 8C: ``forces.h5`` Schema v1, 92-col report cards, ``ForceSession``,
multi-state INI/TOML/HDF5 config, ``MeanField.force(..., return_parts=True)``, CG residual stats,
tail-group ``whole=False`` routing, and bare-config ``restart_state`` probe.
"""
from __future__ import annotations

from contextlib import nullcontext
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
        _real_gamma = False

        def as_complex(self, x):
            return x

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
        aside = staticmethod(nullcontext)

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
    # Multi-state ForceSession widens the shared Zolotarev closest_override from state_A (band 1)
    # to state_B (band 2), so state_B matches standalone res_b_ref to 1e-12 (exact update_carriers
    # algebraic parity) while state_A matches standalone res_a_ref within 6-frequency quadrature
    # accuracy (~5e-6) and matches forces.h5 to 1e-12.
    np.testing.assert_allclose(out["states"]["state_A"], res_a_ref["grad"], atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(out["states"]["state_B"], res_b_ref["grad"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(out["carriers"], out["states"]["state_A"], atol=1e-12, rtol=1e-12)
    assert out["forces_h5"] == str(tmp_path / FORCES_H5_FILENAME)
    assert (tmp_path / "rpa_forces.dat").is_file()
    assert (tmp_path / "gw_density_forces.dat").is_file()
    assert (tmp_path / "gw_density_forces_state_A.dat").is_file()
    assert (tmp_path / "gw_density_forces_state_B.dat").is_file()

    d_h5 = read_forces_h5(out["forces_h5"], mesh=mesh)
    assert d_h5["attrs"]["state_names"] == ["rpa", "state_A", "state_B"]
    assert "tail_kept_mask" in d_h5["calculation"]["band_tail"]
    np.testing.assert_allclose(d_h5["states"]["state_A"]["total_force"], -out["states"]["state_A"], atol=1e-12)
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


# ---------------------------------------------------------------------------
# 8. Polish Lane 8P-1 critic-fix regressions (P0-1..P0-6, 8ABD P0-2, P1-1..P1-7, P2)
# ---------------------------------------------------------------------------

def test_p0_1_and_p0_6_update_carriers_kstar_rebuild_alias_free_and_handoff_reset(cpu_mesh_2x2, monkeypatch):
    """P0-1 + P0-6: update_carriers rebuilds full_bz blocks when nk_star < nk_full, clears k_star,
    recomputes alias_free, and resets _has_bt_window + releases _handoff_atom_states."""
    from gw import band_tail as bt, band_tail_crystal as btc, band_tail_fields as btf, band_tail_moments as btm
    from gw.forces.preparation import Preparation, Stack
    from common.q_store import DeviceQStore

    mesh = cpu_mesh_2x2
    n_occ, n_stored, n_q, n_mu = 1, 4, 1, 4
    face = NamedSharding(mesh, P(None, "x", "y"))

    prep = object.__new__(Preparation)
    prep.mesh = mesh
    prep.n_q = n_q
    prep.n_mu = n_mu
    prep.n_occ = n_occ
    prep.qids = np.array([0], dtype=np.int64)
    prep.q_neg = np.array([0], dtype=np.int64)
    prep.real = np.array([True], dtype=bool)
    prep.trs_holds = True
    prep.device_budget = float(1 << 30)
    prep.stacks = set()
    prep.receipt = {"seconds": {}}
    prep.lap = lambda *_a, **_k: None
    prep.sym = NS(nk_tot=2)
    prep.meta = NS()
    prep.config = NS()
    prep.wfns = None
    prep.wfn = NS(
        nspinor=1,
        kvecs=lambda k="full_bz": np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
    )
    e_all = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]], dtype=np.float64)
    prep.energy = e_all
    prep.levels = btc.Levels(
        band_energy=e_all,
        energy=e_all[:, :2],
        occupation=np.array([[1.0, 0.0], [1.0, 0.0]]),
        scf_occupation=np.array([[1.0, 0.0], [1.0, 0.0]]),
        window=None, top_ry=0.0, edge_ry=2.0, n_stored=n_stored, n_internal=n_stored, first_ry=1.0,
    )
    prep._has_bt_window = True
    prep._bt_n_external = 3
    prep._bt_n_internal = 4
    g_arr = jnp.ones((2, 2), dtype=jnp.float64)
    fold_arr = jnp.ones((2, 2), dtype=jnp.float64)
    c_arr = jnp.ones((2, 2), dtype=jnp.float64)
    prep._handoff_atom_states = btm.AtomStates(None, g_arr, fold_arr, c_arr, 0.0, 8)
    prep._atoms_set0 = None
    prep._atoms_set1 = None
    prep._keep_carrier_reuse = True
    prep._carrier_reuse = {"own": None, "share": None, "alias_free": False}

    # Blocks currently on k-star wedge (1 k-point < n_k == 2), even though n_bands >= n_use!
    wedge_blocks = NS(
        n_bands=4,
        k_crys=np.zeros((1, 3), dtype=np.float64),
        index=np.zeros((1, 4), dtype=np.int32),
    )
    rebuilt_calls = []

    class _FullBlocks:
        n_bands = 4
        k_crys = np.zeros((2, 3), dtype=np.float64)
        index = np.zeros((2, 4), dtype=np.int32)

        def k_chunk_size(self, _n):
            return 2

        def tables(self, *_a, **_kw):
            return jnp.zeros((1, 4), dtype=jnp.float64), None, jnp.zeros((2, 2), dtype=jnp.float64)

        def release_device_cache(self):
            pass

    def _fake_load_blocks(*_a, **kw):
        rebuilt_calls.append(kw.get("k_spec"))
        return _FullBlocks()

    prep.crystal = btc.Crystal(
        grid=(4, 4, 4), levels=prep.levels, blocks=wedge_blocks,
        hamiltonian=NS(projectors=None), atoms=None, sets=[], atom_states=None,
        long_waves=1.0, k_star=NS(nk_full=2), g_grid=NS(axis=0), g_tables=None,
    )
    prep.potentials = NS(
        crystal=prep.crystal,
        plan=None,
        waves=lambda _iq: (None, True),
        _block_units=lambda _p, _m: 1,
    )
    prep.fields = jax.device_put(jnp.zeros((1, n_mu, 4), dtype=jnp.float64), NamedSharding(mesh, P(None, ("x", "y"), None)))
    monkeypatch.setattr(prep, "roomy", lambda *_a, **_kw: False)
    prep.closure = Stack(prep, 8, readonly_ok=True)
    prep.stored = Stack(prep, 8, readonly_ok=True)

    alias_seen = []

    def _fake_alias_free(idx, grid, **_kw):
        alias_seen.append((idx.shape, grid))
        return True

    def _fake_build_sets(table, k_sh, atoms_s1, *_a, alias_free=False, **_kw):
        assert alias_free is True
        return [NS(theta=jnp.zeros((1,)), constant=jnp.zeros((1,)), kernel=None)]

    stored_arr = jax.device_put(jnp.zeros((4 * n_q, n_mu, n_mu), dtype=jnp.float64), face)

    with monkeypatch.context() as mp:
        mp.setattr(btc, "load_orbital_blocks", _fake_load_blocks)
        mp.setattr(btf, "is_alias_free_wfn_grid", _fake_alias_free)
        mp.setattr(btf, "build_orbital_sets_g", _fake_build_sets)
        mp.setattr(
            btf, "moment_program",
            lambda *_a, **_kw: (lambda *_args: jax.device_put(jnp.zeros((4, n_mu, n_mu), dtype=jnp.float64), face)),
        )
        mp.setattr(bt, "_stored_moments", lambda *_a, **_kw: DeviceQStore(stored_arr, mesh_xy=mesh))
        p_car = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
        prep.update_carriers(p_car)

    assert rebuilt_calls == ["full_bz"]
    assert prep.crystal.k_star is None
    assert alias_seen == [((2, 4), (4, 4, 4))]
    assert prep._carrier_reuse["alias_free"] is True
    assert prep._has_bt_window is False
    assert prep._bt_n_external == 0
    assert prep._bt_n_internal == 0
    assert prep._handoff_atom_states is None
    assert g_arr.is_deleted() and fold_arr.is_deleted() and c_arr.is_deleted()
    prep.closure.release()
    prep.stored.release()


def test_p0_2_p0_3_p0_4_p0_5_carrier_reuse_gates_upgrade_rebind_and_leaks(cpu_mesh_2x2, monkeypatch):
    """P0-2/P0-3/P0-4/P0-5: GATE forces_carrier_reuse, 4->8 rollback + Joined rebind,
    u/k_sh/f_iq deletion when fields_is_qs=False & n_q>1, and dual-reuse atoms_id guard."""
    from gw import band_tail as bt, band_tail_crystal as btc, band_tail_fields as btf
    from gw.forces.closure import Closure
    from gw.forces.driver import ForceSession, ForceStateSpec
    from gw.forces.preparation import Joined, Preparation, Stack
    from common.q_store import DeviceQStore

    mesh = cpu_mesh_2x2
    n_q, n_mu = 2, 4
    face = NamedSharding(mesh, P(None, "x", "y"))

    # 1. P0-3: Preparation.update_carriers fails closed if crystal.atoms is not None and share/own missing
    prep = object.__new__(Preparation)
    prep.mesh = mesh
    prep.n_q = n_q
    prep.n_mu = n_mu
    prep.n_occ = 1
    prep.qids = np.array([0, 1], dtype=np.int64)
    prep.q_neg = np.array([0, 1], dtype=np.int64)
    prep.real = np.array([True, True], dtype=bool)
    prep.trs_holds = True
    prep.device_budget = float(1 << 30)
    prep.stacks = set()
    prep.receipt = {"seconds": {}}
    prep.lap = lambda *_a, **_k: None
    prep.sym = NS(nk_tot=1)
    prep.meta = NS()
    prep.config = NS()
    prep.wfns = None
    prep.wfn = NS(nspinor=1, kvecs=lambda k="full_bz": np.zeros((1, 3), dtype=np.float64))
    e_all = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float64)
    prep.energy = e_all
    prep.levels = btc.Levels(
        band_energy=e_all, energy=e_all[:, :2],
        occupation=np.array([[1.0, 0.0]]), scf_occupation=np.array([[1.0, 0.0]]),
        window=None, top_ry=0.0, edge_ry=2.0, n_stored=4, n_internal=4, first_ry=1.0,
    )
    prep.crystal = NS(atoms=NS(dummy=True))
    prep._carrier_reuse = None
    with pytest.raises(ValueError, match="GATE forces_carrier_reuse"):
        prep.update_carriers(np.array([[-1.0, 1.0]]))

    # 2. P0-3: ForceSession.run_state(..., is_first=False) fails closed unless carrier reuse enabled
    sess = ForceSession(None, None, None, None, sym=None, V_q=None, zeta_source=None, mesh_xy=mesh, specs=())
    sess.prep = NS(_keep_carrier_reuse=False, receipt={})
    sess.work = NS(closure=NS())
    spec = ForceStateSpec(name="s1", carriers=np.array([[-1.0, 1.0]]))
    with pytest.raises(ValueError, match="GATE forces_carrier_reuse"):
        sess.run_state(spec, broadening=0.01, is_first=False)

    # 3. P0-2 rollback: if 4->8 copy raises, upgraded stack is released and original stack stays intact
    prep.crystal = NS(atoms=None)
    monkeypatch.setattr(prep, "roomy", lambda *_a, **_kw: False)
    st4 = Stack(prep, 4, readonly_ok=True)
    for row_idx in range(4):
        st4.put(row_idx, range(0, n_q), jax.device_put(jnp.full((n_q, n_mu, n_mu), float(row_idx + 1)), face))
    prep.stored = st4
    prep.closure = None
    released_stacks = []
    orig_release = Stack.release

    def _spy_release(self_st):
        released_stacks.append(self_st)
        return orig_release(self_st)

    def _boom_get(*_a, **_kw):
        raise RuntimeError("injected upgrade copy error")

    with monkeypatch.context() as mp:
        mp.setattr(Stack, "release", _spy_release)
        mp.setattr(st4, "get", _boom_get)
        with pytest.raises(RuntimeError, match="injected upgrade copy error"):
            prep.update_carriers(np.array([[-1.0, 1.0]]))
    assert st4 not in released_stacks
    assert len(released_stacks) == 1 and prep.stored is st4

    # 4. P0-2 rebind + P0-4 deletion (u, k_sh, table, f_iq when fields_is_qs=False & n_q=2)
    u_dev = jnp.ones((1, 2), dtype=jnp.float64)
    k_sh_dev = jnp.ones((4, 1, 2, 2, 2), dtype=jnp.float64)
    table_dev = jnp.ones((1, 4), dtype=jnp.float64)
    fields_dev = jax.device_put(jnp.zeros((n_q, n_mu, 4), dtype=jnp.float64), NamedSharding(mesh, P(None, ("x", "y"), None)))
    prep.fields = fields_dev
    prep.closure = Stack(prep, 4, readonly_ok=True)
    for row_idx in range(4):
        prep.closure.put(row_idx, range(0, n_q), jax.device_put(jnp.zeros((n_q, n_mu, n_mu)), face))
    prep._atoms_set0 = NS(tag="set0")
    prep._atoms_set1 = prep._atoms_set0
    prep._carrier_reuse = {
        "own": NS(), "share": NS(places=[0]), "index_host": None, "pos_host": None,
        "counts_all": None, "alias_free": False,
    }
    blocks_stub = NS(
        n_bands=4,
        k_crys=np.zeros((1, 3), dtype=np.float64),
        k_of=np.zeros((2,), dtype=np.int32),
        band_of=np.array([0, 1], dtype=np.int32),
        k_chunk_size=lambda _n: 1,
        per_slot=lambda arr: np.asarray(arr).reshape(np.asarray(arr).shape[0], -1),
        tables=lambda *_a, **_kw: (table_dev, None, u_dev),
        release_device_cache=lambda: None,
    )
    prep.crystal = btc.Crystal(
        grid=(4, 4, 4), levels=prep.levels, blocks=blocks_stub,
        hamiltonian=NS(projectors=None), atoms=prep._atoms_set0, sets=[], atom_states=None,
        long_waves=1.0, k_star=None, g_grid=NS(axis=0), g_tables=None,
    )
    prep.potentials = NS(
        crystal=prep.crystal, plan=None,
        waves=lambda _iq: (None, True), _block_units=lambda _p, _m: 1,
    )

    f_iq_seen = []
    orig_fields_for = prep.fields_for

    def _spy_fields_for(rows):
        sl = orig_fields_for(rows)
        f_iq_seen.append(sl)
        return sl

    prep.fields_for = _spy_fields_for

    chi_tau = Stack(prep, 1, readonly_ok=True)
    chi_tau.put(0, range(0, n_q), jax.device_put(jnp.zeros((n_q, n_mu, n_mu)), face))

    class _SpyLevelsClosure:
        def __init__(self, crystal):
            self.crystal = crystal
            self.local = None

    sess2 = ForceSession(
        None, None, None, None, sym=None, V_q=None, zeta_source=None, mesh_xy=mesh,
        specs=(), allow_dynamic_states=True,
    )
    sess2._carrier_reuse_enabled = True
    sess2.prep = prep
    spy_clos = _SpyLevelsClosure(prep.crystal)
    sess2.work = NS(chi=Joined(chi_tau, st4, 4), closure=spy_clos, field=None)

    stored_arr = jax.device_put(jnp.zeros((4 * n_q, n_mu, n_mu), dtype=jnp.float64), face)
    atoms_s1_stub = NS(tag="set1", index=jnp.zeros((1, 2), dtype=jnp.int32), basis=jnp.zeros((1, 2, 2)))

    with monkeypatch.context() as mp:
        def _spy_orbitals_by_few(u_in, _own, _blocks, weights, **_kw):
            assert np.asarray(weights).ndim == 2
            if hasattr(u_in, "delete"):
                u_in.delete()
            return NS(functions=None, g=None, left_out=0.0)

        mp.setattr(btc, "orbitals_by_few", _spy_orbitals_by_few)
        mp.setattr(
            btc, "shard_atoms_and_sphere_kernels",
            lambda **_kw: (atoms_s1_stub, k_sh_dev, None, 0.0, None),
        )
        mp.setattr(
            btf, "build_orbital_sets_g",
            lambda *_a, **_kw: [NS(theta=jnp.zeros((1,)), constant=jnp.zeros((1,)), kernel=jnp.zeros((1,)))],
        )
        mp.setattr(
            btf, "moment_program",
            lambda *_a, **_kw: (lambda *_args: jax.device_put(jnp.zeros((4, n_mu, n_mu), dtype=jnp.float64), face)),
        )
        mp.setattr(btf, "atom_projection_program", lambda *_a, **_kw: (lambda *_args: jnp.zeros((1,))))
        mp.setattr(btf, "atom_moments_program", lambda *_a, **_kw: (lambda m, *_args: m))
        mp.setattr(bt, "_stored_moments", lambda *_a, **_kw: DeviceQStore(stored_arr, mesh_xy=mesh))

        from gw.forces import energies as _en_mod
        mp.setattr(_en_mod, "carrier_energy", lambda *_a, **_kw: ({"e_DFT": 0.0}, NS()))
        mp.setattr(sess2, "_record_carrier", lambda sp, parts, sl, **_kw: {"name": sp.name})
        sess2.run_state(spec, broadening=0.01, is_first=False)

    # Levels-only update keeps the same Closure instance and updates clos.crystal.levels in place.
    assert sess2.work.closure is spy_clos
    assert spy_clos.crystal.levels is prep.levels
    assert prep.stored is not st4 and prep.stored.n == 8
    assert sess2.work.chi.parts[1] is prep.stored
    # Joined.get on rows 1..4 reads upgraded prep.stored rows 0..3 without UAF!
    np.testing.assert_allclose(np.asarray(sess2.work.chi.get(1, range(0, n_q))), 1.0)
    assert u_dev.is_deleted() and k_sh_dev.is_deleted() and table_dev.is_deleted()
    assert len(f_iq_seen) == n_q
    assert all(sl.is_deleted() for sl in f_iq_seen)
    assert not fields_dev.is_deleted()
    fields_dev.delete()
    chi_tau.release()
    prep.closure.release()
    prep.stored.release()

    # 5. C2 P0-2: Nonlocal set-0 (row=0) vs set-1 (row=4) atom + local_functions isolation on Leave-Alone Closure.
    from gw import band_tail_moments as btm
    from gw.forces import energies as _en_mod, planewaves as pw

    n_own_at, n_s = 1, 6
    b_own = jnp.asarray(np.array([[[1.0, 0.5, 0.25, 0.0, 0.75, 0.5], [0.2, 0.4, 0.6, 0.8, 0.1, 0.3]]]))
    loc_s0 = jnp.asarray(np.ones((n_own_at, 2, n_s), dtype=np.float64))
    loc_s1 = jnp.asarray(np.full((n_own_at, 3, n_s), 2.5, dtype=np.float64))
    g_s1, fold_s1, c_s1 = jnp.ones((1, 2)), jnp.ones((1, 2)), jnp.ones((1, 2))
    atoms_s0 = NS(tag="atoms_set0")
    atoms_s1 = NS(tag="atoms_set1")

    prep_iso = object.__new__(Preparation)
    prep_iso.mesh = mesh
    prep_iso.n_q = 1
    prep_iso.n_mu = n_mu
    prep_iso.n_occ = 1
    prep_iso.qids = np.array([0], dtype=np.int64)
    prep_iso.q_neg = np.array([0], dtype=np.int64)
    prep_iso.real = np.array([True], dtype=bool)
    prep_iso.trs_holds = True
    prep_iso.device_budget = float(1 << 30)
    prep_iso.stacks = set()
    prep_iso.receipt = {"seconds": {}}
    prep_iso.lap = lambda *_a, **_k: None
    prep_iso.sym = NS(nk_tot=1)
    prep_iso.meta = NS()
    prep_iso.config = NS()
    prep_iso.wfns = None
    prep_iso.wfn = NS(nspinor=1, kvecs=lambda k="full_bz": np.zeros((1, 3), dtype=np.float64))
    prep_iso.energy = e_all
    prep_iso.levels = btc.Levels(
        band_energy=e_all, energy=e_all[:, :2],
        occupation=np.array([[1.0, 0.0]]), scf_occupation=np.array([[1.0, 0.0]]),
        window=None, top_ry=0.0, edge_ry=2.0, n_stored=4, n_internal=4, first_ry=1.0,
    )
    prep_iso.local_functions = loc_s0
    prep_iso._local_functions_set0 = loc_s0
    prep_iso._local_functions_set1 = loc_s0
    prep_iso._atoms_set0 = atoms_s0
    prep_iso._atoms_set1 = atoms_s0
    prep_iso._keep_carrier_reuse = True
    prep_iso._carrier_reuse = {
        "own": NS(b=b_own), "share": NS(places=[0]), "index_host": None, "pos_host": None,
        "counts_all": None, "alias_free": False,
    }
    monkeypatch.setattr(prep_iso, "roomy", lambda *_a, **_kw: False)
    prep_iso.closure = Stack(prep_iso, 8, readonly_ok=True)
    prep_iso.stored = Stack(prep_iso, 8, readonly_ok=True)
    prep_iso.fields = jax.device_put(jnp.zeros((1, n_mu, 4), dtype=jnp.float64), NamedSharding(mesh, P(None, ("x", "y"), None)))
    prep_iso.crystal = btc.Crystal(
        grid=(4, 4, 4), levels=prep_iso.levels, blocks=blocks_stub,
        hamiltonian=NS(projectors=None), atoms=atoms_s0, sets=[], atom_states=None,
        long_waves=1.0, k_star=None, g_grid=NS(axis=0), g_tables=None,
    )
    prep_iso.potentials = NS(
        crystal=prep_iso.crystal, plan=None,
        waves=lambda _iq: (None, True), _block_units=lambda _p, _m: 1,
    )
    u_close_calls = []

    class _ClosableU:
        def close(self):
            u_close_calls.append("closed")

    blocks_iso = NS(
        n_bands=4, k_crys=np.zeros((1, 3), dtype=np.float64), k_of=np.zeros((2,), dtype=np.int32),
        band_of=np.array([0, 1], dtype=np.int32), k_chunk_size=lambda _n: 1,
        per_slot=lambda arr: np.asarray(arr).reshape(np.asarray(arr).shape[0], -1),
        tables=lambda *_a, **_kw: (jnp.ones((1, 4)), None, _ClosableU()),
        release_device_cache=lambda: None,
    )
    prep_iso.crystal = btc.Crystal(
        grid=(4, 4, 4), levels=prep_iso.levels, blocks=blocks_iso,
        hamiltonian=NS(projectors=None), atoms=atoms_s0, sets=[], atom_states=None,
        long_waves=1.0, k_star=None, g_grid=NS(axis=0), g_tables=None,
    )
    ast_1 = btm.AtomStates(None, g_s1, fold_s1, c_s1, 0.0, 64, local=loc_s1)
    stored_iso = jax.device_put(jnp.zeros((4, n_mu, n_mu), dtype=jnp.float64), face)
    with monkeypatch.context() as mp:
        def _spy_orbitals_iso(u_in, _own, _blocks, weights, **_kw):
            assert np.asarray(weights).ndim == 2
            u_in.close()
            return NS(functions=loc_s1, g=g_s1, left_out=0.0)

        mp.setattr(btc, "orbitals_by_few", _spy_orbitals_iso)
        mp.setattr(btc, "shard_atoms_and_sphere_kernels", lambda **_kw: (atoms_s1, jnp.ones((4, 1, 2, 2, 2)), ast_1, 0.0, None))
        mp.setattr(btf, "build_orbital_sets_g", lambda *_a, **_kw: [NS(theta=jnp.zeros((1,)), constant=jnp.zeros((1,)), kernel=jnp.zeros((1,)))])
        mp.setattr(btf, "moment_program", lambda *_a, **_kw: (lambda *_args: jax.device_put(jnp.zeros((4, n_mu, n_mu), dtype=jnp.float64), face)))
        mp.setattr(btf, "atom_projection_program", lambda *_a, **_kw: (lambda *_args: jnp.zeros((1,))))
        mp.setattr(btf, "atom_moments_program", lambda *_a, **_kw: (lambda m, *_args: m))
        mp.setattr(bt, "_stored_moments", lambda *_a, **_kw: DeviceQStore(stored_iso, mesh_xy=mesh))
        atoms_s1.index = jnp.zeros((1, n_s), dtype=jnp.int32)
        atoms_s1.basis = jnp.zeros((1, n_s, 2), dtype=jnp.float64)
        prep_iso.update_carriers(np.array([[-1.0, 1.0]]))

    assert u_close_calls == ["closed"]
    assert prep_iso._atoms_set0 is atoms_s0 and prep_iso._atoms_set1 is atoms_s1
    assert prep_iso.local_functions is loc_s0 and prep_iso._local_functions_set1 is loc_s1
    assert g_s1.is_deleted() and fold_s1.is_deleted() and c_s1.is_deleted()
    assert not loc_s1.is_deleted()

    seen_calls = []

    class _IsoClosure(Closure):
        aside = staticmethod(nullcontext)

        def __call__(self, pulls, row, orbitals, weight):
            seen_calls.append((row, self.crystal.atoms, self.local, np.asarray(self.local)[:n_own_at].copy()))
            return (
                jnp.zeros_like(orbitals.rows),
                jnp.zeros_like(orbitals.rows),
                np.zeros(64, dtype=np.float64),
                np.zeros((1, 3), dtype=np.float64),
            )

    clos_iso = object.__new__(_IsoClosure)
    clos_iso.prep = prep_iso
    clos_iso.crystal = prep_iso.crystal
    env = btm._envelope_weights(b_own)[:, None, :]
    orig_local = clos_iso._by_atom(loc_s0 * env)
    clos_iso.local = orig_local

    orb_rows = jax.device_put(jnp.zeros((1, 4, 4), dtype=jnp.complex128), NamedSharding(mesh, pw.ROWS))
    orb = pw.Orbitals(orb_rows, None, np.zeros((1, 4), dtype=np.float64), 0, 4)
    outer = NS(
        orbitals=orb,
        open=jnp.zeros_like(orb_rows),
        mixing=jax.device_put(jnp.zeros((1, 4, 4), dtype=jnp.complex128), face),
    )
    work_iso = NS(prep=prep_iso, field=NS(rest=lambda: None), closure=clos_iso)
    back_iso = NS(add=lambda *_a, **_kw: None, aside=nullcontext, mixing=None)
    w_orb = np.ones((1, 4), dtype=np.float64)

    _en_mod._outer_slope(work_iso, [], None, None, 0, outer, w_orb, back_iso, release_z=False)
    _en_mod._outer_slope(work_iso, [], None, None, 4, outer, w_orb, back_iso, release_z=False)

    assert seen_calls[0][0] == 0 and seen_calls[0][1] is atoms_s0 and seen_calls[0][2] is orig_local
    np.testing.assert_allclose(seen_calls[0][3], np.asarray(loc_s0 * env), atol=1e-14)
    assert seen_calls[1][0] == 4 and seen_calls[1][1] is atoms_s1 and seen_calls[1][2] is not orig_local
    np.testing.assert_allclose(seen_calls[1][3], np.asarray(loc_s1 * env), atol=1e-14)
    # Restored to set-0 and temporary set-1 local buffer freed after _outer_slope exits!
    assert clos_iso.crystal.atoms is atoms_s0 and clos_iso.local is orig_local
    assert seen_calls[1][2].is_deleted()
    assert not orig_local.is_deleted()
    orig_local.delete()
    prep_iso.release()
    assert loc_s0.is_deleted() and loc_s1.is_deleted()


def test_8abd_p0_2_energy_pseudo_dir_no_fallback_and_missing_element_gate(tmp_path, monkeypatch):
    """8ABD P0-2: MeanField energy_pseudo_dir passes allow_fallback=False and fails closed with
    GATE forces_energy_pseudos on missing/typo directory or missing WFN element Z."""
    from gw.forces.meanfield import MeanField
    import file_io.qe_save_reader as qe_reader
    import gw.forces.meanfield as mf_mod
    import psp.dft_scalars as dft_scalars
    import psp.ionic_gspace as ionic_gspace
    import psp.pseudos as psp_pseudos
    import psp.species as psp_species
    import psp.vnl_ops as vnl_ops
    from common.fft_helpers import SphereBoxPlan

    # Create a decoy UPF in ../qe/scf so allow_fallback=True would have silently succeeded!
    run_dir = tmp_path / "gw"
    scf_dir = tmp_path / "qe" / "scf"
    run_dir.mkdir(parents=True)
    scf_dir.mkdir(parents=True)
    (scf_dir / "Si.upf").write_text("<UPF/>")

    seen_calls = []

    def _spy_load(pseudo_dir, input_dir=None, *, mesh=None, allow_fallback=True, **_kw):
        seen_calls.append((pseudo_dir, allow_fallback))
        if not allow_fallback:
            if "only_si" in str(pseudo_dir):
                return {"Si": NS()}, str(pseudo_dir)
            return {}, str(pseudo_dir)
        return {"Si": NS(), "O": NS()}, str(scf_dir)

    mesh = Mesh(np.array(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    grid = (4, 4, 4)
    wfn = NS(
        atom_types=np.array([14, 8], dtype=np.int32),
        atom_crys=np.zeros((2, 3), dtype=np.float64),
        ecutwfc=5.0,
        bdot=np.eye(3), bvec=np.eye(3), blat=1.0, cell_volume=64.0, nspinor=1,
    )
    spheres = NS(
        spins=1, g=np.zeros((1, 2, 3), dtype=np.int32), k_crys=np.zeros((1, 3)),
        live=np.ones((1, 2), dtype=bool), partner=None,
    )
    stored = NS(
        occupied=NS(rows=jnp.zeros((1, 1, 2), dtype=jnp.complex128), energy=np.zeros((1, 1)), real_gamma=False),
        spheres=spheres,
    )
    blocks_stub = NS(k_chunk_size=lambda: 1, release_device_cache=lambda: None)

    def _run_with_dir(ep_dir: str):
        cfg = NS(input_dir=str(run_dir), head=NS(correction="off"), forces=NS(energy_pseudos=ep_dir), nlcc=False)
        prep = NS(
            wfn=wfn, config=cfg, mesh=mesh, g_s=2.0, meta=NS(sys_dim=3),
            crystal=NS(grid=grid, blocks=blocks_stub, hamiltonian=NS(v_scf=jnp.zeros(grid), g_cart=None)),
            levels=NS(top_ry=0.0, scf_occupation=np.ones((1, 1))),
        )
        return MeanField(prep, stored)

    with monkeypatch.context() as mp:
        mp.setattr(psp_pseudos, "load_pseudopotentials_agreed", _spy_load)
        mp.setattr(psp_species, "extract_species", lambda _p: [])
        mp.setattr(qe_reader, "dft_sys_dim", lambda _w, fallback=3: fallback)
        mp.setattr(dft_scalars, "spin_degeneracy_factor", lambda _w: 2.0)
        mp.setattr(vnl_ops, "build_vnl_setup", lambda *_a, **_kw: NS(nspinor=1, total_R=1, Gp_table=None, atom_tau=np.zeros((2, 3))))
        mp.setattr(vnl_ops, "build_vnl_streaming_pack", lambda *_a, **_kw: None)
        mp.setattr(mf_mod, "_grid_programs", lambda *_a, **_kw: (None, None, None))
        mp.setattr(mf_mod, "_compute_density_via_qsgw", lambda *_a, **_kw: jnp.zeros(grid))
        mp.setattr(SphereBoxPlan, "from_gvecs_with_index", staticmethod(lambda *_a, **_kw: (NS(), np.zeros((1, 2), dtype=np.int32))))
        mp.setattr(ionic_gspace, "build_ionic_and_core", lambda *_a, **_kw: (np.zeros(grid), None, None))

        # 1. Typo / empty directory refuses (never falls back to ../qe/scf)
        with pytest.raises(ValueError, match="GATE forces_energy_pseudos"):
            _run_with_dir("typo_pseudos")
        assert seen_calls[-1][1] is False

        # 2. Directory missing O (Z=8) refuses with GATE forces_energy_pseudos
        with pytest.raises(ValueError, match="GATE forces_energy_pseudos"):
            _run_with_dir("only_si")
        assert seen_calls[-1][1] is False


def test_p1_1_run_rpa_and_first_non_overlapping_diagnostics():
    """P1-1: ForceSession.run_rpa_and_first delegates sequentially to run_rpa() + run_state(..., is_first=True)
    with strictly separate RPA/carrier passes and exact non-overlapping border/closure/above/response diagnostics."""
    from gw.forces import driver as drv, energies as en

    receipt: dict = {}
    call_order: list[str] = []
    sess = drv.ForceSession(None, None, None, None, sym=None, V_q=None, zeta_source=None, mesh_xy=None, specs=())
    sess.prep = NS(receipt=receipt, n_occ=1, fields_aside=nullcontext)
    sess.wfn = NS(ntran=1)
    sess.work = NS(field=NS(other=None), closure=NS(aside=nullcontext))

    def _fake_rpa(_work):
        call_order.append("rpa_correlation")
        receipt.setdefault("steps_border", []).append(5)
        receipt.setdefault("border_residuals", []).append(1.0e-7)
        receipt.setdefault("closure_error", []).append(2.0e-8)
        return -1.0, NS()

    def _fake_car(_work, *, broadening, kernel=None):
        call_order.append("carrier_energy")
        receipt.setdefault("steps_border", []).append(9)
        receipt.setdefault("border_residuals", []).append(4.0e-6)
        receipt.setdefault("closure_error", []).append(3.0e-6)
        receipt.setdefault("steps_above", []).append(7)
        receipt.setdefault("above_residual", []).append(5.0e-7)
        return {"e_DFT": 0.5}, NS()

    def _fake_grad(label, _slope, *, symmetrize=True):
        call_order.append(f"grad:{label}")
        if "RPA" in label or "E_x" in label:
            receipt.setdefault("response_steps", []).append(3)
            receipt.setdefault("response_residuals", []).append(1.0e-8)
        else:
            receipt.setdefault("response_steps", []).append(11)
            receipt.setdefault("response_residuals", []).append(6.0e-7)
        return np.zeros((2, 3)), {}

    orig_rpa = en.rpa_correlation
    orig_car = en.carrier_energy
    orig_ex = en.exchange_minus_xc
    try:
        en.rpa_correlation = _fake_rpa
        en.carrier_energy = _fake_car
        en.exchange_minus_xc = lambda _w: (call_order.append("exchange_minus_xc"), (-0.4, NS()))[1]
        sess._gradient = _fake_grad
        spec0 = drv.ForceStateSpec(name="ex1", carriers=np.array([[-1.0, 1.0]]))
        rpa_res, car_res = sess.run_rpa_and_first(spec0, broadening=0.01)
    finally:
        en.rpa_correlation = orig_rpa
        en.carrier_energy = orig_car
        en.exchange_minus_xc = orig_ex

    assert call_order == [
        "rpa_correlation",
        "grad:RPA correlation force",
        "exchange_minus_xc",
        "grad:force of E_x - E_xc",
        "carrier_energy",
        "grad:force of the carriers",
    ]
    d_rpa = rpa_res["record"].diagnostics
    d_car = car_res["record"].diagnostics
    assert d_rpa["cg_border_steps"] == 5 and d_rpa["cg_border_residual"] == pytest.approx(1.0e-7)
    assert d_rpa["closure_error"] == pytest.approx(2.0e-8)
    assert d_rpa["cg_response_steps"] == 6 and d_rpa["cg_response_residual"] == pytest.approx(1.0e-8)
    assert "cg_above_steps" not in d_rpa
    assert d_rpa["wall_s"] >= 0.0

    assert d_car["cg_border_steps"] == 9 and d_car["cg_border_residual"] == pytest.approx(4.0e-6)
    assert d_car["closure_error"] == pytest.approx(3.0e-6)
    assert d_car["cg_above_steps"] == 7 and d_car["cg_above_residual"] == pytest.approx(5.0e-7)
    assert d_car["cg_response_steps"] == 11 and d_car["cg_response_residual"] == pytest.approx(6.0e-7)
    assert d_car["wall_s"] >= 0.0


def test_p1_2_stem_disambiguation_non_evec_multistate_and_uncommitted_probe(tmp_path):
    """P1-2: colliding multi_file stems disambiguate via parent dir or index, non-eigenvectors files
    refuse len(raw_states) > 1, and _probe_density_file calls assert_committed."""
    from gw import _bank_quadrature as bq
    from gw.forces.driver import _disambiguate_file_stems, _probe_density_file, resolve_state_specs

    assert _disambiguate_file_stems(["ex1/exciton_gradient.h5", "ex2/exciton_gradient.h5"]) == [
        "ex1_exciton_gradient", "ex2_exciton_gradient",
    ]
    assert _disambiguate_file_stems(["a/sub/exciton_gradient.h5", "b/sub/exciton_gradient.h5"]) == [
        "exciton_gradient_1", "exciton_gradient_2",
    ]

    kpts = np.zeros((1, 3), dtype=np.float64)
    p = np.array([[-1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    for sub in ("ex1", "ex2"):
        d = tmp_path / sub
        d.mkdir()
        with h5py.File(d / "exciton_gradient.h5", "w") as h5:
            h5["kpts"] = kpts
            h5["density"] = p

    # Uncommitted file refuses in _probe_density_file
    uncomm = tmp_path / "uncomm.h5"
    with h5py.File(uncomm, "w") as h5:
        h5["density"] = p
        set_commit_state(h5, False)
    with pytest.raises(ValueError, match="GATE io_global_commit"):
        _probe_density_file(str(uncomm), mesh=None)

    energy = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float64)
    occ = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    wfn_stub = NS(ntran=1, kvecs=lambda k="full_bz": kpts)
    sym_stub = NS(nk_tot=1, q_irr_full_idx=np.array([0]))
    meta_stub = NS(b_id_3=4, b_id_4=4)
    orig_rw = bq.response_weights
    try:
        bq.response_weights = lambda *_a, **_k: (energy, occ, None, None, {"band_stop": 4})
        cfg_col = NS(
            input_dir=str(tmp_path),
            forces=NS(
                rpa=False, density_file="",
                density_files=("ex1/exciton_gradient.h5", "ex2/exciton_gradient.h5"),
                density_state=1, density_states=(1,),
            ),
        )
        specs = resolve_state_specs(cfg_col, None, wfn_stub, meta_stub, sym_stub, mesh_xy=None)
        assert [s.name for s in specs] == ["ex1_exciton_gradient", "ex2_exciton_gradient"]

        # len(raw_states) > 1 on non-eigenvectors file refuses with GATE forces_values
        cfg_bad = NS(
            input_dir=str(tmp_path),
            forces=NS(
                rpa=False, density_file="ex1/exciton_gradient.h5",
                density_files=("ex1/exciton_gradient.h5",),
                density_state=1, density_states=(1, 2),
            ),
        )
        with pytest.raises(ValueError, match="GATE forces_values"):
            resolve_state_specs(cfg_bad, None, wfn_stub, meta_stub, sym_stub, mesh_xy=None)
    finally:
        bq.response_weights = orig_rw


def test_p1_3_forces_output_nan_diag_empty_fp_scalar_names_and_empty_merge(tmp_path):
    """P1-3 + P2-5: NaN diagnostic ndarray refusal, empty fingerprint refusal, scalar state_names
    resilience, 0-state merge_forces_h5 refusal, and ForceSystem.from_wfn g_s / None atoms."""
    system = _sample_system(nat=4)
    meta = _sample_meta(n_q=4)
    f1 = _zero_sum_force(31, 4)

    # 1. NaN ndarray in rec.diagnostics refuses before staging
    bad_rec = ForceStateRecord(
        name="rpa", kind="rpa", total_force_ry_bohr=f1,
        diagnostics={"custom_vec": np.array([1.0, np.nan], dtype=np.float64)},
    )
    nan_path = tmp_path / "nan_diag.h5"
    with pytest.raises(ValueError, match="GATE forces_nonfinite"):
        write_forces_h5(nan_path, system, meta, [bad_rec])
    assert not nan_path.exists()

    # 2. Empty system_basis_fingerprint refuses
    p_fp = tmp_path / "empty_fp.h5"
    write_forces_h5(p_fp, system, meta, [ForceStateRecord(name="rpa", kind="rpa", total_force_ry_bohr=f1)])
    with h5py.File(p_fp, "r+") as h5:
        h5.attrs["system_basis_fingerprint"] = ""
    with pytest.raises(ValueError, match="GATE forces_h5_corrupt"):
        read_forces_h5(p_fp)

    # 3. Scalar state_names attribute does not iterate characters; falls back to /states keys
    p_sc = tmp_path / "scalar_names.h5"
    write_forces_h5(p_sc, system, meta, [ForceStateRecord(name="rpa", kind="rpa", total_force_ry_bohr=f1)])
    with h5py.File(p_sc, "r+") as h5:
        h5.attrs["state_names"] = "rpa"
    d_sc = read_forces_h5(p_sc)
    assert list(d_sc["states"].keys()) == ["rpa"]

    # 4. 0-state merge_forces_h5 refuses with GATE forces_empty before atomic write
    p_zero = tmp_path / "zero_states.h5"
    write_forces_h5(p_zero, system, meta, [ForceStateRecord(name="rpa", kind="rpa", total_force_ry_bohr=f1)])
    with h5py.File(p_zero, "r+") as h5:
        del h5["states"]["rpa"]
        h5.attrs["state_names"] = np.asarray([], dtype=h5py.string_dtype("utf-8"))
    out_empty = tmp_path / "merged_empty.h5"
    with pytest.raises(ValueError, match="GATE forces_empty"):
        merge_forces_h5(out_empty, [p_zero])
    assert not out_empty.exists()

    # 5. ForceSystem.from_wfn: g_s = 2 / (nspin * nspinor) and explicit None atoms
    wfn_none = NS(
        alat=10.0, avec=np.eye(3), atom_crys=None, atom_types=None, nspin=2, nspinor=1, ntran=1, trs_holds=True,
    )
    fs = ForceSystem.from_wfn(wfn_none)
    assert fs.nat == 0 and fs.atom_positions_crys.shape == (0, 3) and fs.atom_z.shape == (0,)
    assert fs.g_s == pytest.approx(1.0)


def test_p1_4_duplicate_states_empty_toml_list_and_forces_config_sync(tmp_path):
    """P1-4: duplicate gw_density_state refusal, empty TOML gw_density_file = [] refusal,
    and ForcesConfig(density_files=...) populates density_file."""
    from common.deck_toml import flatten_gw_bse_toml, load_toml_deck
    from gw.gw_config import ForcesConfig, LorraxConfig, refuse_unsupported_forces

    # 1. ForcesConfig syncs density_file when only density_files is passed
    fc = ForcesConfig(density_files=("a.h5", "b.h5"))
    assert fc.density_file == "a.h5, b.h5"
    assert ForcesConfig(density_files=("only.h5",)).density_file == "only.h5"

    # 2. Duplicate state indices refuse with GATE forces_values
    for bad_states in ("1, 1", "1-3, 2-4"):
        deck = tmp_path / "dup.in"
        deck.write_text(
            "[cohsex]\nsys_dim = 3\nnval = 2\nncond = 2\nnumber_bands = 16\ncompute_mode = tangential\n"
            "w_band_tail = true\ngw_density_file = eigenvectors.h5\n"
            f"gw_density_state = {bad_states}\n"
        )
        with pytest.raises(ValueError, match="GATE forces_values"):
            LorraxConfig.from_input_file(str(deck))

    cfg_stub = NS(
        forces=ForcesConfig(rpa=False, density_file="eigenvectors.h5", density_states=(2, 2)),
        screening=NS(w_band_tail=True), sys_dim=3, head=None,
    )
    with pytest.raises(ValueError, match="GATE forces_values"):
        refuse_unsupported_forces(cfg_stub)

    # 3. Empty TOML gw_density_file = [] refuses with GATE toml_invalid_value
    toml_deck = tmp_path / "lorrax.in"
    toml_deck.write_text("[system]\ncoulomb_truncation = \"none\"\n[gw]\ngw_density_file = []\n")
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        flatten_gw_bse_toml(load_toml_deck(str(toml_deck)), path=str(toml_deck))
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        LorraxConfig.from_input_file(str(toml_deck))

    # 4. gw_jax._forces_file_rows checks density_files even when density_file is empty
    from gw.gw_jax import _forces_file_rows
    cfg_rows = NS(
        paths=None, input_dir=str(tmp_path), restart=False,
        forces=NS(rpa=False, density_file="", density_files=("a.h5",)),
    )
    rows = _forces_file_rows(args=None, config=cfg_rows, input_dir=str(tmp_path), tensors_filename=None, report=None)
    labels = [r[0] for r in rows]
    assert "GW carrier/exciton forces" in labels and "Structured forces (HDF5)" in labels


def test_8abd_p1_7_and_p2_5_single_window_load_and_states_bounds(cpu_mesh_2x2, monkeypatch):
    """8ABD P1-7 & P2-5: _finish_carriers loads states.window(stored) once (frees points/split
    after follow, keeps rows for slope.pairs) and States.of checks rotation window bounds."""
    from gw.forces import active, energies as en
    from gw.forces.planewaves import Orbitals, ROWS

    # 1. P2-5: States.of bounds check
    u = np.broadcast_to(np.eye(4, dtype=np.complex128), (1, 4, 4)).copy()
    dm = np.zeros((1, 3, 3), dtype=np.complex128)
    dm[0, 0, 0], dm[0, 2, 2] = -1.0, 1.0
    e = np.array([[0.0, 0.5, 1.5, 2.0, 2.5, 3.0]], dtype=np.float64)
    # lo < 0 (kernel.first=0 < rotation_first=1)
    k_lo = NS(first=0, rotation_first=1, density_matrix=dm, rotation=u)
    with pytest.raises(ValueError, match="GATE exciton_gradient_qp_rotation"):
        active.States.of(k_lo, e)
    # lo + n_dm > rotation.shape[2] (2 + 3 = 5 > 4)
    k_hi = NS(first=3, rotation_first=1, density_matrix=dm, rotation=u)
    with pytest.raises(ValueError, match="GATE exciton_gradient_qp_rotation"):
        active.States.of(k_hi, e)

    # 2. P1-7: _finish_carriers calls states.window(stored) exactly ONCE
    mesh = cpu_mesh_2x2
    rows_arr = jax.device_put(jnp.zeros((1, 4, 4), dtype=jnp.complex128), NamedSharding(mesh, ROWS))
    pts_arr = jax.device_put(jnp.zeros((1, 4, 4), dtype=jnp.complex128), NamedSharding(mesh, ROWS))
    split_arr = jax.device_put(jnp.zeros((1, 4, 4), dtype=jnp.float64), NamedSharding(mesh, ROWS))
    win_orb = Orbitals(rows_arr, pts_arr, np.zeros((1, 4)), 0, 4, split_arr)
    win_loads = [0]

    class _SpyStates:
        first = 0
        mix = np.broadcast_to(np.eye(4, dtype=np.complex128), (1, 4, 4)).copy()
        weight = np.array([[-1.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        energy = np.array([[0.0, 0.5, 1.5, 2.0]], dtype=np.float64)

        def window(self, _stored):
            win_loads[0] += 1
            return win_orb, self, np.ones((1, 4), dtype=np.complex128)

    st_obj = _SpyStates()
    prep = NS(
        mesh=mesh, energy=np.array([[0.0, 0.5, 1.5, 2.0]]), n_occ=2, shift=0.0,
        states=st_obj, carriers=np.array([[-1.0, 0.0, 1.0, 0.0]]),
        groups=[range(0, 1)], q_weight=np.array([1.0]),
        frame=NS(get=lambda *_a: jnp.zeros((1, 4, 4))),
        receipt={}, lap=lambda *_a, **_k: None,
    )
    stored_stub = NS(mesh=mesh, spheres=NS(partner=None), prep=prep, bands=win_orb)
    field_stub = NS(
        other=None,
        v_xc=lambda: np.zeros(4),
        replaced=lambda: np.zeros(4),
        on=lambda _v, o: jnp.zeros_like(o.rows),
        density=lambda _o, _h: np.zeros(4),
    )
    work = NS(prep=prep, stored=stored_stub, field=field_stub)

    z_chi = NS(release=lambda: None)
    z_line = NS(put=lambda *_a: None, release=lambda: None, prep=prep, get=lambda *_a: jnp.zeros((1, 4, 4)))
    pulls = NS(release=lambda: None, get=lambda *_a: jnp.zeros((1, 4, 4)))
    follow_win_seen = []

    def _spy_follow(_w, _k, _st, window, _phase, _outer, _terms, _z, _p, _r, _fp, _b, _tol, captured):
        follow_win_seen.append(window)
        captured[1] = np.zeros((1, 4), dtype=np.float64)
        return NS(local=0.0, projector=0.0), jnp.zeros_like(rows_arr), (window, jnp.zeros_like(rows_arr))

    with monkeypatch.context() as mp:
        mp.setattr(en, "Backward", lambda _s: NS())
        mp.setattr(
            en, "_response_slope",
            lambda *_a, **_k: NS(
                pairs=[(win_orb, jnp.zeros_like(rows_arr))],
                local=0.0, projector=0.0, xc=0.0, start=0.0, rhs=jnp.zeros_like(rows_arr),
            ),
        )
        mp.setattr(en, "_subtract", lambda *_a, **_k: None)
        mp.setattr(en, "rotated", lambda _st, w, *_a: Orbitals(jnp.zeros_like(w.rows), jnp.zeros_like(w.points), np.zeros((1, 4)), 0, 4, None))
        mp.setattr(en, "follow", _spy_follow)
        mp.setattr(en, "_internal_bands", lambda *_a, **_k: None)
        mp.setattr(en.algebra, "face_ops", lambda _m: NS(lin=lambda *_a, **_k: jnp.zeros((1, 4, 4))))
        _parts, slope_out = en._finish_carriers(
            work, (0.0, 0.0, 0.0), z_chi, z_line, pulls,
            rule=NS(c=np.zeros((1, 1)), points=(), error=0.0), waves=(), terms=[],
            p=prep.carriers, depth=(0.1, 0.1), held=(prep.carriers != 0.0), kernel=None, cell=None,
        )

    assert win_loads[0] == 1
    assert follow_win_seen == [win_orb]
    assert pts_arr.is_deleted() and split_arr.is_deleted()
    assert not rows_arr.is_deleted()
    assert slope_out.pairs[-1][0].rows is rows_arr
    rows_arr.delete()


def test_p0_2_p0_3_p0_5_dynamic_session_upfront_8_rows_and_set_atoms_isolation(cpu_mesh_2x2, tmp_path, monkeypatch):
    """P0-2/P0-3/P0-5: ForceSession(specs=(), rpa=True, allow_dynamic_states=True) allocates 8 rows upfront
    for closure/stored and runs run_rpa() -> run_state(is_first=False); sequential rpa_forces + carrier_forces
    isolate set-0 (row=0) vs set-1 (row=4) atoms on Closure."""
    from dataclasses import replace as _dc_replace
    from tests.unit.test_unit_band_tail_forces_handoff import (
        _build_exact_insulator_bundle,
        _make_config,
        _patch_local_dft_for_exact_bundle,
    )
    import psp.ionic_gspace as ionic_gspace
    import psp.vnl_ops as vnl_ops
    from gw.forces import energies as forces_energies, meanfield as mf_mod
    from gw.forces.driver import ForceSession, ForceStateSpec

    mesh = cpu_mesh_2x2
    fx = _build_exact_insulator_bundle(
        mesh, kgrid=(1, 1, 1), grid=(6, 6, 6), n_mu=8, n_occ=1, nb_sigma=4, n_stored=10, seed=20261231,
    )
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

    cfg = _make_config(sigma_band_tail=False, rpa_forces=True, forces_only=True)
    cfg.input_dir = str(tmp_path)
    cfg.nlcc = False
    cfg.level_shift = ""
    cfg.forces.frequencies = 6
    cfg.forces.density_files = ()
    cfg.forces.density_states = ()
    n_r = int(np.prod(fx.wfn.fft_grid))

    class _MinField:
        other = None
        _real_gamma = False

        def as_complex(self, x):
            return x

        def __init__(self, prep, stored):
            self.prep, self.stored, self.mesh = prep, stored, prep.mesh
            self.setup = NS(atom_tau=fx.wfn.atom_crys, atom_z=fx.wfn.atom_types, total_R=1)
            self.grid = prep.crystal.grid
            self.short_waves = jnp.ones((1, 1, 1))
            self.ground = (np.ones(n_r, dtype=np.float64) / float(n_r),)
            self.volume_element = float(fx.wfn.cell_volume) / float(n_r)
            self.missing = np.zeros(n_r, dtype=np.float64)
            self.nlcc = False

        def v_xc(self):
            return np.zeros(n_r, dtype=np.float64)

        def replaced(self):
            return np.zeros(n_r, dtype=np.float64)

        def on(self, _v, orbitals):
            return jnp.zeros_like(orbitals.rows)

        def density(self, _o, _c):
            return np.zeros(n_r, dtype=np.float64)

        def shifted(self, x, _o, **_kw):
            return x * 2.0

        def rest(self):
            pass

        def release(self):
            pass

        def force(self, _slope, *, symmetrize=True, return_parts=False, stats=None):
            g = np.zeros((2, 3), dtype=np.float64)
            return (g, {"local_ionic_nlcc": g, "nonlocal": g, "nonlocal_explicit": g}) if return_parts else g

    class _MinClosure:
        aside = staticmethod(nullcontext)

        def __init__(self, prep, *_a, **_kw):
            self.prep = prep
            self.crystal = prep.crystal
            self.seen_atoms: list[tuple[int, object]] = []

        def __call__(self, _pulls, row, orbitals, _weight):
            self.seen_atoms.append((row, self.crystal.atoms))
            return jnp.zeros_like(orbitals.rows), jnp.zeros_like(orbitals.rows), np.zeros(n_r), np.zeros((2, 3))

        def release(self):
            pass

    p_a = np.zeros((1, 4), dtype=np.float64)
    p_a[0, 0], p_a[0, 1] = -1.0, 1.0
    spec_a = ForceStateSpec(name="dyn_A", carriers=p_a, kind="carriers", description="dyn", source_file="a.h5")

    with monkeypatch.context() as mp:
        mp.setattr(forces_energies, "MeanField", _MinField)
        mp.setattr(forces_energies, "Closure", _MinClosure)
        mp.setattr(ionic_gspace, "ionic_gradient", lambda *_a, **_k: np.zeros((2, 3)))
        mp.setattr(vnl_ops, "build_vnl_setup", lambda *_a, **_k: NS(total_R=0))
        mp.setattr(mf_mod, "head_wanted", lambda _c: False)
        mp.setattr(forces_energies, "head_wanted", lambda _c: False)

        with ForceSession(
            fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op, zeta_source=fx.zeta_source,
            mesh_xy=mesh, specs=(), rpa=True, frequencies=6, allow_dynamic_states=True,
        ) as sess:
            # P0-2: upfront 8-row allocation even when carriers=None at init!
            assert sess.prep.closure.n == 8 and sess.prep.stored.n == 8
            stored_id_before = id(sess.prep.stored)
            sess.run_rpa()
            sess.run_state(spec_a, broadening=0.02, is_first=False)
            assert id(sess.prep.stored) == stored_id_before
            assert sess.work.chi.parts[1] is sess.prep.stored

            # P0-2: when _atoms_set0 is not _atoms_set1, _outer_slope isolates set-0 (row=0) vs set-1 (row=4).
            a0, a1 = NS(a=0), NS(a=1)
            sess.prep._atoms_set0 = a0
            sess.prep._atoms_set1 = a1
            sess.work.closure.crystal = _dc_replace(sess.work.closure.crystal, atoms=a0)
            sess.work.closure.seen_atoms.clear()
            forces_energies.rpa_forces(sess.work, return_parts=True)
            forces_energies.carrier_forces(sess.work, broadening=0.02, return_parts=True)
            assert sess.work.closure.seen_atoms == [(0, a0), (0, a0), (4, a1)]
            assert sess.work.closure.crystal.atoms is a0
    fx.v_op.values.delete()
