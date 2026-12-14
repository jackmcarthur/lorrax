"""Consolidated LORRAX test suite: ``tests/unit/test_unit_exciton_bands.py``.

Covers: test_exciton_bands_retired_flags_cpu, test_exciton_bands_table_and_refusals_cpu, test_exciton_exchange_momentum_cpu, test_exciton_qp_inputs_cpu, test_exciton_storage_memory_cpu, test_refit_coulomb_gram_cpu, test_refit_device_integration_cpu, test_refit_zeta_q_labels_cpu, test_galerkin_refit_residual_cpu.
"""

# ==========================================================================
# Source: tests/test_exciton_bands_retired_flags_cpu.py
# ==========================================================================
import os
import subprocess
import sys
from pathlib import Path

import pytest

from runtime import renames

PROGRAM = "bse.exciton_bands"
ROOT = Path(__file__).parents[2]

RETIRED = [
    (["--refit-points", "0,8,15"], "`--refit-points`", "--vq-mode refit"),
    (["--refit-points=0,8,15"], "`--refit-points`", "--vq-mode refit"),
    (["--rerun-check"], "`--rerun-check`", "solved once"),
    (["--skip-rerun-check"], "`--skip-rerun-check`", "drop the flag"),
    (["--extra-q", "0.1,0,0;0,0.1,0"], "`--extra-q`", "K_POINTS crystal_b"),
    (["--head-minibz-average"], "deck key `head_minibz_average`", "head_minibz_average = true"),
    (["--w-head-densify", "srlr"], "deck key `w_head_densify`", "only value"),
    (["--vq-mode", "both"], "`--vq-mode both`", "--vq-mode refit"),
    (["--vq-mode=both"], "`--vq-mode both`", "--vq-mode refit"),
]


@pytest.mark.parametrize("argv, named, hint", RETIRED)
def test_a_retired_flag_refuses_by_name_with_the_date_and_the_remedy(argv, named, hint):
    lines = renames.old_cli_flags(["-i", "cohsex.in", *argv], program=PROGRAM)
    assert len(lines) == 1, lines
    assert named in lines[0] and "retired 2026-12-01" in lines[0] and hint in lines[0], lines[0]


def test_the_refusal_is_the_drivers_own_not_another_programs():
    assert renames.old_cli_flags(["--rerun-check", "--vq-mode", "both"],
                                 program="bse.bse_jax") == []


@pytest.mark.parametrize("argv", [
    # The MoS2 tutorial command line.
    ["-i", "x.in", "--vq-mode", "refit", "--refit-window", "bse", "--cert-grade",
     "visualization", "--q-per-segment", "1", "--out-prefix", "X", "--report-file", "Y"],
    # The driver suite (tests/hsuite/chain.py).
    ["-i", "excited.in", "--vq-mode", "ongrid", "--q-per-segment", "1", "--px", "2",
     "--py", "2", "--out-prefix", "exciton", "--report-file", "exciton.out"],
    ["-i", "x.in", "--vq-mode=interp", "--refit-guard-bands", "4", "--refit-r-chunk", "512",
     "--a-band", "3", "--alpha", "0.3", "--eps-tik", "1e-4", "--w-coarse-grid", "2,2,1"],
])
def test_the_kept_command_lines_are_not_refused(argv):
    assert renames.old_cli_flags(argv, program=PROGRAM) == []
    exb = import_exciton_bands()
    args = exb.build_parser().parse_args(argv)
    assert args.input


@pytest.mark.parametrize("flag", ["--refit-points", "--rerun-check", "--skip-rerun-check",
                                  "--extra-q", "--head-minibz-average", "--w-head-densify"])
def test_the_parser_no_longer_has_the_retired_flags(flag, capsys):
    exb = import_exciton_bands()
    ap = exb.build_parser()
    assert flag not in ap._option_string_actions
    with pytest.raises(SystemExit):
        ap.parse_args(["-i", "x.in", flag, "1"])
    with pytest.raises(SystemExit):
        ap.parse_args(["-i", "x.in", "--vq-mode", "both"])


def test_the_driver_start_refuses_a_retired_flag_before_anything_runs(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), JAX_PLATFORMS="cpu",
               OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-m", "bse.exciton_bands", "-i", str(tmp_path / "none.in"),
         "--vq-mode", "both"],
        env=env, cwd=tmp_path, text=True, capture_output=True, timeout=300)
    assert result.returncode != 0
    assert "retired 2026-12-01" in result.stdout + result.stderr


# ==========================================================================
# Source: tests/test_exciton_bands_table_and_refusals_cpu.py
# ==========================================================================
import ast
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from tests._wave_fixtures import import_bse_jax, import_exciton_bands  # noqa: E402
from bse.exchange_path import path_routes  # noqa: E402
from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402

SOURCE = Path(__file__).parents[2] / "src/bse/exciton_bands.py"


# ---------------------------------------------------------------- (a) the mode column
def _table(route):
    exb = import_exciton_bands()
    Qpath = np.array([[0., 0., 0.], [.25, 0., 0.], [.5, 0., 0.], [1., 0., 0.]])
    x_path = np.array([0., .25, .5, 1.])
    evs = np.arange(8, dtype=float).reshape(4, 2) / exb.RY2EV
    rows = exb._dat_rows(evs, x_path, Qpath, path_routes(Qpath, route))
    return [row.split() for row in rows]


@pytest.mark.parametrize("route", ["interp", "refit", "ongrid"])
def test_the_mode_column_names_the_route_that_produced_each_row(route):
    rows = _table(route)
    # Γ and the next lattice point take the production q=0 tile on every route.
    assert [r[5] for r in rows] == ["gamma", route, route, "gamma"]
    assert [int(r[0]) for r in rows] == [0, 1, 2, 3]
    np.testing.assert_allclose([float(v) for v in rows[2][1:5]], [.5, .5, 0., 0.])
    np.testing.assert_allclose([float(v) for v in rows[2][6:]], [4., 5.], atol=1e-6)


def test_the_mode_column_keeps_its_width_so_the_levels_stay_aligned():
    exb = import_exciton_bands()
    Qpath = np.array([[0., 0, 0], [.25, 0, 0], [.3, 0, 0]])
    rows = exb._dat_rows(np.zeros((3, 1)), [0., 1., 2.], Qpath,
                         ["gamma", "refit", "interp"])
    assert len({len(r) for r in rows}) == 1
    assert len({r.rindex("0.000000") for r in rows}) == 1


def test_the_writer_no_longer_hardcodes_interp():
    assert 'mode = "interp"' not in SOURCE.read_text()


# ------------------------------------------------------- (b) the on-grid gate is a refusal
def _gate_inputs():
    import jax
    from jax.sharding import Mesh
    mesh = Mesh(np.array(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    rng = np.random.default_rng(3)
    nk, nc, ns, mu = 2, 2, 1, 4
    psi = (rng.normal(size=(nk, nc, ns, mu)) + 1j * rng.normal(size=(nk, nc, ns, mu)))
    # Orthonormal bands at each k, so the overlap of a cache with itself is the identity.
    psi = np.stack([np.linalg.qr(p.reshape(nc, -1).T)[0].T.reshape(nc, ns, mu)
                    for p in psi]).astype(np.complex64)
    eps = np.sort(rng.normal(size=(nk, nc)), axis=1).astype(np.float32)
    data = dict(eps_c=jax.numpy.asarray(eps), psi_c_X=jax.numpy.asarray(psi), n_cond=nc)
    return mesh, psi, eps, data


def test_the_on_grid_gate_passes_a_consistent_cache():
    exb = import_exciton_bands()
    import jax.numpy as jnp
    mesh, psi, eps, data = _gate_inputs()
    d_eps, smin = exb.gate_htransform_vs_stored(jnp.asarray(psi), jnp.asarray(eps), data, mesh)
    assert d_eps < 1e-6 and smin > 0.99


def test_the_on_grid_gate_refuses_an_energy_error_above_its_limit_naming_both_numbers():
    exb = import_exciton_bands()
    import jax.numpy as jnp
    mesh, psi, eps, data = _gate_inputs()
    with pytest.raises(RuntimeError, match="GATE exb_htransform_on_grid") as err:
        exb.gate_htransform_vs_stored(jnp.asarray(psi), jnp.asarray(eps + .06), data, mesh)
    assert "816.3 meV" in str(err.value) and "680.3 meV" in str(err.value)


def test_the_on_grid_gate_refuses_a_lost_subspace():
    exb = import_exciton_bands()
    import jax.numpy as jnp
    mesh, psi, eps, data = _gate_inputs()
    other = np.zeros_like(psi)
    stored = np.zeros_like(psi)
    other[..., 2:] = psi[..., 2:]
    stored[..., :2] = psi[..., :2]
    data["psi_c_X"] = jnp.asarray(stored)
    with pytest.raises(RuntimeError, match="GATE exb_htransform_on_grid.*min-sval = 0.000"):
        exb.gate_htransform_vs_stored(jnp.asarray(other), jnp.asarray(eps), data, mesh)


def test_the_on_grid_gate_has_no_assert_python_dash_O_would_remove():
    tree = ast.parse(SOURCE.read_text())
    gate = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "gate_htransform_vs_stored")
    assert not [n for n in ast.walk(gate) if isinstance(n, ast.Assert)]


# ----------------------------------- (c) degeneracy_check_override against band_degeneracy
def _exb_deck(lines):
    fd = tempfile.NamedTemporaryFile("w", suffix=".in", delete=False)
    fd.write("[cohsex]\nsys_dim = 3\nnval = 5\nncond = 5\ncentroids_file = centroids_frac.txt\n"
             "number_val_bands_fine = 3\nnumber_cond_bands_fine = 3\n"
             + "".join(f"{line}\n" for line in lines))
    fd.close()
    return fd.name


def _exb_settings(lines):
    exb = import_exciton_bands()
    ap = exb.build_parser()
    args = ap.parse_args(["-i", _exb_deck(lines)])
    exb.deck_settings(ap, args)
    return args


SENTENCE = ("`degeneracy_check_override` is band_degeneracy = off; "
            "the deck also sets band_degeneracy = strict")


def test_the_override_with_an_explicit_band_degeneracy_refuses_as_bse_jax_does(capsys):
    bse_jax = import_bse_jax()
    lines = ["band_degeneracy = strict", "degeneracy_check_override = true"]
    with pytest.raises(SystemExit):
        _exb_settings(lines)
    exb_err = capsys.readouterr().err
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck(lines)])
    jax_err = capsys.readouterr().err
    assert SENTENCE in exb_err and SENTENCE in jax_err


@pytest.mark.parametrize("lines, mode", [
    (["degeneracy_check_override = true"], "off"),
    (["band_degeneracy = off", "degeneracy_check_override = true"], "off"),
    (["band_degeneracy = snap"], "snap"),
    ([], "strict"),
])
def test_the_override_without_a_conflict_still_means_off(lines, mode):
    assert _exb_settings(lines).band_degeneracy == mode


# ==========================================================================
# Source: tests/test_exciton_exchange_momentum_cpu.py
# ==========================================================================
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


def _functions(path, names, namespace):
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def _host_owners(monkeypatch, metric):
    # Only placement and the expensive fit/evaluator are substituted. The
    # native route selection, certification rows and exporter call are real.
    root = Path(__file__).parents[2]
    package = ModuleType("bse")
    package.__path__ = []
    owner = ModuleType("bse.exchange_path")
    vq = ModuleType("bse.vq_interp")
    vq.refit_vq = lambda _zx, _rst, q, *_a, **_kw: metric(q)
    package.vq_interp = vq
    for name, module in (("bse", package), ("bse.exchange_path", owner),
                          ("bse.vq_interp", vq)):
        monkeypatch.setitem(sys.modules, name, module)
    put = lambda x, *_a, **_kw: np.asarray(x)
    namespace = dict(__package__="bse", np=np, jnp=np,
                     jax=SimpleNamespace(device_put=put, jit=lambda fn, **_kw: fn),
                     NamedSharding=lambda *_a: None, P=lambda *_a: None,
                     device_put_process_local=put, log=SimpleNamespace(info=lambda *_: None))
    _functions(root/"src/bse/exchange_path.py",
               {"exchange_tile_momentum", "_tile_index", "_slice_ongrid_herm", "_hermitize",
                "is_gamma_q", "exchange_tiles"},
               namespace)
    owner.__dict__.update(namespace)
    exporter = dict(namespace, _log=lambda *_: None)
    _functions(root/"src/bse/bsemat_export.py", {"exchange_tile_momentum", "exchange_tile"}, exporter)
    return owner, exporter["exchange_tile"]


def _plane_wave_fixture():
    # Complete real-space centroid basis: no ISDF approximation. G are a 3D
    # plane-wave subset (Gx,0,0); the fields are constant in y,z. The smooth
    # transition densities fit below Nyquist, so the discrete Fourier map is exact.
    n = 11
    x = np.arange(n)/n
    g = np.fft.fftfreq(n, d=1/n)
    fourier = np.exp(-2j*np.pi*g[:, None]*x[None, :])/np.sqrt(n)
    rho = np.stack((np.exp(2j*np.pi*x)+.4j*np.exp(6j*np.pi*x),
                    .5*np.exp(-4j*np.pi*x)+np.exp(2j*np.pi*x)))

    def coulomb(q):
        k2 = (g+q[0])**2 + q[1]**2 + q[2]**2
        values = np.zeros(n)
        np.divide(4*np.pi, k2, out=values, where=k2 > 1e-15)
        return values

    def metric(q):
        # The producer's declared V_mu,nu(q)=sum_G conj(zeta_mu) v(q+G) zeta_nu.
        return fourier.conj().T @ (coulomb(q)[:, None]*fourier)

    def literal(q):
        density_g = rho @ fourier.T
        return (density_g.conj()*coulomb(q)[None, :]) @ density_g.T

    return n, rho.conj(), metric, literal


@pytest.mark.parametrize("route", ["ongrid", "refit", "interp"])
def test_native_exchange_and_certificate_match_plane_wave_sum(monkeypatch, route):
    n, pair, metric, literal = _plane_wave_fixture()
    owner, _ = _host_owners(monkeypatch, metric)
    grid = np.array([4, 1, 1])
    stored = np.stack([metric(np.array([q, 0., 0.]))
                       for q in np.fft.fftfreq(4)], axis=-1)[:, :, :, None, None]
    q = np.array([.25, 0., 0.])
    gamma = 3*np.eye(n)  # The exact-Q=0 production shortcut must remain intact.
    rows, _, _, count = owner.exchange_tiles(
        np.array([q, np.zeros(3)]), route=route, mesh_xy=None,
        V_q0=gamma, V_ongrid=stored, kgrid_vq=grid, n_rmu=n, n_rmu_pad=n,
        refit=(None, None), interp=(None, {"V_SRc": None},
            lambda momentum, *_a: metric(momentum), None, None),
        cert_idx=(0,))
    for index in (0, 2):  # Native solve and on-grid certificate.
        actual = pair @ rows[index] @ pair.conj().T
        np.testing.assert_allclose(actual, literal(q), rtol=2e-14, atol=1e-12)
    np.testing.assert_array_equal(rows[1], gamma)
    assert count == 1
    # A real signed-momentum oracle: the old tile gives a different operator.
    assert np.max(np.abs(pair @ metric(-q) @ pair.conj().T-literal(q))) > 1.


def test_bgw_exporter_preserves_its_positive_q_plane_wave_contract(monkeypatch):
    n, pair, metric, literal = _plane_wave_fixture()
    _, export = _host_owners(monkeypatch, metric)
    stored = np.stack([metric(np.array([q, 0., 0.]))
                       for q in np.fft.fftfreq(4)], axis=-1)[:, :, :, None, None]
    q = np.array([.25, 0., 0.])
    actual, _ = export(q, 2, data={"V_q0":np.eye(n), "V_q_full":stored},
                       input_file="unused", restart="unused", grid=(4,1,1),
                       n_rmu=n, n_rmu_pad=n, mesh_xy=None)
    np.testing.assert_allclose(pair @ actual @ pair.conj().T,
                               literal(q), rtol=2e-14, atol=1e-12)


# ==========================================================================
# Source: tests/test_exciton_qp_inputs_cpu.py
# ==========================================================================
import ast
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


def _qp_owner(monkeypatch, coarse, corrected):
    # Exercise the production routing owner without starting MPI/JAX; only
    # immutable file reads and the pre-existing coarse reslicer are replaced.
    source = Path(__file__).parents[2] / "src/bse/bse_window.py"
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "apply_eqp_to_bse_window")
    module = ModuleType("file_io.restart_bundle")
    module.read_metadata = lambda _path: {"energies": coarse}
    package = ModuleType("file_io")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "file_io", package)
    monkeypatch.setitem(sys.modules, "file_io.restart_bundle", module)
    calls = []

    def corrections(energies, *_args, **kwargs):
        np.testing.assert_array_equal(energies, coarse)
        assert kwargs["state_artifact_path"] == "restart.h5"
        return corrected.copy()

    def reslice(*_args, **_kwargs):
        calls.append("coarse reslice")
        v = np.column_stack((corrected[:, 1], np.full(len(coarse), -1e6)))
        c = np.column_stack((corrected[:, 2], np.full(len(coarse), +1e6)))
        return v, c, 2

    namespace = dict(DEFAULT_MODE="error", DEGENERACY_TOL_RY=1e-4,
                     _log0=lambda _: None, os=os, RYD_TO_EV=13.6056980659,
                     refuse_eqp_on_a_qp_wfn=lambda *_: None,
                     resolve_n_occ=lambda *_args, **_kwargs: 2,
                     apply_eqp_corrections=corrections,
                     apply_eqp_and_reslice_bands=reslice)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[node.name], calls


def test_densified_qp_payload_keeps_fine_grid_and_signed_padding(monkeypatch):
    coarse = np.array([[-3., -1., 2., 4.], [-2.8, -.9, 2.1, 4.2]])
    corrected = coarse + np.array([-.2, -.1, .4, .5])
    owner, calls = _qp_owner(monkeypatch, coarse, corrected)
    k = np.arange(7) / 7
    fine_v = np.column_stack((-1.1 + .2*np.cos(2*np.pi*k), np.full(7, -1e6)))
    fine_c = np.column_stack((2.4 + .3*np.sin(2*np.pi*k), np.full(7, +1e6)))
    data = dict(densified=True, n_val=1, n_cond=1, eps_v=fine_v,
                eps_c=fine_c, psi_c_X=np.zeros((7, 2, 1, 3)))
    before_v, before_c = fine_v.copy(), fine_c.copy()
    full = owner(data, "restart.h5", "eqp.dat", "gw.in", mesh_shape=(2, 2))
    np.testing.assert_array_equal(full, corrected)
    assert data["eps_v"] is fine_v and data["eps_c"] is fine_c
    np.testing.assert_array_equal(fine_v, before_v)
    np.testing.assert_array_equal(fine_c, before_c)
    assert not calls


def test_native_qp_reslice_and_unmarked_grid_mismatch_remain_guarded(monkeypatch):
    coarse = np.array([[-3., -1., 2., 4.], [-2.8, -.9, 2.1, 4.2]])
    corrected = coarse + np.array([-.2, -.1, .4, .5])
    owner, calls = _qp_owner(monkeypatch, coarse, corrected)
    data = dict(densified=False, n_val=1, n_cond=1, psi_c_X=np.zeros((2, 2, 1, 3)))
    full = owner(data, "restart.h5", "eqp.dat", "gw.in", mesh_shape=(2, 2))
    np.testing.assert_array_equal(full, corrected)
    np.testing.assert_array_equal(data["eps_v"][:, 0], corrected[:, 1])
    np.testing.assert_array_equal(data["eps_c"][:, 0], corrected[:, 2])
    assert np.all(data["eps_v"][:, 1] == -1e6)
    assert np.all(data["eps_c"][:, 1] == +1e6)
    assert calls == ["coarse reslice"]
    data["psi_c_X"] = np.zeros((7, 2, 1, 3))
    with pytest.raises(ValueError, match="native restart grid"):
        owner(data, "restart.h5", "eqp.dat", "gw.in", mesh_shape=(2, 2))


def test_continuum_matches_literal_same_k_transition_minimum():
    source = Path(__file__).parents[2] / "src/bse/exciton_bands.py"
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "_continuum_threshold_ry")
    node.decorator_list = []  # Pure array identity; no JAX/device bootstrap.
    namespace = {"jnp": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    rng = np.random.default_rng(417)
    ev = rng.normal(-2., .5, (7, 2))
    ec = rng.normal(+2., .5, (3, 7, 3))
    # Deliberately attractive pad values prove only logical bands are read.
    ev_pad = np.pad(ev, ((0, 0), (0, 2)), constant_values=+1e6)
    ec_pad = np.pad(ec, ((0, 0), (0, 0), (0, 1)), constant_values=-1e6)
    actual = namespace[node.name](ec_pad, ev_pad, n_val=2, n_cond=3)
    expected = np.array([min(ec[q, k, c]-ev[k, v]
                            for k in range(7) for c in range(3) for v in range(2))
                         for q in range(3)])
    np.testing.assert_array_equal(actual, expected)


# ==========================================================================
# Source: tests/test_exciton_storage_memory_cpu.py
# ==========================================================================
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import runtime  # Install BLAS policy before numerical libraries in the subprocess.
import h5py
import numpy as np
import pytest


ROOT__exciton_storage_memory = Path(__file__).parents[2]
SOURCE__exciton_storage_memory = ROOT__exciton_storage_memory / "src/bse/exciton_bands.py"


def _owners(names, namespace):
    nodes = [node for node in ast.parse(SOURCE__exciton_storage_memory.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE__exciton_storage_memory), "exec"), namespace)
    return namespace


def _zeta(path, rows, *, grid=(3, 3, 1), complete=True):
    with h5py.File(path, "w") as f:
        f["mf_header/kpoints/kgrid"] = grid
        f["isdf_header/zeta_layout"] = np.bytes_("G_flat")
        f["isdf_header/zeta_is_done"] = complete
        # Large sparse datasets: a count preflight must never read these.
        f.create_dataset("zeta_q_G", (rows, 10000, 10000), dtype="c16", chunks=True)
        f.create_dataset("isdf_header/gvec_components", (rows, 3, 10000), dtype="i4")


def test_exchange_storage_preflight_reads_counts_and_precedes_wavefunctions(tmp_path, monkeypatch):
    owner = _owners({"require_zeta_for_interp"}, dict(os=os, np=np))["require_zeta_for_interp"]
    restart = tmp_path / "isdf_tensors.h5"
    zeta = tmp_path / "zeta_q.h5"
    _zeta(zeta, 3)
    read = h5py.Dataset.__getitem__
    seen = []

    def scalar_metadata(dataset, key):
        seen.append(dataset.name)
        assert dataset.name in ("/mf_header/kpoints/kgrid", "/isdf_header/zeta_layout",
                                "/isdf_header/zeta_is_done")
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", scalar_metadata)
    assert owner(restart, "ongrid", (3, 3, 1)) == "" and not seen
    assert owner(restart, "refit", (3, 3, 1)) == str(zeta)
    with pytest.raises(SystemExit, match=r"3 of 9.*--vq-mode=refit"):
        owner(restart, "interp", (3, 3, 1))
    with pytest.raises(SystemExit, match="coarse WFN grid"):
        owner(restart, "refit", (9, 1, 1))
    _zeta(zeta, 9)
    assert owner(restart, "interp", (3, 3, 1)) == str(zeta)
    _zeta(zeta, 3, complete=False)
    with pytest.raises(SystemExit, match="incomplete"):
        owner(restart, "refit", (3, 3, 1))
    _zeta(zeta, 10)
    with pytest.raises(SystemExit, match="10 rows for a 9-q grid"):
        owner(restart, "refit", (3, 3, 1))
    # The refusal must run before either fine-grid BSE loading or path Φ.
    tree = ast.parse(SOURCE__exciton_storage_memory.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = {name: [n.lineno for n in ast.walk(main)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == name]
             for name in ("require_zeta_for_interp", "load_bse_data_from_restart_sharded",
                          "compute_wfns_fi")}
    assert len(calls["require_zeta_for_interp"]) == 1
    assert calls["require_zeta_for_interp"][0] < min(
        calls["load_bse_data_from_restart_sharded"] + calls["compute_wfns_fi"])


def _compiled_stack_controls():
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.sharding_fit import fit_sharding

    jax.config.update("jax_enable_x64", True)
    namespace = _owners({"_conduction_stack_program", "build_conduction_stacks"},
                        dict(jax=jax, jnp=jnp, partial=partial,
                             NamedSharding=NamedSharding, P=P, PAD_EPS_GUARD_RY=1000.))
    records = []
    for p in (1, 2):
        mesh = Mesh(np.array(jax.devices("cpu")[:p*p]).reshape(p, p), ("x", "y"))
        rep = NamedSharding(mesh, P())
        for nc, ns, mu, ncp, mup in ((4, 2, 8, 4, 8), (3, 2, 7, 4, 8),
                                     (1, 1, 8, 2, 8), (4, 2, 7, 4, 8)):
            shape = (3, 4, nc, ns, mu)
            values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
            values = values + 1j*(values[::-1] + .25)
            energies = np.arange(3*4*nc, dtype=np.float64).reshape(12, nc)
            yspec = fit_sharding(mesh, P(None, None, None, "y"), (12, nc, ns, mu))
            # The consuming owner receives device-owned buffers. CPU device_put
            # may otherwise borrow aligned NumPy storage and prevent donation.
            y = jax.device_put(values.reshape(12, nc, ns, mu), yspec).copy()
            eps = jax.device_put(energies, rep).copy()
            # P1 explicitly exercises X/Y sharing one underlying allocation.
            tx = y if p == 1 else jax.device_put(values.reshape(12, nc, ns, mu).transpose(0, 3, 1, 2),
                   fit_sharding(mesh, P(None, "x", None, None), (12, mu, nc, ns)))
            bundle = SimpleNamespace(psi_rmu_Y=y, psi_rmuT_X=tx, enk_full=eps)
            program = namespace["_conduction_stack_program"](mesh, shape, (ncp, mup))
            memory = program.lower(y, eps).compile().memory_analysis()
            legacy = jax.jit(program.__wrapped__, out_shardings=(
                NamedSharding(mesh, P(None, None, None, None, "x")),
                NamedSharding(mesh, P(None, None, None, None, "y")), rep))
            old_memory = legacy.lower(y, eps).compile().memory_analysis()
            # Previously the unused X layout stayed live during this program.
            old_x_bytes = tx.addressable_shards[0].data.nbytes if tx is not y else 0
            price = lambda m: (m.argument_size_in_bytes + m.output_size_in_bytes
                               + m.temp_size_in_bytes - m.alias_size_in_bytes)
            old_price = price(old_memory) + old_x_bytes
            new_price = price(memory)
            assert new_price <= old_price
            if old_x_bytes or (nc, mu) == (ncp, mup):
                assert new_price < old_price
            pointers = {s.data.unsafe_buffer_pointer() for s in y.addressable_shards}
            actual = namespace["build_conduction_stacks"](bundle, 3, 4, nc, ncp, mu, mup, mesh)
            jax.block_until_ready(actual)
            expected = np.pad(values, ((0, 0), (0, 0), (0, ncp-nc), (0, 0), (0, mup-mu)))
            expected_eps = np.pad(energies.reshape(3, 4, nc),
                                  ((0, 0), (0, 0), (0, ncp-nc)), constant_values=1000.)
            np.testing.assert_array_equal(actual[0], expected)
            np.testing.assert_array_equal(actual[1], expected)
            np.testing.assert_array_equal(actual[2], expected_eps)
            assert bundle.psi_rmu_Y is bundle.psi_rmuT_X is bundle.enk_full is None
            if (nc, mu) == (ncp, mup):
                assert memory.alias_size_in_bytes >= memory.argument_size_in_bytes
                output_pointers = {s.data.unsafe_buffer_pointer() for a in actual[:2]
                                   for s in a.addressable_shards}
                assert pointers <= output_pointers
                assert y.is_deleted() and eps.is_deleted()
            records.append(dict(mesh=p*p, shape=shape, padded=(ncp, mup),
                                baseline_program_and_live_X_bytes=old_price,
                                candidate_program_bytes=new_price,
                                memory={key: int(getattr(memory, key)) for key in
                                        ("argument_size_in_bytes", "output_size_in_bytes",
                                         "temp_size_in_bytes", "alias_size_in_bytes")}))
        # A padded htransform result names its physical centroid count.
        # Preserve that authority while consuming its already-legal carrier.
        logical, carried = 13, (13 if p == 1 else 16)
        values = np.arange(3*3*2*carried).reshape(3, 3, 2, carried).astype(complex)
        values[..., logical:] = 0
        y = jax.device_put(values, fit_sharding(
            mesh, P(None, None, None, "y"), values.shape))
        energies = jax.device_put(np.arange(9.).reshape(3, 3), rep)
        bundle = SimpleNamespace(psi_rmu_Y=y, psi_rmuT_X=None, enk_full=energies,
                                 n_mu_logical=logical, n_mu_carrier=carried)
        actual = namespace["build_conduction_stacks"](
            bundle, 1, 3, 3, 4, logical, carried, mesh)
        wanted = np.pad(values[None], ((0, 0), (0, 0), (0, 1), (0, 0), (0, 0)))
        np.testing.assert_array_equal(actual[0], wanted)
        np.testing.assert_array_equal(actual[1], wanted)
        # A wrong basis must refuse before taking ownership of the buffers.
        bundle = SimpleNamespace(psi_rmu_Y=np.zeros((12, 4, 2, 7)),
                                 psi_rmuT_X=object(), enk_full=np.zeros((12, 4)))
        with pytest.raises(ValueError, match="restart bundle stores mu=8"):
            namespace["build_conduction_stacks"](bundle, 3, 4, 4, 4, 8, 8, mesh)
        assert bundle.psi_rmu_Y is not None and bundle.psi_rmuT_X is not None
    print(json.dumps(records))


def test_conduction_stacks_cpu_p1_p4_padding_alias_and_compiled_memory():
    pp = os.pathsep.join(
        p for p in (str(ROOT__exciton_storage_memory / "src"), str(ROOT__exciton_storage_memory), os.environ.get("PYTHONPATH", "")) if p
    )
    env = dict(os.environ, PYTHONPATH=pp,
               XLA_FLAGS="--xla_force_host_platform_device_count=4", OPENBLAS_NUM_THREADS="1",
               JAX_PLATFORMS="cpu")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stack-controls"],
                            env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"mesh": 4' in result.stdout


# ==========================================================================
# Source: tests/test_refit_coulomb_gram_cpu.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys


_CHILD = r'''
import gc
import json
import re
import sys
import weakref
import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from common.collectives import gather_to_host
from gw import v_q_g_flat as G
from lxkit import memory
from runtime.aot_memory import compiled_new_bytes
jax.config.update('jax_enable_x64', True)
side = int(sys.argv[1])
mesh = Mesh(np.asarray(jax.devices()).reshape(side, side), ('x', 'y'))
logical, ng, panel = 13, 11, 4
nmu = 16 if side == 2 else 18
zs = NamedSharding(mesh, P(None, ('x', 'y'), None))
vs = NamedSharding(mesh, P())
rng = np.random.default_rng(482 + side)
physical = rng.normal(size=(logical, ng)) + 1j*rng.normal(size=(logical, ng))
host = np.full((1, nmu, ng), np.nan + 1j*np.nan, np.complex128)
host[0, :logical] = physical
signed = np.linspace(-0.7, 1.3, ng)
signed[0] = 7.25
complex_weights = signed + 0.03j*np.arange(ng)
head_only = np.zeros(ng, np.complex128)
head_only[0] = 2.0 + 3.0j
weights_cases = (signed, complex_weights, head_only, np.zeros(ng))
original_admit = memory.admit
quotes = []
def observe(stage, routes, room, **kw):
    if stage == 'Coulomb G-flat Gram':
        quotes.append(routes[0][1].bytes())
    return original_admit(stage, routes, room, **kw)
memory.admit = observe
worst = 0.0
for nout in ((14, 18) if side == 2 else (15, 21)):
    z = jax.device_put(host, zs)
    before = np.asarray(gather_to_host(z))
    for weights in weights_cases:
        got = G.coulomb_gram_gflat(z, weights, mesh_xy=mesh,
            n_mu_logical=logical, n_mu_out=nout, g_chunk=panel)
        assert got.sharding == NamedSharding(mesh, P('x', 'y'))
        value = np.asarray(gather_to_host(got))
        want = np.zeros((nout, nout), np.complex128)
        # Literal weighted sum: neither v nor the right zeta is conjugated.
        want[:logical, :logical] = np.einsum('mg,g,ng->mn',
            physical.conj(), weights, physical, optimize=False)
        np.testing.assert_allclose(value, want, rtol=2e-13, atol=3e-13)
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[logical:], 0)
        np.testing.assert_array_equal(value[:, logical:], 0)
        scale = max(np.linalg.norm(want), 1.0)
        worst = max(worst, float(np.linalg.norm(value-want)/scale))
    # write_g0=False does not erase the G=0 column from the Gram.
    without_head = np.einsum('mg,g,ng->mn', physical.conj(),
        np.r_[0.0, signed[1:]], physical, optimize=False)
    with_head = np.einsum('mg,g,ng->mn', physical.conj(), signed,
        physical, optimize=False)
    assert np.linalg.norm(with_head-without_head) > 1.0
    np.testing.assert_array_equal(np.asarray(gather_to_host(z)), before)
    program = G._gflat_gram_program(mesh, nmu, ng, logical, nout, panel)
    executable = program.lower(
        jax.ShapeDtypeStruct((1, nmu, ng), np.complex128, sharding=zs),
        jax.ShapeDtypeStruct((ng,), np.complex128, sharding=vs)).compile()
    assert quotes[-1] == compiled_new_bytes(executable)
    # Inspect partitioned instructions, not global shape annotations: all
    # panel gathers remain bounded and legal crop/pad stays on mesh faces.
    hlo = executable.as_text()
    forbidden = {(1,nmu,ng), (nmu,ng), (1,nmu,nmu), (nmu,nmu), (nout,nout)}
    for line in hlo.splitlines():
        match = re.match(r'\s*(?:ROOT\s+)?%[^=]+ = c128\[([0-9,]*)\]', line)
        if match:
            shape = tuple(int(x) for x in match[1].split(',') if x)
            assert shape not in forbidden, line
        if ' all-gather(' in line or ' all-gather-start(' in line:
            match = re.search(r'c128\[([0-9,]+)\]', line)
            if match:
                shape = tuple(map(int, match[1].split(',')))
                assert shape == (nmu//side, panel), line
    ref = weakref.ref(z)
    del z, got
    gc.collect()
    assert ref() is None, 'the geometry cache retained a zeta payload'
memory.admit = original_admit
print(json.dumps(dict(side=side, worst_relative=worst, quote_checks=len(quotes))))
'''


def test_weighted_gram_g0_carriers_and_local_memory_contract():
    root = Path(__file__).resolve().parents[2]
    for side in (2, 3):
        env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONPATH=str(root/'src'))
        flags = env.get('XLA_FLAGS', '')
        # Each invocation starts its own backend; parent test ordering cannot
        # turn the P9 control into a one-device skip.
        env['XLA_FLAGS'] = flags + f' --xla_force_host_platform_device_count={side*side}'
        result = subprocess.run([sys.executable, '-c', _CHILD, str(side)],
            cwd=root, env=env, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr


# ==========================================================================
# Source: tests/test_refit_device_integration_cpu.py
# ==========================================================================
from types import SimpleNamespace
import sys

import runtime
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('side,ns', [(2, 2), (3, 1)])
def test_streamed_refit_has_no_zeta_or_matrix_host_gather(monkeypatch, side, ns):
    import distrib_la
    from bse import vq_interp as V
    from common import collectives
    from ffi import fft as F
    from isdf import galerkin as G
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    # The local reference uses the canonical exact JAX eigensolver; the
    # native multi-process gate separately uses the production providers.
    original_plan = distrib_la.plan
    monkeypatch.setattr(distrib_la, 'plan', lambda op, m, **kw:
        original_plan(op, m, **dict(kw, backend='off')) if op == 'eigh'
        else original_plan(op, m, **kw))
    nodes, nr, nk, logical_mu = 3, 13, 1, 13
    nb = ns*nodes
    rng = np.random.default_rng(954+side)
    q = np.linalg.qr(rng.normal(size=(nb, nb))+1j*rng.normal(size=(nb, nb)))[0]
    continuation = rng.normal(size=(nodes, nr))+1j*rng.normal(size=(nodes, nr))
    continuation[:, :nodes] = np.eye(nodes)
    physical_c = q.T[None]
    values = np.einsum('kbsn,nr->kbsr', physical_c.reshape(nk, nb, ns, nodes), continuation)
    carrier = G._rank_carrier(nb, mesh, nb)
    coeff = jax.device_put(np.pad(physical_c, ((0,0),(0,0),(0,carrier-nb))),
        NamedSharding(mesh, P(None,None,('x','y'))))
    basis = G.GalerkinBasis(coeff,
        G.NodalInterp(coeff, np.zeros((nodes,3)), np.eye(3), 3, ns),
        nb, (0,nb), tuple((i,0,0) for i in range(nodes)), refit_rcond=1e-7)
    bc = -(-nb//side)*side

    class Source:
        band_chunk_ranges = ((0,nb),)
        band_chunk_carrier = bc

        def iter_rchunk_bandwise(self, r0, r1, *, product_r_spec):
            rpad = -(-(r1-r0)//(side*side))*(side*side)
            a = np.pad(values[:,:,:,r0:r1], ((0,0),(0,bc-nb),(0,0),(0,rpad-(r1-r0))))
            yield (0,nb), jax.device_put(a, NamedSharding(mesh, product_r_spec))

    from runtime.padding import padded_mu_extent
    mu_pad = padded_mu_extent(logical_mu, mesh)
    psi_mu = np.pad(values, ((0,0),(0,0),(0,0),(0,mu_pad-logical_mu)))
    psi = jax.device_put(psi_mu, NamedSharding(mesh, P(None,None,None,('x','y'))))
    zx = dict(nk=nk,nb=nb,ns=ns,n_mu=mu_pad,n_mu_logical=logical_mu,
        nx=nr,ny=1,nz=1,bvec=np.diag([1.,100.,100.]),zeta_cutoff=36.01,psi=psi)
    rst = dict(rank=carrier,zeta_solve=('rank_truncate',1e-12),
        sym=SimpleNamespace(find_qpoint_index=lambda k:0), k_frac=np.zeros((1,3)),
        psi_source=Source(),basis=basis,meta=SimpleNamespace(nspinor=ns,n_rtot=nr),
        r_chunk_ranges=((0,4),(4,nr)),window_abs=(0,nb),galerkin_rel=0.,
        v_on_set=lambda q,gs:1.+.1*gs[0]**2)

    def no_host(*a, **kw):
        raise AssertionError('production refit attempted a zeta/V host gather')

    # The former production tail calls this exact owner. It must fail the
    # baseline even when all virtual devices are addressable by this process.
    monkeypatch.setattr(V, '_to_host', no_host)
    original_gather = collectives.gather_to_host
    original_get = jax.device_get

    def guarded(fn):
        def call(a, *args, **kw):
            shape = getattr(a, 'shape', ())
            if len(shape)>=2 and min(shape[-2:])>=logical_mu:
                no_host()
            return fn(a, *args, **kw)
        return call

    monkeypatch.setattr(collectives, 'gather_to_host', guarded(original_gather))
    monkeypatch.setattr(jax, 'device_get', guarded(original_get))
    target = 14 if side == 2 else 15
    with F.xla_reference():
        result = V.refit_vq(zx,rst,np.zeros(3),mesh,m_leg='stored',n_mu_out=target,
                            log_fn=lambda *_:None)
    assert result.sharding.is_equivalent_to(NamedSharding(mesh,P('x','y')),2)
    # Literal charge-fit equations, independent of the sharded factor/Gram:
    # C=X^H X, zeta=C^+ X^H rho, followed by its explicit Fourier sum.
    x = np.einsum('kmsu,knsu->kmnu', values.conj(), values).reshape(-1,nr)
    c = x.conj().T @ x
    zeta_r = np.linalg.pinv(c,rcond=1e-12) @ c
    gs = np.arange(-6,7)
    zeta_g = zeta_r @ np.exp(-2j*np.pi*np.arange(nr)[:,None]*gs[None,:]/nr)
    expected = np.zeros((target,target),complex)
    expected[:nr,:nr] = (zeta_g.conj()*(1.+.1*gs**2)) @ zeta_g.T
    np.testing.assert_allclose(np.asarray(result), expected, rtol=3e-8, atol=3e-8)
    np.testing.assert_array_equal(np.asarray(result)[logical_mu:],0)
    np.testing.assert_array_equal(np.asarray(result)[:,logical_mu:],0)

    # The production htransform returns physical targets while the loader
    # uses an all-rank carrier. Exercise that boundary with an exact on-grid
    # reconstruction, retaining the real Galerkin and streamed FFT owners.
    cm = np.pad(physical_c.transpose(0,2,1),((0,0),(0,carrier-nb),(0,0)))
    bundle = SimpleNamespace(psi_rmu_Y=jax.device_put(values,
        NamedSharding(mesh,P())),coeffs_fi=jax.device_put(cm,NamedSharding(mesh,P())))
    monkeypatch.setitem(sys.modules,'bandstructure.bse_setup',
        SimpleNamespace(compute_wfns_fi=lambda **kw:bundle))
    rst.update(ctilde=coeff,B_at_mu=basis.basis_at_nodes,enk_sigma=None,kgrid_co=(1,1,1))
    with F.xla_reference():
        reconstructed = V.refit_vq(zx,rst,np.zeros(3),mesh,m_leg='htransform',
                                   n_mu_out=target,log_fn=lambda *_:None)
    assert reconstructed.sharding.is_equivalent_to(NamedSharding(mesh,P('x','y')),2)
    np.testing.assert_allclose(np.asarray(reconstructed),expected,rtol=3e-8,atol=3e-8)


def test_explicit_host_diagnostics_use_exact_phase_and_refuse_before_io():
    from bse import vq_interp as V
    shape = (3,4,2)
    q = np.array([.13,-.27,.31])
    zx = dict(nx=3,ny=4,nz=2,qfr=np.array([q]))
    coords = np.stack(np.meshgrid(*(np.arange(n)/n for n in shape),indexing='ij'),axis=-1).reshape(-1,3)
    for sign in (-1,+1):
        np.testing.assert_allclose(V._diagnostic_phase(zx,0,sign),
            np.exp(sign*2j*np.pi*(coords@q)),rtol=1e-14,atol=1e-14)

    class Unread:
        def __getitem__(self,key):
            raise AssertionError('oversized diagnostic touched the basis file')
    huge = dict(n_mu=100000,n_rtot=100000,ngkmax=1,ZG=Unread())
    with pytest.raises(ValueError,match='fixed diagnostic limit'):
        V.recon(huge,0)
    with pytest.raises(ValueError,match='fixed diagnostic limit'):
        V.to_sphere(huge,SimpleNamespace(shape=(100000,100000)),0)


# ==========================================================================
# Source: tests/test_refit_zeta_q_labels_cpu.py
# ==========================================================================
import runtime  # noqa: F401
from types import ModuleType, SimpleNamespace as NS
import sys

import h5py
import numpy as np
import pytest


def _fixture(tmp_path, monkeypatch):
    from symmetry_maps import QirrTables, write_qirr_tensor
    import file_io
    from file_io import restart_bundle as rb
    path = tmp_path/'restart.h5'
    parent = np.array([[0., 0., 0.], [0., 1/3, 0.], [1/3, 1/3, 0.]])
    raw = np.array([[0., 0., 0.], [0., 1/3, 0.], [0., 2/3, 0.], [1/3, 1/3, 0.]])
    full = np.stack(np.meshgrid(np.arange(3), np.arange(3), [0], indexing='ij'), -1).reshape(-1, 3)/[3, 3, 1]
    ops = []
    for swap in (False, True):
        for sx in (1, -1):
            for sy in (1, -1):
                s = np.eye(3, dtype=int)
                s[:2, :2] = np.array([[0, sx], [sy, 0]]) if swap else np.diag([sx, sy])
                ops.append(s)
    ops = np.asarray(ops)
    labels = []
    for q in full:
        candidates = [(iq, ir) for iq, p in enumerate(parent) for ir, s in enumerate(ops)
                      if np.allclose(s@p-q, np.rint(s@p-q), atol=1e-14)]
        labels.append(candidates[0])
    tables = QirrTables(irr_idx_q=np.array(labels)[:, 0], sym_idx_q=np.array(labels)[:, 1],
        q_irr_frac=parent, sym_perm=np.zeros((len(ops), 1), int),
        L_table=np.zeros((len(ops), 1, 3), int), n_sym_spatial=len(ops))
    write_qirr_tensor(path, 'V_qmunu', np.ones((3, 1, 1), complex), tables=tables,
                 centroids_frac=np.zeros((1, 3)), sym_matrices=ops, tau=np.zeros((len(ops), 3)))
    gx, gy = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing='ij')
    all_g = np.stack((gx.ravel(), gy.ravel(), np.zeros(gx.size, int)))
    spheres = [all_g[:, np.sum((q[:, None]+all_g)**2, axis=0) <= 1.] for q in parent]
    ng = np.array([g.shape[1] for g in spheres])
    gvec = np.zeros((3, 3, ng.max()), int)
    for i, g in enumerate(spheres):
        gvec[i, :, :g.shape[1]] = g
    loader = NS(gvec_components=gvec, ngk_per_q=ng, fft_grid=np.array([5, 5, 1]),
        kpoints=raw, adot=np.eye(3), blat=1., bvec=np.eye(3), cell_volume=1.,
        r_mu_fft_idx=np.zeros((1, 3), int), zeta_cutoff_ry=1., ifmax=np.ones((1, 4), int))
    monkeypatch.setattr(rb, 'read_coarse_interactions', lambda *_a, **_k:
        dict(psi=np.zeros((9, 1, 1, 1), complex), kgrid=np.array([3, 3, 1]),
             n_mu_logical=1))
    monkeypatch.setattr(rb, 'open_zeta', lambda *_a, **_k: loader)
    monkeypatch.setattr(rb, '_ZetaGTiles', lambda *_a, **_k: NS(shape=(3, 1, int(ng.max()))))
    monkeypatch.setattr(file_io, 'read_coulomb_policy_from_h5', lambda *_a: None)
    vq = ModuleType('bse.vq_interp')
    vq.assert_slab_scope = lambda *_a, **_k: None
    monkeypatch.setitem(sys.modules, 'bse.vq_interp', vq)
    # The real metadata reader may read q tables, never the interaction payload.
    original = h5py.Dataset.__getitem__
    def metadata_only(ds, key):
        assert ds.name != '/V_qmunu', 'Metadata transport must not read the V payload'
        return original(ds, key)
    monkeypatch.setattr(h5py.Dataset, '__getitem__', metadata_only)
    return rb, path, loader, parent


def test_refit_nonminimal_wfn_wedge_uses_authenticated_zeta_parent_labels(tmp_path, monkeypatch):
    rb, path, loader, parent = _fixture(tmp_path, monkeypatch)
    wrong = dict(nq=3, qfr_raw=loader.kpoints[:3], qfr=loader.kpoints[:3].copy(),
                 ngk=loader.ngk_per_q, gvec=loader.gvec_components, bvec=np.eye(3), zeta_cutoff=1.)
    with pytest.raises(AssertionError, match='q=2: no candidate wrap'):
        rb._fix_sphere_wrap(wrong)
    zx = rb.read_vq_payload(str(path), 'header-only-zeta',
        require_slab=False, require_full_bz_zeta=False, include_interactions=False,
        log_fn=lambda *_a: None)
    np.testing.assert_array_equal(zx['qfr'], parent)
    np.testing.assert_array_equal(zx['gvec'], loader.gvec_components)
    assert zx['nk'] == 9 and zx['nq'] == 3 and zx['zeta_cutoff'] == 1.
    with pytest.raises(ValueError, match='FULL-BZ zeta'):
        rb.read_vq_payload(str(path), 'header-only-zeta', require_slab=False)
    # Correct labels must still refuse a genuinely corrupt physical sphere.
    loader.gvec_components[2, :, 0] = [9, 9, 0]
    with pytest.raises(AssertionError, match='no candidate wrap'):
        rb.read_vq_payload(str(path), 'header-only-zeta',
            require_slab=False, require_full_bz_zeta=False, include_interactions=False,
            log_fn=lambda *_a: None)


def test_zeta_parent_metadata_refuses_wrong_extent_grid_or_torn_tables(tmp_path, monkeypatch):
    rb, path, _loader, _parent = _fixture(tmp_path, monkeypatch)
    for nq, grid in ((4, (3, 3, 1)), (3, (4, 4, 1))):
        with pytest.raises(ValueError, match='GATE vq_zeta_q_labels'):
            rb._zeta_parent_qpoints(str(path), nq, grid)
    with h5py.File(path, 'a') as f:
        f['V_qmunu__qirr/q_irr_frac'][2, 0] = .123
    with pytest.raises(ValueError, match='table hash mismatch'):
        rb._zeta_parent_qpoints(str(path), 3, (3, 3, 1))
    legacy = tmp_path/'legacy.h5'
    with h5py.File(legacy, 'w') as f:
        f.create_dataset('V_qmunu', shape=(9, 1, 1), dtype=complex)
    with pytest.raises(ValueError, match='GATE vq_zeta_q_labels'):
        rb._zeta_parent_qpoints(str(legacy), 3, (3, 3, 1))


def test_refit_metadata_never_builds_the_full_real_space_grid(tmp_path, monkeypatch):
    rb, path, loader, _parent = _fixture(tmp_path, monkeypatch)
    loader.fft_grid = np.array([32768, 32768, 32768])
    original = np.meshgrid

    def no_real_grid(*axes, **kwargs):
        if any(np.size(axis) >= 32768 for axis in axes):
            raise AssertionError('metadata loader constructed a full FFT coordinate grid')
        return original(*axes, **kwargs)

    monkeypatch.setattr(np, 'meshgrid', no_real_grid)
    zx = rb.read_vq_payload(str(path), 'header-only-zeta',
        require_slab=False, require_full_bz_zeta=False, include_interactions=False,
        log_fn=lambda *_a: None)
    assert zx['n_rtot'] == 32768**3
    assert 'rfrac' not in zx and all(k not in zx for k in ('RX', 'RY', 'RZ'))


# ==========================================================================
# Source: tests/test_galerkin_refit_residual_cpu.py
# ==========================================================================
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('ns', (1, 2))
def test_refit_residual_reuses_full_blocks_but_preserves_clips_and_tail(monkeypatch, ns):
    import distrib_la
    from common.gpu_utils import resolve_device_budget_gb
    from isdf import galerkin as G
    if jax.device_count() < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    resolve_device_budget_gb(linalg='distributed')
    # Local units use the existing exact JAX eigensolver on the tiny Gram;
    # native P4 refit controls separately exercise the distributed provider.
    original_plan = distrib_la.plan

    def reference_plan(op, mesh, **kw):
        assert op == 'eigh'
        return original_plan(op, mesh, **dict(kw, backend='off'))

    monkeypatch.setattr(distrib_la, 'plan', reference_plan)
    p, nk, nb, nodes, nr = 2, 3, 5, 7, 13
    rng = np.random.default_rng(311 + ns)
    physical = ns * nodes
    carrier = G._rank_carrier(physical, mesh, 3)
    q = np.linalg.qr(rng.normal(size=(nk, physical, nb))
                     + 1j * rng.normal(size=(nk, physical, nb)))[0]
    c = q.transpose(0, 2, 1)
    cp = np.pad(c, ((0, 0), (0, 0), (0, carrier - physical)))
    coeff = jax.device_put(cp, NamedSharding(mesh, P(None, None, ('x', 'y'))))
    interp = G.NodalInterp(coeff, np.zeros((nodes, 3)), np.eye(3), 3, ns)
    basis = G.GalerkinBasis(coeff, interp, physical, (0, nb),
        tuple((i, 0, 0) for i in range(nodes)), refit_rcond=1e-7)
    continuation = rng.normal(size=(nodes, nr)) + 1j * rng.normal(size=(nodes, nr))
    values = np.einsum('kbsn,nr->kbsr', c.reshape(nk, nb, ns, nodes), continuation)

    class Source:
        band_chunk_ranges = ((0, 3), (3, nb))
        band_chunk_carrier = 4

        def iter_rchunk_bandwise(self, r0, r1, *, product_r_spec):
            extent = -(-(r1-r0) // (p*p)) * (p*p)
            for lo, hi in self.band_chunk_ranges:
                chunk = np.pad(values[:, lo:hi, :, r0:r1],
                    ((0, 0), (0, self.band_chunk_carrier-(hi-lo)),
                     (0, 0), (0, extent-(r1-r0))))
                yield (lo, hi), jax.device_put(chunk, NamedSharding(mesh, product_r_spec))

    calls = []
    original = G._coefficient_matrix

    def observe(*a, **kw):
        calls.append((kw.get('band_range'), kw.get('band_carrier')))
        return original(*a, **kw)

    monkeypatch.setattr(G, '_coefficient_matrix', observe)
    for keep in ((0, 3), (0, 5), (1, 4), (3, 5)):
        calls.clear()
        receipt = {}
        for r0, r1, rows, retained in G.iter_galerkin_rchunks(
                Source(), basis, SimpleNamespace(nspinor=ns, n_rtot=nr), mesh,
                r_chunk_ranges=((0, 3), (3, 8), (8, nr)),
                retained_band_range=keep, receipt=receipt):
            got = np.asarray(rows)
            want = np.zeros_like(got)
            for spin in range(ns):
                want[spin*nodes:(spin+1)*nodes, spin, :r1-r0] = continuation[:, r0:r1]
            np.testing.assert_allclose(got, want, atol=3e-11)
            for (lo, hi), part in retained:
                np.testing.assert_array_equal(np.asarray(part)[:, :, :, :r1-r0],
                                               values[:, lo:hi, :, r0:r1])
        assert receipt['zeta'] < 1e-11, receipt
        assert receipt['fh'] < 1e-7, receipt
        # The independent continuation/residual checks above are primary.
        # Count only redundant coefficient constructions: the already-live
        # full block must not be rebuilt once per spatial slab. A clipped
        # piece or shorter tail still takes the original construction.
        residual = [bands for bands, width in calls if width is None]
        if keep in ((0, 3), (0, 5)):
            assert (0, 3) not in residual
        if keep == (1, 4):
            assert (1, 3) in residual and (3, 4) in residual
        if keep in ((0, 5), (3, 5)):
            assert (3, 5) in residual  # default2 differs from the source's4


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_exciton_storage_memory_cpu.py
if __name__ == "__main__" and "--stack-controls" in sys.argv:
    _compiled_stack_controls()
