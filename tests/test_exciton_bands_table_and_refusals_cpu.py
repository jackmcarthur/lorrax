"""bse.exciton_bands: the table names the route of each row; the on-grid gate and the
degeneracy override refuse properly.

``JAX_PLATFORMS=cpu python -m pytest tests/test_exciton_bands_table_and_refusals_cpu.py``.
"""
import ast
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from bse import bse_jax  # noqa: E402
from bse import exciton_bands as exb  # noqa: E402
from bse.exchange_path import path_routes  # noqa: E402
from tests.test_bse_default_solver import _toy_deck  # noqa: E402

SOURCE = Path(__file__).parents[1] / "src/bse/exciton_bands.py"


# ---------------------------------------------------------------- (a) the mode column
def _table(route):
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
    import jax.numpy as jnp
    mesh, psi, eps, data = _gate_inputs()
    d_eps, smin = exb.gate_htransform_vs_stored(jnp.asarray(psi), jnp.asarray(eps), data, mesh)
    assert d_eps < 1e-6 and smin > 0.99


def test_the_on_grid_gate_refuses_an_energy_error_above_its_limit_naming_both_numbers():
    import jax.numpy as jnp
    mesh, psi, eps, data = _gate_inputs()
    with pytest.raises(RuntimeError, match="GATE exb_htransform_on_grid") as err:
        exb.gate_htransform_vs_stored(jnp.asarray(psi), jnp.asarray(eps + .06), data, mesh)
    assert "816.3 meV" in str(err.value) and "680.3 meV" in str(err.value)


def test_the_on_grid_gate_refuses_a_lost_subspace():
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
    ap = exb.build_parser()
    args = ap.parse_args(["-i", _exb_deck(lines)])
    exb.deck_settings(ap, args)
    return args


SENTENCE = ("`degeneracy_check_override` is band_degeneracy = off; "
            "the deck also sets band_degeneracy = strict")


def test_the_override_with_an_explicit_band_degeneracy_refuses_as_bse_jax_does(capsys):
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
