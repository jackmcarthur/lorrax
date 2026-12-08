"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bse_deck_and_gates.py``.

Covers: test_bse_band_count_cpu, test_bse_bgw_keys_cpu, test_bse_deck_spellings_cpu, test_bse_full_route_options_cpu, test_bse_haydock_names_cpu, test_bse_haydock_retired_cpu, test_bse_q0_head_required_cpu, test_bse_report_spectra_cpu, test_bse_retired_keys_feast_cpu, test_bse_retired_keys_kpm_cpu, test_bse_retired_keys_lanczos_cpu, test_bsemat_retired_keys_cpu, test_w_bse_bispinor_refusal_cpu, test_w_bse_trs_gate_message_cpu.
"""

# ==========================================================================
# Source: tests/test_bse_band_count_cpu.py
# ==========================================================================
import pytest

pytest.importorskip("jax")

from bse.bse_loading import require_band_counts  # noqa: E402


def test_counts_within_the_file_pass_unchanged():
    assert require_band_counts(4, 6, 8, 20) == (4, 6)
    assert require_band_counts(8, 12, 8, 20) == (8, 12)


def test_none_takes_every_band_on_that_side():
    assert require_band_counts(None, None, 8, 20) == (8, 12)
    assert require_band_counts(2, None, 8, 20) == (2, 12)


@pytest.mark.parametrize("n_val,n_cond", [(9, 4), (4, 13), (10**9, 10**9)])
def test_counts_above_the_file_are_refused(n_val, n_cond):
    with pytest.raises(ValueError, match="GATE bse_band_count") as exc:
        require_band_counts(n_val, n_cond, 8, 20)
    msg = str(exc.value)
    assert f"got {n_val} valence and {n_cond} conduction" in msg
    assert "holds 20 bands with 8 occupied" in msg
    assert "at most 8 valence and 12 conduction" in msg


def test_loader_calls_the_gate_and_no_min_cut_is_left():
    import inspect
    from bse import bse_loading
    src = inspect.getsource(bse_loading.load_bse_data_from_restart_sharded)
    assert "require_band_counts(" in src
    assert "min(n_val" not in src and "min(n_cond" not in src


# ==========================================================================
# Source: tests/test_bse_bgw_keys_cpu.py
# ==========================================================================
import h5py
import numpy as np
import pytest

from bandstructure.bse_setup import uniform_kgrid_frac
from bse import bse_deck, bse_preconditioner
from bse.absorption_common import polarization_directions
from gw.gw_config import _bgw_line
from runtime import renames


def test_old_names_refuse_with_one_line():
    with pytest.raises(ValueError, match=r"`bse_k_grid` is now `kgrid_fine`"):
        renames.refuse_old_deck_keys("gw", {"bse_k_grid": "4 4 4"})
    lines = renames.old_cli_flags(["--n-val", "4"], program="bse.bse_jax")
    assert lines == ["`--n-val` is now deck key `number_val_bands_fine`"]


@pytest.mark.parametrize("line, want", [
    ("use_momentum\n", "use_momentum = true\n"),
    ("number_val_bands_fine 4\n", "number_val_bands_fine = 4\n"),
    ("kgrid_fine_shift 0.47 0.37 0.31  # WFN_fi\n", "kgrid_fine_shift = 0.47 0.37 0.31  # WFN_fi\n"),
    ("nval = 4\n", "nval = 4\n"),
    ("# comment\n", "# comment\n"),
    ("[cohsex]\n", "[cohsex]\n"),
])
def test_bgw_line_syntax(line, want):
    assert _bgw_line(line) == want


@pytest.fixture
def spin(monkeypatch, tmp_path):
    wfn = tmp_path / "WFN.h5"
    wfn.write_bytes(b"")
    def run(nspinor, **keys):
        monkeypatch.setattr(bse_deck, "wfn_spin", lambda path: (nspinor, 1))
        return bse_deck.spin_kernel(keys, set(keys), str(wfn))
    return run


def test_spin_model(spin):
    k = spin(2)
    assert (k["include_w"], k["channel"], k["nspinor"]) == (True, "singlet", 2)
    assert bse_preconditioner.exchange_spin_weight(2) == 1.0
    assert spin(1)["channel"] == "singlet"
    assert bse_preconditioner.exchange_spin_weight(1) == 2.0
    assert spin(1, spin_triplet="true")["channel"] == "triplet"
    assert bse_preconditioner.exchange_spin_weight(1, "triplet") == 0.0
    assert bse_preconditioner.exchange_spin_weight(2, "triplet") == 1.0
    assert spin(1, local_fields="true")["include_w"] is False
    with pytest.raises(bse_deck.DeckError, match="non-spinor"):
        spin(2, spin_singlet="true")


def test_polarization_is_cartesian_normalized(tmp_path):
    bvec = np.array([[1.0, 0.0, 0.0], [0.5, np.sqrt(3) / 2, 0.0], [0.0, 0.0, 2.0]])
    wfn = tmp_path / "WFN.h5"
    with h5py.File(wfn, "w") as f:
        f["mf_header/crystal/bvec"] = bvec
    d, labels = polarization_directions(None, str(wfn))
    assert labels == ("b1", "b2", "b3") and np.allclose(d, np.eye(3))
    d, labels = polarization_directions([1, 1, 0], str(wfn))
    e = bvec[0] + bvec[1]
    assert labels == ("e",) and np.allclose(d[0], e / np.linalg.norm(e))
    assert np.isclose(np.linalg.norm(d[0]), 1.0)


def test_kgrid_fine_shift_follows_kgrid_x():
    k = uniform_kgrid_frac((4, 3, 2), (0.47, 0.37, 0.31))
    assert np.allclose(k[0], [0.47 / 4, 0.37 / 3, 0.31 / 2])
    half = uniform_kgrid_frac((3, 3, 3), (0.5, 0.5, 0.5))
    fine = uniform_kgrid_frac((6, 6, 6), (0.0, 0.0, 0.0)).reshape(6, 6, 6, 3)[1::2, 1::2, 1::2]
    assert np.allclose(half, fine.reshape(-1, 3))


# ==========================================================================
# Source: tests/test_bse_deck_spellings_cpu.py
# ==========================================================================
import os

import pytest

pytest.importorskip("jax")

from bse.bse_head import _parse_head_overrides  # noqa: E402
from bse.bse_window import _parse_wfn_path  # noqa: E402

SPELLINGS = ("{k} = {v}", "{k}: {v}", "{k} {v}", "{k}={v}  # trailing comment")


def _deck(tmp_path, lines, name="gw.in"):
    path = tmp_path / name
    path.write_text("[cohsex]\nsys_dim = 3\n" + "".join(f"{line}\n" for line in lines))
    return str(path)


@pytest.mark.parametrize("form", SPELLINGS)
def test_wfn_file_every_spelling(tmp_path, form):
    deck = _deck(tmp_path, [form.format(k="wfn_file", v="sub/WFN_co.h5")])
    assert _parse_wfn_path(deck) == os.path.join(str(tmp_path), "sub", "WFN_co.h5")


def test_wfn_file_absent_and_absolute(tmp_path):
    assert _parse_wfn_path(_deck(tmp_path, [])) == os.path.join(str(tmp_path), "WFN.h5")
    deck = _deck(tmp_path, ["wfn_file = /abs/WFN.h5"], name="b.in")
    assert _parse_wfn_path(deck) == "/abs/WFN.h5"


def test_rewritten_deck_is_reread(tmp_path):
    deck = _deck(tmp_path, ["wfn_file = A.h5"])
    assert _parse_wfn_path(deck).endswith("A.h5")
    with open(deck, "w") as fh:
        fh.write("[cohsex]\nsys_dim = 3\nwfn_file = Bee.h5\n")
    assert _parse_wfn_path(deck).endswith("Bee.h5")


@pytest.mark.parametrize("form", SPELLINGS)
def test_head_overrides_every_spelling(tmp_path, form):
    deck = _deck(tmp_path, [form.format(k="vhead", v="3303.748102"),
                            form.format(k="whead_0freq", v="1.25")])
    assert _parse_head_overrides(deck) == (complex(3303.748102), complex(1.25))


def test_head_overrides_absent(tmp_path):
    assert _parse_head_overrides(_deck(tmp_path, ["wfn_file = WFN.h5"])) == (None, None)


@pytest.mark.parametrize("line", ["whead_0freq =", "vhead:", "vhead = abc"])
def test_empty_or_bad_head_override_refuses(tmp_path, line):
    with pytest.raises(ValueError, match="GATE bse_head_override"):
        _parse_head_overrides(_deck(tmp_path, [line]))


def test_repeated_key_refuses(tmp_path):
    with pytest.raises(ValueError):
        _parse_head_overrides(_deck(tmp_path, ["vhead = 1.0", "vhead 2.0"]))


@pytest.mark.parametrize("form", SPELLINGS[:3])
def test_agrees_with_the_gw_reader(tmp_path, form):
    from gw.gw_config import read_lorrax_input
    deck = _deck(tmp_path, [form.format(k="wfn_file", v="X.h5"),
                            form.format(k="vhead", v="2.5"),
                            form.format(k="whead_0freq", v="0.75")])
    params = read_lorrax_input(deck)
    assert os.path.basename(_parse_wfn_path(deck)) == params["wfn_file"]
    assert _parse_head_overrides(deck) == (complex(params["vhead"]),
                                           complex(params["whead_0freq"]))


# ==========================================================================
# Source: tests/test_bse_full_route_options_cpu.py
# ==========================================================================
import pytest

pytest.importorskip("jax")

from tests._wave_fixtures import import_bse_jax  # noqa: E402
from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402


def _rows(lines):
    """``{key: Setting}`` of the SETTINGS table a deck with ``lines`` gives."""
    bse_jax = import_bse_jax()
    _, args = bse_jax.parse_args(["-i", _toy_deck(lines)])
    return {row.key: row for row in bse_jax.settings_rows(args, source=lambda *keys: "default")}


def test_full_bse_settings_name_the_dense_route():
    full = _rows(["full_bse = true", "full_bse_solver = dense"])
    assert full["solver"].value == "dense" and full["solver"].source == "derived"
    text = " ".join(f"{row.value} {row.effect}" for row in full.values())
    assert "preconditioner" not in text and "Krylov" not in text
    assert "davidson_tol_mev" not in full
    tda = _rows([])                                   # the default route is unchanged
    assert tda["solver"].value == "davidson" and "exact diagonal preconditioner" in tda["solver"].effect
    assert "davidson_tol_mev" in tda


@pytest.mark.parametrize("line, key", [
    ("davidson_precond = bare", "davidson_precond"), ("davidson_margin = 4", "davidson_margin"),
    ("davidson_olsen = true", "davidson_olsen")])
def test_full_bse_refuses_unread_eigensolver_keys(line, key, capsys):
    """An eigensolver key set away from its default refuses under full_bse; the TDA run still reads it
    (``solver``, ``davidson_tol_mev`` and the iteration cap are deck keys other BSE drivers
    share, which the existing unread-key rule leaves alone on every route)."""
    bse_jax = import_bse_jax()
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck(["full_bse = true", "full_bse_solver = dense", line])])
    err = capsys.readouterr().err
    assert f"`{key}`" in err and "not read by full_bse_solver = dense" in err
    if key.startswith("davidson"):
        bse_jax.parse_args(["-i", _toy_deck([line])])             # the default route reads it
        bse_jax.parse_args(["-i", _toy_deck(["full_bse = true", line])])   # and so does the default full solver


@pytest.mark.parametrize("line, key", [("solver_max_iter = 50", "solver_max_iter"),
                                       ("davidson_tol_mev = 0.1", "davidson_tol_mev")])
def test_dense_full_bse_refuses_the_unread_stop_keys(line, key, capsys):
    """The dense solve has no iteration: ``solver_max_iter`` and ``davidson_tol_mev`` set by the input
    file refuse, and ``full_bse_solver = davidson`` (which reads both) takes them."""
    bse_jax = import_bse_jax()
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck(["full_bse = true", "full_bse_solver = dense", line])])
    err = capsys.readouterr().err
    assert f"`{key}`" in err and "dense solve has no iteration" in err and "full_bse_solver = davidson" in err
    bse_jax.parse_args(["-i", _toy_deck(["full_bse = true", "full_bse_solver = davidson", line])])
    bse_jax.parse_args(["-i", _toy_deck(["full_bse = true", line])])    # the default full solver reads both
    bse_jax.parse_args(["-i", _toy_deck([line])])                       # and the Tamm-Dancoff run


# ==========================================================================
# Source: tests/test_bse_haydock_names_cpu.py
# ==========================================================================
import numpy as np
import pytest

from bse.absorption_haydock import write_haydock_outputs


def _write(prefix, labels):
    n_pol, n_iter = len(labels), 4
    directions = np.eye(3)[:n_pol]
    write_haydock_outputs(
        out_prefix=str(prefix), directions=directions, labels=labels,
        alphas=np.full((n_pol, n_iter), 0.3), betas=np.full((n_pol, n_iter), 0.01),
        norms=np.ones(n_pol), d_alpha=np.full((3, 1, 2, 2), 0.1 + 0.0j),
        de_cv=np.full((1, 2, 2), 0.3), V_cell=100.0, nk=1, eta_eV=0.1, n_spin=1, n_spinor=1,
        omega_min_eV=0.0, omega_max_eV=10.0, n_omega=11, no_eps1=False, n_iter=n_iter)


@pytest.mark.parametrize("stem", ["absorption_haydock", "run7_haydock"])
def test_three_axes_carry_the_prefix(tmp_path, stem):
    _write(tmp_path / stem, ("b1", "b2", "b3"))
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted([f"{stem}.h5"] + [f"{stem}_{b}_eh.dat" for b in ("b1", "b2", "b3")])


def test_one_polarization_carries_the_prefix(tmp_path):
    _write(tmp_path / "run7_haydock", ("e",))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run7_haydock.h5", "run7_haydock_eh.dat"]


# ==========================================================================
# Source: tests/test_bse_haydock_retired_cpu.py
# ==========================================================================
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"


def test_standalone_entry_refuses_at_once():
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "bse.absorption_haydock", "-i", "x.in"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0
    assert "GATE bse_retired_entry" in r.stderr
    assert "2026-12-01" in r.stderr and "haydock = true" in r.stderr
    assert "bse.bse_jax" in r.stderr
    assert len(r.stderr.strip().splitlines()) == 1


def test_haydock_dat_column4_names_the_independent_particle_spectrum(tmp_path):
    from bse.absorption_common import write_absorption_dat
    from bse.absorption_haydock import HAYDOCK_COLUMN4
    w = np.linspace(0.0, 1.0, 3)
    write_absorption_dat(tmp_path / "h.dat", w, w, w, w, col4=HAYDOCK_COLUMN4)
    write_absorption_dat(tmp_path / "b.dat", w, w, w, w)
    h = (tmp_path / "h.dat").read_text().splitlines()
    b = (tmp_path / "b.dat").read_text().splitlines()
    assert h[3] == " # Column 4: eps2(omega) without electron-hole interaction"
    assert b[3] == " # Column 4: JDOS(omega)"          # BerkeleyGW's layout unchanged
    assert h[:3] == b[:3] and h[4:] == b[4:]


# ==========================================================================
# Source: tests/test_bse_q0_head_required_cpu.py
# ==========================================================================
import inspect

import numpy as np
import pytest

pytest.importorskip("jax")

from bse import bse_loading  # noqa: E402
from bse.bse_loading import q0_head_absent_text, require_q0_head  # noqa: E402


def _req(**kw):
    args = dict(head_vector=True, cell_volume=270.0, vhead=1.0 + 0j,
                whead=np.array([0.5 + 0j]), w_series="w_rpa")
    args.update(kw)
    require_q0_head("isdf.h5", None, **args)


def test_complete_head_passes():
    _req()
    _req(vhead=False)                  # no exchange head asked for
    _req(whead=False)                  # no screened direct term
    _req(vhead=0j, whead=np.array([0j]))   # head_correction = off: zeros, not missing


@pytest.mark.parametrize("kw,piece", [
    (dict(head_vector=False), "G0_mu_nu"),
    (dict(cell_volume=None), "cell volume"),
    (dict(vhead=None), "vhead"),
    (dict(whead=None), "whead"),
    (dict(whead=None, w_series="w_bse"), "whead_ladder"),
])
def test_missing_piece_refuses(kw, piece):
    with pytest.raises(ValueError, match="GATE bse_q0_head") as exc:
        _req(**kw)
    assert piece in str(exc.value) and "fix:" in str(exc.value)


def test_absent_text():
    assert q0_head_absent_text(1.0, np.array([0.5]), "v:restart, w:restart") is None
    assert q0_head_absent_text(0j, np.array([0.5]), "v:restart, w:restart") is None
    off = q0_head_absent_text(0j, np.array([0j]), "v:restart, w:restart")
    assert off.startswith("no q = 0 head: the GW run was made without it")
    assert "input file" in q0_head_absent_text(0j, None, "v:deck, w:none")
    assert q0_head_absent_text(None, None, "none") is None


def test_loader_has_no_warn_and_continue_path():
    src = inspect.getsource(bse_loading.load_bse_data_from_restart_sharded)
    assert "warnings.warn" not in src and "require_q0_head(" in src
    assert "q0_head_absent_text(" in src


# ==========================================================================
# Source: tests/test_bse_report_spectra_cpu.py
# ==========================================================================
from types import SimpleNamespace

import pytest

pytest.importorskip("jax")

from bse.report_lines import broadening_text, spectrum_rows  # noqa: E402


def test_broadening_text():
    assert broadening_text("gaussian", 0.1) == "Gaussian, standard deviation 0.1000 eV"
    assert broadening_text("lorentzian", 0.05) == "Lorentzian, half width 0.0500 eV"
    with pytest.raises(ValueError):
        broadening_text("voigt", 0.1)


def test_one_row_per_spectrum_file():
    rows = spectrum_rows(
        ["absorption_b1_eh.dat", "absorption_b1_noeh.dat"], kind="gaussian",
        width_ev=0.15, n_states=5, complete_ev=3.21549,
        haydock_files=["./absorption_haydock_b1_eh.dat"], haydock_eta_ev=0.15,
        haydock_steps=200)
    assert [label for label, _ in rows] == ["spectrum"] * 3
    eh, noeh, hay = (value for _, value in rows)
    assert eh.startswith("absorption_b1_eh.dat: Gaussian, standard deviation 0.1500 eV")
    assert "the 5 computed states, complete below 3.2155 eV" in eh
    assert noeh == ("absorption_b1_noeh.dat: Gaussian, standard deviation 0.1500 eV; "
                    "every window transition")
    assert hay == ("absorption_haydock_b1_eh.dat: Lorentzian, half width 0.1500 eV; "
                   "Haydock recursion, 200 steps")


def test_no_spectrum_no_row():
    assert spectrum_rows([]) == []


def test_output_files_list_noeh_and_haydock_dat():
    bse_jax = import_bse_jax()
    result = {"restart_file": "r.h5", "eigenvector_file": None, "haydock_file": "h.h5",
              "roots_files": ("eigenvalues_b1.dat",), "noeh_files": ("eigenvalues_b1_noeh.dat",),
              "spectrum_files": ("absorption_b1_eh.dat",),
              "haydock_files": ("absorption_haydock_b1_eh.dat",)}
    rows = bse_jax._file_rows(result, "WFN.h5", SimpleNamespace(eqp=None, qp_rotations=None,
                                                               input="gw.in"))
    written = [path for _, state, path in rows if state == "written"]
    assert "eigenvalues_b1_noeh.dat" in written and "absorption_haydock_b1_eh.dat" in written


# ==========================================================================
# Source: tests/test_bse_retired_keys_feast_cpu.py
# ==========================================================================
import pytest

pytest.importorskip("jax")

from tests._wave_fixtures import import_bse_jax  # noqa: E402
from bse.bse_deck import DeckError, RETIRED_KEYS, refuse_retired_keys  # noqa: E402
from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402

FEAST_KEYS = (
    "feast", "feast_n_lanczos", "feast_buffer", "feast_n_quad1", "feast_n_quad2",
    "feast_quadrature", "feast_ritz_count", "feast_tol_mev", "feast_iter",
    "feast_window1", "feast_window2", "gmres_max_iter", "gmres_tol", "gmres_seed",
    "gmres_fp32")


def test_feast_true_refuses_in_the_bse_jax_parser(capsys):
    bse_jax = import_bse_jax()
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck(["feast = true", "full_bse = true"])])
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and "`feast`" in err
    assert "retired 2026-11-27" in err and "full_bse_solver = davidson" in err


@pytest.mark.parametrize("key", FEAST_KEYS)
def test_every_feast_key_is_retired(key):
    assert key in RETIRED_KEYS
    with pytest.raises(DeckError, match=f"GATE bse_retired_key: `{key}`"):
        refuse_retired_keys({key: "1"}, {key})


# ==========================================================================
# Source: tests/test_bse_retired_keys_kpm_cpu.py
# ==========================================================================
import pytest

pytest.importorskip("jax")

from tests._wave_fixtures import import_bse_jax  # noqa: E402
from bse.bse_deck import DeckError, RETIRED_KEYS, refuse_retired_keys  # noqa: E402
from runtime import renames  # noqa: E402
from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402

KPM_KEYS = (
    "kpm_dos", "kpm_window_count", "kpm_n_moments", "kpm_n_random", "kpm_n_lanczos",
    "kpm_emin_ev", "kpm_emax_ev", "kpm_plot_file")


def test_kpm_dos_true_refuses_in_the_bse_jax_parser(capsys):
    bse_jax = import_bse_jax()
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck(["kpm_dos = true"])])
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and "`kpm_dos`" in err
    assert "retired 2026-12-01" in err and "haydock = true" in err


@pytest.mark.parametrize("key", KPM_KEYS)
def test_every_kpm_key_is_retired(key):
    assert key in RETIRED_KEYS
    with pytest.raises(DeckError, match=f"GATE bse_retired_key: `{key}`.*retired 2026-12-01"):
        refuse_retired_keys({key: "1"}, {key})


@pytest.mark.parametrize("key", KPM_KEYS)
def test_a_kpm_key_alone_refuses_in_the_bse_jax_parser(key, capsys):
    bse_jax = import_bse_jax()
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck([f"{key} = 1"])])
    assert f"`{key}`" in capsys.readouterr().err


def test_the_old_command_line_flags_say_retired():
    flags = [flag for (prog, flag) in renames.CLI_FLAGS
             if prog == "bse.bse_jax" and flag.startswith("--kpm-")]
    assert len(flags) == len(KPM_KEYS)
    for flag in flags:
        assert "retired 2026-12-01" in renames.CLI_FLAGS[("bse.bse_jax", flag)].note


# ==========================================================================
# Source: tests/test_bse_retired_keys_lanczos_cpu.py
# ==========================================================================
import tempfile

import pytest

pytest.importorskip("jax")

from bse import bse_deck  # noqa: E402
from tests._wave_fixtures import import_bse_jax, import_exciton_bands  # noqa: E402
from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402

#: retired input line -> the key the refusal names
RETIRED_LINES = [
    ("trlan_m_max = 40", "trlan_m_max"),
    ("trlan_n_keep = 12", "trlan_n_keep"),
    ("solver = trlan", "solver = trlan"),
    ("block_size = 8", "block_size"),
    ("lanczos_rtol = 1e-6", "lanczos_rtol"),
    ("lanczos_check_every = 2", "lanczos_check_every"),
    ("lanczos_n_reorth = 10", "lanczos_n_reorth"),
    ("solver = block_lanczos", "solver = block_lanczos"),
]


def _exciton_bands_deck(lines):
    fd = tempfile.NamedTemporaryFile("w", suffix=".in", delete=False)
    fd.write("[cohsex]\nsys_dim = 3\nnval = 5\nncond = 5\ncentroids_file = centroids_frac.txt\n"
             "number_val_bands_fine = 3\nnumber_cond_bands_fine = 3\n"
             + "".join(f"{line}\n" for line in lines))
    fd.close()
    return fd.name


@pytest.mark.parametrize("line, named", RETIRED_LINES)
def test_bse_jax_refuses_a_retired_key_or_solver(line, named, capsys):
    bse_jax = import_bse_jax()
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck([line])])
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and named in err and "retired 2026-11-27" in err


@pytest.mark.parametrize("line, named", RETIRED_LINES)
def test_exciton_bands_refuses_a_retired_key_or_solver(line, named, capsys):
    exb = import_exciton_bands()
    ap = exb.build_parser()
    args = ap.parse_args(["-i", _exciton_bands_deck([line])])
    with pytest.raises(SystemExit):
        exb.deck_settings(ap, args)
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and named in err


def test_the_davidson_default_and_the_named_davidson_still_parse():
    bse_jax = import_bse_jax()
    for lines in ([], ["solver = davidson"]):
        route, args = bse_jax.parse_args(["-i", _toy_deck(lines)])
        assert route == "lanczos" and args.solver == "davidson"


def test_every_retired_key_has_a_remedy():
    for key, (what, fix) in bse_deck.RETIRED_KEYS.items():
        assert what and fix, key


def test_the_retired_keys_refuse_under_full_bse_too(capsys):
    """The refusal comes before every route check: the full BSE does not read them either."""
    bse_jax = import_bse_jax()
    for line in ("block_size = 4", "solver = block_lanczos"):
        with pytest.raises(SystemExit):
            bse_jax.parse_args(["-i", _toy_deck(["full_bse = true", line])])
        assert "GATE bse_retired_key" in capsys.readouterr().err


# ==========================================================================
# Source: tests/test_bsemat_retired_keys_cpu.py
# ==========================================================================
import pytest

pytest.importorskip("jax")

from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402

KERNEL = ["number_val_bands = 2", "number_cond_bands = 2"]


def _settings(lines):
    from tests._wave_fixtures import _lazy_import_driver
    bsemat_cli = _lazy_import_driver("bse.bsemat_cli")
    ap = bsemat_cli.build_parser()
    a = ap.parse_args(["-i", _toy_deck(KERNEL + lines), "--wfn-co", "WFN_co.h5"])
    bsemat_cli.kernel_settings(ap, a)
    return a


@pytest.mark.parametrize("line,named", [("feast = true", "`feast`"),
                                        ("trlan_m_max = 40", "`trlan_m_max`"),
                                        ("solver = trlan", "`solver = trlan`")])
def test_retired_key_refuses_in_the_kernel_export(capsys, line, named):
    with pytest.raises(SystemExit):
        _settings([line])
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and named in err


def test_a_clean_deck_still_reads():
    a = _settings([])
    assert (a.n_val, a.n_cond) == (2, 2)


# ==========================================================================
# Source: tests/test_w_bse_bispinor_refusal_cpu.py
# ==========================================================================
from dataclasses import replace

import pytest

from gw.gw_config import (LorraxConfig, ScreeningDiagrams,
                          refuse_unsupported_screening_diagrams)


def _config(tmp_path, *, diagrams="w_rpa", mode="cohsex", extra=""):
    path = tmp_path / "gw.in"
    path.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = {mode}\n"
                    f"screening_diagrams = {diagrams}\nhead_correction = off\n"
                    "number_bands = 30\nnval = 4\nncond = 4\n" + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                        runtime_platform="cpu", print_fn=lambda *_a: None)


def test_ladder_refuses_a_bispinor_reference_by_name(tmp_path):
    ladder = _config(tmp_path, diagrams="w_bse")
    assert ladder.screening.diagrams is ScreeningDiagrams.W_BSE and not ladder.bispinor
    refuse_unsupported_screening_diagrams(ladder)           # two-component: served
    with pytest.raises(ValueError, match="GATE w_bse_bispinor_uncertified") as err:
        refuse_unsupported_screening_diagrams(replace(ladder, bispinor=True))
    text = str(err.value)
    for part in ("got:", "want:", "fix:", "why:", "bispinor = true",
                 "screening_diagrams = w_rpa"):
        assert part in text


def test_other_diagram_sets_keep_their_bispinor_behaviour(tmp_path):
    for diagrams in ("w_rpa", "w_rpa_resolvent"):
        config = _config(tmp_path, diagrams=diagrams)
        refuse_unsupported_screening_diagrams(replace(config, bispinor=True))


def test_an_input_file_with_both_keys_refuses_at_parse(tmp_path):
    for mode in ("cohsex", "gn_ppm", "tangential"):
        with pytest.raises(ValueError, match="GATE w_bse_bispinor_uncertified"):
            _config(tmp_path, diagrams="w_bse", mode=mode, extra="bispinor = true\n")


# ==========================================================================
# Source: tests/test_w_bse_trs_gate_message_cpu.py
# ==========================================================================
from types import SimpleNamespace as NS

import pytest

from gw.gw_config import ScreeningDiagrams
from gw.screening import refuse_w_bse_without_trs


def _config__w_bse_trs_gate_message(diagrams=ScreeningDiagrams.W_BSE):
    return NS(screening=NS(diagrams=diagrams))


def _refusal(sym) -> str:
    with pytest.raises(RuntimeError, match="GATE w_bse_requires_measured_trs") as err:
        refuse_w_bse_without_trs(_config__w_bse_trs_gate_message(), sym)
    return str(err.value)


def test_missing_schema_is_named_with_its_fix():
    text = _refusal(NS(trs_allowed=False, qe_symmetry_binding=None,
                       qe_symmetry_diagnostic="no nearby data-file-schema.xml candidate was found"))
    assert "no evidence either way" in text
    assert "two-component WFN has no matching QE data-file-schema.xml" in text
    assert "no nearby data-file-schema.xml candidate was found" in text
    fix = text.split("fix:")[1].split("why:")[0]
    assert "stage the data-file-schema.xml" in fix and ".save" in fix
    assert "w_rpa" not in fix


def test_schema_without_a_matching_scf_is_named_with_its_fix():
    binding = NS(n_antiunitary=0, scf_absolute_magnetization=None)
    text = _refusal(NS(trs_allowed=False, qe_symmetry_binding=binding))
    assert "no evidence either way" in text and "no SCF schema" in text
    assert "stage the data-file-schema.xml" in text.split("fix:")[1].split("why:")[0]


@pytest.mark.parametrize("binding", [
    NS(n_antiunitary=2, scf_absolute_magnetization=None),      # QE types t_rev rows
    NS(n_antiunitary=0, scf_absolute_magnetization=3.2),       # a magnetic SCF
    NS(n_antiunitary=0, scf_absolute_magnetization=0.0),       # the Kramers check failed
])
def test_a_reference_that_breaks_time_reversal_is_sent_to_w_rpa(binding):
    text = _refusal(NS(trs_allowed=False, qe_symmetry_binding=binding))
    assert "breaks time reversal" in text and "no evidence" not in text
    assert "screening_diagrams = w_rpa" in text.split("fix:")[1].split("why:")[0]


def test_gate_is_silent_with_time_reversal_and_for_other_diagrams():
    refuse_w_bse_without_trs(_config__w_bse_trs_gate_message(), NS(trs_allowed=True, qe_symmetry_binding=None))
    off = NS(trs_allowed=False, qe_symmetry_binding=None)
    for diagrams in (ScreeningDiagrams.W_RPA, ScreeningDiagrams.W_RPA_RESOLVENT):
        refuse_w_bse_without_trs(_config__w_bse_trs_gate_message(diagrams), off)


def test_bse_exact_diagonal_face_vx_and_sharded_pair_amplitude_parity():
    """2D face-sharded _exact_diagonal_kernel matches dense reference without replicating V_q0,
    and compute_pair_amplitude_sharded matches compute_pair_amplitude."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from bse.bse_davidson_helpers import _exact_diagonal_kernel, build_bse_exact_diagonal
    from bse.bse_preconditioner import compute_pair_amplitude, compute_pair_amplitude_sharded

    jax.config.update("jax_enable_x64", True)
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(123)
    nk, nc, nv, ns, nmu = 3, 4, 6, 1, 8
    c = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)
    eps_c_np = rng.uniform(0.3, 1.2, (nk, nc))
    eps_v_np = rng.uniform(-0.8, -0.1, (nk, nv))
    psi_c_np = c(nk, nc, ns, nmu) / 4.0
    psi_v_np = c(nk, nv, ns, nmu) / 4.0
    W_np = c(nmu, nmu) / 5.0
    W_np = 0.5 * (W_np + W_np.conj().T)
    V_np = c(nmu, nmu) / 5.0
    V_np = 0.5 * (V_np + V_np.conj().T)
    occ_np = rng.uniform(0.2, 1.0, (nc, nv, nk))

    psi_c_X = jax.device_put(psi_c_np, NamedSharding(mesh, P(None, None, None, "x")))
    psi_v_Y = jax.device_put(psi_v_np, NamedSharding(mesh, P(None, None, None, "y")))
    M_ref = np.asarray(compute_pair_amplitude(psi_c_np, psi_v_np))
    M_sh = compute_pair_amplitude_sharded(psi_c_X, psi_v_Y, mesh)
    assert M_sh.sharding.spec == P(None, "x", "y", None), M_sh.sharding.spec
    np.testing.assert_allclose(np.asarray(M_sh), M_ref, atol=1e-14, rtol=1e-14)

    eps_c_dev = jax.device_put(eps_c_np, NamedSharding(mesh, P(None, "x")))
    eps_v_dev = jax.device_put(eps_v_np, NamedSharding(mesh, P(None, "y")))
    W_dev = jax.device_put(W_np, NamedSharding(mesh, P("x", "y")))
    V_dev = jax.device_put(V_np, NamedSharding(mesh, P("x", "y")))
    occ_dev = jax.device_put(occ_np, NamedSharding(mesh, P("x", "y", None)))
    sh_diag = NamedSharding(mesh, P("x", "y", None))

    # Exact NumPy reference for diagonal H_{cvk, cvk}.
    dE_ref = eps_c_np.T[:, None, :] - eps_v_np.T[None, :, :]
    a_np = np.sum(np.abs(psi_c_np) ** 2, axis=2)
    b_np = np.sum(np.abs(psi_v_np) ** 2, axis=2)
    Wd_ref = np.einsum("kcM,MN,kvN->cvk", a_np, W_np, b_np)
    Vx_ref = 2.0 * np.einsum("kcvM,MN,kcvN->cvk", M_ref, V_np, np.conj(M_ref))

    for complex_out in (False, True):
        for use_w in (True, False):
            for use_occ in (True, False):
                got = build_bse_exact_diagonal(
                    eps_c_dev, eps_v_dev, psi_c_X, psi_v_Y,
                    W_dev if use_w else None, M_sh, V_dev, nk,
                    sharding=sh_diag,
                    occupation_weights=occ_dev if use_occ else None,
                    complex_out=complex_out,
                )
                num = (Vx_ref - Wd_ref) if use_w else Vx_ref
                if not complex_out:
                    num = np.real(num)
                expected = dE_ref + (occ_np ** 2 if use_occ else 1.0) * (num / nk)
                np.testing.assert_allclose(np.asarray(got), expected, atol=1e-13, rtol=1e-13)

    # Compiled HLO must NOT all-gather V_q0 onto every rank (zero c128[nmu, nmu] all-gather).
    exe = _exact_diagonal_kernel.lower(
        eps_c_dev, eps_v_dev, psi_c_X, psi_v_Y, W_dev, M_sh, V_dev,
        nk=nk, sharding=sh_diag, occupation_weights=None,
        complex_out=False, exchange_channel="singlet",
    ).compile()
    hlo = exe.as_text()
    assert f"c128[{nmu},{nmu}]" not in hlo, "V_q0 must remain face-sharded P('x','y') without replication"


def test_dedup_star_qpath_respects_isdf_centroid_orbit_closure():
    """dedup_star_qpath collapses Q-stars when centroids are orbit-closed under real-space sym_matrices,
    and preserves all Q when symmetry-broken or when real-space sym_matrices are absent."""
    import numpy as np
    from types import SimpleNamespace
    from bse.exciton_bands import dedup_star_qpath

    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)
    eye3 = np.eye(3, dtype=np.int32)
    spatial = np.stack([eye3, rot90, rot90 @ rot90, rot90 @ rot90 @ rot90], axis=0)
    sym_k = np.concatenate([spatial.transpose(0, 2, 1), -spatial.transpose(0, 2, 1)], axis=0)
    sym = SimpleNamespace(
        sym_matrices=spatial,
        translations=np.zeros((4, 3), dtype=np.float64),
        sym_mats_k=sym_k,
        kgrid=np.array([4, 4, 1], dtype=np.int32),
        use_trs=True,
    )
    qpath = np.array([[0.25, 0.0, 0.0], [0.0, 0.25, 0.0]], dtype=np.float64)
    closed_cent = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.25, 0.0],
                            [0.75, 0.0, 0.0], [0.0, 0.75, 0.0]], dtype=np.float64)
    broken_cent = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)

    u_closed, inv_closed = dedup_star_qpath(qpath, sym=sym, kgrids=((4, 4, 1),),
                                            centroids_frac=closed_cent, fft_grid=(4, 4, 1))
    assert u_closed.size == 1 and inv_closed.tolist() == [0, 0]

    u_broken, inv_broken = dedup_star_qpath(qpath, sym=sym, kgrids=((4, 4, 1),),
                                            centroids_frac=broken_cent, fft_grid=(4, 4, 1))
    assert u_broken.size == 2 and inv_broken.tolist() == [0, 1]

    # Without real-space sym_matrices (only reciprocal/TRS sym_mats_k), conservatively disable star collapsing.
    sym_no_real = SimpleNamespace(sym_mats_k=sym_k, kgrid=np.array([4, 4, 1], dtype=np.int32), use_trs=True)
    u_cons, inv_cons = dedup_star_qpath(qpath, sym=sym_no_real, kgrids=((4, 4, 1),),
                                        centroids_frac=closed_cent, fft_grid=(4, 4, 1))
    assert u_cons.size == 2 and inv_cons.tolist() == [0, 1]


def test_davidson_photon_and_psi_g_cache_release_hygiene():
    """LAST_DAVIDSON, _PHOTON_V_HOST, and _PSI_G_CACHE release device/host pins cleanly without id() ABA."""
    import gc
    from bse import bse_nontda
    from gw import response_bank as rb
    from gw import sc_iteration as sc

    # 1. LAST_DAVIDSON drops special_vectors while keeping host metadata.
    bse_nontda.LAST_DAVIDSON.clear()
    bse_nontda.LAST_DAVIDSON.update(line="ok", lam_min_ry=0.1, n_special=0, special_vectors=object())
    bse_nontda.release_last_davidson_vectors()
    assert bse_nontda.LAST_DAVIDSON.get("special_vectors") is None
    assert bse_nontda.LAST_DAVIDSON["line"] == "ok"
    bse_nontda.clear_last_davidson()
    assert not bse_nontda.LAST_DAVIDSON

    # 2. release_coulomb_cache clears _PHOTON_V_HOST and _COULOMB_ROOTS.
    rb._PHOTON_V_HOST[("unit_sentinel",)] = object()
    rb.release_coulomb_cache()
    assert ("unit_sentinel",) not in rb._PHOTON_V_HOST
    assert len(rb._PHOTON_V_HOST) == 0

    # 3. _PSI_G_CACHE weakref identity token + finalize auto-eviction + clear_psi_g_cache().
    import weakref
    sc.clear_psi_g_cache()

    class _DummyObj:
        pass

    w1, m1 = _DummyObj(), _DummyObj()
    tok_w1, ref_w1 = sc._psi_g_identity_token(w1)
    tok_m1, ref_m1 = sc._psi_g_identity_token(m1)
    assert ref_w1 is not None and ref_w1() is w1
    assert ref_m1 is not None and ref_m1() is m1
    k1 = (tok_w1, tok_m1, 0, 4, False, None, "ibz")
    sc._PSI_G_CACHE[k1] = (ref_w1, ref_m1, ("sentinel",))
    weakref.finalize(w1, sc._PSI_G_CACHE.pop, k1, None)
    assert k1 in sc._PSI_G_CACHE
    del w1
    gc.collect()
    assert k1 not in sc._PSI_G_CACHE
    assert ref_w1() is None
    sc._PSI_G_CACHE[("manual",)] = (None, None, ("sentinel2",))
    sc.clear_psi_g_cache()
    assert not sc._PSI_G_CACHE
