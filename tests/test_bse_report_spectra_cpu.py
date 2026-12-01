"""bse.out records what each spectrum file is, and lists eigenvalues*_noeh.dat.

One ``energy_resolution`` feeds a Gaussian (standard deviation) or Lorentzian
eigensolve spectrum and the Lorentzian (half width) Haydock spectrum; the
BerkeleyGW ``.dat`` headers stay four lines, so the report says it.
``absorption*_eh.dat`` sums only the computed states.
"""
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
    from bse import bse_jax
    result = {"restart_file": "r.h5", "eigenvector_file": None, "haydock_file": "h.h5",
              "roots_files": ("eigenvalues_b1.dat",), "noeh_files": ("eigenvalues_b1_noeh.dat",),
              "spectrum_files": ("absorption_b1_eh.dat",),
              "haydock_files": ("absorption_haydock_b1_eh.dat",)}
    rows = bse_jax._file_rows(result, "WFN.h5", SimpleNamespace(eqp=None, qp_rotations=None,
                                                               input="gw.in"))
    written = [path for _, state, path in rows if state == "written"]
    assert "eigenvalues_b1_noeh.dat" in written and "absorption_haydock_b1_eh.dat" in written
