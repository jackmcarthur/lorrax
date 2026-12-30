"""The xc of the core charge in the one-body matrix (deck key ``nlcc``)."""
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tests.unit.test_unit_onebody_unification import (
    _FIXTURE_NA, _deterministic_cpu_room, _run_standalone_kin_ion, _runtime_mesh, _write_lorrax_in)

__all__ = ["_deterministic_cpu_room"]
NB = 10


def _sodium_with_a_core(folder: Path) -> Path:
    """The fixture's pseudopotential with a Gaussian core charge of 1.5 electrons."""
    from psp.pseudos import load_pseudopotentials
    text = (_FIXTURE_NA / "Na.upf").read_text()
    r = np.asarray(load_pseudopotentials(str(_FIXTURE_NA))["Na"].pp_mesh.pp_r.value, dtype=float)
    core = 1.5 / (np.pi ** 1.5 * 0.9 ** 3) * np.exp(-(r / 0.9) ** 2)
    block = (f'  <PP_NLCC type="real" size="{len(r)}" columns="4">\n'
             + "\n".join(" ".join(f"{x:.12E}" for x in core[i:i + 4]) for i in range(0, len(r), 4))
             + "\n  </PP_NLCC>\n")
    assert text.count('core_correction="F"') == 1 and text.count("<PP_LOCAL") == 1
    folder.mkdir()
    (folder / "Na.upf").write_text(
        text.replace('core_correction="F"', 'core_correction="T"').replace("<PP_LOCAL", block + "<PP_LOCAL"))
    return folder


def _one_body(folder: Path, pseudos: Path, extra: str, program: str) -> Path:
    mesh = _runtime_mesh()          # starts the runtime, also where the compiled library is missing
    folder.mkdir()
    deck = _write_lorrax_in(folder / "lorrax.in", wfn_path=_FIXTURE_NA / "WFN.h5",
                            nval=5, ncond=5, nband=NB, extra=extra)
    out = folder / "one.h5"
    if program == "kin_ion":
        _run_standalone_kin_ion(folder, input_file=deck, pseudo_dir=pseudos, out_path=out)
    else:
        from psp.get_onebody_mtxels import run_onebody_in_process
        run_onebody_in_process(input_file=str(deck), out_path=str(out), mesh=mesh,
                               components=("kin_ion",), pseudo_dir=str(pseudos))
    return out


def _matrix(path: Path):
    with h5py.File(path) as f:
        data = f["kin_ion"] if isinstance(f["kin_ion"], h5py.Dataset) else f["kin_ion/kin_ion"]
        return np.asarray(data[()]), data.attrs["core_xc"]


def _expected(pseudos: Path) -> np.ndarray:
    """``<m| V_xc[rho + core] - V_xc[rho] |n>`` at the k of the WFN, from plain sums.

    The density is the sum over all k with the occupations of the WFN (sodium is a metal).
    """
    import jax.numpy as jnp
    from common import Meta
    from psp.dft_operators import build_G_cart
    from psp.ionic_gspace import build_ionic_and_core
    from psp.pseudos import load_pseudopotentials
    from psp.xc import compute_V_xc, pbe_functional
    from wfn_loader import IBZRows, WfnLoader
    with WfnLoader(str(_FIXTURE_NA / "WFN.h5"), mesh=_runtime_mesh()) as wfn:
        sym = wfn.symmetry()
        grid = tuple(int(n) for n in Meta.from_system(wfn, sym, 5, 5, NB, 0, False).fft_grid)
        size, volume = int(np.prod(grid)), float(wfn.cell_volume)

        def on_grid(k, index):
            rows = np.asarray(wfn.load_process_local(bands=(0, NB), k=k))[0, :, 0]
            live = np.abs(rows).max(axis=0) > 0
            box = np.zeros((NB, size), complex)
            box[:, np.asarray(index)[:rows.shape[1]][live]] = rows[:, live]
            return np.fft.ifftn(box.reshape(NB, *grid), axes=(1, 2, 3)).reshape(NB, -1) * np.sqrt(size)

        filled = np.asarray(wfn.physical_density_occupations(k="full_bz", unit_as_none=False))
        index, n_k = wfn.box_index(k="full_bz"), int(sym.nk_tot)
        rho = sum(filled[ik, :NB] @ np.abs(on_grid([ik], index[ik])) ** 2 for ik in range(n_k))
        rho = (rho * 2.0 / n_k * size / volume).reshape(grid)
        assert rho.sum() * volume / size == pytest.approx(9.0, abs=1e-6)
        core = np.asarray(build_ionic_and_core(wfn, load_pseudopotentials(str(pseudos)), grid)[1])
        assert core.sum() * volume / size == pytest.approx(1.5, rel=1e-3)
        g = build_G_cart(*grid, float(wfn.blat) * np.asarray(wfn.bvec))
        v = [np.asarray(compute_V_xc(jnp.asarray(n), jnp.asarray(np.fft.fftn(n)), g, *pbe_functional()))
             for n in (rho + core, rho)]
        change, index = (v[0] - v[1]).reshape(-1), wfn.box_index(k="ibz")
        psi = [on_grid(IBZRows((ik,)), index[ik]) for ik in range(int(wfn.nkpts))]
        return np.stack([p.conj() @ (change * p).T for p in psi])


@pytest.mark.parametrize("program", ("kin_ion", "onebody"))
def test_the_core_charge_in_the_one_body_matrix(tmp_path, program):
    core = _sodium_with_a_core(tmp_path / "psp")
    plain, state = _matrix(_one_body(tmp_path / "off", core, "nlcc = false\n", program))
    assert state == "off"
    with_core, state = _matrix(_one_body(tmp_path / "default", core, "", program))
    assert state == "included"
    want = _expected(core)
    assert np.abs(want).max() > 1e-3
    np.testing.assert_allclose((with_core - plain)[:len(want)], want, atol=1e-8)


def test_without_a_core_charge_nothing_changes(tmp_path):
    plain, _ = _matrix(_one_body(tmp_path / "off", _FIXTURE_NA, "nlcc = false\n", "kin_ion"))
    same, state = _matrix(_one_body(tmp_path / "default", _FIXTURE_NA, "", "kin_ion"))
    assert state == "no core charge"
    np.testing.assert_array_equal(same, plain)


@pytest.mark.parametrize("line, wanted", (("", True), ("nlcc = false\n", False), ("nlcc = true\n", True)))
def test_the_key_in_both_deck_formats(tmp_path, line, wanted):
    from gw.gw_config import LorraxConfig
    (tmp_path / "WFN.h5").write_bytes(b"stub")
    ini, toml = tmp_path / "gw.in", tmp_path / "lorrax.toml"
    ini.write_text(f"[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\nnumber_bands = 30\nnval = 4\nncond = 4\n{line}")
    toml.write_text('[system]\ncoulomb_truncation = "none"\nkgrid = [2, 2, 2]\n\n[gw]\n'
                    f'number_bands = 30\nnval = 4\nncond = 4\n{line}')
    for deck in (ini, toml):
        config = LorraxConfig.from_input_file(
            str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None)
        assert config.nlcc is wanted and ("nlcc" in config.raw_input_keys) == bool(line)


def test_a_magnetic_run_goes_on_without_the_term(tmp_path, caplog):
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import core_xc_state
    wfn = SimpleNamespace(atom_types=np.array([11]), nspin=1, nspinor=2, domag=True)
    core, none = (load_pseudopotentials(str(p)) for p in (_sodium_with_a_core(tmp_path / "psp"), _FIXTURE_NA))
    assert core_xc_state(wfn, none, nlcc=True, named=True) == "no core charge"
    other = SimpleNamespace(atom_types=np.array([17]), nspin=1, nspinor=2, domag=True)
    assert core_xc_state(other, core, nlcc=True, named=True) == "no core charge"    # no sodium in that cell
    assert core_xc_state(wfn, core, nlcc=False, named=True) == "off"
    assert core_xc_state(wfn, core, nlcc=True, named=False) == "not available"
    assert any("core charge of Na" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    with pytest.raises(ValueError, match="GATE nlcc"):
        core_xc_state(wfn, core, nlcc=True, named=True)


@pytest.mark.parametrize("stored, nlcc, elements, fits", (
    ("included", True, None, True), ("included", False, None, False),
    ("off", True, None, False), ("off", False, None, True),
    (b"no core charge", True, None, True), ("no core charge", False, None, True),
    ("not available", True, None, True), ("not available", False, None, True),
    # A file from before the key: only the pseudopotentials tell, and only if the term is wanted.
    (None, True, ["Cl", "S"], False), (None, True, [], True), (None, False, None, True)))
def test_when_a_file_fits_the_deck(stored, nlcc, elements, fits):
    from file_io.kin_ion import core_xc_mismatch

    def asked():
        assert elements is not None, "the pseudopotentials are read only for an old file"
        return elements
    assert (core_xc_mismatch(stored, nlcc, False, asked) is None) == fits
    # A deck that names the key gets the term or a refusal.
    assert (core_xc_mismatch(stored, nlcc, True, asked) is None) == (fits and (stored, nlcc) != ("not available", True))


def test_an_old_file_is_rebuilt_or_refused_before_any_work(tmp_path):
    from gw.gw_jax import _check_core_xc
    from gw.restart_state import DiskStatus, _probe_onebody_component_on_rank0
    from wfn_loader import WfnLoader
    core = _sodium_with_a_core(tmp_path / "psp")
    path = _one_body(tmp_path / "off", _FIXTURE_NA, "", "kin_ion")
    with h5py.File(path, "r+") as f:
        del f["kin_ion"].attrs["core_xc"]

    def judged(elements):
        return _probe_onebody_component_on_rank0(
            str(path.parent), str(path), component="kin_ion", legacy_name="kin_ion.h5", wfn_fp=None,
            min_bands=None, core_xc=(True, False, lambda: elements))[1]
    assert judged([]) is DiskStatus.DONE and judged(["Cl"]) is DiskStatus.STALE
    said = []
    with WfnLoader(str(_FIXTURE_NA / "WFN.h5"), mesh=_runtime_mesh()) as wfn:
        def start(pseudos, nlcc=True, named=()):
            _check_core_xc(SimpleNamespace(paths=SimpleNamespace(kin_ion_file=str(path)), nlcc=nlcc, input_dir=str(pseudos),
                                           raw_input_keys=frozenset(named)), wfn, _runtime_mesh(), said.append)
        start(_FIXTURE_NA)
        start(core, nlcc=False)
        with pytest.raises(ValueError, match="GATE kin_ion_nlcc.*core charge of Na"):
            start(core)
        wfn.domag = True            # a magnetic run: the term is not to be had, so the old file is as good as a new one
        start(core)
        assert not said
        with h5py.File(path, "r+") as f:
            f["kin_ion"].attrs["core_xc"] = "not available"
        start(core)
        assert "leave out the xc" in said[0]
        with pytest.raises(ValueError, match="GATE kin_ion_nlcc.*nonmagnetic PBE only"):
            start(core, named=("nlcc",))


@pytest.mark.parametrize("flag, found", (("T", True), (".true.", True), ("true", True), ("F", False), ("false", False)))
def test_every_spelling_of_the_core_correction_flag(tmp_path, flag, found):
    from psp.pseudos import load_pseudopotentials
    from psp.species import extract_species
    folder = _sodium_with_a_core(tmp_path / "psp")
    text = (folder / "Na.upf").read_text()
    (folder / "Na.upf").write_text(text.replace('core_correction="T"', f'core_correction="{flag}"'))
    assert extract_species(load_pseudopotentials(str(folder)))[0].has_nlcc is found


def test_pbe_without_jax_xc_meets_the_reference_points_and_autodiff(monkeypatch):
    """``psp.xc.pbe_functional``, which every GW run with a core charge calls: no ``jax_xc``, PBE96
    energies and derivatives at reference points, analytic derivatives equal to autodiff."""
    import math
    import sys
    import jax
    import jax.numpy as jnp
    import psp.xc as psp_xc

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "jax_xc", None)      # an import of it now raises
        eps_fn, level = psp_xc.pbe_functional()
    assert level == psp_xc.XCLevel.GGA
    assert getattr(eps_fn, "_analytic_gga_derivs", None) is psp_xc._pbe_unpol_derivs

    # Exact known PBE96 reference points (Hartree = Ry / 2, verified to 60 digits):
    #   - UEG r_s = 1 (Slater + PW92): eps_Ha = -0.517938979090
    #   - UEG r_s = 2 (Slater + PW92): eps_Ha = -0.273842143986
    #   - (rho=0.1, sigma=0.01):       eps_Ha = -0.396918281638, df_dr_Ha = -0.514908531647, df_ds_Ha = -0.015691775511
    #   - (rho=1.0, sigma=2.5):        eps_Ha = -0.811060242239, df_dr_Ha = -1.060069575412, df_ds_Ha = -0.000940805079
    ref_points = [
        (3.0 / (4.0 * math.pi), 0.0, -0.517938979090, -0.678345556836, 0.0),
        (3.0 / (4.0 * math.pi * 8.0), 0.0, -0.273842143986, -0.356936343928, 0.0),
        (0.1, 0.01, -0.396918281638, -0.514908531647, -0.015691775511),
        (1.0, 2.5, -0.811060242239, -1.060069575412, -0.000940805079),
    ]
    for r_val, s_val, e_ha, dr_ha, ds_ha in ref_points:
        e_ry, lda_ry, dr_ry, ds_ry = psp_xc._pbe_unpol_eps_and_derivs(r_val, s_val)
        np.testing.assert_allclose(float(e_ry) / 2.0, e_ha, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(float(eps_fn(r_val, s_val)) / 2.0, e_ha, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(float(dr_ry) / 2.0, dr_ha, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(float(ds_ry) / 2.0, ds_ha, rtol=1e-10, atol=1e-12)
        if s_val == 0.0:
            np.testing.assert_allclose(float(lda_ry), float(dr_ry), rtol=1e-15, atol=1e-15)

    # Analytic derivatives vs jax.grad across 7+ orders of magnitude of rho and 20+ of sigma.
    rhos = np.geomspace(1e-4, 1e3, 29)
    s_red = np.geomspace(0.15, 10.0, 17)
    R, S_red = np.meshgrid(rhos, s_red, indexing="ij")
    Sig = (S_red ** 2) * psp_xc._PBE_CS * (R ** (8.0 / 3.0))
    Rj, Sj = jnp.asarray(R), jnp.asarray(Sig)
    eps_a, lda_a, dr_a, ds_a = psp_xc._pbe_unpol_eps_and_derivs(Rj, Sj)
    lda_ad = jax.grad(lambda r: jnp.sum(r * eps_fn(r, jnp.zeros_like(r))))(Rj)
    dr_ad, ds_ad = jax.grad(lambda r, s: jnp.sum(r * eps_fn(r, s)), argnums=(0, 1))(Rj, Sj)
    np.testing.assert_allclose(np.asarray(eps_a), np.asarray(eps_fn(Rj, Sj)), rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(np.asarray(lda_a), np.asarray(lda_ad), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(dr_a), np.asarray(dr_ad), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ds_a), np.asarray(ds_ad), rtol=1e-13, atol=1e-13)

    # Extreme regime finiteness & zero-density mask (rho in [0, 1e3], sigma in [0, 1e6]).
    r_ext = jnp.asarray([0.0, 1e-16, 1e-10, 1e-10, 1e3, 1e3], dtype=jnp.float64)
    s_ext = jnp.asarray([0.0, 1.0, 0.0, 1e6, 0.0, 1e6], dtype=jnp.float64)
    out_ext = psp_xc._pbe_unpol_eps_and_derivs(r_ext, s_ext)
    for arr in out_ext:
        arr_np = np.asarray(arr)
        assert np.isfinite(arr_np).all()
        assert arr_np[0] == 0.0 and arr_np[1] == 0.0
