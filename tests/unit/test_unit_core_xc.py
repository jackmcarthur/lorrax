"""The xc of the core charge in the one-body matrix (deck key ``nlcc``)."""
from pathlib import Path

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
    folder.mkdir()
    deck = _write_lorrax_in(folder / "lorrax.in", wfn_path=_FIXTURE_NA / "WFN.h5",
                            nval=5, ncond=5, nband=NB, extra=extra)
    out = folder / "one.h5"
    if program == "kin_ion":
        _run_standalone_kin_ion(folder, input_file=deck, pseudo_dir=pseudos, out_path=out)
    else:
        from psp.get_onebody_mtxels import run_onebody_in_process
        run_onebody_in_process(input_file=str(deck), out_path=str(out), mesh=_runtime_mesh(),
                               components=("kin_ion",), pseudo_dir=str(pseudos))
    return out


def _matrix(path: Path):
    with h5py.File(path) as f:
        data = f["kin_ion"] if isinstance(f["kin_ion"], h5py.Dataset) else f["kin_ion/kin_ion"]
        return np.asarray(data[()]), bool(data.attrs["nlcc"])


def _expected(pseudos: Path) -> np.ndarray:
    """``<m| V_xc[rho + core] - V_xc[rho] |n>`` at the k of the WFN, from plain sums.

    The density is the sum over all k with the occupations of the WFN (sodium is a metal).
    """
    import jax.numpy as jnp
    from common import Meta
    from psp.ionic_gspace import build_ionic_and_core
    from psp.pseudos import load_pseudopotentials
    from psp.xc import compute_V_xc, pbe_functional
    from vcoul import fft_box_g_cart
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
        g = fft_box_g_cart(grid, float(wfn.blat) * np.asarray(wfn.bvec), device=True, layout="channels_last")
        v = [np.asarray(compute_V_xc(jnp.asarray(n), jnp.asarray(np.fft.fftn(n)), g, *pbe_functional()))
             for n in (rho + core, rho)]
        change, index = (v[0] - v[1]).reshape(-1), wfn.box_index(k="ibz")
        psi = [on_grid(IBZRows((ik,)), index[ik]) for ik in range(int(wfn.nkpts))]
        return np.stack([p.conj() @ (change * p).T for p in psi])


@pytest.mark.parametrize("program", ("kin_ion", "onebody"))
def test_the_core_charge_in_the_one_body_matrix(tmp_path, program):
    mesh = _runtime_mesh()
    assert mesh is not None
    core = _sodium_with_a_core(tmp_path / "psp")
    plain, stamp = _matrix(_one_body(tmp_path / "off", core, "", program))
    assert not stamp
    with_core, stamp = _matrix(_one_body(tmp_path / "on", core, "nlcc = true\n", program))
    assert stamp
    want = _expected(core)
    assert np.abs(want).max() > 1e-3
    np.testing.assert_allclose((with_core - plain)[:len(want)], want, atol=1e-8)


def test_without_a_core_charge_nothing_changes(tmp_path):
    _runtime_mesh()
    plain, _ = _matrix(_one_body(tmp_path / "off", _FIXTURE_NA, "", "kin_ion"))
    same, _ = _matrix(_one_body(tmp_path / "on", _FIXTURE_NA, "nlcc = true\n", "kin_ion"))
    np.testing.assert_allclose(same, plain, atol=1e-12)


def test_a_file_of_the_other_setting_refuses(tmp_path):
    from file_io import validate_kin_ion_against_run
    _runtime_mesh()
    for name, extra, made in (("off", "", False), ("on", "nlcc = true\n", True)):
        path = _one_body(tmp_path / name, _FIXTURE_NA, extra, "kin_ion")
        validate_kin_ion_against_run(str(path), expected_bispinor=False, expected_nlcc=made)
        with pytest.raises(ValueError, match="GATE kin_ion_nlcc"):
            validate_kin_ion_against_run(str(path), expected_bispinor=False, expected_nlcc=not made)
