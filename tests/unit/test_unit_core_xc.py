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


@pytest.mark.parametrize("with_core", (False, True))
def test_the_slope_of_the_xc_energy_is_its_potential(with_core):
    """Central difference of ``compute_E_xc`` along a change of the valence density against ``V_xc``."""
    import jax.numpy as jnp
    from psp.dft_operators import compute_E_xc, compute_V_H_and_V_xc
    from vcoul import fft_box_g_cart
    n, blat = 15, 2.0 * np.pi / 7.0
    at = np.stack(np.meshgrid(*[np.arange(n) / n] * 3, indexing="ij"))

    def wave(*m):
        return np.cos(2.0 * np.pi * np.tensordot(np.array(m, float), at, 1))
    rho, change = 0.05 * (1.5 + wave(1, 0, 0) * wave(0, 1, 0) + 0.3 * wave(1, 1, 1)), 0.01 * (wave(0, 1, 1) + wave(2, 0, 0))
    core = 0.03 * (1.2 + wave(0, 0, 1)) if with_core else None
    rest = (core, None if core is None else jnp.asarray(np.fft.fftn(core)),
            fft_box_g_cart((n, n, n), blat * np.eye(3), device=True, layout="channels_last"),
            jnp.asarray(blat**2 * np.eye(3)), jnp.asarray(np.eye(3)), jnp.asarray(blat))
    h = 1.0e-3
    up, down = (float(compute_E_xc(jnp.asarray(rho + s * h * change), *rest)) for s in (1.0, -1.0))
    want = float(np.sum(np.asarray(compute_V_H_and_V_xc(jnp.asarray(rho), *rest)[1]) * change))
    assert abs(want) > 1.0e-2
    assert (up - down) / (2.0 * h) == pytest.approx(want, rel=1e-6)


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


def test_ionic_potential_p4_replicated_rho_and_core_none_shortcircuit(tmp_path, monkeypatch):
    """P0-1: ionic_potential unwraps P=4 replicated rho_val cleanly without device-sharding clash."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import Meta
    from psp import scf_potential
    from psp.pseudos import load_pseudopotentials
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    core_dir = _sodium_with_a_core(tmp_path / "psp")
    pps_core = load_pseudopotentials(str(core_dir))
    pps_plain = load_pseudopotentials(str(_FIXTURE_NA))
    with WfnLoader(str(_FIXTURE_NA / "WFN.h5"), mesh=mesh) as wfn:
        sym = wfn.symmetry()
        grid = tuple(int(n) for n in Meta.from_system(wfn, sym, 5, 5, NB, 0, False).fft_grid)
        rng = np.random.default_rng(81)
        rho_np = 0.05 + 0.02 * rng.random(grid)
        rho_rep = jax.device_put(jnp.asarray(rho_np, dtype=jnp.float64), NamedSharding(mesh, P()))

        v_p4 = scf_potential.ionic_potential(wfn, pps_core, grid, truncation_2d=False, rho_val=rho_rep)
        v_1d = scf_potential.ionic_potential(wfn, pps_core, grid, truncation_2d=False, rho_val=rho_np)
        np.testing.assert_allclose(np.asarray(v_p4), np.asarray(v_1d), atol=1e-12, rtol=1e-12)
        # Must remain uncommitted so multi-device sweep_matrix_elements accepts it alongside sharded psi.
        assert not getattr(v_p4, "_committed", False)
        psi_sh = jax.device_put(jnp.ones((4, 4), dtype=jnp.float64), NamedSharding(mesh, P("x", "y")))
        out = jax.jit(lambda p, v: p + v[0, 0, 0])(psi_sh, v_p4)
        np.testing.assert_allclose(np.asarray(out), 1.0 + float(np.asarray(v_p4)[0, 0, 0]), atol=1e-14)

        # Short-circuit when rho_val is None or pseudopotentials carry no core charge (never calls compute_V_H_and_V_xc).
        def _boom(*_a, **_kw):
            raise AssertionError("compute_V_H_and_V_xc must not run when rho_val or core is None")

        monkeypatch.setattr(scf_potential, "compute_V_H_and_V_xc", _boom)
        v_none = scf_potential.ionic_potential(wfn, pps_core, grid, truncation_2d=False, rho_val=None)
        v_nocore = scf_potential.ionic_potential(wfn, pps_plain, grid, truncation_2d=False, rho_val=rho_rep)
        assert v_none.shape == grid and v_nocore.shape == grid


def test_check_core_xc_uses_agreed_path_and_rank0_payload(tmp_path, monkeypatch):
    """P0-2: _check_core_xc uses agreed_path_exists and rank0_read_payload instead of raw host I/O."""
    from file_io import commit_state
    from gw.gw_jax import _check_core_xc
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()
    core = _sodium_with_a_core(tmp_path / "psp")
    path = _one_body(tmp_path / "run", core, "nlcc = false\n", "onebody")

    exists_calls = []
    payload_calls = []
    real_exists = commit_state.agreed_path_exists
    real_payload = commit_state.rank0_read_payload

    def _spy_exists(p, *, mesh=None):
        exists_calls.append((str(p), mesh))
        return real_exists(p, mesh=mesh)

    def _spy_payload(p, *, stage, read, mesh=None):
        payload_calls.append((str(p), stage, mesh))
        return real_payload(p, stage=stage, read=read, mesh=mesh)

    monkeypatch.setattr(commit_state, "agreed_path_exists", _spy_exists)
    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_payload)

    with WfnLoader(str(_FIXTURE_NA / "WFN.h5"), mesh=mesh) as wfn:
        # Missing file: calls agreed_path_exists, never rank0_read_payload for gw.kin_ion.core_xc.
        missing = str(tmp_path / "missing_kin_ion.h5")
        _check_core_xc(
            SimpleNamespace(paths=SimpleNamespace(kin_ion_file=missing), nlcc=True, input_dir=str(core),
                            raw_input_keys=frozenset()),
            wfn, mesh, lambda *_: None,
        )
        assert len(exists_calls) == 1 and exists_calls[0] == (missing, mesh)
        core_xc_calls = [c for c in payload_calls if c[1] == "gw.kin_ion.core_xc"]
        assert len(core_xc_calls) == 0

        # Existing file with nlcc=False matches ("off") and uses rank0_read_payload.
        _check_core_xc(
            SimpleNamespace(paths=SimpleNamespace(kin_ion_file=str(path)), nlcc=False, input_dir=str(core),
                            raw_input_keys=frozenset()),
            wfn, mesh, lambda *_: None,
        )
        core_xc_calls = [c for c in payload_calls if c[1] == "gw.kin_ion.core_xc"]
        assert len(core_xc_calls) == 1 and core_xc_calls[0] == (str(path), "gw.kin_ion.core_xc", mesh)

        # Mismatched nlcc=True refuses with GATE kin_ion_nlcc.
        with pytest.raises(ValueError, match="GATE kin_ion_nlcc"):
            _check_core_xc(
                SimpleNamespace(paths=SimpleNamespace(kin_ion_file=str(path)), nlcc=True, input_dir=str(core),
                                raw_input_keys=frozenset()),
                wfn, mesh, lambda *_: None,
            )


def test_8abd_p2_1_check_core_xc_decodes_bytes(tmp_path, monkeypatch):
    """8ABD P2-1: _check_core_xc decodes bytes CORE_XC_NOT_AVAILABLE cleanly."""
    import file_io
    from file_io import commit_state
    from file_io.kin_ion import CORE_XC_ATTR, CORE_XC_NOT_AVAILABLE
    from gw.gw_jax import _check_core_xc

    printed = []
    dummy_h5 = tmp_path / "kin_ion.h5"
    dummy_h5.write_bytes(b"stub")
    with monkeypatch.context() as mp:
        mp.setattr(commit_state, "agreed_path_exists", lambda *_a, **_kw: True)
        mp.setattr(file_io, "read_kin_ion_provenance", lambda _p: {CORE_XC_ATTR: CORE_XC_NOT_AVAILABLE.encode()})
        _check_core_xc(
            SimpleNamespace(paths=SimpleNamespace(kin_ion_file=str(dummy_h5)), nlcc=True,
                            input_dir=str(tmp_path), raw_input_keys=frozenset()),
            None, None, printed.append,
        )
    assert any("WARNING:" in msg and "nlcc" in msg for msg in printed)


def test_8abd_p2_6_ionic_potential_sharding_guard(monkeypatch):
    """8ABD P2-6: ionic_potential refuses non-replicated rho_val instead of reading only shard 0."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from psp import ionic_gspace, scf_potential

    devs = jax.devices("cpu")[:4]
    mesh = Mesh(np.array(devs).reshape(2, 2), ("x", "y"))
    rho_sharded = jax.device_put(
        jnp.ones((4, 4, 4), dtype=jnp.float64), NamedSharding(mesh, P("x", "y", None)),
    )
    assert not rho_sharded.sharding.is_fully_replicated
    with monkeypatch.context() as mp:
        mp.setattr(
            ionic_gspace, "build_ionic_and_core",
            lambda *_a, **_kw: (jnp.zeros((4, 4, 4)), jnp.ones((4, 4, 4)), jnp.ones((4, 4, 4), dtype=jnp.complex128)),
        )
        with pytest.raises(ValueError, match="GATE scf_potential_sharding"):
            scf_potential.ionic_potential(
                SimpleNamespace(bdot=np.eye(3), bvec=np.eye(3), blat=1.0),
                {}, (4, 4, 4), truncation_2d=False, rho_val=rho_sharded,
            )
