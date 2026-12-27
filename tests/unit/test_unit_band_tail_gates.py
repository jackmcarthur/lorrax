"""The band tail outside its numerics: deck refusals, identities, stamps and driver order.

``w_band_tail`` / ``sigma_band_tail`` belong to one route.  Every other route would ignore
them without a word, so the deck is refused when it is parsed.  A stored artifact must tell
a run with the tail from one without it, and nothing may change for runs without the keys.
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gw import gw_config
from gw.gw_config import (
    BAND_TAIL_SCHEME, LorraxConfig, band_tail_identity, band_tail_stamp)

REPO = Path(__file__).resolve().parents[2]
W = "w_band_tail = true\n"
BOTH = W + "sigma_band_tail = true\n"


def _config(tmp_path, extra="", mode="tangential", bands="number_bands = 30\n"):
    deck = tmp_path / "gw.in"
    deck.write_text(f"[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\n{bands}nval = 4\nncond = 4\n"
                    f"compute_mode = {mode}\n{extra}")
    return LorraxConfig.from_input_file(
        str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("keys, tail, gate, got", [
    ("", W, "w_band_tail_scope", "compute_mode = cohsex"),
    ("", W, "w_band_tail_scope", "compute_mode = gn_ppm"),
    ("", W, "w_band_tail_scope", "compute_mode = hl_ppm"),
    ("", W, "w_band_tail_scope", "compute_mode = x_only"),
    ("head_correction = off\nuse_band_extrapolation = false\n", W, "w_band_tail_scope",
     "compute_mode = cd"),
    ("qp_solver = self_consistent\n", W, "w_band_tail_scope", "qp_solver = self_consistent"),
    ("qp_solver = self_consistent\n", BOTH, "w_band_tail_scope", "qp_solver = self_consistent"),
    ("bispinor = true\n", W, "w_band_tail_scope", "bispinor = true"),
    ("bispinor = true\nbispinor_gw = full_tangential\n", W, "w_band_tail_scope",
     "bispinor = true"),
    ("screening_diagrams = w_bse\n", W, "w_band_tail_scope", "screening_diagrams = w_bse"),
    ("hubbard_input = scf.in\nhubbard_occupations = occup.txt\n", W, "w_band_tail_hamiltonian",
     "hubbard_input = scf.in"),
    ("screened_coulomb_cutoff = 15\n", W, "w_band_tail_coulomb", "screened_coulomb_cutoff = 15"),
    ("screened_coulomb_cutoff = 15\nbare_coulomb_cutoff = 20\n", W, "w_band_tail_coulomb",
     "screened_coulomb_cutoff = 15"),
    ("use_bgw_vcoul = true\nbgw_vcoul_file = vcoul\n", W, "w_band_tail_coulomb",
     "use_bgw_vcoul = true"),
    ("write_poles = true\n", W, "w_band_tail_export", "write_poles = true"),
    ("write_w = true\n", W, "w_band_tail_export", "write_w = true"),
    ("sigma_omega_grid_debug = true\n", BOTH, "sigma_band_tail_shell",
     "sigma_omega_grid_debug = true"),
])
def test_a_deck_the_tail_does_not_serve_is_refused_when_parsed(tmp_path, keys, tail, gate, got):
    mode = got.split(" = ")[1] if got.startswith("compute_mode") else "tangential"
    _config(tmp_path, keys, mode)                                   # control: runs without the tail
    with pytest.raises(ValueError) as refused:
        _config(tmp_path, keys + tail, mode)
    text = str(refused.value)
    assert text.startswith(f"GATE {gate}: got {got};"), text
    assert all(part in text for part in ("; want ", "; why: ", "; fix: ")), text


def test_the_packed_photon_route_and_every_fault_of_a_deck_are_named(tmp_path):
    packed = "bispinor = true\nbispinor_gw = full_static_cohsex\nhead_correction = off\n"
    _config(tmp_path, packed, "cohsex")
    with pytest.raises(ValueError) as refused:
        _config(tmp_path, packed + W, "cohsex")
    text = str(refused.value)
    assert text.count("GATE w_band_tail_scope") == 2
    assert "got compute_mode = cohsex" in text and "got bispinor = true" in text


@pytest.mark.parametrize("keys, gate", [
    ("sigma_band_tail = true\n", "sigma_band_tail_needs_w"),
    (BOTH + "use_band_extrapolation = true\n", "sigma_band_tail_extrapolation"),
])
def test_the_two_keys_and_the_extrapolation(tmp_path, keys, gate):
    with pytest.raises(ValueError, match=f"GATE {gate}:"):
        _config(tmp_path, keys)


def test_decks_the_tail_serves(tmp_path):
    assert _config(tmp_path).sigma.band_extrapolation
    only_w = _config(tmp_path, W)
    assert only_w.screening.w_band_tail and only_w.sigma.band_extrapolation
    both = _config(tmp_path, BOTH)
    assert both.sigma.band_tail and not both.sigma.band_extrapolation
    # Equal cutoffs are no second Coulomb matrix, and W's part exists on a frequency grid.
    _config(tmp_path, BOTH + "screened_coulomb_cutoff = 20\nbare_coulomb_cutoff = 20\n")
    _config(tmp_path, W + "sigma_omega_grid_debug = true\n")


@pytest.mark.parametrize("trs, nspin, refused", [(True, 1, None), (False, 1, "time-reversal"),
                                                 (True, 2, "nspin = 2")])
def test_wfns_the_closure_is_not_derived_for_refuse(trs, nspin, refused):
    from gw.band_tail import validate_band_tail
    if refused is None:
        return validate_band_tail(NS(nspin=nspin), NS(trs_allowed=trs))
    with pytest.raises(ValueError, match=f"GATE w_band_tail_scope: got: .*{refused}"):
        validate_band_tail(NS(nspin=nspin), NS(trs_allowed=trs))


def test_a_static_w_is_not_rebuilt_without_the_tail(tmp_path, monkeypatch):
    from gw import static_screening
    monkeypatch.setattr(static_screening, "LorraxConfig",
                        NS(from_input_file=lambda *_a, **_k: _config(tmp_path, W)))
    with pytest.raises(ValueError, match="GATE bse_static_w_band_tail"):
        static_screening.build_static_w_from_restart("isdf.h5", "gw.in", None)


def _documented_gates():
    """Gate ids on the input reference page, with the ``_suffix`` short forms spelled out."""
    out, prefix = set(), ""
    page = (REPO / "docs" / "input_reference.md").read_text(encoding="utf-8")
    for key in ("w_band_tail", "sigma_band_tail"):
        row = next(x for x in page.splitlines() if x.startswith(f"| `{key}` |"))
        for full, short in re.findall(r"`GATE (\w*band_tail)(?=_)|`(_[a-z_]+)`", row):
            if full:
                prefix = full
            else:
                out.add(prefix + short)
        out.update(re.findall(r"`GATE (\w+)`", row))
    return out


def test_every_gate_of_the_feature_is_documented():
    used = set()
    for path in (REPO / "src").rglob("*.py"):
        used.update(re.findall(r"GATE (\w*band_tail_\w+)", path.read_text(encoding="utf-8")))
    source = (REPO / "src" / "gw" / "gw_config.py").read_text(encoding="utf-8")
    used.update(re.findall(r'"((?:w|sigma)_band_tail_[a-z]+)", f?"', source))
    assert {"w_band_tail_scope", "w_band_tail_export", "sigma_band_tail_shell"} <= used
    assert used <= _documented_gates(), sorted(used - _documented_gates())


# ---------------------------------------------------------------------------
# Identities
# ---------------------------------------------------------------------------

def _w_model_identity(config, monkeypatch):
    import jax
    from gw.tangential_screening import tangential_identity
    monkeypatch.setattr("common.parallel_transport.wfn_fingerprint", lambda _w: "wfn")
    monkeypatch.setattr("file_io.tagged_arrays.coulomb_policy_digest",
                        lambda *_a, **_k: dict(digest="policy", policy={}))
    wfns = NS(enk=jax.numpy.asarray([[-1.0, 1.0]]), occ=jax.numpy.asarray([[1.0, 0.0]]),
              slices=NS(b0=0, b4_logical=2))
    meta = NS(b_id_4_chi_user=2, nspinor=1, nspinor_wfnfile=1, nk_tot=1,
              tangential_recipe=dict(recipe_hash="r", gate_hash="g"))
    return tangential_identity(wfns, meta, label="oneshot", wfn=None, binding=None,
                               centroid_indices=np.zeros((1, 3), int), config=config)


def _checkpoint_parts(config, tmp_path, monkeypatch):
    """Everything the Sigma sweep checkpoint's identity is hashed from."""
    from gw.sigma_dispatch import _sweep_checkpoint
    seen = {}
    monkeypatch.setattr("file_io.sigma_checkpoint.sweep_identity", lambda **kw: seen.update(kw))
    _sweep_checkpoint(config, str(tmp_path), {"iteration_id": "oneshot"}, "digest", None, False,
                      e_qp_ev=np.zeros((1, 2)), body_options={}, efermi_ry=0.0,
                      band_slices=NS(b0=0, b3=2, sigma_range=(0, 2)))
    return seen


def _artifact_section(config):
    from file_io.tagged_arrays import build_artifact_identity
    return build_artifact_identity(
        cfg=config, sections=("screening",))["sections"]["screening"]


def test_identities_change_with_the_keys_and_only_then(tmp_path, monkeypatch):
    split = "number_bands_chi = 30\nnumber_bands_sigma = {}\n"
    decks = dict(off=_config(tmp_path), w=_config(tmp_path, W), both=_config(tmp_path, BOTH),
                 count=_config(tmp_path, BOTH, bands=split.format(24)))

    def identities():
        return {name: dict(
            model=_w_model_identity(config, monkeypatch),
            sweep=_checkpoint_parts(config, tmp_path, monkeypatch),
            artifact=_artifact_section(config)) for name, config in decks.items()}
    ids = identities()
    # Without the keys: exactly what these identities held before the tail existed.
    assert set(ids["off"]["model"]) == {
        "iteration_id", "hamiltonian", "wavefunctions", "energies", "occupations", "centroids",
        "recipe_hash", "gate_hash", "coulomb_policy_digest"}
    assert set(ids["off"]["sweep"]) == {
        "schema", "w_digest", "w_identity", "head", "e_qp_ev", "options", "sigma_bands",
        "band_extrapolation", "efermi_ry"}
    assert set(ids["off"]["artifact"]) == {
        "compute_mode", "screening_diagrams", "w_series", "n_poles", "eta_ev", "recipe_hash",
        "w0_lr_n_z"}

    keys = dict(band_tail_scheme=BAND_TAIL_SCHEME, w_band_tail=True, sigma_band_tail=True)
    for kind in ("sweep", "artifact"):
        assert {k: ids["both"][kind][k] for k in keys} == keys
        assert ids["w"][kind]["sigma_band_tail"] is False
        assert [ids[n][kind]["number_bands_sigma"] for n in ("both", "count")] == [30, 24]
    # W does not depend on the number of bands in the sum over G: a restart may change it.
    assert {k: ids["both"]["model"][k] for k in keys} == keys
    assert ids["both"]["model"] == ids["count"]["model"] != ids["w"]["model"]

    monkeypatch.setattr(gw_config, "BAND_TAIL_SCHEME", BAND_TAIL_SCHEME + 1)
    bumped = identities()
    assert bumped["off"]["model"] == ids["off"]["model"]
    assert all(bumped["w"][kind]["band_tail_scheme"] == BAND_TAIL_SCHEME + 1
               for kind in ("model", "sweep", "artifact"))


def test_a_config_without_the_fields_has_no_tail():
    assert band_tail_identity(None) == {} and band_tail_identity(NS()) == {}
    assert band_tail_stamp(NS(screening=NS(), sigma=NS())) is None


# ---------------------------------------------------------------------------
# Stamps
# ---------------------------------------------------------------------------

def test_text_headers_name_the_tail(tmp_path):
    from common.provenance import provenance_header, set_run_provenance
    try:
        for extra, line in (("", None), (W, "w_band_tail"), (BOTH, "w_band_tail + sigma_band_tail")):
            set_run_provenance(band_tail=band_tail_stamp(_config(tmp_path, extra)))
            header = provenance_header()
            if line is None:
                assert "band_tail" not in header
            else:
                assert f"\n# band_tail = {line} (scheme {BAND_TAIL_SCHEME})\n" in header
    finally:
        set_run_provenance()


def test_the_driver_declares_the_stamp(tmp_path, monkeypatch):
    """``gw_jax`` hands the stamp to every output: the eqp headers and ``sigma_mnk.h5``."""
    from common import provenance
    from gw import gw_jax
    gw_jax._load_deps()

    class Reached(Exception):
        pass

    def stop(*_a, **_k):
        raise Reached
    config = _config(tmp_path, BOTH + "centroids_file = c.dat\n")
    monkeypatch.setattr(gw_jax, "_ensure_runtime", lambda: None)
    monkeypatch.setattr(gw_jax, "LorraxConfig", NS(from_input_file=lambda *_a, **_k: config))
    monkeypatch.setattr(gw_jax, "GWProductionReport", stop)
    try:
        with pytest.raises(Reached):
            gw_jax._open_production_report(NS(input="gw.in"))
        assert provenance.run_provenance()["band_tail"] == band_tail_stamp(config)
    finally:
        provenance.set_run_provenance()


def test_the_stored_static_w_says_whether_the_tail_is_in_it(tmp_path):
    import h5py
    from gw.gw_output import _stamp_screening_diagrams
    path = str(tmp_path / "isdf.h5")
    with h5py.File(path, "w") as f:
        f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2)))
        f.create_dataset("whead", data=np.zeros(1))
    for extra, want in ((W, f"scheme {BAND_TAIL_SCHEME}"), ("", "off")):     # a rerun relabels it
        _stamp_screening_diagrams(path, _config(tmp_path, extra), members=("W0_qmunu", "whead"))
        with h5py.File(path, "r") as f:
            assert f["W0_qmunu"].attrs["w_band_tail"] == want
            assert f["W0_qmunu"].attrs["screening_diagrams"] == "w_rpa"
            assert "w_band_tail" not in f["whead"].attrs           # the head sums stored bands


# ---------------------------------------------------------------------------
# Driver order: the second stage runs only when Sigma_c is swept
# ---------------------------------------------------------------------------

class _Tail:
    v_screen = "V~"

    def __init__(self, calls):
        self.calls = calls

    def release_work(self):
        self.calls.append("released")


def _fake_band_tail(monkeypatch, calls):
    """``gw.band_tail`` replaced by a recorder: the order of the calls is tested, not they."""
    fake = types.ModuleType("gw.band_tail")
    fake.validate_band_tail = lambda *_a, **_k: calls.append("validated")
    fake.build_band_tail = lambda *_a, **_k: calls.append("built") or _Tail(calls)
    fake.finish_band_tail = lambda tail, handle, *_a, **_k: calls.append(f"finished {handle}")
    fake.add_band_tail_sigma = lambda body, *_a, **_k: calls.append("added") or body
    monkeypatch.setitem(sys.modules, "gw.band_tail", fake)


def _screened(calls):
    from gw import gw_jax
    isdf = NS(hl_zeta_source=NS(close=lambda: calls.append("zeta closed")))
    return gw_jax._screen_with_band_tail(
        lambda V_q_scr: calls.append(f"screened {V_q_scr}") or {"tangential": "model"}, "V", isdf,
        config=None, meta=None, sym=None, wfn=None, wfns=None, mesh_xy=None,
        occupation_state=None)


def test_screening_leaves_the_second_stage_to_sigma(monkeypatch):
    calls: list = []
    _fake_band_tail(monkeypatch, calls)
    roles = _screened(calls)
    assert calls == ["validated", "built", "zeta closed", "screened V~"]
    roles["_band_tail_finish"]()
    assert calls[4:] == ["finished model"]


def test_td_agw_does_not_take_its_screening_from_a_run_with_the_tail(monkeypatch):
    from gw.ppm_pipeline import observe_window_sigma_source
    calls: list = []
    _fake_band_tail(monkeypatch, calls)
    with observe_window_sigma_source(), pytest.raises(ValueError, match="GATE w_band_tail_scope"):
        _screened(calls)
    assert calls == []


@pytest.mark.parametrize("hit", [False, True])
def test_a_sigma_checkpoint_hit_skips_the_second_stage(tmp_path, monkeypatch, hit):
    from gw import quadrature_log, sigma_dispatch
    calls: list = []
    _fake_band_tail(monkeypatch, calls)
    config = _config(tmp_path, W + "sigma_omega_grid_debug = true\nhead_correction = off\n"
                     f"use_band_extrapolation = false\nrestart = {'true' if hit else 'false'}\n")
    host = dict(head_diag=None, band_axis=None, band_extrapolation=None,
                odd_even_residue_ratio=None)

    def sweep(*_a, **_k):
        calls.append("swept")
        return NS(sigma_c_kij="Sigma_c", sigma_c_odd_kij=None, band_axis=None,
                  odd_even_residue_ratio=None)
    monkeypatch.setattr("gw.mpa.sigma.compute_sigma_c_mpa_omega_grid", sweep)
    monkeypatch.setattr("gw.efermi.resolve_sigma_efermi_ry", lambda **_k: (0.0, "test"))
    monkeypatch.setattr("gw.ppm_pipeline.release_la_workspace",
                        lambda _mesh: calls.append("workspace released"))
    monkeypatch.setattr("file_io.sigma_checkpoint.read_sigma_checkpoint",
                        lambda *_a, **_k: (dict(body="stored", odd=None, unextrap=None), host))
    monkeypatch.setattr(sigma_dispatch, "_sweep_checkpoint",
                        lambda *_a, **_k: ("sigma.h5", "identity") if hit else None)
    monkeypatch.setattr(sigma_dispatch, "finalize_dynamic_sigma", lambda body, *_a, **_k: body)
    roles = {"tangential": dict(path="model.h5", identity={}, digest="d"),
             "_band_tail": _Tail(calls), "_band_tail_finish": lambda: calls.append("finished")}
    names = ("e_qp_ev", "fixed_quadrature_session", "h_transverse", "input_dir", "iteration_head",
             "mesh_xy", "meta", "occupation_state", "print_fn", "sig_h", "sig_x", "sigma_lorentz",
             "sym", "v_h_scalar", "wfn", "wfns", "wfns_transverse", "mu_bases")
    got = sigma_dispatch._compute_mpa_sigma(
        W_by_role=roles, band_slices=None, config=config, material_class="insulator",
        omit_v_h=False, write_sigma_omega_h5=False, **dict.fromkeys(names))
    assert quadrature_log.side_name() is None
    if hit:
        assert got == "stored" and calls == ["released"]
    else:
        assert got == "Sigma_c"
        assert calls == ["finished", "workspace released", "swept", "added"]
