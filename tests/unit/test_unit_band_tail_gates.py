"""The band tail outside its numerics: deck refusals, identities, stamps, I/O, compiles and driver order.

``w_band_tail`` / ``sigma_band_tail`` belong to one route.  Every other route would ignore
them without a word, so the deck is refused when it is parsed.  A stored artifact must tell
a run with the tail from one without it, and nothing may change for runs without the keys.
"""
from __future__ import annotations

import logging
import os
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


def _toml_config(tmp_path, gw_extra="", sys_extra=""):
    deck = tmp_path / "lorrax.in"
    deck.write_text(
        "[system]\n"
        'coulomb_truncation = "none"\n'
        "kgrid = [4, 4, 4]\n"
        'wfn_file = "WFN.h5"\n'
        f"{sys_extra}\n"
        "[gw]\n"
        'calculation = "g0w0"\n'
        'frequency_dependence = "tangential"\n'
        "number_bands = 30\n"
        "nval = 4\n"
        "ncond = 4\n"
        f"{gw_extra}\n"
    )
    return LorraxConfig.from_input_file(
        str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None)


# ---------------------------------------------------------------------------
# Refusals & canonical TOML lorrax.in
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
    ("mc_average_placement = bgw\n", W, "w_band_tail_coulomb",
     "mc_average_placement = bgw"),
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
    assert text.startswith(f"GATE {gate}: got: {got};"), text
    assert all(part in text for part in ("; want: ", "; why: ", "; fix: ")), text


def test_the_packed_photon_route_and_every_fault_of_a_deck_are_named(tmp_path):
    packed = "bispinor = true\nbispinor_gw = full_static_cohsex\nhead_correction = off\n"
    _config(tmp_path, packed, "cohsex")
    with pytest.raises(ValueError) as refused:
        _config(tmp_path, packed + W, "cohsex")
    text = str(refused.value)
    assert text.count("GATE w_band_tail_scope") == 2
    assert "got: compute_mode = cohsex" in text and "got: bispinor = true" in text
    assert text.count("; want: ") == 2 and text.count("; why: ") == 2 and text.count("; fix: ") == 2


@pytest.mark.parametrize("keys, gate", [
    ("sigma_band_tail = true\n", "sigma_band_tail_needs_w"),
    (BOTH + "use_band_extrapolation = true\n", "sigma_band_tail_extrapolation"),
])
def test_the_two_keys_and_the_extrapolation(tmp_path, keys, gate):
    with pytest.raises(ValueError) as refused:
        _config(tmp_path, keys)
    text = str(refused.value)
    assert text.startswith(f"GATE {gate}: got: "), text
    assert all(part in text for part in ("; want: ", "; why: ", "; fix: ")), text


def test_canonical_toml_lorrax_in_supports_band_tail_keys(tmp_path):
    cfg_w = _toml_config(tmp_path, "w_band_tail = true\n")
    assert cfg_w.screening.w_band_tail is True
    assert cfg_w.sigma.band_tail is False
    assert cfg_w.sigma.band_extrapolation is True

    cfg_both = _toml_config(tmp_path, "w_band_tail = true\nsigma_band_tail = true\n")
    assert cfg_both.screening.w_band_tail is True
    assert cfg_both.sigma.band_tail is True
    assert cfg_both.sigma.band_extrapolation is False

    # Explicit band_extrapolation = false is accepted with sigma_band_tail = true.
    cfg_both_off = _toml_config(
        tmp_path, "w_band_tail = true\nsigma_band_tail = true\nband_extrapolation = false\n"
    )
    assert cfg_both_off.sigma.band_tail is True and not cfg_both_off.sigma.band_extrapolation

    # Explicit band_extrapolation = true + sigma_band_tail = true refuses with GATE sigma_band_tail_extrapolation.
    with pytest.raises(ValueError) as refused:
        _toml_config(tmp_path, "w_band_tail = true\nsigma_band_tail = true\nband_extrapolation = true\n")
    text = str(refused.value)
    assert "GATE sigma_band_tail_extrapolation:" in text
    assert "band_extrapolation" in text

    # Non-boolean value in TOML refuses cleanly.
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        _toml_config(tmp_path, 'w_band_tail = "yes"\n')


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


def test_sigma_band_tail_refuses_shifted_non_gq_closed_kgrid_on_reduced_wedge():
    from gw.band_tail import validate_band_tail
    # 90-deg rotation around z: (x, y, z) -> (-y, x, z)
    rot_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    ident = np.eye(3, dtype=np.int64)
    sym_mats_k = np.stack([ident, rot_z, -ident, -rot_z])
    meta = NS(nspin=1, kgrid=(4, 4, 4))

    def _sym(k0, *, reduced=True):
        grid = np.stack(np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij"), -1).reshape(-1, 3)
        kpts = (grid / 4.0) + np.asarray(k0, dtype=np.float64)[None, :]
        return NS(
            trs_allowed=True,
            nk_tot=64,
            q_irr_full_idx=np.arange(10 if reduced else 64, dtype=np.int64),
            sym_idx_q=np.array([0, 1, 2, 3], dtype=np.int64),
            sym_mats_k=sym_mats_k,
            unfolded_kpts=kpts,
        )

    # Unshifted and symmetric half-shifted (1/8, 1/8, 1/8) grids pass.
    validate_band_tail(meta, _sym([0.0, 0.0, 0.0]), sigma_band_tail=True)
    validate_band_tail(meta, _sym([0.125, 0.125, 0.125]), sigma_band_tail=True)

    # Asymmetric shift (0.125, 0.0, 0.0) fails rot_z closure on reduced q wedge.
    with pytest.raises(ValueError, match="GATE sigma_band_tail_kgrid: got: "):
        validate_band_tail(meta, _sym([0.125, 0.0, 0.0]), sigma_band_tail=True)

    # Generic shift (0.1, 0.0, 0.0) fails TRS (-I) closure on reduced q wedge.
    with pytest.raises(ValueError, match="GATE sigma_band_tail_kgrid: got: "):
        validate_band_tail(meta, _sym([0.1, 0.0, 0.0]), sigma_band_tail=True)

    # Whole-zone q (no reduction) does not trigger the reduced-wedge gate.
    validate_band_tail(meta, _sym([0.1, 0.0, 0.0], reduced=False), sigma_band_tail=True)
    # W-only band tail does not trigger the sigma_band_tail k-grid gate.
    validate_band_tail(meta, _sym([0.1, 0.0, 0.0]), sigma_band_tail=False)


def test_a_static_w_is_not_rebuilt_without_the_tail(tmp_path, monkeypatch):
    from gw import static_screening
    monkeypatch.setattr(static_screening, "LorraxConfig",
                        NS(from_input_file=lambda *_a, **_k: _config(tmp_path, W)))
    with pytest.raises(ValueError, match="GATE bse_static_w_band_tail"):
        static_screening.build_static_w_from_restart("isdf.h5", "gw.in", None)


def test_downfold_w0_lr_band_tail_refusal_has_valid_fix(tmp_path, monkeypatch):
    import jax
    from jax.sharding import Mesh
    from gw import downfold_run

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nwfn_file = WFN.h5\nnumber_bands = 30\n"
                    "nval = 4\nncond = 4\ncompute_mode = tangential\nw_band_tail = true\n")
    monkeypatch.setattr(downfold_run, "resolve_restart_file", lambda p, **_k: str(p))
    monkeypatch.setattr(
        downfold_run, "read_downfold_geometry",
        lambda *_a, **_k: dict(
            n_rmu_logical=4, kgrid=(2, 2, 2), nb=30, nspinor=1,
            parent_k_rows=np.arange(8, dtype=np.int64), nq_disk=8, v_q_storage="full",
        ),
    )
    monkeypatch.setattr(downfold_run, "read_interaction_orbits", lambda *_a, **_k: None)
    with pytest.raises(ValueError) as refused:
        downfold_run.reconstruct_w0_lr_sidecar(
            "parent.h5", str(deck), str(tmp_path / "lr.h5"), mesh_xy=mesh,
        )
    text = str(refused.value)
    assert "GATE downfold_w0_lr_band_tail:" in text
    assert "w_band_tail = false" in text
    assert "coarse grid without srlr" in text


def test_band_tail_negative_control_gates(tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw import band_tail

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))

    # GATE w_band_tail_zeta: zeta_source=None refuses cleanly.
    with pytest.raises(ValueError) as exc:
        band_tail.build_band_tail(
            wfns=None, wfn=None, meta=NS(mu_basis=NS(n_packed=2)), config=_config(tmp_path, W),
            sym=NS(q_irr_full_idx=np.array([0])), V_q=np.eye(2)[None], zeta_source=None, mesh_xy=mesh,
        )
    assert "GATE w_band_tail_zeta:" in str(exc.value)
    assert "write_zeta = true" in str(exc.value)

    # GATE w_band_tail_wedge: q_irr_full_idx is None.
    with pytest.raises(ValueError, match="GATE w_band_tail_wedge: got: sym.q_irr_full_idx is None"):
        band_tail.build_band_tail(
            wfns=None, wfn=None, meta=NS(mu_basis=NS(n_packed=2)), config=_config(tmp_path, W),
            sym=NS(q_irr_full_idx=None), V_q=np.eye(2)[None], zeta_source="zeta.h5", mesh_xy=mesh,
        )

    # GATE w_band_tail_wedge: V row count disagrees with q_irr_full_idx.
    with pytest.raises(ValueError, match="GATE w_band_tail_wedge: got: V on 2 q rows, screening on 1"):
        band_tail.build_band_tail(
            wfns=None, wfn=None, meta=NS(mu_basis=NS(n_packed=2)), config=_config(tmp_path, W),
            sym=NS(q_irr_full_idx=np.array([0])), V_q=np.zeros((2, 2, 2)), zeta_source="zeta.h5",
            mesh_xy=mesh,
        )

    # GATE w_band_tail_zeta_rows + collective-safe loader.__exit__ with exception forwarding.
    exits: list = []

    class _FakeLoader:
        gvec_components = np.zeros((3, 3, 2), dtype=np.int32)
        ngk_per_q = np.array([2, 2, 2], dtype=np.int32)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            exits.append((exc_type, str(exc_val) if exc_val is not None else None))
            return False

    monkeypatch.setattr("file_io.restart_bundle.open_zeta", lambda *_a, **_k: _FakeLoader())
    monkeypatch.setattr("file_io.isdf_header.off_box_lattice", lambda *_a, **_k: (1, 1, 1))
    fake_op = NS(values=np.zeros((2, 2, 2)))
    fake_crystal = NS(sets=[None], atoms=None, grid=(2, 2, 2))
    fake_meta = NS(mu_basis=NS(lattice=(1, 1, 1), n_canonical=2, n_packed=2), fft_grid=(2, 2, 2))
    with pytest.raises(ValueError, match="GATE w_band_tail_zeta_rows: got: 3 zeta rows for 2 rows"):
        band_tail.Potentials(
            fake_crystal, fake_op, None, fake_meta, _config(tmp_path, W),
            zeta_source="fake_zeta.h5", mesh_xy=mesh,
        )
    assert len(exits) == 1 and exits[0][0] is ValueError and "w_band_tail_zeta_rows" in exits[0][1]

    # GATE w_band_tail_moments: NaN in algebra output refuses.
    face = NamedSharding(mesh, P(None, "x", "y"))
    nan_arr = jax.device_put(jnp.full((1, 2, 2), jnp.nan, dtype=jnp.complex128), face)
    with pytest.raises(ValueError, match="GATE w_band_tail_moments:"):
        band_tail._refuse_unsound(mesh, nan_arr)

    # GATE band_tail_order: add_band_tail_sigma without finish_band_tail refuses.
    empty_tail = band_tail.BandTail(edge_ry=1.0, wedge=None)
    with pytest.raises(ValueError, match="GATE band_tail_order:"):
        band_tail.add_band_tail_sigma(
            body=None, tail=empty_tail, wfns=None, meta=None, mesh_xy=mesh,
            config=_config(tmp_path, W), options={}, efermi_ry=0.0,
        )


def test_w_band_tail_coulomb_nonpositive_v_refuses(tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.q_store import wrap_q_store
    from gw import band_tail

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    bad_v = jax.device_put(jnp.asarray([[[-1.0, 0.0], [0.0, -1.0]]], dtype=jnp.complex128), face)
    coulomb = wrap_q_store(bad_v, mesh_xy=mesh)
    monkeypatch.setattr(
        band_tail.algebra, "run_stage",
        lambda *_a, **_k: dict(
            h=jnp.full_like(bad_v, jnp.nan),
            h_sub=jnp.full_like(bad_v, jnp.nan),
            h_inv=jnp.full_like(bad_v, jnp.nan),
        ),
    )
    fields = NS(mesh=mesh, fixed=lambda _iq: True, n_q=1)
    tail = band_tail.BandTail(edge_ry=1.0, wedge=NS(is_whole_zone=lambda: True))
    with pytest.raises(ValueError, match="GATE w_band_tail_coulomb:"):
        band_tail._first_stage(
            range(1), tail, fields, coulomb, stored=None, levels=None, meta=None, sym=None,
            lap=band_tail.Laps({}), whole=False, left_out_all=[],
        )


def test_w_band_tail_left_out_warning_is_aggregated_across_groups(tmp_path, monkeypatch, caplog):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from symmetry_maps import QirrOperator
    from gw import band_tail

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    v_arr = jax.device_put(jnp.broadcast_to(jnp.eye(2, dtype=jnp.complex128), (3, 2, 2)), face)
    op = QirrOperator.whole_zone(v_arr)
    cfg = _config(tmp_path, W)
    meta = NS(
        nspin=1, nspinor_wfnfile=1, kgrid=(3, 1, 1),
        mu_basis=NS(n_packed=2, canonical_indices=np.zeros((2, 3), int)),
        tangential_capacity=NS(live_stages=("ambient",)),
    )
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(3, dtype=np.int64))
    wfns = NS(slices=NS(nb_sigma=2))

    class _FakeCrystal:
        released = False
        sets = [None]
        atoms = atom_states = None
        grid = (2, 2, 2)

        def release(self):
            self.released = True

    fake_crystal = _FakeCrystal()

    class _FakePotentials:
        n_q = 3
        g = np.zeros((3, 3, 2), dtype=np.int32)

        def __init__(self, *_a, **_k):
            self.mesh = mesh

        def close(self, *_a):
            pass

    monkeypatch.setattr(band_tail, "read_levels", lambda *_a, **_k: NS(
        edge_ry=2.0, first_ry=1.5, n_stored=10, sets=[None], window=None, n_internal=10,
    ))
    monkeypatch.setattr(band_tail, "build_crystal", lambda *_a, **kw: (
        kw["receipt"].update(orbital_remainder_ry=0.1) or fake_crystal
    ))
    monkeypatch.setattr(band_tail, "_stored_moments", lambda *_a, **_k: NS(release=lambda: None))
    monkeypatch.setattr(band_tail, "Potentials", _FakePotentials)
    monkeypatch.setattr(band_tail.algebra, "group_width", lambda *_a, **_k: 1)

    def _fake_first(rows, tail, _f, _c, _s, _l, _m, _sym, _lap, *, whole, left_out_all, tables_done=None):
        tail.receipt["weakest"] = 1.0
        left_out_all.extend(int(iq) for iq in rows)
        tail._v_screen_store.put_device(rows.start, v_arr[rows.start:rows.stop], delete=False)
        return band_tail._Group(rows)

    monkeypatch.setattr(band_tail, "_first_stage", _fake_first)

    with caplog.at_level(logging.WARNING, logger="lorrax.gw.band_tail"):
        tail = band_tail.build_band_tail(
            wfns, None, meta, cfg, sym=sym, V_q=op, zeta_source="zeta.h5", mesh_xy=mesh,
        )
    # Aggregated into ONE warning naming all 3 q rows, not 3 separate warnings!
    left_out_recs = [
        r for r in caplog.records
        if isinstance(getattr(r, "lorrax", None), dict) and r.lorrax.get("id") == "w_band_tail_left_out"
    ]
    assert len(left_out_recs) == 1
    assert left_out_recs[0].lorrax["found"] == ("q rows", "0, 1, 2")
    # Also verify crystal.release() ran (sigma_band_tail=False), live_stages was NOT clobbered,
    # and BandTail.wedge stripped bare V_q (values is None, n_wedge == 3).
    assert fake_crystal.released is True
    assert meta.tangential_capacity.live_stages == ("ambient",)
    assert tail.wedge.values is None
    assert tail.wedge.n_wedge == 3
    tail.release_all()

    # Regression: a real unbound CapacityLedger raises ValueError when
    # .live_stages is read before binding; build_band_tail must bind it to () cleanly.
    from gw.tangential_recipe import CapacityLedger
    real_ledger = CapacityLedger(
        NS(nk_tot=3, nspinor=1, n_rmu=2), mesh_xy=mesh, device_budget_bytes=4 << 30,
    )
    with pytest.raises(ValueError, match="GATE tangential_capacity_lifetimes"):
        _ = real_ledger.live_stages
    meta_real = NS(
        nspin=1, nspinor_wfnfile=1, kgrid=(3, 1, 1),
        mu_basis=NS(n_packed=2, canonical_indices=np.zeros((2, 3), int)),
        tangential_capacity=real_ledger,
    )
    tail2 = band_tail.build_band_tail(
        wfns, None, meta_real, cfg, sym=sym, V_q=op, zeta_source="zeta.h5", mesh_xy=mesh,
    )
    assert real_ledger.live_stages == ()
    tail2.release_all()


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
        used.update(re.findall(r"GATE (\w*band_tail\w*)(?![\w*])", path.read_text(encoding="utf-8")))
    source = (REPO / "src" / "gw" / "gw_config.py").read_text(encoding="utf-8")
    used.update(re.findall(r'"((?:w|sigma)_band_tail_[a-z]+)", f?"', source))
    assert {
        "w_band_tail_scope", "w_band_tail_export", "sigma_band_tail_shell",
        "bse_static_w_band_tail", "downfold_w0_lr_band_tail",
        "w0_band_tail_torn", "srlr_w_band_tail", "sigma_band_tail_kgrid",
        "band_tail_order",
    } <= used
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

    assert BAND_TAIL_SCHEME == 4
    # Sigma sweep checkpoint binds BOTH w_band_tail, sigma_band_tail, and number_bands_sigma.
    keys = dict(band_tail_scheme=BAND_TAIL_SCHEME, w_band_tail=True, sigma_band_tail=True)
    assert {k: ids["both"]["sweep"][k] for k in keys} == keys
    assert ids["w"]["sweep"]["sigma_band_tail"] is False
    assert [ids[n]["sweep"]["number_bands_sigma"] for n in ("both", "count")] == [30, 24]

    # W model and screening artifact section bind w_band_tail + sigma_band_tail (because
    # sphere_kernels builds a shared sphere SVD over occupied + external sets when
    # sigma_band_tail=True, changing V~ / coulomb_sha256), while omitting number_bands_sigma.
    for kind in ("model", "artifact"):
        assert ids["w"][kind]["band_tail_scheme"] == BAND_TAIL_SCHEME
        assert ids["w"][kind]["w_band_tail"] is True
        assert ids["w"][kind]["sigma_band_tail"] is False
        assert ids["both"][kind]["sigma_band_tail"] is True
        assert "number_bands_sigma" not in ids["both"][kind]
        assert ids["both"][kind] == ids["count"][kind]
        assert ids["w"][kind] != ids["both"][kind]

    monkeypatch.setattr(gw_config, "BAND_TAIL_SCHEME", BAND_TAIL_SCHEME + 1)
    bumped = identities()
    assert bumped["off"]["model"] == ids["off"]["model"]
    assert all(bumped["w"][kind]["band_tail_scheme"] == BAND_TAIL_SCHEME + 1
               for kind in ("model", "sweep", "artifact"))


def test_a_config_without_the_fields_has_no_tail():
    assert band_tail_identity(None) == {} and band_tail_identity(NS()) == {}
    assert band_tail_identity(None, sigma_sum=False) == {}
    assert band_tail_stamp(NS(screening=NS(), sigma=NS())) is None


def test_finish_after_forces_registers_files_and_releases_vq_spill(tmp_path, monkeypatch):
    """P2-5: _finish_after_forces registers written force files in report.files and releases V_q spills."""
    from types import SimpleNamespace
    from common import collectives as _coll
    from gw import gw_jax

    rpa_file = tmp_path / "rpa_forces.dat"
    dens_file = tmp_path / "gw_density_forces.dat"
    rpa_file.write_text("# rpa forces\n", encoding="utf-8")
    dens_file.write_text("# density forces\n", encoding="utf-8")

    released = []
    monkeypatch.setattr(_coll, "release_host_spill", lambda obj: released.append(obj))
    monkeypatch.setattr(_coll, "process_rank", lambda: 0)
    monkeypatch.setattr(gw_jax, "_close_timing", lambda *_a, **_k: 1.25)

    recorded_files = []
    finished = []

    class _FakeReport:
        path = str(tmp_path / "gwjax.out")

        def timings(self, *_a, **_k):
            pass

        def warnings(self):
            pass

        def files(self, rows):
            recorded_files.extend(rows)

        def finish(self, *, wall=None):
            finished.append(wall)

    fake_spill = object()
    fake_vq = SimpleNamespace(values=fake_spill)
    fake_isdf = SimpleNamespace(V_qmunu=fake_vq)
    fake_cfg = SimpleNamespace(
        restart=False,
        paths=SimpleNamespace(wfn_file=str(tmp_path / "WFN.h5"), centroids_file=str(tmp_path / "c.h5")),
        forces=SimpleNamespace(rpa=True, density_file="eigenvectors.h5", only=True),
        input_dir=str(tmp_path),
    )
    fake_args = SimpleNamespace(input=str(tmp_path / "lorrax.in"))

    rc = gw_jax._finish_after_forces(
        0.0, 0.0, SimpleNamespace(rank=0), lambda *_a: None, _FakeReport(),
        args=fake_args, config=fake_cfg, input_dir=str(tmp_path),
        tensors_filename=None, V_q=fake_vq, isdf=fake_isdf,
    )
    assert rc == 0
    assert finished == [1.25]
    assert fake_spill in released
    assert fake_isdf.V_qmunu is None
    written_paths = {p for _role, state, p in recorded_files if state == "written"}
    assert str(rpa_file) in written_paths
    assert str(dens_file) in written_paths


# ---------------------------------------------------------------------------
# Stamps, stale W0_lr deletion & W0_qmunu / W0_lr provenance checks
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


def test_gw_jax_warns_when_w_band_tail_restart_lacks_write_zeta(tmp_path, caplog):
    from gw import gw_jax
    gw_jax._load_deps()
    cfg_warn = _config(tmp_path, W + "write_restart_tensors = true\nwrite_zeta_file = false\n")
    with caplog.at_level(logging.WARNING, logger="lorrax.gw.gw_jax"):
        gw_jax._report_head_and_photon_policy(cfg_warn, None)
    ids = [r.lorrax.get("id") for r in caplog.records if isinstance(getattr(r, "lorrax", None), dict)]
    assert "w_band_tail_restart_zeta" in ids

    caplog.clear()
    cfg_ok = _config(tmp_path, W + "write_restart_tensors = true\nwrite_zeta_file = true\n")
    with caplog.at_level(logging.WARNING, logger="lorrax.gw.gw_jax"):
        gw_jax._report_head_and_photon_policy(cfg_ok, None)
    ids_ok = [r.lorrax.get("id") for r in caplog.records if isinstance(getattr(r, "lorrax", None), dict)]
    assert "w_band_tail_restart_zeta" not in ids_ok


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


@pytest.mark.parametrize("w0_already_written", [False, True])
def test_persist_w0_deletes_stale_w0_lr_when_w_band_tail_is_active(
    tmp_path, monkeypatch, w0_already_written,
):
    import h5py
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from file_io.commit_state import set_commit_state
    from file_io.tagged_arrays import LR_CHANNELS_GROUP
    from gw import gw_output
    from gw.gw_output import persist_w0_and_head

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    path = str(tmp_path / "interactions.h5")
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2), dtype=np.complex128))
        ds.attrs["W0_ready"] = True
        ds.attrs["screening_diagrams"] = "w_rpa"
        ds.attrs["w_band_tail"] = "off"
        grp = f.create_group(LR_CHANNELS_GROUP)
        grp.create_dataset("Ft", data=np.zeros((1, 1, 2), dtype=np.complex128))
        grp.attrs["screening_diagrams"] = "w_rpa"
        grp.attrs["w_band_tail"] = "off"
        set_commit_state(f, True)

    if not w0_already_written:
        # Exercise the real need_slab_io=True pre-SlabIO stale W0_lr deletion hermetically
        # (without requiring compiled liblorrax_ffi_host.so on CPU-only test runners).
        import file_io.slab_io as slab_io_mod
        seen_lr_present_at_slabio_open: list[bool] = []

        class _FakeSlabIO:
            def __init__(self, filename, mode="a", mesh=None):
                self._filename = filename
                self._attrs: list[tuple[str, dict]] = []
                self._datasets: list[tuple[str, object]] = []
                with h5py.File(filename, "r") as f:
                    seen_lr_present_at_slabio_open.append(LR_CHANNELS_GROUP in f)

            def stamp_dataset_attrs(self, name, attrs):
                self._attrs.append((name, dict(attrs)))

            def write_attr(self, name, data):
                self._datasets.append((name, data))

            def close(self):
                with h5py.File(self._filename, "a") as f:
                    for name, data in self._datasets:
                        if name in f:
                            del f[name]
                        f.create_dataset(name, data=np.asarray(data))
                    for name, attrs in self._attrs:
                        if name in f:
                            for k, v in attrs.items():
                                f[name].attrs[k] = v
                    set_commit_state(f, True)

        monkeypatch.setattr(slab_io_mod, "SlabIO", _FakeSlabIO)
        monkeypatch.setattr(gw_output, "_stream_write_w0_slab", lambda *a, **k: None)

    cfg = _config(tmp_path, W + "write_restart_tensors = true\n")
    face = NamedSharding(mesh, P(None, "x", "y"))
    w0 = jax.device_put(jnp.zeros((1, 2, 2), dtype=jnp.complex128), face)
    meta = NS(n_rmu=2, mu_basis=None)
    head_static = NS(
        omega=0.0j, vc0=1.0 + 0j, wcoul0=0.5 + 0j, head_correction="full",
        response_kind="rpa", source="s_tensor", S_cart=None,
    )
    persist_w0_and_head(
        w0, tensors_filename=path, head_resolver=None,
        static_head_only=True, static_head_sample=head_static,
        meta=meta, mesh_xy=mesh, config=cfg, sym=None,
        w0_already_written=w0_already_written,
    )
    if not w0_already_written:
        assert seen_lr_present_at_slabio_open == [False], "stale W0_lr must be deleted before SlabIO opens"
    with h5py.File(path, "r") as f:
        assert LR_CHANNELS_GROUP not in f, "stale W0_lr must be deleted when w_band_tail is active"
        assert f["W0_qmunu"].attrs["w_band_tail"] == f"scheme {BAND_TAIL_SCHEME}"


def test_w0_band_tail_torn_provenance_and_bse_densify_refusals(tmp_path, monkeypatch):
    import h5py
    import jax
    from jax.sharding import Mesh
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import (
        describe_w0_provenance, read_w0_provenance, require_w0_series,
    )
    from file_io.tagged_arrays import LR_CHANNELS_GROUP
    from bse import bse_densify

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))

    # 1. Torn file: W0_qmunu has w_band_tail = "scheme 3", W0_lr has "off".
    torn = str(tmp_path / "torn.h5")
    with h5py.File(torn, "w") as f:
        ds = f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2), dtype=np.complex128))
        ds.attrs["screening_diagrams"] = "w_rpa"
        ds.attrs["w_band_tail"] = f"scheme {BAND_TAIL_SCHEME}"
        wh = f.create_dataset("whead", data=np.zeros(1, dtype=np.complex128))
        wh.attrs["screening_diagrams"] = "w_rpa"
        grp = f.create_group(LR_CHANNELS_GROUP)
        grp.create_dataset("Ft", data=np.zeros((1, 1, 2), dtype=np.complex128))
        grp.create_dataset("P", data=np.zeros((1, 1, 1), dtype=np.complex128))
        grp.create_dataset("gvec", data=np.zeros((1, 1, 3), dtype=np.int32))
        grp.create_dataset("v", data=np.ones((1, 1), dtype=np.float64))
        grp.create_dataset("q_frac", data=np.zeros((1, 3), dtype=np.float64))
        grp.attrs["n_z"] = 1
        grp.attrs["sys_dim"] = 3
        grp.attrs["head_kernel"] = "none"
        grp.attrs["screening_diagrams"] = "w_rpa"
        grp.attrs["w_band_tail"] = "off"
        set_commit_state(f, True)

    prov = read_w0_provenance(torn)
    assert prov["w_band_tail"] == f"scheme {BAND_TAIL_SCHEME}"
    assert prov["w0_lr_band_tail"] == "off"
    assert f"w_band_tail (scheme {BAND_TAIL_SCHEME})" in describe_w0_provenance(prov, consumer="test")

    with pytest.raises(ValueError, match="GATE w0_band_tail_torn:"):
        require_w0_series(torn, want="w_rpa", consumer="test")

    # Fails fast via read_lr_channels before touching SlabIO.
    with pytest.raises(ValueError, match="GATE w0_band_tail_torn:"):
        bse_densify._srlr_terms(
            torn, wfn=None, sym=None, meta=NS(sys_dim=3), params={}, input_file=None,
            coarse_grid=(1, 1, 1), fine_grid=(2, 2, 2), centroid_frac=np.zeros((2, 3)),
            n_rmu=2, n_rmu_pad=2, mesh_xy=mesh,
        )

    # Also verify bse_densify._srlr_terms's own defensive check if read_lr_channels returns torn metadata.
    with monkeypatch.context() as mp:
        mp.setattr(
            "file_io.restart_bundle.read_lr_channels",
            lambda *_a, **_k: {"w0_band_tail": f"scheme {BAND_TAIL_SCHEME}", "w_band_tail": "off"},
        )
        with pytest.raises(ValueError, match="GATE w0_band_tail_torn:"):
            bse_densify._srlr_terms(
                torn, wfn=None, sym=None, meta=NS(sys_dim=3), params={}, input_file=None,
                coarse_grid=(1, 1, 1), fine_grid=(2, 2, 2), centroid_frac=np.zeros((2, 3)),
                n_rmu=2, n_rmu_pad=2, mesh_xy=mesh,
            )

    # 2. Untorn w_band_tail bundle without W0_lr: require_w0_series passes, srlr refuses with GATE srlr_w_band_tail.
    tail_only = str(tmp_path / "tail_only.h5")
    with h5py.File(tail_only, "w") as f:
        ds = f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2), dtype=np.complex128))
        ds.attrs["screening_diagrams"] = "w_rpa"
        ds.attrs["w_band_tail"] = f"scheme {BAND_TAIL_SCHEME}"
        wh = f.create_dataset("whead", data=np.zeros(1, dtype=np.complex128))
        wh.attrs["screening_diagrams"] = "w_rpa"
        set_commit_state(f, True)

    ok_prov = require_w0_series(tail_only, want="w_rpa", consumer="test", print_fn=lambda *_: None)
    assert ok_prov["w_band_tail"] == f"scheme {BAND_TAIL_SCHEME}"

    with pytest.raises(ValueError, match="GATE srlr_w_band_tail:"):
        bse_densify._srlr_terms(
            tail_only, wfn=None, sym=None, meta=NS(sys_dim=3), params={}, input_file=None,
            coarse_grid=(1, 1, 1), fine_grid=(2, 2, 2), centroid_frac=np.zeros((2, 3)),
            n_rmu=2, n_rmu_pad=2, mesh_xy=mesh,
        )


def test_cohsex_sigma_occupied_weights_refuses_oversized_diag():
    from gw.cohsex_sigma import _occ_diag_host_pad
    with pytest.raises(ValueError, match="exceeds"):
        _occ_diag_host_pad(np.ones((2, 5), dtype=np.float64), nb_sigma=2, nb_full=4)
    out = _occ_diag_host_pad(np.ones((2, 3), dtype=np.float64), nb_sigma=2, nb_full=4)
    assert out.shape == (2, 4) and np.all(out[:, 3] == 0.0)


# ---------------------------------------------------------------------------
# Tangential store digest cache hygiene
# ---------------------------------------------------------------------------

def test_tangential_store_digest_cache_invalidation_cap_and_rank0(tmp_path, monkeypatch):
    from file_io import tangential_store as ts

    ts._FINALIZED_DIGESTS.clear()
    try:
        # 1. Rank > 0 never populates _FINALIZED_DIGESTS.
        p0 = tmp_path / "m0.h5"
        p0.write_bytes(b"hello")
        monkeypatch.setattr(ts, "process_rank", lambda: 1)
        ts._record_finalized_digest(p0, "abc")
        assert len(ts._FINALIZED_DIGESTS) == 0

        # 2. Rank 0 records generation including st_ctime_ns and invalidates on overwrite / chmod.
        monkeypatch.setattr(ts, "process_rank", lambda: 0)
        ts._record_finalized_digest(p0, "abc")
        assert len(ts._FINALIZED_DIGESTS) == 1
        gen_before = ts._file_generation(p0)
        assert len(gen_before) == 5  # (path, st_ino, st_size, st_mtime_ns, st_ctime_ns)
        assert ts._finalized_digest_current(p0, "abc") is True

        # Same-size overwrite with preserved mtime still bumps st_ctime_ns on next clock tick.
        import time
        st = p0.stat()
        time.sleep(0.02)
        p0.write_bytes(b"world")
        os.utime(p0, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert ts._file_generation(p0) != gen_before
        assert ts._finalized_digest_current(p0, "abc") is False

        # 3. Cache caps strictly at _FINALIZED_DIGESTS_MAX (64) entries.
        ts._FINALIZED_DIGESTS.clear()
        for i in range(ts._FINALIZED_DIGESTS_MAX + 12):
            fp = tmp_path / f"cap_{i}.h5"
            fp.write_bytes(b"x")
            ts._record_finalized_digest(fp, f"d{i}")
        assert len(ts._FINALIZED_DIGESTS) == ts._FINALIZED_DIGESTS_MAX
    finally:
        ts._FINALIZED_DIGESTS.clear()


# ---------------------------------------------------------------------------
# _bank_moments single-compile-count across equal-width q_ids batches
# ---------------------------------------------------------------------------

def test_charge_moment_kernel_compiles_once_across_equal_width_q_batches(monkeypatch):
    import jax
    from jax.sharding import Mesh
    from ffi import fft as F
    from gw import response_bank as owner
    from gw._bank_moments import (
        CLOSURE_MOMENT_TERMS, _charge_moment_kernel, exact_bare_moments, stored_band_moments,
    )
    from gw.subtile_stream import _STREAM_KERNELS
    from lxkit import memory as _lx_mem
    import tests.unit.test_unit_response_and_minimax as fixture

    # Pin steady host/device room so prior in-process tests' CPU RSS does not flip
    # axis/face layout mid-batch while testing _charge_moment_kernel compile reuse.
    monkeypatch.setattr(_lx_mem, "room", lambda *a, **kw: 4 << 30)
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    wfns, meta, _, _ = fixture.system(mesh, fractional=False)
    nk = int(meta.nk_tot)

    before_keys = set(_STREAM_KERNELS)
    try:
        with F.xla_reference():
            k0, _, _ = _charge_moment_kernel(
                wfns, meta, mesh_xy=mesh, q_ids=(0, 1), ordered=False,
                band_ranges=((0, 2), (0, int(wfns.slices.nb_full))), stream_pass=False,
                even_terms=CLOSURE_MOMENT_TERMS,
            )
            k1, _, _ = _charge_moment_kernel(
                wfns, meta, mesh_xy=mesh, q_ids=(2, 3), ordered=False,
                band_ranges=((0, 2), (0, int(wfns.slices.nb_full))), stream_pass=False,
                even_terms=CLOSURE_MOMENT_TERMS,
            )
            k2, _, _ = _charge_moment_kernel(
                wfns, meta, mesh_xy=mesh, q_ids=(4, 5), ordered=False,
                band_ranges=((0, 2), (0, int(wfns.slices.nb_full))), stream_pass=False,
                even_terms=CLOSURE_MOMENT_TERMS,
            )
            assert k0 is k1 is k2, "equal-width q_ids batches must reuse ONE compiled kernel"
            assert len(set(_STREAM_KERNELS) - before_keys) == 1

            compile_hits = []

            def _exec(fn, args, *_a, **_k):
                exe = owner._compiled(fn, args)
                compile_hits.append(exe)
                return exe(*args)

            # 1. stored_band_moments: 4 batches of width 2 compile ONCE and match full-zone bit-exact.
            full = np.asarray(stored_band_moments(
                wfns, meta, mesh_xy=mesh, q_ids=tuple(range(nk)), execute=_exec,
            ))
            compile_hits.clear()
            parts = [
                np.asarray(stored_band_moments(
                    wfns, meta, mesh_xy=mesh, q_ids=(q0, q0 + 1), execute=_exec,
                ))
                for q0 in range(0, nk, 2)
            ]
            assert len({id(e) for e in compile_hits}) == 1, "expected 1 compiled executable across all width-2 batches"
            np.testing.assert_allclose(np.concatenate(parts, axis=1), full, rtol=1e-12, atol=1e-12)

            # 2. exact_bare_moments (ordered=True): batches compile ONCE and match full-zone bit-exact.
            full_ord = exact_bare_moments(
                wfns, meta, mesh_xy=mesh, q_ids=tuple(range(nk)), execute=_exec, ordered=True,
            )[:-1]
            compile_hits.clear()
            ord_parts = [
                exact_bare_moments(
                    wfns, meta, mesh_xy=mesh, q_ids=(q0, q0 + 1), execute=_exec, ordered=True,
                )[:-1]
                for q0 in range(0, nk, 2)
            ]
            assert len({id(e) for e in compile_hits}) == 1, "expected 1 compiled executable across ordered width-2 batches"
            for o in range(4):
                stitched = np.concatenate([np.asarray(p[o]) for p in ord_parts], axis=0)
                np.testing.assert_allclose(stitched, np.asarray(full_ord[o]), rtol=1e-12, atol=1e-12)
    finally:
        for k in list(_STREAM_KERNELS):
            if k not in before_keys:
                _STREAM_KERNELS.pop(k, None)


# ---------------------------------------------------------------------------
# BandTail.release_all() & release_screening_spills unwind + small helper guards
# ---------------------------------------------------------------------------

def test_band_tail_release_all_and_release_screening_spills_unwind(monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import collectives
    from common.q_store import allocate_q_store
    from gw.band_tail import BandTail, _Group
    from gw._screening_io import release_screening_spills

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    holds: list = []
    monkeypatch.setattr("gw.band_tail.record_host_hold", lambda name, b: holds.append((name, float(b))))

    v_store = allocate_q_store((1, 2, 2), np.complex128, face, tier="host", tag="test_v")
    v_store.put_device(0, jax.device_put(jnp.eye(2, dtype=jnp.complex128)[None], face), delete=True)
    res_store = allocate_q_store((1, 2, 2), np.complex128, face, tier="host", tag="test_res")
    res_store.put_device(0, jax.device_put(jnp.eye(2, dtype=jnp.complex128)[None], face), delete=True)
    held_spill = collectives.spill_to_host(jax.device_put(jnp.eye(2, dtype=jnp.complex128)[None], face))
    field_spill = collectives.spill_to_host(jax.device_put(jnp.zeros((1, 2, 2), dtype=jnp.complex128), face))
    events: list = []

    tail = BandTail(
        edge_ry=1.0,
        wedge=NS(),
        v_screen=NS(values=v_store.raw),
        groups=[_Group(range(1), held={"h_sub": held_spill}, fields=[(field_spill, False)])],
        residues=[res_store],
        crystal=NS(release=lambda: events.append("crystal.release")),
        potentials=NS(close=lambda: events.append("potentials.close")),
        _v_screen_store=v_store,
    )
    release_screening_spills({"_band_tail": tail})
    assert tail.v_screen is None and tail._v_screen_store is None
    assert tail.groups == [] and tail.residues == []
    assert tail.crystal is None and tail.potentials is None
    assert v_store.is_deleted() and res_store.is_deleted()
    assert held_spill.is_deleted() and field_spill.is_deleted()
    assert events == ["potentials.close", "crystal.release"]
    assert holds and holds[-1] == ("band tail", 0.0)
    # Idempotent second call must not raise.
    tail.release_all()


def test_host_spill_sharding_guard_without_is_equivalent_to():
    from common.host_spill import QHostSpill, _validate_q_host_write

    class _MinimalSharding:
        pass

    s1, s2 = _MinimalSharding(), _MinimalSharding()
    spill = QHostSpill(shape=(2, 2, 2), dtype=np.dtype(np.complex128), sharding=s1, q_shards=[None, None])
    arr_ok = NS(shape=(1, 2, 2), dtype=np.complex128, sharding=s1, ndim=3)
    assert _validate_q_host_write(spill, 0, arr_ok) == (0, 1)
    arr_bad = NS(shape=(1, 2, 2), dtype=np.complex128, sharding=s2, ndim=3)
    with pytest.raises(ValueError, match="write_q_host_slice sharding"):
        _validate_q_host_write(spill, 0, arr_bad)


# ---------------------------------------------------------------------------
# Driver order: the second stage runs only when Sigma_c is swept
# ---------------------------------------------------------------------------

class _Tail:
    v_screen = "V~"

    def __init__(self, calls):
        self.calls = calls

    def release_work(self):
        self.calls.append("released")

    def release_all(self):
        self.calls.append("released_all")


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


def test_screen_with_band_tail_releases_tail_when_screen_raises(monkeypatch):
    from gw import gw_jax

    calls: list = []
    _fake_band_tail(monkeypatch, calls)
    isdf = NS(hl_zeta_source=NS(close=lambda: calls.append("zeta closed")))

    def _boom(V_q_scr):
        calls.append(f"screened {V_q_scr}")
        raise RuntimeError("screening failed")

    with pytest.raises(RuntimeError, match="screening failed"):
        gw_jax._screen_with_band_tail(
            _boom, "V", isdf, config=None, meta=None, sym=None,
            wfn=None, wfns=None, mesh_xy=None, occupation_state=None,
        )
    assert calls == ["validated", "built", "zeta closed", "screened V~", "released_all"]

    # Also unwinds if closing hl_zeta_source raises a non-OSError before screen() is reached.
    calls.clear()

    def _bad_close():
        calls.append("zeta close boom")
        raise RuntimeError("close failed")

    isdf_bad = NS(hl_zeta_source=NS(close=_bad_close))
    with pytest.raises(RuntimeError, match="close failed"):
        gw_jax._screen_with_band_tail(
            lambda V_q_scr: {"tangential": "model"}, "V", isdf_bad, config=None, meta=None,
            sym=None, wfn=None, wfns=None, mesh_xy=None, occupation_state=None,
        )
    assert calls == ["validated", "built", "zeta close boom", "released_all"]

    # Also unwinds if screen() omits the 'tangential' role before _band_tail is attached.
    calls.clear()
    isdf_ok = NS(hl_zeta_source=NS(close=lambda: calls.append("zeta closed")))
    with pytest.raises(KeyError, match="tangential"):
        gw_jax._screen_with_band_tail(
            lambda V_q_scr: calls.append(f"screened {V_q_scr}") or {}, "V", isdf_ok,
            config=None, meta=None, sym=None, wfn=None, wfns=None, mesh_xy=None,
            occupation_state=None,
        )
    assert calls == ["validated", "built", "zeta closed", "screened V~", "released_all"]


def test_resident_object_bytes_cycles_aliasing_and_vsource():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.q_store import allocate_q_store
    from gw.band_tail import _remaining_hbm, _resident_object_bytes
    from gw.v_source import VSource

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    arr = jax.device_put(jnp.zeros((2, 4, 4), dtype=jnp.complex128), face)
    expected = float(arr.nbytes)

    # 1. Cyclic containers (list, dict, attr-graph) terminate cleanly without RecursionError.
    cyc_list: list = [arr]
    cyc_list.append(cyc_list)
    assert _resident_object_bytes(cyc_list, mesh) == pytest.approx(expected)

    cyc_dict: dict = {"a": arr, "b": arr}
    cyc_dict["self"] = cyc_dict
    assert _resident_object_bytes(cyc_dict, mesh) == pytest.approx(expected)

    node_a = NS(values=arr)
    node_b = NS(pair=node_a, matrices=arr)
    node_a.pair = node_b
    assert _resident_object_bytes(node_a, mesh) == pytest.approx(expected)

    # 2. Aliased arrays across multiple residents are counted once in _remaining_hbm.
    v_dev = VSource.of(arr, mesh_xy=mesh)
    assert _resident_object_bytes(v_dev, mesh) == pytest.approx(expected)
    assert _resident_object_bytes([v_dev, arr, v_dev.store], mesh) == pytest.approx(expected)
    rem_one = _remaining_hbm(mesh, arr)
    rem_aliased = _remaining_hbm(mesh, arr, v_dev, NS(psi_mun=arr, psi_nmu=arr))
    assert rem_aliased == pytest.approx(rem_one)

    # 3. Host-backed VSource contributes 0 device bytes.
    h_store = allocate_q_store((2, 4, 4), np.complex128, face, tier="host", tag="test_vsrc_host")
    h_store.put_device(0, arr, delete=False)
    v_host = VSource.of(h_store, mesh_xy=mesh)
    try:
        assert _resident_object_bytes(v_host, mesh) == 0.0
    finally:
        h_store.release()
        arr.delete()


def test_band_tail_host_hold_and_stage2_acc_cleanup(tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.q_store import allocate_q_store
    from symmetry_maps import QirrOperator
    from gw import band_tail

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    holds: list = []
    monkeypatch.setattr(band_tail, "record_host_hold", lambda name, b: holds.append((name, float(b))))

    # 1. release_work preserves live host-resident residue bytes; release_all clears to 0.0.
    res_store = allocate_q_store((2, 4, 4), np.complex128, face, tier="host", tag="test_res_hold")
    res_store.put_device(0, jax.device_put(jnp.zeros((2, 4, 4), dtype=jnp.complex128), face), delete=True)
    expected_res = float(res_store.host_resident_bytes())
    assert expected_res > 0.0
    tail = band_tail.BandTail(edge_ry=1.0, wedge=NS(), residues=[res_store])
    tail.release_work()
    assert holds[-1] == ("band tail", expected_res)
    tail.release_all()
    assert holds[-1] == ("band tail", 0.0)

    # 1b. add_band_tail_sigma resets host hold to 0.0 once residues are consumed.
    res_store2 = allocate_q_store((1, 2, 2), np.complex128, face, tier="host", tag="test_res_sigma")
    res_store2.put_device(0, jax.device_put(jnp.zeros((1, 2, 2), dtype=jnp.complex128), face), delete=True)
    tail_sig = band_tail.BandTail(
        edge_ry=1.0,
        wedge=QirrOperator.whole_zone(np.zeros((1, 2, 2), dtype=np.complex128)),
        residues=[res_store2],
    )
    tail_sig.release_work()
    assert holds[-1] == ("band tail", float(res_store2.host_resident_bytes()))
    with monkeypatch.context() as mp:
        mp.setattr("gw.mpa.sigma_pole_source.SharedPoleSource", lambda *_a, **_k: NS())
        mp.setattr(band_tail, "_pole_matrices", lambda s, *_a, **_k: s)
        mp.setattr("gw.mpa.sigma.compute_sigma_c_mpa_omega_grid",
                   lambda *_a, **_k: NS(sigma_c_kij=2.0))
        mp.setattr("common.production_report.emit_milestone", lambda *_a, **_k: None)
        from dataclasses import dataclass as _dc

        @_dc
        class _Body:
            sigma_c_kij: float

        out_body = band_tail.add_band_tail_sigma(
            _Body(1.0), tail_sig, wfns=None,
            meta=NS(n_rmu=2, mu_basis=NS(active_mask=None)), mesh_xy=mesh,
            config=NS(screening=NS(diagrams="w_rpa")), options={}, efermi_ry=0.0,
        )
    assert out_body.sigma_c_kij == 3.0
    assert tail_sig.residues == []
    assert holds[-1] == ("band tail", 0.0)
    res_store2.release()

    # 2. finish_band_tail accounts for acc in _remaining_hbm and releases acc on exception.
    from contextlib import nullcontext
    acc_leaf = jax.device_put(jnp.zeros((1, 101, 8), dtype=jnp.float64), NamedSharding(mesh, P(("x", "y"))))
    op = QirrOperator.whole_zone(np.zeros((1, 2, 2), dtype=np.complex128))
    wedge_no_vals = op.with_values(np.zeros((1, 2, 2), dtype=np.complex128))
    import dataclasses
    wedge_no_vals = dataclasses.replace(wedge_no_vals, values=None)
    seen_extra: list[float] = []
    orig_rem = band_tail._remaining_hbm

    def _spy_rem(m, *res, extra_bytes=0.0):
        seen_extra.append(float(extra_bytes))
        return orig_rem(m, *res, extra_bytes=extra_bytes)

    monkeypatch.setattr(band_tail, "_remaining_hbm", _spy_rem)
    monkeypatch.setattr("file_io.tangential_store.validate_tangential_model", lambda *_a, **_k: {})
    monkeypatch.setattr("file_io.tangential_store.open_tangential_model", lambda *_a, **_k: nullcontext(NS()))
    monkeypatch.setattr(
        "gw.band_tail_electrons.internal_electron_sigma",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("sigma boom")),
    )
    crystal_released = []
    tail2 = band_tail.BandTail(
        edge_ry=1.0,
        wedge=wedge_no_vals,
        crystal=NS(
            grid=(4, 4, 4),
            to_device=lambda _m: None,
            release=lambda: crystal_released.append(True),
        ),
        potentials=NS(empty_pull=lambda: (acc_leaf,), close=lambda: None),
    )
    meta = NS(mu_basis=NS(n_packed=2), tangential_capacity=None)
    with pytest.raises(RuntimeError, match="sigma boom"):
        band_tail.finish_band_tail(
            tail2, {"path": "fake.h5", "identity": {}}, wfns=None, meta=meta,
            config=None, sym=None, mesh_xy=mesh,
        )
    assert seen_extra[0] == float(band_tail.BAND_TAIL_ACC_FIELDS * 8 * int(np.prod((4, 4, 4))))
    assert acc_leaf.is_deleted() is True
    assert crystal_released == [True]
    assert holds[-1] == ("band tail", 0.0)


def test_build_band_tail_prices_planned_v_store_host_bytes(tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.q_store import allocate_q_store
    from symmetry_maps import QirrOperator
    from gw import band_tail

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    v_arr = jax.device_put(jnp.broadcast_to(jnp.eye(4, dtype=jnp.complex128), (3, 4, 4)), face)
    op = QirrOperator.whole_zone(v_arr)
    cfg = _config(tmp_path, W)
    meta = NS(
        nspin=1, nspinor_wfnfile=1, kgrid=(3, 1, 1),
        mu_basis=NS(n_packed=4, canonical_indices=np.zeros((4, 3), int)),
        tangential_capacity=None,
    )
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(3, dtype=np.int64))
    wfns = NS(slices=NS(nb_sigma=2))

    # Force v_store onto host tier (0 host_resident_bytes before any row is written!).
    host_v_store = allocate_q_store((3, 4, 4), np.complex128, face, tier="host", tag="test_v_planned")
    assert host_v_store.tier == "host" and host_v_store.host_resident_bytes() == 0

    seen_proposed: list[float] = []
    monkeypatch.setattr(band_tail, "matrix_store", lambda *_a, **_k: host_v_store)
    monkeypatch.setattr(band_tail, "read_levels", lambda *_a, **_k: NS(
        edge_ry=2.0, first_ry=1.5, n_stored=10, sets=[None], window=None, n_internal=10,
    ))
    monkeypatch.setattr(band_tail, "build_crystal", lambda *_a, **kw: (
        kw["receipt"].update(orbital_remainder_ry=0.1) or NS(sets=[None], atoms=None, atom_states=None, grid=(2, 2, 2), release=lambda: None)
    ))
    monkeypatch.setattr(band_tail, "_stored_moments", lambda *_a, **_k: NS(release=lambda: None))
    monkeypatch.setattr(band_tail, "Potentials", lambda *_a, **_k: NS(
        mesh=mesh, n_q=3, g=np.zeros((3, 3, 2), dtype=np.int32), close=lambda *_x: None,
    ))
    monkeypatch.setattr(band_tail.algebra, "group_width", lambda *_a, **_k: 1)
    monkeypatch.setattr(
        band_tail, "_should_park_to_disk",
        lambda b, _m: seen_proposed.append(float(b)) or False,
    )

    def _fake_first(rows, tail, _f, _c, _s, _l, _m, _sym, _lap, *, whole, left_out_all, tables_done=None):
        tail.receipt["weakest"] = 0.9
        tail._v_screen_store.put_device(rows.start, v_arr[rows.start:rows.stop], delete=False)
        return band_tail._Group(rows)

    monkeypatch.setattr(band_tail, "_first_stage", _fake_first)
    tail = band_tail.build_band_tail(
        wfns, None, meta, cfg, sym=sym, V_q=op, zeta_source="zeta.h5", mesh_xy=mesh,
    )
    try:
        # 2 non-Hermitian frame faces (4x4=16) + 3 Hermitian-packed faces (2x5=10) + 1 host v_store (16).
        p_h, p_w = band_tail._hermitian_pack_shape(4, mesh)
        expected_proposed = float((2 * 16 + 3 * p_h * p_w + 16) * 3 * 16)
        assert seen_proposed == [expected_proposed]
        assert tail.wedge.values is None
    finally:
        tail.release_all()

    # With defer_frame=True (gw_jax production path), h_sub/h_inv are not parked -> 0 frame faces!
    seen_proposed.clear()
    host_v_store2 = allocate_q_store((3, 4, 4), np.complex128, face, tier="host", tag="test_v_planned2")
    monkeypatch.setattr(band_tail, "matrix_store", lambda *_a, **_k: host_v_store2)
    tail2 = band_tail.build_band_tail(
        wfns, None, meta, cfg, sym=sym, V_q=op, zeta_source="zeta.h5", mesh_xy=mesh,
        defer_frame=True,
    )
    try:
        expected_defer = float((3 * p_h * p_w + 16) * 3 * 16)
        assert seen_proposed == [expected_defer]
    finally:
        tail2.release_all()
        v_arr.delete()


def test_zeta_leaves_before_the_atoms_move_to_host_memory(tmp_path, monkeypatch):
    """Both together are the peak of the host memory: 24 and 19 GB per rank for 368 atoms on four ranks."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from symmetry_maps import QirrOperator
    from gw import band_tail

    mesh, order = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y")), []
    v_arr = jax.device_put(jnp.eye(4, dtype=jnp.complex128)[None], NamedSharding(mesh, P(None, "x", "y")))
    monkeypatch.setattr(band_tail, "read_levels", lambda *_a, **_k: NS(
        edge_ry=2.0, first_ry=1.5, n_stored=10, sets=[None, None], window=None, n_internal=10))
    monkeypatch.setattr(band_tail, "build_crystal", lambda *_a, **kw: (
        kw["receipt"].update(orbital_remainder_ry=0.1) or NS(
            sets=[None, None], atoms=None, grid=(2, 2, 2), release=lambda: None,
            to_host=lambda: order.append("atoms") or 0)))
    monkeypatch.setattr(band_tail, "_stored_moments", lambda *_a, **_k: NS(release=lambda: None))
    monkeypatch.setattr(band_tail, "Potentials", lambda *_a, **_k: NS(
        mesh=mesh, n_q=1, g=np.zeros((1, 3, 2), dtype=np.int32), close=lambda *_x: order.append("reader")))

    def _fake_first(rows, tail, *_a, tables_done=None, **_k):
        tail.receipt["weakest"] = 0.9
        tail._v_screen_store.put_device(rows.start, v_arr[rows.start:rows.stop], delete=False)
        tables_done([v_arr])
        return band_tail._Group(rows)

    monkeypatch.setattr(band_tail, "_first_stage", _fake_first)
    tail = band_tail.build_band_tail(
        NS(slices=NS(nb_sigma=2)), None,
        NS(nspin=1, nspinor_wfnfile=1, kgrid=(1, 1, 1), tangential_capacity=None,
           mu_basis=NS(n_packed=4, canonical_indices=np.zeros((4, 3), int))),
        _config(tmp_path, W + "sigma_band_tail = true\n"),
        sym=NS(trs_allowed=True, q_irr_full_idx=np.arange(1, dtype=np.int64)), V_q=QirrOperator.whole_zone(v_arr),
        zeta_source="zeta.h5", mesh_xy=mesh, defer_frame=True, zeta_done=lambda: order.append("zeta"))
    try:
        assert order[:3] == ["reader", "zeta", "atoms"] and order.count("atoms") == order.count("zeta") == 1
    finally:
        tail.release_all()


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


def test_b2_dispatch_orders_finish_before_v_release_and_clears_retained_psi_g(tmp_path, monkeypatch):
    """Lever 2 & 5: _band_tail_finish runs BEFORE _maybe_release_v_after_fit, clear_retained_psi_G
    runs in finally (even on error or checkpoint hit), compute_sigma_xc forwards clear_retained=False
    to direct_field_matrices iff sigma_band_tail is active, and _screen_with_band_tail forwards
    defer_frame=True and V_q=V_q."""
    from gw import gw_jax, hartree, ppm_pipeline, sigma_dispatch
    from gw.gw_config import ComputeMode

    # 1. _screen_with_band_tail forwards defer_frame=True and V_q=V_q.
    bt_calls: list = []
    fake = types.ModuleType("gw.band_tail")
    fake.validate_band_tail = lambda *_a, **_k: None
    fake.build_band_tail = lambda *_a, **kw: bt_calls.append(("build", kw.get("defer_frame"))) or _Tail([])
    fake.finish_band_tail = lambda tail, handle, *_a, **kw: bt_calls.append(("finish", kw.get("V_q")))
    monkeypatch.setitem(sys.modules, "gw.band_tail", fake)
    isdf = NS(hl_zeta_source=NS(close=lambda: None))
    roles = gw_jax._screen_with_band_tail(
        lambda V_q_scr: {"tangential": "model"}, "LIVE_V", isdf,
        config=None, meta=None, sym=None, wfn=None, wfns=None, mesh_xy=None, occupation_state=None,
    )
    roles["_band_tail_finish"]()
    assert bt_calls == [("build", True), ("finish", "LIVE_V")]

    # 2. _compute_mpa_sigma runs _band_tail_finish BEFORE _maybe_release_v_after_fit and
    #    always calls clear_retained_psi_G (both normal and exception paths).
    events: list[str] = []
    config = _config(tmp_path, W + "sigma_omega_grid_debug = true\nhead_correction = off\n"
                     "use_band_extrapolation = false\nrestart = false\n")
    monkeypatch.setattr("gw.mpa.sigma.compute_sigma_c_mpa_omega_grid",
                        lambda *_a, **_k: NS(sigma_c_kij="S", sigma_c_odd_kij=None,
                                             band_axis=None, odd_even_residue_ratio=None))
    monkeypatch.setattr("gw.efermi.resolve_sigma_efermi_ry", lambda **_k: (0.0, "test"))
    monkeypatch.setattr(ppm_pipeline, "_maybe_release_v_after_fit", lambda: events.append("release_v"))
    monkeypatch.setattr(ppm_pipeline, "release_la_workspace", lambda _m: events.append("release_ws"))
    monkeypatch.setattr(hartree, "clear_retained_psi_G", lambda: events.append("clear_retained"))
    monkeypatch.setattr(sigma_dispatch, "_sweep_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(sigma_dispatch, "finalize_dynamic_sigma", lambda body, *_a, **_k: body)
    fake.add_band_tail_sigma = lambda body, *_a, **_k: body

    names = ("e_qp_ev", "fixed_quadrature_session", "h_transverse", "input_dir", "iteration_head",
             "mesh_xy", "meta", "occupation_state", "print_fn", "sig_h", "sig_x", "sigma_lorentz",
             "sym", "v_h_scalar", "wfn", "wfns", "wfns_transverse", "mu_bases")
    roles_ok = {"tangential": dict(path="m.h5", identity={}, digest="d"),
                "_band_tail": _Tail([]),
                "_band_tail_finish": lambda: events.append("finish")}
    sigma_dispatch._compute_mpa_sigma(
        W_by_role=roles_ok, band_slices=None, config=config, material_class="insulator",
        omit_v_h=False, write_sigma_omega_h5=False, **dict.fromkeys(names))
    assert events == ["finish", "release_v", "clear_retained", "release_ws"]

    # Exception in _band_tail_finish still releases V and clears retained_psi_G!
    events.clear()

    def _boom():
        events.append("finish_boom")
        raise RuntimeError("tail finish failed")

    roles_bad = {"tangential": dict(path="m.h5", identity={}, digest="d"),
                 "_band_tail": _Tail([]), "_band_tail_finish": _boom}
    with pytest.raises(RuntimeError, match="tail finish failed"):
        sigma_dispatch._compute_mpa_sigma(
            W_by_role=roles_bad, band_slices=None, config=config, material_class="insulator",
            omit_v_h=False, write_sigma_omega_h5=False, **dict.fromkeys(names))
    assert events == ["finish_boom", "release_v", "clear_retained"]

    # 3. compute_sigma_xc passes clear_retained=False to _sigma_hartree_fields iff sigma_band_tail=True.
    seen_clear: list[bool] = []
    monkeypatch.setattr(sigma_dispatch, "_validate_sigma_stage", lambda *_a, **_k: None)
    monkeypatch.setattr(sigma_dispatch, "_should_spill_idle_w_for_sigma_x", lambda *_a, **_k: False)
    monkeypatch.setattr(sigma_dispatch, "_static_sigma_channels",
                        lambda *_a, **_k: (None, None, None, None, None, None, None))
    monkeypatch.setattr(
        sigma_dispatch, "_sigma_hartree_fields",
        lambda *_a, clear_retained=True, **_k: (seen_clear.append(bool(clear_retained)) or (None, None, None)),
    )
    monkeypatch.setattr(sigma_dispatch, "_compute_mpa_sigma", lambda *_a, **_k: "DONE")
    for cfg_extra, want_clear in ((BOTH, False), (W, True)):
        seen_clear.clear()
        cfg_t = _config(tmp_path, cfg_extra)
        res = sigma_dispatch.compute_sigma_xc(
            ComputeMode.TANGENTIAL, wfns=None, V_q=None, W_by_role={"_band_tail": _Tail([])},
            e_qp_ev=np.zeros((1, 2)), static_head_terms=None, head_resolver=None, quad=None,
            config=cfg_t, meta=None, mesh_xy=None, sym=None, wfn=None, band_slices=None,
            input_dir=str(tmp_path), material_class="insulator",
        )
        assert res == "DONE"
        assert seen_clear == [want_clear]


def test_b2_gw_init_band_tail_occupied_band_stop():
    """gw_init.band_tail_occupied_band_stop matches read_levels smearing support and returns 0 off-scope."""
    from gw.gw_init import band_tail_occupied_band_stop

    e_ry = np.array([[-1.0, -0.5, 0.0, 0.02, 0.08, 0.5, 1.0, 2.0]], dtype=np.float64)
    wfn_metal = NS(
        nbands=8,
        energies=e_ry[None, :, :],
        kweights=np.array([1.0], dtype=np.float64),
        num_electrons=6.0,
        nspin=1,
        nspinor=1,
        occs=np.array([[1.0, 1.0, 0.6, 0.4, 0.0, 0.0, 0.0, 0.0]]),
        occupation_state_capacity=2.0,
    )
    wfn_ins = NS(**{**wfn_metal.__dict__, "occs": np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])})
    cfg_off = NS(screening=NS(w_band_tail=False), occ_broadening_ry=0.02, occ_smearing_family="fd",
                 occupation_clamp_tol=1e-12)
    cfg_fd = NS(screening=NS(w_band_tail=True), occ_broadening_ry=0.02, occ_smearing_family="fd",
                occupation_clamp_tol=1e-12)
    cfg_mp1 = NS(screening=NS(w_band_tail=True), occ_broadening_ry=0.02, occ_smearing_family="mp1",
                 occupation_clamp_tol=1e-12)

    assert band_tail_occupied_band_stop(cfg_off, wfn_metal, nb_logical=8) == 0
    assert band_tail_occupied_band_stop(cfg_fd, wfn_ins, nb_logical=8) == 0
    stop_fd = band_tail_occupied_band_stop(cfg_fd, wfn_metal, nb_logical=8)
    stop_mp1 = band_tail_occupied_band_stop(cfg_mp1, wfn_metal, nb_logical=8)
    assert 4 <= stop_fd <= 6
    assert 4 <= stop_mp1 <= 6


def test_lane_b_fused_two_set_stored_moments_and_gf_cache_parity_4dev(cpu_mesh_2x2, monkeypatch):
    """4-device parity (< 1e-12) for fused 2-set stored_band_moments (sharing Gu_b + Gf_a cache)
    vs 2 separate single-set calls, both cached and uncached."""
    from ffi import fft as F
    from gw import response_bank as owner
    from gw._bank_moments import stored_band_moments
    from gw.subtile_stream import _STREAM_KERNELS
    from lxkit import memory as _lx_mem
    import tests.unit.test_unit_response_and_minimax as fixture

    monkeypatch.setattr(_lx_mem, "room", lambda *a, **kw: 4 << 30)
    wfns, meta, _, _ = fixture.system(cpu_mesh_2x2, fractional=False)
    nk = int(meta.nk_tot)
    nb_full = int(wfns.slices.nb_full)
    rng = np.random.default_rng(20261228)
    win = np.zeros((nk, nb_full), dtype=np.float64)
    win[:, : min(3, nb_full)] = rng.uniform(0.2, 1.0, size=(nk, min(3, nb_full)))

    compile_hits = []

    def _exec(fn, args, *_a, **_k):
        exe = owner._compiled(fn, args)
        compile_hits.append(exe)
        return exe(*args)

    before_keys = set(_STREAM_KERNELS)
    try:
        with F.xla_reference():
            # Unfused reference (2 separate single-set calls)
            ref0 = np.asarray(stored_band_moments(
                wfns, meta, mesh_xy=cpu_mesh_2x2, q_ids=tuple(range(nk)), execute=_exec,
            ))
            ref1 = np.asarray(stored_band_moments(
                wfns, meta, mesh_xy=cpu_mesh_2x2, q_ids=tuple(range(nk)), left=win, execute=_exec,
            ))

            # Fused 2-set with Gf_a caching active (TILE_BYTES large)
            compile_hits.clear()
            fused_cached = stored_band_moments(
                wfns, meta, mesh_xy=cpu_mesh_2x2, q_ids=tuple(range(nk)),
                extra_lefts=(win,), execute=_exec,
            )
            assert fused_cached.shape == (2 * ref0.shape[0], *ref0.shape[1:])
            assert len({id(e) for e in compile_hits}) == 1
            np.testing.assert_allclose(np.asarray(fused_cached[:4]), ref0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(fused_cached[4:]), ref1, rtol=1e-12, atol=1e-12)

            # Fused 2-set with Gf_a caching disabled (TILE_BYTES tiny)
            import runtime.tiles as _lxt
            with monkeypatch.context() as mp:
                mp.setattr(_lxt, "TILE_BYTES", 1)
                fused_uncached = stored_band_moments(
                    wfns, meta, mesh_xy=cpu_mesh_2x2, q_ids=tuple(range(nk)),
                    extra_lefts=(win,), execute=_exec,
                )
            np.testing.assert_allclose(np.asarray(fused_uncached[:4]), ref0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(fused_uncached[4:]), ref1, rtol=1e-12, atol=1e-12)
    finally:
        for k in list(_STREAM_KERNELS):
            if k not in before_keys:
                _STREAM_KERNELS.pop(k, None)


def test_lane_b_compute_sigma_x_stored_tail_shared_g_and_host_parity_4dev(cpu_mesh_2x2, monkeypatch):
    """4-device parity (< 1e-12) for cohsex_sigma.compute_sigma_x_stored_tail on BOTH
    all-resident (shared-G_m) AND host-staged (single-sweep HostQStore) tiers vs 10x compute_sigma_x."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.q_store import allocate_q_store
    from ffi import fft as F
    from gw import cohsex_sigma, qsgw_utils
    from lxkit import memory as _lx_mem
    from symmetry_maps import QirrOperator
    import tests.unit.test_unit_response_and_minimax as fixture

    monkeypatch.setattr(_lx_mem, "room", lambda *a, **kw: 4 << 30)
    wfns, meta, _, _ = fixture.system(cpu_mesh_2x2, fractional=False)
    nk = int(meta.nk_tot)
    n_mu = int(meta.mu_basis.n_packed)
    nb_sig = int(wfns.slices.nb_sigma)
    nb_full = int(wfns.slices.nb_full)
    face = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    rng = np.random.default_rng(20261229)

    # 4 Hermitian interactions across all q (whole-zone QirrOperator).
    mats = []
    for _ in range(4):
        a = rng.standard_normal((nk, n_mu, n_mu)) + 1j * rng.standard_normal((nk, n_mu, n_mu))
        mats.append(0.5 * (a + np.swapaxes(np.conj(a), -1, -2)))
    wedge = QirrOperator.whole_zone(jax.device_put(jnp.asarray(mats[0]), face))
    # 4 distinct weight arrays (nb_full wide, supported on first nb_sig bands).
    weights_list = []
    e_fake = rng.uniform(-1.0, 1.0, size=(nk, nb_full))
    occ_mask = (np.arange(nb_full) < max(2, nb_sig))[None] * 1.0
    for m in range(4):
        weights_list.append(occ_mask * (e_fake ** m))
    pairs = [(p, m) for p in range(4) for m in range(p + 1)]

    with F.xla_reference():
        # Reference: 10 individual compute_sigma_x calls.
        ref_diags = []
        for p, m in pairs:
            v_dev = jax.device_put(jnp.asarray(mats[p]), face)
            sx = cohsex_sigma.compute_sigma_x(
                wfns, wedge.with_values(v_dev), meta, cpu_mesh_2x2,
                Gij=weights_list[m], receipt_label="",
            )
            ref_diags.append(np.real(qsgw_utils.static_sigma_diag_to_host(sx, cpu_mesh_2x2))[:, :nb_sig])
            v_dev.delete()

        # Path 1: All-resident device stores -> shared-G_m single compiled pass.
        dev_stores = []
        for p in range(4):
            st = allocate_q_store((nk, n_mu, n_mu), np.complex128, face, tier="device", tag=f"tail_dev_{p}")
            st.put_device(0, jax.device_put(jnp.asarray(mats[p]), face), delete=True)
            dev_stores.append(st)
        got_dev = cohsex_sigma.compute_sigma_x_stored_tail(
            wfns, dev_stores, wedge, weights_list, pairs, meta, cpu_mesh_2x2, nb_out=nb_sig,
        )
        assert all(st.is_deleted() for st in dev_stores)
        assert len(got_dev) == len(ref_diags)
        for g_d, r_d in zip(got_dev, ref_diags):
            np.testing.assert_allclose(g_d, r_d, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(r_d).max())))

        # Path 2: Host-staged stores -> 4 sweeps (not 10), zero materialize_device calls!
        host_stores = []
        for p in range(4):
            st = allocate_q_store((nk, n_mu, n_mu), np.complex128, face, tier="host", tag=f"tail_host_{p}")
            st.put_device(0, jax.device_put(jnp.asarray(mats[p]), face), delete=True)
            assert st.tier == "host"
            host_stores.append(st)
        with monkeypatch.context() as mp:
            mp.setattr(
                type(host_stores[0]), "materialize_device",
                lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must never materialize host store")),
            )
            got_host = cohsex_sigma.compute_sigma_x_stored_tail(
                wfns, host_stores, wedge, weights_list, pairs, meta, cpu_mesh_2x2, nb_out=nb_sig,
            )
        assert all(st.is_deleted() and st.host_resident_bytes() == 0 for st in host_stores)
        assert len(got_host) == len(ref_diags)
        for g_h, r_d in zip(got_host, ref_diags):
            np.testing.assert_allclose(g_h, r_d, rtol=1e-11, atol=1e-11 * max(1.0, float(np.abs(r_d).max())))


def test_lane_b_project_symmetry_policy_hoisted_and_digest_cache_invalidation(tmp_path, monkeypatch):
    """Hoisted _symmetry_policy calls q_wedge once across groups; tangential_store digest cache
    survives stage boundary hook and invalidates cleanly on overwrite or include_finalized=True."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import file_io.tangential_store as ts
    from gw import band_tail

    # 1. Digest cache lifecycle across stage hooks + overwrite invalidation.
    ts._clear_tangential_digests_cache(include_finalized=True)
    p = tmp_path / "model.h5"
    p.write_bytes(b"v1")
    ts._record_finalized_digest(p, "digest_v1")
    ts._INFLIGHT_DIGEST_BATCHES["inflight_key"] = object()
    try:
        # Stage boundary hook clears inflight only, retaining bounded finalized cache.
        ts._clear_tangential_digests_cache()
        assert len(ts._INFLIGHT_DIGEST_BATCHES) == 0
        assert ts._finalized_digest_current(p, "digest_v1") is True
        # Overwrite / restage invalidates the entry explicitly.
        ts._invalidate_finalized_digest(p)
        assert ts._finalized_digest_current(p, "digest_v1") is False
        ts._record_finalized_digest(p, "digest_v2")
        assert ts._finalized_digest_current(p, "digest_v2") is True
        # Explicit full reset clears finalized entries too.
        ts._clear_tangential_digests_cache(include_finalized=True)
        assert ts._finalized_digest_current(p, "digest_v2") is False
    finally:
        ts._clear_tangential_digests_cache(include_finalized=True)

    # 2. Hoisted _symmetry_policy calls q_wedge once across multiple _project_symmetry calls.
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    calls = []
    fake_pol = NS(project_fixed_q=lambda x, rows, **kw: (x, None))
    monkeypatch.setattr("gw.v_q_g_flat.q_wedge", lambda *a, **k: (calls.append(1) or (None, fake_pol)))
    fake_op = NS(is_whole_zone=lambda: False, full_rows=np.array([0]))
    meta = NS(kgrid=(1, 1, 1), mu_basis=NS(n_packed=4, canonical_indices=np.zeros((4, 3), int)))
    sym = NS()
    pol = band_tail._symmetry_policy(fake_op, meta, sym)
    assert len(calls) == 1
    m = jax.device_put(jnp.eye(4, dtype=jnp.complex128)[None], face)
    out1 = band_tail._project_symmetry((m,), fake_op, (0, 1), meta, sym, policy=pol)
    out2 = band_tail._project_symmetry((m,), fake_op, (0, 1), meta, sym, policy=pol)
    assert len(calls) == 1
    np.testing.assert_allclose(np.asarray(out1[0]), np.asarray(m))
    np.testing.assert_allclose(np.asarray(out2[0]), np.asarray(m))


def test_l3_host_spill_and_collectives_consolidation_helpers(cpu_mesh_1x1, cpu_mesh_2x2, monkeypatch):
    """Verify safe_delete*, spill/restore_tree_from_host, to_transpose_partner, all_gather_leading_device,
    and reduce_scalar_processes contracts."""
    import jax
    import jax.numpy as jnp
    import lxkit
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import collectives, host_spill

    # 1. safe_delete & safe_delete_owned: tracer-safe, alias-safe, idempotent.
    a = jnp.ones((4,), dtype=jnp.float64)
    b = jnp.zeros((4,), dtype=jnp.float64)
    host_spill.safe_delete(None, np.zeros(2))
    host_spill.safe_delete_owned(a, a, b)
    assert not a.is_deleted()
    host_spill.safe_delete_owned(a, b)
    assert a.is_deleted() and not b.is_deleted()
    host_spill.safe_delete(a, b)
    assert b.is_deleted()
    assert float(jax.jit(lambda x: (host_spill.safe_delete(x), x + 1.0)[1])(jnp.asarray(2.0))) == 3.0

    # 2. spill_tree_to_host & restore_tree_from_host: two-phase alias-safe + monkeypatchable.
    shared = jnp.arange(12, dtype=jnp.int32).reshape(6, 2)
    wrapped = collectives.put_local_device_shards(
        shared.shape, NamedSharding(cpu_mesh_1x1, P()), [(cpu_mesh_1x1.local_devices[0], shared)]
    )
    other = jnp.ones((3,), dtype=jnp.float64)
    deleted_ptrs: set[int] = set()
    consumed: set[int] = set()

    class _FakeSpill:
        def __init__(self, arr):
            self.arr = np.asarray(arr)
            self.shards = [(0, self.arr)]

    def _buf_key(arr):
        return int(arr.unsafe_buffer_pointer()) if hasattr(arr, "unsafe_buffer_pointer") else id(arr)

    def _fake_spill(arr, *, delete=True):
        if arr.is_deleted() or _buf_key(arr) in deleted_ptrs:
            raise RuntimeError("array already deleted before phase-2")
        if delete:
            deleted_ptrs.add(_buf_key(arr))
        return _FakeSpill(arr)

    def _fake_restore(handle, *, consume=False):
        if id(handle) in consumed:
            raise RuntimeError("spill restored twice")
        if consume:
            consumed.add(id(handle))
        return jnp.asarray(handle.arr)

    with monkeypatch.context() as mp:
        mp.setattr(collectives, "spill_to_host", _fake_spill)
        mp.setattr(collectives, "restore_from_host", _fake_restore)
        mp.setattr(collectives, "is_host_spill", lambda x: isinstance(x, _FakeSpill))
        spilled = collectives.spill_tree_to_host(
            {"a": shared, "b": wrapped, "b2": wrapped, "c": other, "n": np.array([7]), "none": None}
        )
        assert shared.is_deleted() and wrapped.is_deleted() and other.is_deleted()
        assert spilled["b"] is spilled["b2"] and isinstance(spilled["n"], np.ndarray)
        restored = collectives.restore_tree_from_host(spilled, consume=True)
        assert restored["b"] is restored["b2"]
        np.testing.assert_array_equal(np.asarray(restored["a"]), np.arange(12).reshape(6, 2))
        np.testing.assert_array_equal(np.asarray(restored["b"]), np.arange(12).reshape(6, 2))
        np.testing.assert_array_equal(np.asarray(restored["c"]), np.ones(3))
        np.testing.assert_array_equal(restored["n"], np.array([7]))

    # 3. to_transpose_partner delegates to lxkit.to_transpose_partner.
    assert collectives.to_transpose_partner is lxkit.to_transpose_partner
    mat = jnp.arange(16, dtype=jnp.float64).reshape(4, 4)
    mat_sh = jax.device_put(mat, NamedSharding(cpu_mesh_2x2, P("x", "y")))
    np.testing.assert_array_equal(np.asarray(collectives.transpose_xy(mat_sh, cpu_mesh_2x2)), np.asarray(mat).T)

    # 4. all_gather_leading_device on single-process 1x1 and 2x2 meshes + _all_gather_leading_program.
    local_arr = jnp.arange(20, dtype=jnp.float64).reshape(5, 4)
    for msh in (cpu_mesh_1x1, cpu_mesh_2x2):
        got = collectives.all_gather_leading_device(local_arr, 3, msh)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(local_arr[:3]))
    x4 = jnp.arange(96, dtype=jnp.float64).reshape(8, 12)
    x4_sh = jax.device_put(x4, NamedSharding(cpu_mesh_2x2, P(("x", "y"), None)))
    np.testing.assert_array_equal(
        np.asarray(collectives._all_gather_leading_program(cpu_mesh_2x2)(x4_sh)), np.asarray(x4)
    )

    # 5. reduce_scalar_processes (P=1 and mocked P=4 across max/min/or/and + invalid op).
    assert collectives.reduce_scalar_processes(3.5, "max") == 3.5
    assert collectives.reduce_scalar_processes(3.5, "min") == 3.5
    assert collectives.reduce_scalar_processes(0.0, "or") == 0.0
    assert collectives.reduce_scalar_processes(2.0, "and") == 1.0
    with pytest.raises(ValueError, match="unknown op"):
        collectives.reduce_scalar_processes(1.0, "sum")
    with monkeypatch.context() as mp:
        mp.setattr(collectives, "process_count", lambda: 4)
        mp.setattr(collectives, "all_gather_processes", lambda x: np.array([1.5, -2.0, 4.25, 0.0]))
        assert collectives.reduce_scalar_processes(1.5, "max") == 4.25
        assert collectives.reduce_scalar_processes(1.5, "min") == -2.0
        mp.setattr(collectives, "all_gather_processes", lambda x: np.array([0, 1, 0, 0], dtype=np.int8))
        assert collectives.reduce_scalar_processes(0.0, "or") == 1.0
        assert collectives.reduce_scalar_processes(1.0, "and") == 0.0
        mp.setattr(collectives, "all_gather_processes", lambda x: np.array([1, 1, 1, 1], dtype=np.int8))
        assert collectives.reduce_scalar_processes(1.0, "and") == 1.0
