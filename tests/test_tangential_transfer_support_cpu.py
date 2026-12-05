"""Support endpoints of the actual Sigma denominators, including metals."""
from types import SimpleNamespace

import numpy as np
import pytest

from common.units import RYD_TO_EV
from gw.efermi import OCCUPATION_WEIGHT_FLOOR
from gw.mpa.sigma import _branches
from gw.tangential_recipe import bind_tangential_census, resolve_tangential_recipe


def resolve(monkeypatch, levels, occupations, *, reads=(-100., 50.), sigma_bands=4,
            override="", tier="compact", state=True, eta=.25, session=None,
            required_reads=None, sys_dim=3, window=(-2.5, 2.5), trs_allowed=True):
    from common import gpu_utils
    from lxkit import memory

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 10**9)
    monkeypatch.setattr(memory, "room", lambda **kw: 10**9)
    monkeypatch.setattr(memory, "set_nmu", lambda n: None)
    levels = np.atleast_2d(levels) / RYD_TO_EV
    f = np.atleast_2d(np.asarray(occupations, dtype=float))
    slices = SimpleNamespace(b4_logical=levels.shape[1], b0=0, val=slice(0, 2),
                             cond_all_logical=slice(2, None), cond=slice(2, None),
                             sigma_sum=slice(0, sigma_bands), sigma=slice(0, levels.shape[1]))
    occ = SimpleNamespace(f_kn=f, mu_ry=0.0, smearing_family="fixed") if state else None
    # A stale WFN occupation tests the metallic state's precedence.
    wfns = SimpleNamespace(slices=slices, enk=levels, occ=np.ones_like(f) if state else f)
    meta = SimpleNamespace(nk_tot=1, nspinor=1, nspin=1, n_rmu=8, cell_volume=100.)
    bind_tangential_census(wfns, meta, occupation_state=occ, trs_allowed=trs_allowed,
                           state_capacity=2., kweights=[1.])
    config = SimpleNamespace(bispinor=False, sys_dim=sys_dim, sigma=SimpleNamespace(
        w_model="tangential", w_accuracy=tier, regularization_ev=eta, w_support_sites_ev=override, w_qp_window_ev=window))
    recipe = resolve_tangential_recipe(config, wfns, meta, mesh_xy=SimpleNamespace(shape={"x":1,"y":1}),
        print_fn=lambda *a: None, support_reads_ev=reads, occupation_state=occ,
        support_session=session, required_reads_ev=required_reads)

    # Compare the line metadata to the executive's literal masks. Each read
    # can couple to every live intermediate level in the full-k Sigma sum.
    if tier not in ('compact', 'compact_narrow'):
        return recipe
    center = meta.tangential_census["mu_ry"]
    physical = np.asarray(reads if required_reads is None else required_reads)
    branches = _branches(wfns, physical/RYD_TO_EV-center, center, occupation_state=occ)
    expected = {}
    for branch in branches:
        allowed = levels[:, slices.sigma_sum][np.asarray(branch.base_mask_A)]
        signed = (physical[:, None] - allowed * RYD_TO_EV) if allowed.size else np.array([0.])
        values = signed if branch.space == "cond" else -signed
        expected[branch.space] = max(float(np.max(values)), 0.0)
    cov = recipe["transfer_coverage"]
    assert cov["empty_max_ev"] == pytest.approx(expected["cond"])
    assert cov["occupied_max_ev"] == pytest.approx(expected["val"])
    return recipe


@pytest.mark.parametrize("eta", [.25, .05])
def test_equal_fermi_level_both_branches_and_override(monkeypatch, eta):
    levels = [-72., 0., 0., 37., 250.]
    f = [1., .5, .5, 0., .9]  # band five is in chi, outside the Sigma sum
    automatic = resolve(monkeypatch, levels, f, eta=eta)
    cov = automatic["transfer_coverage"]
    assert cov == pytest.approx(dict(empty_max_ev=50., occupied_max_ev=100.,
                                 max_ev=100., line_top_ev=100., beyond_line_ev=0.))
    assert automatic["unique_evaluations"] <= 40
    fixed = resolve(monkeypatch, levels, f, override="2,15,28 | 1,5", eta=eta)
    assert fixed["transfer_coverage"]["beyond_line_ev"] == pytest.approx(72.)
    assert fixed["line_ev"].tolist() == [2., 15., 28.]
    assert fixed["recipe_hash"] != automatic["recipe_hash"]
    narrower = resolve(monkeypatch, levels, f, reads=(-60., 50.), eta=eta)
    assert narrower["recipe_hash"] != automatic["recipe_hash"]


@pytest.mark.parametrize(("f", "expected"), [
    ([.99, 1., 1., -.02], (122., 137.)),  # a hole below mu and a signed MP tail above
    ([1., 1., 1., 0.], (13., 100.)),     # fully occupied Fermi levels have no particle branch
    ([1., 0., 0., 0.], (50., 28.)),     # empty Fermi levels have no hole branch
    ([1., .5, .5, .5*OCCUPATION_WEIGHT_FLOOR], (50., 100.)),
])
def test_exact_causal_branch_membership(monkeypatch, f, expected):
    rec = resolve(monkeypatch, [-72., 0., 0., 37., -2.], [*f, 1.])
    c = rec["transfer_coverage"]
    np.testing.assert_allclose([c["empty_max_ev"],c["occupied_max_ev"]], expected)
    assert c["beyond_line_ev"] == 0.0


def test_classify_before_rounding_and_preserve_exact_edge(monkeypatch):
    rec = resolve(monkeypatch, [-72., -.003, .003, 37.], [1., 1., 1., 0.])
    cov = rec["transfer_coverage"]
    assert cov["empty_max_ev"] == pytest.approx(13.)
    assert cov["occupied_max_ev"] == pytest.approx(100.003)
    assert cov["line_top_ev"] == pytest.approx(100.003)


def test_inverted_step_insulator_uses_the_executors_boolean_mask(monkeypatch):
    # The fixed-occupation step uses >0.5 rather than a fractional weight.
    rec = resolve(monkeypatch, [-72., -.2, .2, 37.], [1., .4, .6, 0.],
                  state=False)
    cov = rec["transfer_coverage"]
    assert cov["empty_max_ev"] == pytest.approx(50.2)
    assert cov["occupied_max_ev"] == pytest.approx(100.2)
    assert cov["beyond_line_ev"] == 0.


def test_held_sc_endpoint_change_is_recorded():
    from gw.tangential_recipe import _held_line_sites

    session = dict(epoch=1, line_count=3, line_ev=(2.6, 5., 10.))
    receipt = dict(status="hit")
    sites, _ = _held_line_sites(lambda n: np.array([2.6, 5.001, 10.002]),
                                3, dict(reach_ev=10.002), receipt, session,
                                minimum_top_ev=10.001)
    np.testing.assert_array_equal(sites, [2.6, 5., 10.001])
    assert tuple(sites) == session["line_ev"]
    assert receipt["epoch"] == session["epoch"] == 2
    assert receipt["status"] == "expanded"


def test_physical_support_inside_existing_row_preserves_all_sites(monkeypatch):
    levels = [-72., -1., 2., 37.]
    options = dict(reads=(-10.,12.), required_reads=(-6.,8.))
    base = resolve(monkeypatch, levels, [1.,1.,0.,0.], **options)
    metal = resolve(monkeypatch, levels, [1.,.9,.1,0.], **options)
    np.testing.assert_array_equal(metal['z_ry'], base['z_ry'])
    assert metal['transfer_design']['placement'] == 'equilibrium'
    assert metal['transfer_coverage']['max_ev'] == pytest.approx(9.)
    assert metal['transfer_design']['padded_empty_max_ev'] == pytest.approx(13.)
    assert metal['transfer_design']['equilibrium_top_ev'] == pytest.approx(10.)


def test_requested_sigma_grid_can_reach_beyond_padded_band_reads(monkeypatch):
    from gw.qp_support import required_transfer_reads_ev
    sigma = SimpleNamespace(omega_step_ev=.25,omega_min_ev=-100.,omega_max_ev=50.)
    limits = required_transfer_reads_ev(sigma, [[-3., 5.]], [[True, True]])
    np.testing.assert_array_equal(limits, [-100., 50.])
    rec = resolve(monkeypatch, [-72., 0., 0., 37.], [1., .5, .5, 0.],
                  reads=(-8., 10.), required_reads=limits)
    assert rec['transfer_coverage']['line_top_ev'] == pytest.approx(100.)
    assert rec['transfer_design']['placement'] == 'extended'


def test_compact_hermite_sites_bounds_overrides_and_restart_identity(monkeypatch):
    levels, occ = [-72., -1., 2., 37.], [1., 1., 0., 0.]
    options = dict(reads=(-10., 12.), required_reads=(-6., 8.))
    native = resolve(monkeypatch, levels, occ, tier="production", **options)
    compact = resolve(monkeypatch, levels, occ, tier='compact', **options)
    trial, line = native['line_ev'], compact['line_ev']
    rule = compact['line_count_rule']
    np.testing.assert_array_equal(trial[rule['indices']], line)
    np.testing.assert_array_equal(line[[0, -1]], trial[[0, -1]])
    np.testing.assert_array_equal(compact['imaginary_ev'], native['imaginary_ev'])
    assert .75 * len(trial) <= len(line) < len(trial) and compact['density_gram']
    assert compact['reciprocal_gram'] == 'measured-phase-charge-v1'
    assert compact['response_time_rule'] == 'shared-packet-projection-v4'
    assert compact['recipe_version'].endswith('+phase-ports')
    z, zj = trial + 1j*compact['height_ev'], line + 1j*compact['height_ev']
    factors = (z[:, None] - zj) / (z[:, None] - zj.conj())
    residual = np.max(np.abs(np.prod(factors, axis=1))**2)
    assert rule['omitted_kernel_error'] == pytest.approx(residual, abs=1.e-18, rel=1.e-12)
    assert residual <= 1.e-3 and compact['pole_budget'] == 6
    explicit = '2.6,9.5,18|1,8,19'
    native_fixed = resolve(monkeypatch, levels, occ, tier="production", override=explicit, **options)
    compact_fixed = resolve(monkeypatch, levels, occ, tier='compact', override=explicit, **options)
    np.testing.assert_array_equal(compact_fixed['z_ry'], native_fixed['z_ry'])
    assert compact_fixed['recipe_hash'] != native_fixed['recipe_hash']


def test_narrow_midpoint_sites_and_explicit_height(monkeypatch):
    levels, occupations = [-8., -.6, .4, 24.], [1, 1, 0, 0]
    options = dict(eta=.05, reads=(-10., 11.), state=False)
    native = resolve(monkeypatch, levels, occupations, tier='production', **options)
    narrow = resolve(monkeypatch, levels, occupations, tier='compact_narrow', **options)
    line = narrow['line_ev']
    np.testing.assert_array_equal(line[[0, -1]], native['line_ev'][[0, -1]])
    np.testing.assert_array_equal(narrow['imaginary_ev'], native['imaginary_ev'][[0, -1]])
    assert len(line) == int(np.ceil(.75 * len(native['line_ev'])))
    midpoint = np.sqrt(.05**2 + np.mean(np.diff(line)**2) / 4)
    h = np.sqrt(midpoint * native['height_ev'])
    reach = narrow['transfer_coverage']['max_ev']
    for z in narrow['z_ry'] * RYD_TO_EV:
        if z.real > 0:
            assert z.imag == pytest.approx(np.hypot(h, max(0., z.real - reach)))
    assert narrow['pole_budget'] == 6 and narrow['reciprocal_gram'] == 'measured-phase-charge-v1'
    interior = set(narrow['fit_ids'])
    assert not interior.intersection(narrow['held_ids'])
    # The support-list height is authoritative even outside the physical transfers.
    explicit = '2,6,17|1,2,5|.65'
    c = resolve(monkeypatch, levels, occupations, tier='compact', override=explicit, **options)
    n = resolve(monkeypatch, levels, occupations, tier='compact_narrow', override=explicit, **options)
    np.testing.assert_array_equal(n['z_ry'], c['z_ry'])
    assert n['recipe_hash'] != c['recipe_hash']


def test_compact_wide_transfer_uses_physical_heights_and_covers_omitted_sites(monkeypatch):
    opts = dict(reads=(-101., 50.), required_reads=(-100., 48.))
    energies, occ = [-104., -2., 5., 57.], [1., 1., 0., 0.]
    base = resolve(monkeypatch, energies, occ, tier="production", **opts)
    compact = resolve(monkeypatch, energies, occ, tier='compact', **opts)
    assert compact['line_height_slope'] == 1/48 and compact['density_gram']
    n = len(compact['line_ev'])
    trial = base['line_ev']
    line = trial[compact['line_count_rule']['indices']]
    assert n >= .875 * len(trial) and n < len(trial)
    def nodes(x):
        return x + 1j*np.hypot(compact['height_ev'], x/48.)
    np.testing.assert_allclose(compact['z_ry'][:n]*RYD_TO_EV, nodes(line), rtol=3.e-8)
    z, sampled = nodes(trial), nodes(line)
    residual = np.max(np.prod(abs((z[:,None]-sampled)/(z[:,None]-sampled.conj()))**2,axis=1))
    assert residual <= compact['line_count_rule']['omitted_kernel_error']+1.e-14

    # The retained line governs both the slope and rank throughout an SC update.
    session = {'reference_complete': True}
    ref = resolve(monkeypatch, energies, occ, tier='compact', session=session, **opts)
    shrunk = resolve(monkeypatch, energies, occ, tier='compact', session=session,
                     reads=(-8., 10.), required_reads=(-5., 7.))
    assert shrunk['line_count_rule']['strip'] < shrunk['line_count_rule']['cap']
    assert shrunk['line_height_slope'] == ref['line_height_slope']
    assert shrunk['pole_budget'] == ref['pole_budget']


@pytest.mark.parametrize(("tier", "line_top"), [("production", 28.), ("relaxed", 100.)])
def test_native_r5_identity_and_fermi_step_endpoint(monkeypatch, tier, line_top):
    # On the same deck compact covers the partially occupied Fermi level up to 100 eV.
    native = resolve(monkeypatch, [-72., 0., 0., 37.], [1., .5, .5, 0.], tier=tier)
    assert native["recipe_version"] == "shared_real_pole_v1_r5"
    assert native["recipe_hash"] == "87d2086785bf0dd8ff98518d3af0dd76004a2fd6ec5016c838a439056ea2cc9f"
    assert native["line_ev"][-1] == pytest.approx(line_top)


def test_large_explicit_window_keeps_the_core_count_budget_and_the_outer_endpoint(monkeypatch):
    from gw import tangential_recipe
    options = dict(reads=(-14., 20.), required_reads=(-100., 50.))
    fitted = resolve(monkeypatch, [-78., -1., 1., 76.], [1., 1., 0., 0.], tier='compact', **options)
    rule = fitted['line_count_rule']
    assert rule['native_line_count'] < rule['original_count']
    # Sharp separated resonances can require more sites than the nominal budget.
    assert rule['nominal_budget'] < rule['native_line_count']
    assert rule['nominal_budget'] < rule['count'] < rule['original_count']
    assert fitted['line_ev'][-1] >= fitted['transfer_coverage']['max_ev']
    assert rule['omitted_kernel_error'] <= 1.e-3
    assert fitted['response_time_rule'] == tangential_recipe.SHARED_LINE_TIME_RULE
    monkeypatch.setattr(tangential_recipe, 'SHARED_LINE_TIME_RULE', 'shared-packet-projection-v4')
    previous = resolve(monkeypatch, [-78., -1., 1., 76.], [1., 1., 0., 0.], tier='compact', **options)
    np.testing.assert_array_equal(fitted['z_ry'], previous['z_ry'])
    assert fitted['recipe_hash'] != previous['recipe_hash']



def test_optical_window_and_parent_have_distinct_restart_identities(monkeypatch):
    from gw.gw_config import parse_w_qp_window_ev
    from gw.qp_support import screening_transfer_reads_ev

    assert parse_w_qp_window_ev("") == (-2.5, 2.5)
    cfg = SimpleNamespace(w_accuracy="optical", w_qp_window_ev=parse_w_qp_window_ev("-8:3"))
    np.testing.assert_allclose(screening_transfer_reads_ev(cfg, [-30, 40], [True, True], 12.), [4., 15.])
    for invalid in ("0", "3:2", "nan:1", "0:inf"):
        with pytest.raises(ValueError, match="sigma_w_qp_window_ev"):
            parse_w_qp_window_ev(invalid)

    # A partially occupied -6 eV state can participate on the empty branch.
    # The declared high read is +3 eV, so near poles must be copied through 9+2eta.
    args = (monkeypatch, [-10., -6., 1., 15.], [1., .95, 0., 0.])
    options = dict(tier="optical", reads=(-20., 19.), required_reads=(-8., 3.), window=(-8., 3.))
    bulk = resolve(*args, **options)
    slab = resolve(*args, **options, sys_dim=2)
    for result, parent in ((bulk, "compact"), (slab, "production")):
        tail = result["tail_compression"]
        assert tail["parent_accuracy"] == parent
        assert tail["policy"] == "common_trace" and tail["trace_fraction"] == .001
        assert tail["projection"] == "positive-joint-charge-v1"
        assert tail["charge_criterion"] == "equal-optical-exterior-v1"
        np.testing.assert_allclose(tail["exterior_trace_endpoints_ev"], [21., 4.])
        assert "target" not in tail
        assert tail["transfer_ev"] == pytest.approx(9.)
        assert tail["cutoff_ev"] == pytest.approx(9.5)
        assert result["recipe_hash"] != tail["parent_recipe_hash"]
    assert bulk["recipe_hash"] != slab["recipe_hash"]


def test_ordered_optical_preserves_compact_acquisition_and_binds_two_transfer_windows(monkeypatch):
    from gw.tangential_ordered_delivery import ordered_partners
    levels = [-12., -2., 1., 9.]
    occ = [1., .99, .01, 0.]
    kw = dict(required_reads=(-12., 9.), reads=(-15., 12.), sigma_bands=3, trs_allowed=False)
    original = resolve(monkeypatch, levels, occ, **kw)
    fitted = resolve(monkeypatch, levels, occ, tier='ordered_optical', **kw)
    np.testing.assert_array_equal(original['z_ry'], fitted['z_ry'])
    assert fitted['recipe_hash'] != original['recipe_hash']
    assert fitted['pole_budget'] == 2*fitted['n']
    assert fitted['tail_compression']['window'] == pytest.approx(dict(
        transfer_ev=4.5, particle_end_ev=11., hole_end_ev=13., eta_ev=.25, n_centroids=8))
    with pytest.raises(ValueError, match='ordered scalar charge'):
        resolve(monkeypatch, levels, occ, tier='ordered_optical')
    np.testing.assert_array_equal(ordered_partners([3, 1, 0, 2], (1, 1, 4)), [1, 0, 2, 3])
    with pytest.raises(ValueError, match='every full-grid q'):
        ordered_partners([0, 1, 2], (1, 1, 4))


@pytest.mark.parametrize("changed", ["head_correction = full", "screening_diagrams = w_bse",
                                    "qp_solver = self_consistent"])
def test_ordered_optical_refuses_unsupported_input_before_spatial_setup(tmp_path, changed):
    from gw.gw_config import read_lorrax_input
    options = ["head_correction = off", "screening_diagrams = w_rpa", "qp_solver = one_shot_dft"]
    key = changed.split(" = ")[0]
    opts = [changed if v.startswith(key) else v for v in options]
    deck = tmp_path / "ordered.in"
    deck.write_text("\n".join(["[cohsex]", "sys_dim = 3", "compute_mode = tangential",
                               "sigma_w_accuracy = ordered_optical", *opts]))
    with pytest.raises(ValueError, match="one_shot_dft, w_rpa and head_correction = off"):
        read_lorrax_input(str(deck))


def test_optical_window_preserves_existing_positional_sigma_config():
    from gw.gw_config import DynamicSigmaConfig
    sigma=DynamicSigmaConfig(None,None,.1,.25,3.,True,"cover","mpa","production","contour_deformation",192)
    assert sigma.frequency_integration == "contour_deformation" and sigma.cd_imaginary_nodes == 192
    assert sigma.w_qp_window_ev == (-2.5,2.5)


def test_automatic_ordered_recipe_matches_explicit_model_header(monkeypatch):
    from file_io.tangential_store import _json, _metadata
    from gw.tangential_screening import _tangential_tables
    from symmetry_maps import SymMaps

    arguments = (monkeypatch, [-12., -2., 1., 9.], [1., .99, .01, 0.])
    options = dict(required_reads=(-12., 9.), reads=(-15., 12.), sigma_bands=3,
                   trs_allowed=False)
    wfn = SimpleNamespace(trs_holds=False, ntran=1, kgrid=np.array([4, 1, 1]),
        nkpts=4, kpoints=np.column_stack((np.arange(4)/4, np.zeros((4, 2)))),
        sym_matrices=np.eye(3, dtype=int)[None], shift=np.zeros(3))
    sym = SymMaps(wfn)
    grid = (8, 1, 1)
    indices = np.column_stack((np.arange(8), np.zeros((8, 2), dtype=int)))
    basis = SimpleNamespace(n_logical=8, canonical_indices=indices, lattice=grid)
    meta = SimpleNamespace(nkx=4, nky=1, nkz=1, fft_grid=grid, nspinor=1, mu_basis=basis)
    tables = _tangential_tables(meta, sym, indices, grid)
    identity = dict.fromkeys(("iteration_id", "hamiltonian", "energies", "occupations",
                              "wavefunctions", "centroids"), "test")
    headers = []
    for tier in ("optical", "ordered_optical"):
        recipe = resolve(*arguments, tier=tier, **options)
        header = _metadata(meta, tables, recipe, identity, ordered=True)
        assert header["representation"] == "scalar-ordered-ph"
        assert header["q_irr_full_idx"] == list(range(4))
        assert header["recipe"]["tail_compression"]["policy"] == "ordered_nested"
        headers.append(_json(header))
    assert headers[0] == headers[1]


@pytest.mark.parametrize(("tier", "trs", "closed", "expected_q"), [
    ("optical", False, True, 4), ("ordered_optical", False, True, 4),
    ("optical", True, True, 2), ("optical", True, False, 4),
    ("compact", False, True, 2)])
def test_wfn_selects_optical_q_and_requested_reads(monkeypatch, tmp_path, tier, trs, closed, expected_q):
    from gw import gw_jax, screening
    from gw.gw_config import LorraxConfig
    from gw.qp_support import screening_transfer_reads_ev

    deck = tmp_path / "input.in"
    deck.write_text("\n".join(["[cohsex]", "sys_dim = 3", "compute_mode = tangential",
        "head_correction = off", "screening_diagrams = w_rpa", "qp_solver = one_shot_dft",
        f"sigma_w_accuracy = {tier}"]))
    config = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    full = SimpleNamespace(trs_allowed=trs, q_irr_full_idx=np.arange(4), nk_tot=4)
    measured = SimpleNamespace(trs_allowed=trs, q_irr_full_idx=np.arange(2), nk_tot=4,
                               trivial_view=lambda: full)
    wfn = SimpleNamespace(occs=np.array([1., 0.]), fft_grid=(4, 1, 1), symmetry=lambda: measured)
    monkeypatch.setattr(gw_jax, "WfnLoader", lambda *a, **k: wfn)
    def centroid(path, fft_grid, *, sym):
        assert sym is measured
        return SimpleNamespace(orbit_closed=closed, path="basis")
    monkeypatch.setattr(gw_jax, "load_centroid_basis", centroid)
    class ReachedBasis(Exception):
        pass
    def check_view(resolved, view):
        assert len(view.q_irr_full_idx) == expected_q
        sigma = resolved.sigma
        ordered = tier != "compact" and not trs
        assert sigma.w_accuracy == ("ordered_optical" if ordered else tier)
        energy, requested = [-30., -8., 1., 20.], [False, True, True, False]
        actual = screening_transfer_reads_ev(sigma, energy, requested, 12.)
        np.testing.assert_allclose(actual, [2., 15.] if ordered or tier == "compact" else [9.5, 14.5])
        raise ReachedBasis
    monkeypatch.setattr(screening, "refuse_w_bse_without_trs", check_view)
    with pytest.raises(ReachedBasis):
        gw_jax._load_system_inputs(config, str(tmp_path), None, None, lambda *_: None, None)


def test_optical_gate_uses_physical_time_reversal(tmp_path):
    from gw.gw_config import LorraxConfig, resolve_optical_config

    deck = tmp_path / "input.in"
    deck.write_text("\n".join(["[cohsex]", "sys_dim = 3", "compute_mode = tangential",
        "sigma_w_accuracy = optical", "head_correction = full", "qp_solver = one_shot_dft"]))
    config = LorraxConfig.from_input_file(str(deck), resolve_hardware=False, print_fn=lambda *_: None)
    assert resolve_optical_config(config, trs_allowed=True) is config
    with pytest.raises(ValueError, match="head_correction = off"):
        resolve_optical_config(config, trs_allowed=False)
