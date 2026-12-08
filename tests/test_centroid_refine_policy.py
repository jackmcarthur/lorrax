"""Host-side policy of the Coulomb refinement (no device): when it runs, occupations, translations, the descent.

``refine_stage.refine_policy`` decides ``--refine auto`` before the selection is spent: the refinement runs on the
charge channel of a scalar or spinor GW input file whose Coulomb settings it reproduces, for an insulator on the
full uniform k grid, when ``device_bytes_estimate`` fits in 85 % of a card; otherwise ``auto`` writes the pool
selection with the reason, and ``--refine coulomb`` refuses by name.  ``occupied_count`` takes an occupation within
``OCC_TOL`` (1e-6) of 0 or 1 as empty or filled, as GW's insulator test does; ``exact_translations`` snaps a
translation the space-group finder accepted (within 1e-6 of a small fraction) to that fraction, because the point
lattice needs translations to a hundredth of a step (2e-8 at 484000 points).  ``refine_points`` treats a trial step
that would merge two points as a step to refuse, not a run to stop.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from centroid import refine_stage
from centroid.refine_stage import (OCC_TOL, device_bytes_estimate, exact_translations, occupied_count,
                                   refine_policy)


def test_occupations_within_gw_tolerance_count_as_filled():
    occ = np.zeros((4, 8))
    occ[:, :3] = 1.0 - 3e-9                     # a smeared insulator's edge, insulating for GW
    occ[:, 3:] = 2e-10
    assert occupied_count(occ) == 3
    occ[1, 2] = 1.0 - 10 * OCC_TOL              # a partly filled band at one k: a metal
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        occupied_count(occ)


def test_translations_snapped_to_exact_fractions():
    tau = np.array([[0.5 + 5e-8, 1 / 3 + 3e-7, 0.123456], [0.25, 0.0, 0.75 - 2e-6]])
    got = exact_translations(tau)
    assert got[0, 0] == 0.5 and got[0, 1] == 1 / 3 and got[1, 0] == 0.25 and got[1, 1] == 0.0
    assert got[0, 2] == 0.123456 and got[1, 2] == 0.75 - 2e-6      # not a small fraction / too far: unchanged
    assert np.array_equal(exact_translations(got), got)


def test_memory_estimate_against_the_measured_cases():
    """NiO, 4224 points on 2 x 2 x 2 k: 36.4 GB measured per card; CrI3 144/1018 on 3 x 3 x 1 at the predicted
    2185 points fits an 80 GB card; Si on a 20 x 20 x 20 grid does not, at any useful count."""
    nio = device_bytes_estimate(n_k=8, n_band=606, n_s=2, n_g=3000, n_points=4224, n_q=8, n_probes=16,
                                n_left=64, n_right=606, n_dev=4)
    assert 30e9 < nio < 60e9
    cri3 = device_bytes_estimate(n_k=9, n_band=1018, n_s=2, n_g=76500, n_points=2185, n_q=9, n_probes=16,
                                 n_left=144, n_right=1018, n_dev=4)
    assert cri3 < 0.85 * 80e9
    si = device_bytes_estimate(n_k=8000, n_band=52, n_s=2, n_g=300, n_points=270, n_q=8000, n_probes=16,
                               n_left=16, n_right=52, n_dev=4)
    assert si > 80e9


def test_face_memory_estimate_against_the_measured_cases():
    """The face step (``--refine-step face``) on CrI3 144/1018, 3 x 3 x 1 k, four 78 GB cards as a 2 x 2 mesh,
    sketch 32,32,64 (128 bands in the descent), orbital grids (56, 56, 192): 6.9 GiB of grids per card.  Device
    peaks recorded per card: 29.2 GB at 8748 points, 53.0 at 13122 and 48 at 15309 (tiles rebuilt per q) with 4
    probes (prototype: CRI3_FACE3, CRI3_FACE4); 71.9 GB at 8748 with 16 probes and 21.5 GiB of grids (the first
    run of this path, which held the exact bands on grids: CRI3_ASM).  The estimate is within a few GB of each
    and does not refuse 13122 or 15309 points on these cards."""
    from centroid.refine_stage import DEVICE_FRACTION, face_bytes_estimate
    card = 77.7e9                                                              # the device's limit in those runs
    grid = 3 * 56 * 56 * 192 * 2 * 16.0                                        # bytes of one band's grids on a card
    assert abs(128 * grid / 2 ** 30 - 6.9) < 0.05
    kw = dict(n_k=9, n_s=2, n_g=76500, n_q=9, n_probes=4, n_validation=8, sketch=(32, 96), n_sketch=128,
              n_judged=56, n_occ=130, mesh_shape=(2, 2), orbit_bytes=128 * grid, limit_bytes=card)
    est = lambda n, **over: face_bytes_estimate(n_points=n, **dict(kw, **over)) / 1e9
    for points, measured, mine in ((8748, 29.2, 28.0), (13122, 53.0, 52.5), (15309, 48.0, 49.6)):
        assert abs(est(points) - mine) < 0.1 and abs(est(points) - measured) < 2.0, points
        assert est(points) < DEVICE_FRACTION * card / 1e9                      # --refine auto keeps the refinement
    assert est(15309) < est(13122)                                             # the tiles are rebuilt per q there
    # 16 probes: the gradient's residuals per probe pass the Gram tiles at 8748 points
    first_run = est(8748, n_probes=16, orbit_bytes=21.5 * 2 ** 30)
    assert abs(first_run - 70.8) < 0.1 and abs(first_run - 71.9) < 2.0
    assert est(8748, n_probes=16) - est(8748) > 20.0
    # the whole left window judged instead of the 56 near-gap bands: the descent's peak does not move
    assert est(13122, n_judged=144) == est(13122)
    # a small case is the probe projection's block budgets, as in the kernel's estimate
    assert 20.0 < est(200, orbit_bytes=1e8) < 26.0
    # one card (no measurement): it owns every q, and the residuals of nine q pass the tiles rebuilt per q
    assert abs(est(8748, mesh_shape=(1, 1)) - 52.7) < 0.2


def test_device_limit_is_one_number_on_every_process(monkeypatch):
    """``--refine auto`` picks the start and the weight of the whole selection, so every process must reach the
    same decision.  ``jax.devices()[0]`` is the first device of the RUN (process 0's): the other processes read
    no limit there, skipped the memory check and took another start than process 0.  Each process reads its own
    devices and all agree on the smallest limit."""
    import jax

    import common.collectives as collectives
    assert refine_stage._device_limit({"memory_per_device_gb": 40}) == 40e9

    def no_global_device(*a, **k):
        raise AssertionError("the run's first device was asked for its limit")
    card = lambda limit: SimpleNamespace(memory_stats=lambda: {"bytes_limit": limit})
    monkeypatch.setattr(jax, "devices", no_global_device)
    monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [card(80e9), card(78e9)])
    sent = []

    def two_processes(x, **kw):                 # this process and one whose card is smaller
        sent.append(np.asarray(x).copy())
        return np.stack([np.asarray(x), np.array([77e9])])
    monkeypatch.setattr(collectives, "all_gather_processes", two_processes)
    assert refine_stage._device_limit(None) == 77e9 and sent[0].tolist() == [78e9]
    # one process without statistics: no check on any process (the decision stays one)
    monkeypatch.setattr(collectives, "all_gather_processes", lambda x, **kw: np.stack([np.asarray(x), np.zeros(1)]))
    assert refine_stage._device_limit({}) is None
    monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [SimpleNamespace(memory_stats=lambda: None)])
    monkeypatch.setattr(collectives, "all_gather_processes", lambda x, **kw: np.asarray(x)[None])
    assert refine_stage._device_limit(None) is None


def _args(**over):
    base = dict(density_mode="scalar", refine_probes=16, refine_iterations=60)
    base.update(over)
    return SimpleNamespace(**base)


def _wfn():
    return SimpleNamespace(occs=np.repeat([[1.0] * 4 + [0.0] * 8], 8, axis=0), kgrid=(2, 2, 2), shift=(0, 0, 0),
                           kvecs=lambda k: np.array(list(np.ndindex(2, 2, 2))) / 2.0, nspinor=2, ngkmax=500)


def test_auto_decides_and_coulomb_refuses(monkeypatch):
    mesh = SimpleNamespace(devices=np.zeros(4))
    windows, box, group = ((0, 8), (0, 12)), (24, 24, 24), (None, None)
    call = lambda args, deck, n=100, strict=False: refine_policy(args, _wfn(), deck, windows, box, group, n, mesh,
                                                                  strict=strict)
    ok, why = call(_args(density_mode="current"), {"sys_dim": 3})
    assert not ok and "current" in why
    ok, why = call(_args(), None)
    assert not ok and "-i" in why
    ok, why = call(_args(), {"sys_dim": 3, "bispinor": True})
    assert not ok and "bispinor" in why
    with pytest.raises(ValueError, match="GATE refine_bispinor"):
        call(_args(), {"sys_dim": 3, "bispinor": "true"}, strict=True)
    # the static conditions pass (stubbed: they need the Coulomb service); memory decides
    monkeypatch.setattr(refine_stage, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(refine_stage, "_device_limit", lambda deck: 80e9)
    assert call(_args(), {"sys_dim": 3}) == (True, None)
    ok, why = call(_args(), {"sys_dim": 3}, n=200000)
    assert not ok and "GB per card" in why
    with pytest.raises(ValueError, match="GATE refine_memory"):
        call(_args(), {"sys_dim": 3}, n=200000, strict=True)
    # a refusal of the static conditions becomes the reason under auto, and stays a refusal under coulomb
    def smeared(*a, **k):
        raise ValueError("GATE refine_occupations: got: k-point 0 with occupations [0.5]; want: x; why: y; fix: z")
    monkeypatch.setattr(refine_stage, "preflight", smeared)
    ok, why = call(_args(), {"sys_dim": 3})
    assert not ok and why.startswith("refine_occupations: got: k-point 0")
    with pytest.raises(ValueError, match="GATE refine_occupations"):
        call(_args(), {"sys_dim": 3}, strict=True)


def test_a_step_that_merges_points_is_refused_not_fatal():
    """Two points pulled together (J = their squared distance): every trial that would put them on one lattice row
    is refused by the line search; the descent ends with two distinct rows and a lower J."""
    from centroid.refine_descent import refine_points
    box, fine = (8, 8, 8), (64, 64, 64)
    rows = np.array([[1, 1, 1], [5, 5, 5]])
    ident = np.eye(3, dtype=np.int64)[None]

    def pull(r, lattice):
        u = r / np.asarray(lattice, dtype=np.float64)
        d = u[0] - u[1]
        return float(d @ d) + 1e-3, np.stack([2 * d, -2 * d])

    res = refine_points(pull, rows, box, ident, np.zeros((1, 3)), np.eye(3) * 6.0, fine_lattice=fine,
                        max_iters=60, stop=(5, 0.03), accept_cap=True)
    assert len(np.unique(res.rows, axis=0)) == 2 and res.value < res.value_start


def test_exchange_score_and_near_gap_bands():
    """The probe estimate of a set's exchange error: which bands count, the unit, the orbit mean."""
    from centroid.refine_stage import RY_EV, exchange_score, near_gap_bands, orbit_mean

    ev = np.array([-40.0, -40.0, -12.0, -6.0, -3.0, 0.0, 2.0, 5.0]) / RY_EV
    e = np.tile(ev, (4, 1))
    e[1, 5] += 0.3 / RY_EV                                    # the VBM is the maximum over k: threshold -9.7 eV
    assert near_gap_bands(e, (1, 8), 6).tolist() == [False, False, True, True, True, True, True]
    assert near_gap_bands(None, (1, 8), 6) is None and near_gap_bands(e, (1, 8), 0) is None

    # q weights summing to 4: one unit of the sums of (m, k) is RY_EV / 4 eV of |Sigma_x|.  Two k, three bands.
    u = 4.0 / 1e3                                             # the sums that make 1 meV * RY_EV
    caps = np.zeros((2, 3, 3))
    caps[..., 0] = 16.0
    caps[0, :, 1] = 16.0 + np.array([3.0, -1.0, 0.0]) * u     # signed (meV / RY_EV): k0 = [3, -1, 0]
    caps[1, :, 1] = 16.0 + np.array([-1.0, -1.0, 8.0]) * u    #                       k1 = [-1, -1, 8]
    caps[..., 2] = 16.0
    near = np.array([True, True, False])
    got = exchange_score(caps, near, q_weight_sum=4.0)
    np.testing.assert_allclose(got["signed"], RY_EV * np.array([[3.0, -1.0, 0.0], [-1.0, -1.0, 8.0]]), rtol=1e-9)
    np.testing.assert_allclose(got["near_rms"], RY_EV * np.sqrt((9 + 1 + 1 + 1) / 4.0), rtol=1e-9)
    np.testing.assert_allclose(got["near_max"], 3.0 * RY_EV, rtol=1e-9)
    np.testing.assert_allclose(got["near_kmean"], RY_EV * np.sqrt((1.0 + 1.0) / 2.0), rtol=1e-9)   # k-means 1, -1
    np.testing.assert_allclose(got["all_rms"], RY_EV * np.sqrt((9 + 1 + 0 + 1 + 1 + 64) / 6.0), rtol=1e-9)
    np.testing.assert_allclose(got["near_sx"], RY_EV * 16.0 / 4.0, rtol=1e-9)
    assert got["near_bands"] == 2
    assert exchange_score(caps, None, q_weight_sum=4.0)["near_bands"] == 3              # no energies: every band

    # one q per star: both k in one orbit, the sums are averaged over it before anything is read
    np.testing.assert_allclose(orbit_mean(caps, np.array([7, 7]))[0], caps.mean(axis=0))
    star = exchange_score(caps, near, q_weight_sum=4.0, k_class=np.array([7, 7]))
    np.testing.assert_allclose(star["near_rms"], RY_EV * 1.0, rtol=1e-9)                # [1, -1] at both k
    np.testing.assert_allclose(star["near_kmean"], star["near_rms"], rtol=1e-12)
    two = exchange_score(caps, near, q_weight_sum=4.0, k_class=np.array([0, 1]))        # orbits of one k: no change
    np.testing.assert_allclose(two["signed"], got["signed"], rtol=1e-12)


def test_exchange_row_says_how_the_start_was_chosen():
    """The stage's exchange error row: met at the first start, met later, not met, or --starts K."""
    from centroid import kmeans_cli
    r = dict(x_near=3.21, x_near_max=9.5, x_near_bands=36)
    head = "3.21 meV rms (max 9.50) over k and the 36 bands within 10 eV of the gap, estimated from the probes; 5 meV asked"
    assert kmeans_cli._exchange_text(r, 5.0, 1, 3, True, False) == head
    assert kmeans_cli._exchange_text(r, 5.0, 2, 3, True, False) == head + "; start 2 is the first to meet it"
    assert kmeans_cli._exchange_text(r, 5.0, 6, 6, False, True) == head + "; the lowest of 6 starts"
    late = kmeans_cli._exchange_text(dict(r, x_near=6.1), 5.0, 3, 3, False, False)
    assert "the lowest of 3 starts, none meets it" in late and "a larger count lowers it" in late
    assert kmeans_cli.FEW_ORBITS == 12 and kmeans_cli.FEW_ORBIT_STARTS == 10 and kmeans_cli.MORE_STARTS == 3
