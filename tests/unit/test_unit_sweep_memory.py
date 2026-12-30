"""What the W sweep holds on the devices: its samples in groups, prices of what runs, room within the budget."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

GB = 1 << 30            # the planner rounds its room to whole GiB


def _ledger(budget, *, baseline=0, n=20000, p=4):
    from gw.tangential_recipe import CapacityLedger
    ledger = CapacityLedger(NS(nk_tot=1, nspinor=1, n_rmu=n), mesh_xy=NS(shape={"x": p, "y": p}),
                            device_budget_bytes=budget, baseline_bytes=baseline)
    ledger.live_stages = ()
    return ledger


def test_a_reservation_that_was_never_allocated_does_not_lift_the_room_over_the_budget():
    """The room is the free memory plus what live stages hold; a stage that has not allocated yet holds nothing."""
    ledger = _ledger(60 * GB, baseline=GB)
    ledger.reserve("selection", resident_bytes_per_rank=14 * GB, workspace_bytes_per_rank=0, book=False)
    ledger.live_stages = ("selection",)
    ledger.at_phase(room_bytes=55 * GB)                                 # the selection's 14 GB are still free
    row = ledger.preview(resident_bytes_per_rank=0, workspace_bytes_per_rank=0, concurrent_with=("selection",))
    assert row["available_device_bytes_per_rank"] == 59 * GB            # not 69
    assert ledger.room_bytes_per_rank(("selection",)) == 45 * GB
    ledger.at_phase(room_bytes=30 * GB)                                 # now it is allocated and more besides
    assert ledger.room_bytes_per_rank(("selection",)) == 30 * GB


def test_a_solve_lies_beside_the_panels_of_the_choice_not_beside_its_working_space():
    """50,000 centroids on 16 GPUs: 25 GB of samples, panels 6, working space of the choice 26, a solve 15 GB."""
    from gw import response_bank as rb
    ledger = _ledger(66 * GB, baseline=10 * GB, n=50000)
    meta = NS(tangential_capacity=ledger)
    samples, _ = rb._reserve(meta, "bank_outputs", 25 * GB)
    ledger.live_stages = (samples,)
    ledger.live_stages += (rb._reserve_line_choice(meta, 6 * GB, 26 * GB),)
    _, solve = rb._reserve(meta, "sample_dyson", 0, 15 * GB, book=False)
    assert solve["device_budget_status"] == "PASS"
    assert solve["aggregate_bytes_per_rank"] == (25 + 6 + 15) * GB       # not 72 of the 56 GB there are
    choice, = (row for row in ledger.entries if row["stage"] == "line_selection")
    assert choice["aggregate_bytes_per_rank"] == (25 + 6 + 26) * GB      # the choice itself is still checked
    assert choice["device_budget_status"] == "FAIL"


def _group(monkeypatch, *, budget, room, samples=17, carry=3 * GB, solve=17 * GB, **kw):
    from common import gpu_utils
    from gw import _bank_quadrature as bq
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: budget)
    ledger = _ledger(budget)
    ledger.room_bytes = room
    return bq.response_group_size(NS(tangential_capacity=ledger), None, n_samples=samples, carry_per_sample=carry,
                                  stream_workspace=2 * GB, selection=(solve, 0), **kw)


def test_a_group_of_samples_stops_at_the_ceiling_but_not_below_the_least(monkeypatch):
    sizes = lambda **kw: _group(monkeypatch, budget=62 * GB, room=60 * GB, **kw)[0]
    assert sizes() == 13                                                # 2 stream + 17 + 13 x 3 = 58 of 60 GB
    assert sizes(ceiling=40 * GB) == 7                                  # 2 live + 17 + 7 x 3
    assert sizes(ceiling=40 * GB, least=9) == 9                         # another pass would cost too much
    assert sizes(ceiling=20 * GB) == 1 and sizes(ceiling=200 * GB) == 13
    size, fixed, room, live = _group(monkeypatch, budget=62 * GB, room=60 * GB, ceiling=40 * GB)
    assert (fixed, room, live) == (17 * GB, 60 * GB, 2 * GB)


def test_groups_on_the_devices_beat_the_disk_and_a_cheap_host_beats_many_groups():
    from gw._bank_quadrature import passes_beat_store, sample_pass_costs
    # 368 atoms at Gamma: 17 samples, 20,000 points, 3,712 bands, 48 time nodes.
    big = sample_pass_costs(n_samples=17, n_q=1, n_mu=20000, n_parent=1, n_band=3712, n_nodes=48)
    assert big[0] < 0.1 * big[1]                                        # a pass is 7 % of the samples' matrix work
    assert passes_beat_store(3, big, "file") and passes_beat_store(2, big, "host")
    assert not passes_beat_store(6, big, "host")
    # Many k points and few centroids: the pass is the work, so the samples are stored.
    small = sample_pass_costs(n_samples=17, n_q=61, n_mu=600, n_parent=576, n_band=200, n_nodes=48)
    assert small[0] > 0.1 * small[1] and not passes_beat_store(6, small, "host")
    for costs in (big, small):
        assert passes_beat_store(1, costs, "host")


@pytest.mark.parametrize("n, local_rows, rows, chunk", ((1800, 900, 900, 8), (20000, 10000, 1024, 8)))
def test_a_window_keeps_a_thousand_rows_and_eight_nodes(n, local_rows, rows, chunk):
    from gw.subtile_stream import NODES_PER_ACCUMULATE, ROWS_PER_WINDOW, plan_passes
    from runtime.tiles import TILE_BYTES
    nu = n // 2
    row_bytes = lambda c: 16 * (6 * nu + 3712 + 2 * c * nu)
    tables = NS(lsrc=np.tile(np.arange(local_rows), 2)[None])           # one k point, two shards, no symmetry
    plan = plan_passes(tables, NS(shape={"x": 2, "y": 2}), ns=1, row_bytes=row_bytes,
                       chunk_bytes=32 * local_rows * nu, n_nodes=48,
                       least_nodes=NODES_PER_ACCUMULATE, least_rows=ROWS_PER_WINDOW)
    assert plan.chunk >= chunk == NODES_PER_ACCUMULATE
    assert min(plan.rows, ROWS_PER_WINDOW) >= min(rows, 1000)
    assert plan.rows * row_bytes(plan.chunk) <= 4 * TILE_BYTES
    assert sum(live for _, live in plan.passes) == local_rows


def test_directions_of_a_symmetric_w_are_good_to_the_looser_tolerance():
    """Slowly falling singular values: the vectors to about 1e-8, the values (quadratic in that) to rounding."""
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw import tangential_directions as td
    if jax.device_count() < 4:
        pytest.skip("four devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    n, ell, keep = 192, 48, 24
    rng = np.random.default_rng(3)
    u = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    s = np.geomspace(1.0, 1e-6, n)
    w = (u * s) @ u.T
    w = 0.5 * (w + w.T)
    got_s, v = td._rsvd_face_kernel(mesh, n, ell, k_cert=keep, cert_floor=1e-4, symmetric_complex=True)(
        jax.device_put(w[None], NamedSharding(mesh, P(None, "x", "y"))))
    got_s, v = np.asarray(got_s)[0, :keep], np.asarray(v)[0, :, :keep]
    np.testing.assert_allclose(got_s, s[:keep], rtol=1e-12)
    assert np.abs(w.conj().T @ (w @ v) - v * got_s ** 2).max() < 1e-7 * got_s[-1]
    assert np.abs(v.conj().T @ v - np.eye(keep)).max() < 1e-12


def test_the_plan_counts_the_samples_and_stays_within_the_budget():
    from gw._screening_plan import tangential_sweep_peak_bytes as peak
    run = lambda **kw: peak(**{**dict(n_mu=20000, n_q=1, ranks=4, F_bytes=0.3e9, n_samples=17, fit_bytes=57e9,
                                      budget_bytes=62e9, lu_ws_bytes=2.4e9), **kw})
    total, group = run()
    assert 9 <= group <= 13 and 45e9 < total < 60e9                     # 10 samples and 53 GB measured
    assert run(fit_bytes=1e9)[1] == 9                                   # half of the samples at least
    assert run(budget_bytes=30e9)[1] == 3 and run(budget_bytes=30e9)[0] <= 30e9
    assert run(budget_bytes=5e9)[1] == 1                                # never none
    assert run(ranks=16)[1] == 17 and run(ranks=16)[0] < 0.4 * total    # sixteen GPUs hold all of them
