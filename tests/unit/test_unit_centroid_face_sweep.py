"""The weight sweep of the sampling stage shows its band chunks to the face step's mixer, on the real loader.

``sampling_metric.build_feature_metric_diagonal(band_sink=...)`` (the face step, the default of ``kmeans_cli``)
runs here on the hsuite fixture (9 raw k rows, 9 bands, two spinor components) behind a real ``WfnLoader`` (eager
backend) on an emulated 2 x 2 mesh in one process, with the sweep's own chunk plan (one k chunk, one load per band
segment: bands [0, 3), [3, 5), [5, 9) on this file) and with a plan of 3 k and 2 bands per load.

(a) The sink changes nothing of the sweep: with and without it the loads are the same calls in the same order,
    and the weight and the two window densities are the same bit for bit.  Without the argument no sink code
    runs (the function's default): every run without refinement, and ``--refine-step kernel``.
(b) The bands a ``refine_sketch.ChunkMixer`` forms from the sweep's chunks are the bands the intake's own read
    of the file returns (``mix_band_chunks`` on the loader's band-sharded read of the raw rows), and the host
    product of the mixing rows with the bands; the window of the refinement lies inside the sweep's bands.
(c) A sweep whose windows do not hold every band of the refinement's window leaves the mixer declined, with the
    weight unchanged (the stage then reads the file itself); the transverse sweep refuses a sink.
(d) The kernel step's stash of the whole window (``retain_psi_out``) and the sink exclude each other; the stash
    alone is made as before.
(e) The driver's own call of the sweep (``kmeans_cli._resolve_weight``) hands the sink through.
(f) The TIMING table of such a run shows the feature weight with its two parts, the band chunks read and the band
    sink (``kmeans_cli.BAND_SINK_STAGES`` on the sweep's own timing sections).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "hsuite" / "fixture" / "WFN.h5"


def _mesh22():
    import jax
    from jax.sharding import Mesh
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def test_the_weight_sweep_feeds_the_mixer_and_is_unchanged(monkeypatch):
    if not FIXTURE.exists():
        pytest.skip("the hsuite fixture is not in this checkout")
    from common.wfn_layout import band_sphere_spec
    from wfn_loader import IBZRows, WfnLoader

    from centroid import sampling_metric
    from centroid.refine_sketch import ChunkMixer, carried_rows, mix_band_chunks, sketch_plan
    from centroid.sampling_metric import build_feature_metric_diagonal

    mesh = _mesh22()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # the fixture carries no SCF schema for the TRS check
        with WfnLoader(FIXTURE, mesh=mesh, backend="eager") as wfn:
            sym = wfn.symmetry()
            nk, ns, ng = int(wfn.nkpts), int(wfn.nspinor), int(wfn.ngkmax)
            assert (nk, int(wfn.nbands), ns) == (9, 9, 2)
            real_load, loads = wfn.load, []

            def recording(**kw):
                loads.append((tuple(kw["bands"]), tuple(kw["k"].rows)))
                return real_load(**kw)
            monkeypatch.setattr(wfn, "load", recording)

            # the sweep of the density start: the weight on the occupied bands, the densities of the two windows
            def sweep(**kw):
                del loads[:]
                s, (rho_l, rho_r) = build_feature_metric_diagonal(
                    wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh, verbose=False,
                    return_densities=True, density_windows=((0, 5), (0, 9)), **kw)
                return [np.asarray(v) for v in (s, rho_l, rho_r)], list(loads)

            # the refinement's window [1, 8) inside the sweep's bands [0, 9): 4 left bands, 2 occupied, 5 empty
            h0, h1 = 1, 8
            blocks, _, _, _ = sketch_plan((0, 4), (0, 7), 2, (2, 1, 3), seed=5)
            rows = carried_rows(blocks, h1 - h0, np.array([2, 3, 0, 1]))       # then two judged and two occupied
            every_k = tuple(range(nk))
            load = lambda lo, hi, r: real_load(bands=(lo, hi), k=IBZRows(tuple(r)), sharding=band_sphere_spec())
            intake = mix_band_chunks(load, rows, h0, every_k, ns, ng, mesh)   # the intake's read of the file
            psi = np.asarray(load(h0, h1, every_k))[:, :h1 - h0]               # the bands on the host
            np.testing.assert_allclose(intake, np.einsum("sb,kbxg->ksxg", rows, psi), rtol=1e-12, atol=1e-14)
            assert intake.shape == (nk, 2 + 1 + 3 + 4, ns, ng) and np.abs(intake).max() > 1e-3

            real_plan = sampling_metric._metric_chunk_plan
            for plan, n_loads in ((None, 3), ((3, 2), 15)):
                if plan is not None:                    # 3 k per chunk; loads [0, 2), [2, 3), [3, 5), [5, 7), [7, 9)
                    monkeypatch.setattr(sampling_metric, "_metric_chunk_plan",
                                        lambda **kw: plan + (real_plan(**kw)[2],))
                plain, loads_plain = sweep()
                mixer = ChunkMixer(rows, h0, nk, ns, ng, mesh)
                fed, loads_fed = sweep(band_sink=mixer)
                # (a) the sweep is what it was
                assert loads_fed == loads_plain and len(loads_plain) == n_loads
                for a, b in zip(fed, plain):
                    np.testing.assert_array_equal(a, b)
                assert plain[0].shape == tuple(int(v) for v in wfn.fft_grid) and plain[0].max() > 0.0
                # (b) the mixer's bands are the intake's
                got = mixer.result()
                assert mixer.declined is None and got.shape == intake.shape
                np.testing.assert_allclose(got, intake, rtol=1e-12, atol=1e-14)
                # (c) a sweep that never loads bands [3, 8) of the window: declined, the weight unchanged
                partial = ChunkMixer(rows, h0, nk, ns, ng, mesh)
                s_only = np.asarray(build_feature_metric_diagonal(
                    wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh, verbose=False,
                    band_sink=partial))
                np.testing.assert_array_equal(s_only, plain[0])
                assert partial.result() is None
                assert partial.declined.startswith("bands [3, 8) of the window were never shown for k rows [0, 1")
            with pytest.raises(ValueError, match="band_sink is defined for gamma_mode='charge'"):
                build_feature_metric_diagonal(wfn, sym, (0, 3), (0, 3), gamma_mode="transverse", dist_mesh=mesh,
                                              verbose=False, band_sink=ChunkMixer(rows, h0, nk, ns, ng, mesh))
            # (d) the kernel's stash of the whole window and the sink exclude each other; the stash alone is
            # made as before, with the same weight
            with pytest.raises(ValueError, match="exclude each other"):
                build_feature_metric_diagonal(wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh,
                                              verbose=False, retain_psi_out={},
                                              band_sink=ChunkMixer(rows, h0, nk, ns, ng, mesh))
            stash = {}
            s_stash = np.asarray(build_feature_metric_diagonal(
                wfn, sym, (0, 3), (0, 3), gamma_mode="charge", dist_mesh=mesh, verbose=False,
                retain_psi_out=stash))
            np.testing.assert_array_equal(s_stash, s_only)
            assert stash["union_lo"] == 0 and stash["union_hi"] == 3 and len(stash["shards"]) > 0


def test_the_drivers_weight_call_hands_the_sink_to_the_sweep(tmp_path, monkeypatch):
    """(e) ``kmeans_cli._resolve_weight(band_sink=...)``, the driver's own call of the sweep (the density start:
    the weight on the occupied bands, the densities of the two pair windows), with the hsuite stage's arguments
    behind the real loader: the weight and the densities are those of the call without a sink, the mixer is fed
    every k and band of the pair windows' hull, and the sink never travels with the kernel step's stash."""
    import shutil

    from wfn_loader import WfnLoader

    from centroid import kmeans_cli as cli
    from centroid.refine_sketch import ChunkMixer, carried_rows, sketch_plan
    from tests.hsuite import chain

    if not FIXTURE.exists():
        pytest.skip("the hsuite fixture is not in this checkout")
    mesh = _mesh22()
    shutil.copytree(FIXTURE.parent, tmp_path / "h2")
    chain.ensure_auto_refine_deck(tmp_path / "h2")
    monkeypatch.chdir(tmp_path / "h2")
    stage = {name: argv for name, _, argv in chain.STAGES}["kmeans_auto_refine"]
    args = cli.build_parser().parse_args(list(stage))        # the stage's own arguments: the face step by default
    assert args.refine_step == "face"
    cli._load_deps()
    args.sigma_ncond = None
    args.sigma_deck, wfn_path = cli._resolve_deck(args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfn = WfnLoader(wfn_path)
        sym = wfn.symmetry()
        wfn.adopt_mesh(mesh)
        R, _, tau, _, _ = cli._resolve_symmetry(args, wfn)
        n_val, n_cond = cli._resolve_sigma_window(args, wfn)
        left, right, _ = cli.prune_band_ranges(args, n_val, n_cond)
        h0, h1 = min(left[0], right[0]), max(left[1], right[1])
        nk, ns, ng = int(wfn.nkpts), int(wfn.nspinor), int(wfn.ngkmax)
        occupied = ((0, int(n_val)), (0, int(n_val)))

        def weight(**kw):
            densities = {}
            w, _, ranges = cli._resolve_weight(args, wfn, sym, R, tau, dist_mesh=mesh, windows=occupied,
                                              densities=densities, density_windows=(left, right), **kw)
            return np.asarray(w), np.asarray(densities["left"]), np.asarray(densities["right"]), ranges

        plain = weight()
        blocks, _, _, _ = sketch_plan((left[0] - h0, left[1] - h0), (right[0] - h0, right[1] - h0), n_val - h0,
                                      (2, 1, 3), seed=5)
        rows = carried_rows(blocks, h1 - h0, np.arange(2))
        mixer = ChunkMixer(rows, h0, nk, ns, ng, mesh)
        fed = weight(band_sink=mixer)
        for a, b in zip(fed[:3], plain[:3]):
            np.testing.assert_array_equal(a, b)
        assert fed[3] == plain[3] == occupied
        got = mixer.result()
        assert mixer.declined is None and got.shape == (nk, rows.shape[0], ns, ng) and np.abs(got).max() > 1e-3
        # (f) the sweep timed its reads and the sink under the names the driver's TIMING rows read
        from common import timing
        from runtime.run_session import RunSession
        from types import SimpleNamespace
        assert {"metric.load", "metric.band_sink"} <= {str(r["name"]) for r in timing.records()}
        with timing.section("setup.weight"):
            weight(band_sink=ChunkMixer(rows, h0, nk, ns, ng, mesh))
        stages = list(cli.BAND_SINK_STAGES) + list(cli.KMEANS_STAGES[1:])
        table = RunSession.stage_rows(SimpleNamespace(_stages=stages, prefix="kmeans", debug=True))
        assert [(r[0], r[3]) for r in table[1:5]] == [
            ("wavefunction setup", 0), ("feature weight", 0), ("band chunks read", 1),
            ("band sink: the refinement's bands mixed", 1)]
        seconds = {r[0]: r[1] for r in table}
        assert seconds["feature weight"] > 0.0 and seconds["band sink: the refinement's bands mixed"] > 0.0
        assert seconds["band chunks read"] > 0.0
        with pytest.raises(ValueError, match="exclude each other"):
            weight(band_sink=ChunkMixer(rows, h0, nk, ns, ng, mesh), psi_stash={})
        stash = {}
        stashed = weight(psi_stash=stash)                                     # the kernel step's call, as before
        np.testing.assert_array_equal(stashed[0], plain[0])
        assert stash["union_lo"] <= h0 and stash["union_hi"] >= h1
