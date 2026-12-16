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
(g) Which files feed the sink (``refine_stage.full_grid_rows``), on small synthetic files behind the real loader:
    a file whose rows are the grid's k is one whether it wrote its k inside the first zone or, as Quantum
    ESPRESSO's automatic grids do, between -1/2 and 1/2 (the symmetry service lists the grid in [0, 1), so the
    k and the plane-wave tables of such rows differ from the grid's by a reciprocal vector while the coefficients
    are the same slot by slot), and whatever the order of its rows.  A file whose header carries an operation
    that maps rows onto each other is read through the loader's unfolding, and the line says so.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "hsuite" / "fixture" / "WFN.h5"
NA_FIXTURE = Path(__file__).resolve().parents[1] / "hsuite" / "fixture_na" / "WFN.h5"


def _full_grid_file(out_path, grid, *, order="grid", ntran=1, nb=4):
    """A small ``WFN.h5`` whose rows are the full ``grid`` of k (the recipe of
    ``tests/gates/gate_kmeans_capacity_cli.py`` on the header of the Na fixture): ``nb`` orthonormal bands (two
    occupied) on five plane waves per k.  ``order``: ``"grid"`` (k in [0, 1), the last index fastest: the order
    of the symmetry service), ``"wrapped"`` (the same order, components above 1/2 written negative), ``"first"``
    (the first index fastest).  ``ntran = 2`` adds the inversion to the header."""
    import h5py
    kpts = np.array(list(np.ndindex(*grid)), dtype=np.float64) / np.array(grid, dtype=np.float64)
    if order == "first":
        kpts = np.array([idx[::-1] for idx in np.ndindex(*grid[::-1])], dtype=np.float64) / np.array(grid, float)
    elif order == "wrapped":
        kpts = np.where(kpts > 0.5, kpts - 1.0, kpts)
    nk, ng = len(kpts), 5
    gvec = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], np.int32)
    rng = np.random.default_rng(7)
    coeff = rng.standard_normal((nb, 1, nk * ng, 2))
    for k in range(nk):                         # orthonormal bands at every k
        c = coeff[:, 0, k * ng:(k + 1) * ng, 0] + 1j * coeff[:, 0, k * ng:(k + 1) * ng, 1]
        q, _ = np.linalg.qr(c.T)
        coeff[:, 0, k * ng:(k + 1) * ng, 0], coeff[:, 0, k * ng:(k + 1) * ng, 1] = q.T.real, q.T.imag
    with h5py.File(NA_FIXTURE, "r") as source, h5py.File(out_path, "w") as out:
        source.copy("mf_header", out)

        def replace(name, value):
            if name in out:
                del out[name]
            out.create_dataset(name, data=value)
        replace("mf_header/gspace/FFTgrid", np.array([6, 6, 6], np.int32))
        replace("mf_header/gspace/components", gvec)
        replace("mf_header/gspace/ng", np.int32(ng))
        el = np.tile(np.linspace(-0.5, 0.5, nb)[None, None, :], (1, nk, 1))
        occ = np.tile((np.arange(nb) < 2).astype(np.float64)[None, None, :], (1, nk, 1))
        for name, value in dict(
                nrk=np.int32(nk), mnband=np.int32(nb), nspin=np.int32(1), nspinor=np.int32(1),
                ngk=np.full(nk, ng, np.int32), ngkmax=np.int32(ng), kgrid=np.array(grid, np.int32),
                shift=np.zeros(3), w=np.full(nk, 1.0 / nk), rk=kpts,
                ifmin=np.ones((1, nk), np.int32), ifmax=np.full((1, nk), 2, np.int32), el=el, occ=occ).items():
            replace("mf_header/kpoints/" + name, value)
        ops = np.stack([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])[:ntran]
        replace("mf_header/symmetry/ntran", np.int32(ntran))
        replace("mf_header/symmetry/mtrx", ops)
        replace("mf_header/symmetry/tnp", np.zeros((ntran, 3)))
        out.create_dataset("wfns/gvecs", data=np.tile(gvec, (nk, 1)))
        out.create_dataset("wfns/coeffs", data=coeff)
    return str(out_path)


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
            # Unified transverse sweep: band_sink receives 4-spinor RKB chunks and return_densities matches charge!
            mixer_t = ChunkMixer(rows, h0, nk, 4, ng, mesh)
            s_t, (rho_lt, rho_rt) = build_feature_metric_diagonal(
                wfn, sym, (0, 3), (0, 3), gamma_mode="transverse", dist_mesh=mesh,
                verbose=False, return_densities=True, density_windows=((0, 5), (0, 9)),
                band_sink=mixer_t)
            assert np.asarray(s_t).shape == plain[0].shape and float(np.asarray(s_t).max()) > 0.0
            np.testing.assert_allclose(np.asarray(rho_lt), plain[1], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(np.asarray(rho_rt), plain[2], rtol=1e-12, atol=1e-14)
            got_t = mixer_t.result()
            assert mixer_t.declined is None and got_t.shape == (nk, 2 + 1 + 3 + 4, 4, ng)
            # Large-component slice [:2] of transverse mixer matches charge mixer exactly!
            np.testing.assert_allclose(got_t[:, :, :2, :], intake, rtol=1e-12, atol=1e-14)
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


def test_files_that_hold_the_full_grid_feed_the_sink_however_they_wrote_their_k(tmp_path):
    """(g) ``full_grid_rows`` behind the real loader, then ``keep_face_bands``, the real sweep and ``face_bands``:
    the bands handed to the face step are the loader's own unfolded bands of every k of the grid, and the line
    says where they came from."""
    from types import SimpleNamespace

    from wfn_loader import IBZRows, WfnLoader

    from centroid import refine_stage
    from centroid.sampling_metric import build_feature_metric_diagonal

    if not NA_FIXTURE.exists():
        pytest.skip("the hsuite Na fixture is not in this checkout")
    mesh = _mesh22()
    nb = 4
    args = SimpleNamespace(refine_sketch="0,0,0", refine_step="face", seed=3)      # every block exact: bands as read
    windows = ((0, nb), (0, nb))
    geometry = dict(hull=(0, nb), left_rel=(0, nb), right_rel=(0, nb), n_occ_rel=2, n_points=40)
    cases = (("grid", 1, list(range(9)), None, True),
             ("wrapped", 1, list(range(9)), None, True),
             ("first", 1, [0, 3, 6, 1, 4, 7, 2, 5, 8], None, False),
             ("grid", 2, None, "the symmetry maps reach the 9 k of the grid from 5 rows of the file by operations of "
                               "the crystal", False))
    for order, ntran, rows_want, why_want, sweeps in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wfn = WfnLoader(_full_grid_file(tmp_path / f"{order}_{ntran}.h5", (3, 3, 1), order=order, ntran=ntran))
            wfn.adopt_mesh(mesh)
            sym = wfn.symmetry()
            k_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
            cells = np.asarray(wfn.box_index(k="full_bz"))
            nk = len(k_full)
            assert nk == 9 and int(wfn.nkpts) == 9
            rows, why = refine_stage.full_grid_rows(wfn, sym, k_full, cells)
            assert why == why_want and (None if rows is None else rows.tolist()) == rows_want, (order, ntran)
            raw = IBZRows(tuple(range(nk)))
            if order == "wrapped":
                # what the file wrote is not what the service lists, and the tables of those rows are shifted
                assert np.abs(np.asarray(wfn.kvecs(k=raw)) - k_full).max() == 1.0
                assert not np.array_equal(np.asarray(wfn.box_index(k=raw)), cells)
            kept = refine_stage.keep_face_bands(args, wfn, sym, mesh, windows=windows, deck=None)
            assert (kept is None) == (rows is None)
            if sweeps:                          # the driver's order: the sweep feeds the mixer, the stage takes it
                build_feature_metric_diagonal(wfn, sym, (0, 2), (0, 2), gamma_mode="charge", dist_mesh=mesh,
                                              verbose=False, return_densities=True, density_windows=windows,
                                              band_sink=kept.mixer)
            elif kept is not None:
                kept.drop()                     # (the weight sweep of this tree refuses a file in another row order)
                kept = None
            got = refine_stage.face_bands(args, wfn, sym, mesh, kvecs_full=k_full, cells=cells, kept=kept, **geometry)
            unfolded = np.stack([np.asarray(wfn.load_process_local(bands=(0, nb), k=[i]))[0] for i in range(nk)])
        np.testing.assert_array_equal(got.carried[:, :nb], unfolded)               # the left block: the bands as read
        text = got.text()
        if sweeps:
            assert "read as the bands the weight sweep kept (its band-sharded chunks, mixed on the devices there" in text
        elif rows is not None:
            assert text.endswith("read as band-sharded chunks of the file, mixed on the devices")
        else:
            assert text.endswith("read as each process the window of its own k (unfolded by the loader), mixed on "
                                 f"its device ({why_want})")

