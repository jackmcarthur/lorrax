"""Final FACE estimate is an optional strict bound on the returned selection."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_required_probe_rms(monkeypatch):
    from tests._wave_fixtures import _lazy_import_driver
    from centroid import refine_stage as stage
    from common import collectives

    cli = _lazy_import_driver("centroid.kmeans_cli")
    parser = cli.build_parser()
    for bad in ("0", "-1", "inf", "nan"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--require-probe-rms", bad])

    # Drive the actual multi-start selection loop on a synthetic unpruned slab.
    # Stub expensive stages and MPI only. Each seed consumes one validation result.
    cli._load_deps()
    released = []
    scores = []
    wfn = SimpleNamespace(fft_grid=(16,) * 3, avec=np.eye(3), alat=1.,
                          symmetry=lambda: SimpleNamespace(nk_tot=1), adopt_mesh=lambda mesh: None)
    xyz = np.zeros((16, 3), dtype=int)
    xyz[:, 0] = np.arange(16)
    windows = ((0, 2), (0, 4))
    monkeypatch.setattr(cli, "_resolve_symmetry", lambda *a: (None, None, None, 1, False))
    monkeypatch.setattr(cli, "_resolve_sigma_window", lambda *a: (2, 2))
    monkeypatch.setattr(cli, "resolve_sigma_ncond", lambda *a: None)
    monkeypatch.setattr(cli, "prune_band_ranges", lambda *a: (*windows, None))
    monkeypatch.setattr(cli, "_count_rule", lambda *a: None)
    monkeypatch.setattr(cli, "_resolve_weight", lambda *a, **kw: (np.ones(wfn.fft_grid), "unit", windows))
    monkeypatch.setattr(cli, "_kmeans_isdf", SimpleNamespace())
    monkeypatch.setattr(cli, "weighted_kmeans_jax", lambda *a, **kw: (None, xyz / 16, 1, 0.))
    monkeypatch.setattr(cli, "_snap_and_unfold", lambda *a, **kw: (xyz, xyz / 16, 16, None))
    monkeypatch.setattr(stage, "refine_policy", lambda *a, **kw: (True, None))
    monkeypatch.setattr(stage, "keep_face_bands", lambda *a, **kw: None)
    monkeypatch.setattr(stage, "prepare_refine_context", lambda *a, **kw:
                        SimpleNamespace(release=lambda: released.append(True)))
    def evaluate(*a, **kw):
        receipt = dict(x_near=scores.pop(0), step="face", x_near_bands=2, x_near_max=2.,
                       j_start=1., j_end=.1, evals=3)
        return SimpleNamespace(rows=xyz, lattice=wfn.fft_grid, receipt=receipt)

    monkeypatch.setattr(stage, "refine_selection", evaluate)

    def select(*flags):
        args = parser.parse_args(["16", *flags])
        args.sigma_deck = {"sys_dim": 2}
        return cli._select_points_with_wfn(args, wfn, "dummy", mode=args.refine, init_mesh=object(),
                                           keep_weight=False, stages=cli._NoStages(), row=cli._NoStages.row,
                                           report=None)

    gate = ["--require-probe-rms", "1"]
    scores[:] = [1.5, 1., .999871, .75]
    assert select().refine["x_near"] == 1.5
    auto = select(*gate)
    assert len(auto.starts) == 2 and auto.refine["x_near"] == .999871
    assert scores == [.75] and len(released) == 2
    scores[:] = [1., .8, .7, .9]
    with pytest.raises(ValueError, match="GATE refine_probe_rms"):
        select(*gate, "--starts", "1")
    fixed = select(*gate, "--starts", "3")
    assert len(fixed.starts) == 3 and fixed.refine["x_near"] == .7
    assert fixed.refine["kmeans_seed"] == fixed.starts[1][0]
    with pytest.raises(ValueError, match="GATE refine_probe_rms.*QRCP"):
        select(*gate, "--oversample", "2", "--starts", "2")
    scores[:] = [1.1, 1.5, 1., np.nan]
    for flags in ([], ["--starts", "1"], ["--refine-step", "kernel"], ["--refine", "none"]):
        with pytest.raises(ValueError, match="GATE refine_probe_rms"):
            select(*gate, *flags)
    assert not scores and len(released) == 6
    # A passing rank zero cannot mask a failed estimate on a peer.
    for peer in (np.nan, np.inf, -.5, 1.):
        scores[:] = [.5]
        monkeypatch.setattr(collectives, "all_gather_processes", lambda local: np.array([local, [peer]]))
        with pytest.raises(ValueError, match="GATE refine_probe_rms"):
            select(*gate, "--starts", "1")
    assert len(released) == 10
    monkeypatch.setattr(stage, "refine_policy", lambda *a, **kw: (False, "memory"))
    with pytest.raises(ValueError, match="GATE refine_probe_rms.*memory"):
        select(*gate)


@pytest.mark.parametrize("lattice", [(8, 8, 8), (32, 32, 32)])
def test_publish_selection(tmp_path, monkeypatch, lattice):
    """Exercise the FFT-box and refined formats, including an interrupted replacement."""
    from tests._wave_fixtures import _lazy_import_driver
    from common import collectives
    from file_io import centroids

    cli = _lazy_import_driver("centroid.kmeans_cli")
    cli._load_deps()
    path = tmp_path / "centroids_frac_2.txt"
    sel = SimpleNamespace(lattice=lattice, fft_grid=(8, 8, 8), n_unique=2,
                          indices=np.array([[0, 2, 3], [1, 0, 7]], dtype=np.int64))
    cli._publish_selection(path, sel, "original")
    original = path.read_bytes()
    _, rows, grid, count = centroids.read_centroid_table(path, sel.fft_grid)
    assert count == 2 and grid == lattice
    np.testing.assert_array_equal(rows, sel.indices)

    with monkeypatch.context() as patch:
        patch.setattr(collectives, "all_gather_processes", lambda h: np.stack([h, h ^ 1]))
        with pytest.raises(ValueError, match="GATE centroid_consensus"):
            cli._publish_selection(path, sel, "disagree")
    assert path.read_bytes() == original

    writer = centroids.write_centroid_file

    def truncate(staged, indices, *args, **kw):
        writer(staged, indices[:1], *args, **kw)

    monkeypatch.setattr(centroids, "write_centroid_file", truncate)
    with pytest.raises(RuntimeError, match="GATE io_global_commit.*did not reproduce"):
        cli._publish_selection(path, sel, "incomplete")
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
