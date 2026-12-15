"""Opt-in face descent selection, preflight, and provenance."""
import numpy as np
import pytest


def test_face_descent_cli():
    pytest.importorskip("resource", reason="The CLI imports the POSIX process timing module.")
    from centroid import kmeans_cli, refine_stage as stage

    parser = kmeans_cli.build_parser()
    assert stage._face_descent(parser.parse_args([])) == stage.FACE_DESCENT == "balanced"
    for name in ("balanced", "block", "subspace"):
        args = parser.parse_args(["--refine-descent", name])
        stage.step_options(args)
        assert stage._face_descent(args) == name
    for retired in ("host", "scipy"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--refine-descent", retired])


@pytest.mark.parametrize("method", ["block", "subspace"])
def test_face_descent_preflight(monkeypatch, method):
    from centroid import refine_face as face, refine_stage as stage
    from tests.unit import test_unit_centroid_refine as t
    from tests.unit.test_unit_centroid_face_stage import _args, _deck, _Loader

    # An incompatible explicit option must fail even before --refine auto checks for a deck.
    for kwargs in (dict(refine_step="kernel"), dict(refine="none")):
        with pytest.raises(ValueError, match="GATE refine_options.*--refine-descent"):
            stage.refine_policy(_args(refine_descent=method, **kwargs), None, None, None,
                                None, None, None, None, strict=False)

    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh)
    monkeypatch.setattr(face, "MESH_SOLVER", "native2d")  # force the LU provider
    monkeypatch.setattr(stage, "_device_limit", lambda _: 80e9)
    for route, n in (("mesh", 25), ("auto", 30000)):
        args = _args(refine_face_route=route, refine_descent=method)
        with pytest.raises(ValueError, match=f"GATE refine_face_route.*{method}.*LU"):
            stage.refine_policy(args, wfn, _deck(), (t.LEFT, t.RIGHT), t.BOX, (None, None), n, mesh, strict=False)
    assert not wfn.calls


def test_subspace_prices_the_same_sketch():
    from centroid import refine_stage as stage
    from tests.unit import test_unit_centroid_refine as t
    from tests.unit.test_unit_centroid_face_stage import _args, _Loader

    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh)

    def plan(method):
        return stage.face_sketch_sizes(_args(refine_descent=method), wfn, (t.LEFT, t.RIGHT),
                                       t.BOX, 15000, mesh, 80e9)

    base, sub = plan("balanced"), plan("subspace")
    assert plan("balanced") == base
    assert plan("block") == sub
    assert base[:3] == sub[:3]
    assert sub[3] > base[3]


@pytest.mark.parametrize("n_points", [15000, 60000])
def test_subspace_memory_report(n_points):
    """The CLI memory report includes tangents on q owners and on the Cholesky mesh."""
    pytest.importorskip("resource", reason="The memory report imports the POSIX process timing module.")
    from common.memory_plan import build_kmeans_memory_plan

    kw = dict(nk_tot=9, nk_ibz=5, nb_window=1000, nspinor=1, ngkmax=9000,
              fft_points=60 * 60 * 128, n_centroids=n_points, refine=True, n_occ=96, n_judged=160,
              mesh_shape=(2, 2), limit_bytes=78e9, backend="CUDA")
    baseline = build_kmeans_memory_plan(**kw)
    subspace = build_kmeans_memory_plan(**kw, refine_directions=3)
    assert baseline.stages[:-1] == subspace.stages[:-1]
    base, sub = baseline.stages[-1], subspace.stages[-1]
    assert sub.bottleneck.startswith(base.bottleneck) and "3 orbital tangents" in sub.bottleneck
    assert sub.peak_bytes > base.peak_bytes


@pytest.mark.parametrize("route", ["auto", "mesh"])
@pytest.mark.parametrize("method", ["subspace", "block", "balanced"])
def test_face_stage_runs_optional_descent(monkeypatch, route, method):
    from centroid import refine_face as face, refine_stage as stage
    from tests.unit.test_unit_centroid_face_stage import _args, _run

    calls = []
    entry = "value_and_grad_face_with_blocks" if method == "block" else "value_and_grad_face_with_curvature"
    evaluate = getattr(face, entry)

    def measure(*args, **kwargs):
        value, normal = evaluate(*args, **kwargs)
        calls.append(normal.shape)
        return value, normal

    if method == "balanced":
        from centroid import face_metric
        fit = face_metric.fit_diagonal

        def record(*args):
            calls.append(args[3])
            return fit(*args)
        monkeypatch.setattr(face_metric, "fit_diagonal", record)
    else:
        monkeypatch.setattr(face, entry, measure)
    if route == "mesh":
        pytest.importorskip("fcntl", reason="The cached factor uses the POSIX host-spill module.")
        monkeypatch.setattr(face, "MESH_SOLVER", "native2d_chol")
        monkeypatch.setattr(face, "FACE_PCG_RECYCLE", True)
    args = _args(refine_descent=method, refine_face_route=route, refine_iterations=12,
                 refine_sketch="3,2,2", seed=1)
    out, ctx, _, lines = _run(args)
    try:
        receipt = out.receipt
        if method == "balanced":
            assert calls and calls[0] == 0 and max(calls) >= 3
        elif method == "block":
            assert calls == [(len(out.rows), 3, 3)]
        else:
            assert calls and set(calls) == {(3, 3)}
        assert receipt["two_phase"] and receipt["descent"] == method
        assert f"descent {method}" in stage.receipt_line(receipt)
        assert any(f"descent={method}" in line for line in lines)
        assert face._STATE["last_route"][0] == ("owners" if route == "auto" else "mesh")
        assert receipt["j_end"] < receipt["j_start"]
        assert np.isfinite(receipt["x_near"]) and receipt["estimates"] == 1
    finally:
        ctx.release()


@pytest.mark.parametrize("judged,total", [(0, 3), (3, 3)])
def test_empty_validation_cannot_satisfy_required_rms(judged, total):
    from types import SimpleNamespace
    from centroid import refine_stage as stage
    face = SimpleNamespace(n_judged=judged, n_exact=total)
    with pytest.raises(ValueError, match="GATE refine_probe_rms.*empty validation"):
        stage._refine_selection_face(
            SimpleNamespace(require_probe_rms=1.), None, None, None, None, ctx=SimpleNamespace(face=face),
            deck=None, mesh=None, log=None, accept_cap=False, t0=0.)
