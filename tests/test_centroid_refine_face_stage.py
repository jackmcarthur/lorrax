"""The refinement stage on the face step (``kmeans_cli --refine coulomb --refine-step face``), end to end.

``refine_stage.prepare_refine_context`` and ``refine_selection`` run here on the synthetic crystal of
``tests/test_centroid_coulomb_refine.py`` (8 k, 7 bands, C4v, an orbit-closed start of 25 points) behind a stand-in
for the wavefunction loader, on an emulated 2 x 2 mesh in one process: the sketch, the intake (band-sharded chunks,
or each process its own k), the probes projected on the sketched and on the exact pairs, the host L-BFGS on
``refine_face.value_and_grad_face``, the estimate, the receipt and the log lines.

(a) With every block exact the stage's numbers are the kernel's: J at the start and at the result, ``J_v``, and
    the exchange-error estimate of the result (``refine_objective.value_and_grad`` on the stage's own couplings,
    every q, no symmetry reduction).  Both intakes give the same descent.
(b) On a real sketch the descent lowers J, the estimate is made on the exact pairs, and ``--refine-stop-at`` ends
    the descent at the first iterate that meets it, with the estimate carried by every evaluation.
(c) The options that belong to the face step refuse without it, and the memory gate of the face step is its own.
(d) The flags (needs the runtime: skipped where ``kmeans_cli`` cannot be imported).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


class _Loader:
    """The calls of ``WfnLoader`` the stage makes, over the synthetic crystal.  ``full``: every full-zone k is a
    raw row of the file (read band-sharded); otherwise the file is "symmetry-reduced" and only
    ``load_process_local`` of one full-zone k serves."""

    def __init__(self, mesh, full=True, energy_scale=1.0):
        import test_centroid_coulomb_refine as t
        s = t._system()
        self.s, self.mesh, self.full = s, mesh, full
        n_k, n_g = s.live.shape
        n_r = int(np.prod(t.BOX))
        cell = np.ravel_multi_index(tuple((s.miller % np.array(t.BOX)).transpose(2, 0, 1)), t.BOX)
        self._cells = np.where(s.live, cell, n_r + np.arange(n_g)[None, :]).astype(np.int32)
        self.occs = np.repeat([[1.0] * t.N_OCC + [0.0] * (7 - t.N_OCC)], n_k, axis=0)
        self.kgrid, self.shift = np.array([2, 2, 2]), np.zeros(3)
        self.nspinor, self.ngkmax, self.nbands = 1, n_g, 7
        self.nkpts = n_k if full else n_k // 2
        self.avec, self.alat = t.AVEC, 1.0
        self.blat, self.bvec = 1.0, 2 * np.pi * np.linalg.inv(t.AVEC).T
        self.cell_volume, self.ecutwfc = float(np.linalg.det(t.AVEC)), 30.0
        # one energy per band at every k (the k-mean), so that a "reduced" file gives the same table through
        # irr_idx_k; energy_scale spreads the bands: at 40 the two lowest left bands leave the 10 eV below the gap
        self.energies = energy_scale * np.broadcast_to(s.energies[:, :7].mean(axis=0), (n_k, 7))[None]
        self.calls = []

    def symmetry(self):
        n_k = len(self.s.kpts)
        return SimpleNamespace(irr_idx_k=np.arange(n_k) if self.full else np.arange(n_k) // 2,
                               sym_idx_k=np.zeros(n_k, dtype=np.int64) if self.full else np.arange(n_k) % 2,
                               sym_matrices=np.eye(3, dtype=np.int64)[None], translations=np.zeros((1, 3)))

    def _rows(self, k):
        from wfn_loader import IBZRows
        return list(k.rows) if isinstance(k, IBZRows) else None

    def kvecs(self, *, k="full_bz"):
        rows = self._rows(k)
        return self.s.kpts if rows is None else self.s.kpts[rows]

    def box_index(self, *, k="full_bz", cache=True):
        rows = self._rows(k)
        return self._cells if rows is None else self._cells[rows]

    def load(self, *, bands, k, sharding):
        import jax
        from jax.sharding import NamedSharding
        rows = self._rows(k)
        assert rows is not None and self.full
        lo, hi = bands
        self.calls.append(("load", lo, hi, tuple(rows)))
        n_dev = int(self.mesh.devices.size)
        slab = np.zeros((len(rows), -(-(hi - lo) // n_dev) * n_dev) + self.s.psi.shape[2:], dtype=np.complex128)
        slab[:, :hi - lo] = self.s.psi[rows, lo:hi]
        return jax.device_put(slab, NamedSharding(self.mesh, sharding))

    def load_process_local(self, *, bands, k):
        self.calls.append(("local", bands[0], bands[1], tuple(int(v) for v in k)))
        return self.s.psi[list(k), bands[0]:bands[1]].copy()


def _deck():
    import test_centroid_coulomb_refine as t
    return dict(sys_dim=3, bare_coulomb_cutoff=None, mc_average_vcoul_body=False, vhead=t.V_HEAD * 7.8,
                whead_0freq=1.0, use_bgw_vcoul=False, mc_average_placement="off", bgw_metal_q0_treatment="exact",
                head_minibz_average=False)


def _args(**over):
    base = dict(density_mode="scalar", seed=0, refine_iterations=200, refine_probes=4, refine_step="face",
                refine_sketch=None, refine_face_route="auto", refine_stop_at=0.0, tolerance=5.0)
    base.update(over)
    return SimpleNamespace(**base)


def _run(args, *, full=True, context=True, energy_scale=1.0):
    """The stage on the orbit-closed 25-point start: ``(result, context or None, loader, log lines)``."""
    import test_centroid_coulomb_refine as t
    from centroid import refine_stage
    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh, full=full, energy_scale=energy_scale)
    sym = wfn.symmetry()
    W, w = t._group()
    rows0, _ = t._orbits(t.REPS_BOX, t.BOX)
    lines = []
    log = SimpleNamespace(info=lines.append)
    kw = dict(group=(W, w), windows=(t.LEFT, t.RIGHT), deck=_deck(), mesh=mesh, log=log)
    ctx = (refine_stage.prepare_refine_context(args, wfn, sym, t.BOX, n_points=len(rows0), **kw)
           if context else None)
    out = refine_stage.refine_selection(args, wfn, sym, rows0, t.BOX, accept_cap=True, context=ctx, **kw)
    return out, ctx, wfn, lines


def test_face_stage_with_exact_blocks_is_the_kernel_at_its_result():
    import test_centroid_coulomb_refine as t
    from centroid import refine_face
    from centroid.refine_objective import value_and_grad
    from centroid.refine_stage import exchange_score, near_gap_bands
    args = _args(refine_sketch="0,0,0")
    out, ctx, wfn, lines = _run(args, energy_scale=40.0)                     # 4 of the 6 left bands are near the gap
    r = out.receipt
    rows0, _ = t._orbits(t.REPS_BOX, t.BOX)

    # what ran, as the log says it
    text = "\n".join(lines)
    assert [line.split(":")[0] for line in lines] == [
        "  [refine] band sketch", "  [refine] orbitals at the points", "  [refine] face step",
        f"  [refine] J {r['j_start']:.6e} -> {r['j_end']:.6e} in {r['evals']} evaluations ({r['iterates']} iterates, "
        "stopped by", "  [refine] exchange error by the probes"]
    assert "blocks of 6, 4 and 3 bands as 6, 4 and 3 (exact/exact/exact; sizes 0,0,0 from --refine-sketch)" in text
    assert "every k and q with unit weight, no symmetry reduction; the estimate on the 4 left bands within 10 eV "            "of the gap x 4 occupied right bands, exact" in text
    assert "over k and the 4 left bands within 10 eV of the gap" in text and "near-gap bands only" in text
    assert "over all" not in lines[-1]
    assert "read as band-sharded chunks of the file, mixed on the devices" in text
    assert "orbitals at the points: plane-wave sum at every evaluation, sharded over k (at most 20 plane waves" in text
    assert "factorization by the q owners; the estimate on the exact pairs once, at the result" in text
    assert "q 8/8 (full grid)" in text
    assert {c[0] for c in wfn.calls} == {"load"} and all(c[1:3] == (0, 7) for c in wfn.calls)
    assert (r["step"], r["sketch"], r["sketch_bands"], r["exact_bands"]) == ("face", (0, 0, 0), 13, 8)
    assert r["x_bands"].tolist() == [2, 3, 4, 5] and r["x_near_bands"] == 4 and r["x_signed"].shape == (8, 4)
    assert np.isnan(r["x_all"])                                             # no all-band figure on this path
    assert (r["q_eval"], r["n_q"], r["use_ibz"]) == (8, 8, False) and r["probes"] == (3, 1)
    assert out.rows.shape == rows0.shape and t._is_closed(out.rows, out.lattice)
    assert r["j_end"] < 0.5 * r["j_start"] and r["evals"] >= r["iterates"] > 5

    # the kernel on the stage's own problem (the sketched band axis is the original bands reordered; every q)
    q_key = (False, tuple(range(8)))
    problem = ctx.by_q_key[q_key][4]
    exact = ctx.exact_by_q_key[q_key]
    assert (problem.left, problem.right, problem.n_occ) == ((0, 6), (6, 13), 10) and problem.sym_group is None
    assert (exact.left, exact.right, exact.n_occ) == ((0, 4), (4, 8), 8)    # 4 judged left bands, 4 occupied right
    assert isinstance(exact.couplings, np.ndarray) and exact.couplings.shape == (8, 4, 8, 4, 4)
    host = problem._replace(couplings=np.asarray(problem.couplings))
    one = t._mesh((1, 1))
    lattice = np.asarray(out.lattice)
    start = value_and_grad(host, rows0 * (lattice // np.asarray(t.BOX)), out.lattice, mesh=one,
                           use_nufft_psi=False, ibz=False)
    end = value_and_grad(host, out.rows, out.lattice, mesh=one, use_nufft_psi=False, ibz=False)
    np.testing.assert_allclose([r["j_start"], r["j_end"], r["j_v_end"], r["j_x_end"]],
                               [start.value, end.value, end.j_v, end.j_x], rtol=1e-10)
    near = near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel)
    assert near.tolist() == [False, False, True, True, True, True]
    assert ctx.left_rel == t.LEFT and ctx.n_occ_rel == t.N_OCC              # the context keeps the original axis
    want = exchange_score(end.band_caps, near, q_weight_sum=8.0)            # the kernel's sums of all six left bands
    for mine, theirs in (("x_near", "near_rms"), ("x_near_max", "near_max"), ("x_near_kmean", "near_kmean"),
                         ("x_near_resid", "near_resid"), ("x_near_sx", "near_sx")):
        assert abs(r[mine] - want[theirs]) <= 1e-8 * abs(want[theirs]), mine
    np.testing.assert_allclose(r["x_signed"], want["signed"][:, near], rtol=1e-8,
                               atol=1e-8 * np.abs(want["signed"]).max())

    # the context releases the device tables of the face step
    assert refine_face._STATE.get("sources")
    ctx.release()
    assert ctx.face is None and not refine_face._STATE and not ctx.by_q_key and not ctx.exact_by_q_key

    # each process its own k (a file that needs unfolding): the same bands, the same descent
    again, _, wfn_b, lines_b = _run(args, full=False, context=False, energy_scale=40.0)
    assert {c[0] for c in wfn_b.calls} == {"local"} and sorted(c[3][0] for c in wfn_b.calls) == list(range(8))
    assert "read as each process the window of its own k" in "\n".join(lines_b)
    np.testing.assert_allclose([again.receipt["j_start"], again.receipt["j_end"], again.receipt["x_near"]],
                               [r["j_start"], r["j_end"], r["x_near"]], rtol=1e-9)
    np.testing.assert_array_equal(again.rows, out.rows)


def test_face_stage_on_a_sketch_and_the_stop_rule():
    import test_centroid_coulomb_refine as t
    from centroid.refine_face import exchange_sums_face
    from centroid.refine_stage import exchange_score, near_gap_bands
    args = _args(refine_sketch="3,2,2", seed=1)
    out, ctx, wfn, lines = _run(args)
    r = out.receipt
    text = "\n".join(lines)
    assert "blocks of 6, 4 and 3 bands as 3, 2 and 2 (random combinations/random combinations/random combinations; " \
           "sizes 3,2,2 from --refine-sketch); 7 bands in the descent" in text
    assert (r["sketch"], r["sketch_bands"], r["exact_bands"]) == ((3, 2, 2), 7, 10)   # 6 judged + 4 occupied
    assert r["j_end"] < r["j_start"] and t._is_closed(out.rows, out.lattice)
    # the estimate is that of the exact pairs with the sketched fit, at the rows written
    q_key = (False, tuple(range(8)))
    problem, exact = ctx.by_q_key[q_key][4], ctx.exact_by_q_key[q_key]
    assert (problem.left, problem.right, problem.n_occ) == ((0, 3), (3, 7), 5)
    assert np.shape(problem.couplings) == (8, 4, 8, 3, 4) and np.shape(exact.couplings) == (8, 4, 8, 6, 4)
    got = exchange_sums_face(problem, exact, out.rows, out.lattice, mesh=t._mesh((2, 2)))
    assert got.band_caps.shape == (8, 6, 3) and abs(got.value - r["j_end"]) < 1e-12 * r["j_end"]
    assert near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel).all()   # here every left band is near the gap
    want = exchange_score(got.band_caps, None, q_weight_sum=8.0)
    assert abs(r["x_near"] - want["near_rms"]) <= 1e-10 * want["near_rms"] and r["x_near"] > 0.0
    assert r["x_signed"].shape == (8, 6)
    # the exact pairs' "|c|^2" column does not depend on the sketch or the points: the exact exchange of the probes
    ex_host = np.asarray(exact.couplings)
    np.testing.assert_allclose(got.band_caps[..., 0], np.sum(np.abs(ex_host) ** 2, axis=(0, 1, 4)), rtol=1e-12)
    ctx.release()

    # --refine-stop-at: an estimate at every evaluation; a bar far above it ends the descent at the first iterate
    stopped, _, _, lines_s = _run(_args(refine_sketch="3,2,2", seed=1, refine_stop_at=1e6), context=False)
    assert stopped.receipt["stop"] == "tolerance" and stopped.receipt["iterates"] == 1
    assert "the estimate on the exact pairs at every evaluation" in "\n".join(lines_s)
    assert stopped.receipt["x_near"] <= 1e6 * 5.0
    # the rule sizes the sketch when the flag is not given (K = 32: every block of this crystal stays exact)
    ruled, _, _, lines_r = _run(_args(), context=False)
    assert ruled.receipt["sketch"] == (32, 32, 64) and "sizes 32,32,64 by the rule" in "\n".join(lines_r)


def test_face_options_and_its_memory_gate(monkeypatch):
    import test_centroid_coulomb_refine as t
    from centroid import refine_stage
    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh)
    windows = (t.LEFT, t.RIGHT)
    # options of the face step refuse without it; a malformed sketch, an unknown step or route refuse by name
    for bad in (_args(refine_step="kernel", refine_sketch="3,2,2"),
                _args(refine_step="kernel", refine_face_route="mesh"),
                _args(refine_sketch="3,2"), _args(refine_step="tiles"), _args(refine_face_route="rows")):
        with pytest.raises(ValueError, match="GATE refine_options"):
            refine_stage.preflight(bad, wfn, _deck(), windows)
        with pytest.raises(ValueError, match="GATE refine_options"):       # under --refine auto as well: no silent skip
            refine_stage.refine_policy(bad, wfn, _deck(), windows, t.BOX, (None, None), 25, mesh, strict=False)
    refine_stage.preflight(_args(refine_sketch="3,2,2"), wfn, _deck(), windows)
    refine_stage.preflight(_args(refine_step="kernel"), wfn, _deck(), windows)
    assert refine_stage.refine_step(SimpleNamespace()) == "kernel" and refine_stage.refine_step(_args()) == "face"
    with pytest.raises(ValueError, match="GATE refine_options.*n_points"):
        refine_stage.prepare_refine_context(_args(), wfn, wfn.symmetry(), t.BOX, group=(None, None), windows=windows,
                                            deck=_deck(), mesh=mesh, log=SimpleNamespace(info=lambda s: None))

    # the gate: the face step is judged by its own estimate, the kernel's is not consulted
    def never(**kw):
        raise AssertionError("the kernel's estimate judged the face step")
    monkeypatch.setattr(refine_stage, "device_bytes_estimate", never)
    monkeypatch.setattr(refine_stage, "_device_limit", lambda deck: 80e9)
    call = lambda n, strict=False: refine_stage.refine_policy(_args(), wfn, _deck(), windows, t.BOX, (None, None), n,
                                                              mesh, strict=strict)
    assert call(25) == (True, None)
    ok, why = call(200000)
    assert not ok and "GB per card for 200000 points on 8 k with the face step (80 GB available)" in why
    with pytest.raises(ValueError, match="GATE refine_memory"):
        call(200000, strict=True)


def test_refine_step_flags():
    try:
        from centroid import kmeans_cli
    except Exception as err:
        if type(err).__name__ != "JaxSupportError":            # only the runtime's refusal of this interpreter's JAX
            raise
        pytest.skip("kmeans_cli starts the runtime, which refuses this JAX")
    p = kmeans_cli.build_parser()
    args = p.parse_args(["16"])
    assert (args.refine_step, args.refine_sketch, args.refine_face_route) == ("kernel", None, "auto")
    args = p.parse_args(["16", "--refine-step", "face", "--refine-sketch", "32,32,64", "--refine-face-route", "owners"])
    assert (args.refine_step, args.refine_sketch, args.refine_face_route) == ("face", "32,32,64", "owners")
    for bad in (["--refine-step", "tiles"], ["--refine-face-route", "rows"], ["--refine-q", "3"], ["--refine-face"]):
        with pytest.raises(SystemExit):
            p.parse_args(["16"] + bad)
