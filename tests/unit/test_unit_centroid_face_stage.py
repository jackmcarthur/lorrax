"""The refinement stage on the face step (``kmeans_cli --refine coulomb``; ``--refine-step face`` is the default), end
to end.

``refine_stage.prepare_refine_context`` and ``refine_selection`` run here on the synthetic crystal of
``tests/unit/test_unit_centroid_refine.py`` (8 k, 7 bands, C4v, an orbit-closed start of 25 points) behind a stand-in
for the wavefunction loader, on an emulated 2 x 2 mesh in one process: the sketch, the intake (band-sharded chunks,
or each process its own k), the two probe sets (the descent's on the sketched pairs; independent validation
probes on the sketched pairs and on the exact near-gap pairs), the host L-BFGS on
``refine_face.value_and_grad_face``, the estimate (``refine_face.exchange_sums_face``), the receipt and the log.

(a) With every block exact the stage's numbers are the kernel's: J at the start and at the result and ``J_v`` on
    the descent's probes (``refine_objective.value_and_grad`` on the stage's own couplings, every q, no symmetry
    reduction); the exchange-error estimate is the kernel's for the VALIDATION probes at the rows written,
    restricted to the left bands near the gap, which is also the dense referee's exchange error of the fit for
    those couplings; it is not the in-sample figure.  Both intakes give the same descent.
(b) On a real sketch the descent lowers J and the estimate is that of the exact pairs under the sketched fit of
    the validation probes; ``--refine-stop-at`` makes the estimate at every 5th accepted iterate and ends the
    descent there when it is met; the checks do not move a descent they do not end.
(c) An evaluation of the descent never reads the exact bands; an estimate reads every k once.
(d) The options that belong to the face step refuse without it; the memory gate of the face step is its own;
    the descent's probes default to 4 on the face step and to the kernel's adaptive count on the kernel.
(e) The flags: the face step is the default of the parser and of arguments that carry no ``refine_step``;
    ``--refine-step kernel`` selects the kernel; the rows of the driver say which probes an estimate was made with.
(f) The bands kept from the weight sweep (``keep_face_bands``, the sweep's calls on its mixer, ``kept=`` of the
    context) are the intake's; the context and the stage then read nothing from the file.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest



class _Loader:
    """The calls of ``WfnLoader`` the stage makes, over the synthetic crystal.  ``full``: every full-zone k is a
    raw row of the file (read band-sharded); otherwise the file is "symmetry-reduced" and only
    ``load_process_local`` of one full-zone k serves."""

    def __init__(self, mesh, full=True, energy_scale=1.0):
        from tests.unit import test_unit_centroid_refine as t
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
    from tests.unit import test_unit_centroid_refine as t
    return dict(sys_dim=3, bare_coulomb_cutoff=None, mc_average_vcoul_body=False, vhead=t.V_HEAD * 7.8,
                whead_0freq=1.0, use_bgw_vcoul=False, mc_average_placement="off", bgw_metal_q0_treatment="exact",
                head_minibz_average=False)


def _args(**over):
    base = dict(density_mode="scalar", seed=0, refine_iterations=200, refine_probes=4, refine_step="face",
                refine_sketch=None, refine_face_route="auto", refine_stop_at=0.0, tolerance=5.0)
    base.update(over)
    return SimpleNamespace(**base)


def _weight_sweep(wfn, sink, *, k_chunk=4, band_chunk=3):
    """The calls the weight sweep of the sampling stage makes on its ``band_sink``: per k chunk of raw rows
    ``begin``, one ``add`` per band chunk it loads (band-sharded, every band of the file), ``end``."""
    from common.wfn_layout import band_sphere_spec
    from wfn_loader import IBZRows
    for c0 in range(0, wfn.nkpts, k_chunk):
        rows = tuple(range(c0, min(c0 + k_chunk, wfn.nkpts)))
        sink.begin(rows)
        for lo in range(0, wfn.nbands, band_chunk):
            hi = min(lo + band_chunk, wfn.nbands)
            sink.add(lo, hi, wfn.load(bands=(lo, hi), k=IBZRows(rows), sharding=band_sphere_spec()))
        sink.end()


def _run(args, *, full=True, context=True, energy_scale=1.0, sweep=False, deck=None):
    """The stage on the orbit-closed 25-point start: ``(result, context or None, loader, log lines)``.

    ``sweep``: as ``kmeans_cli`` does on the face step, ask ``keep_face_bands`` before the weight sweep, let
    the sweep feed the mixer, and hand the kept bands to the context (``loader.calls`` then ends with the
    marker ``("context",)`` followed by whatever the context preparation and the stage still read)."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_stage
    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh, full=full, energy_scale=energy_scale)
    sym = wfn.symmetry()
    W, w = t._group()
    rows0, _ = t._orbits(t.REPS_BOX, t.BOX)
    lines = []
    log = SimpleNamespace(info=lines.append)
    deck = _deck() if deck is None else deck
    kw = dict(group=(W, w), windows=(t.LEFT, t.RIGHT), deck=deck, mesh=mesh, log=log)
    if sweep:
        kept = refine_stage.keep_face_bands(args, wfn, sym, mesh, windows=(t.LEFT, t.RIGHT), deck=deck)
        if kept is not None:
            _weight_sweep(wfn, kept.mixer)
        wfn.calls.append(("context",))
        kw["kept"] = kept
    ctx = (refine_stage.prepare_refine_context(args, wfn, sym, t.BOX, n_points=len(rows0), **kw)
           if context else None)
    kw.pop("kept", None)
    out = refine_stage.refine_selection(args, wfn, sym, rows0, t.BOX, accept_cap=True, context=ctx, **kw)
    return out, ctx, wfn, lines


def test_face_stage_with_exact_blocks_is_the_kernel_at_its_result():
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face
    from centroid.refine_objective import value_and_grad
    from centroid.refine_stage import exchange_score, near_gap_bands
    args = _args(refine_sketch="0,0,0")
    out, ctx, wfn, lines = _run(args, energy_scale=40.0)                    # 4 of the 6 left bands are near the gap
    r = out.receipt
    rows0, _ = t._orbits(t.REPS_BOX, t.BOX)

    # what ran, as the log says it
    text = "\n".join(lines)
    assert [line.split(":")[0] for line in lines] == [
        "  [refine] band sketch", "  [refine] orbitals at the points", "  [refine] factorization",
        "  [refine] face step",
        f"  [refine] J {r['j_start']:.6e} -> {r['j_end']:.6e} in {r['evals']} evaluations ({r['iterates']} iterates, "
        "stopped by", "  [refine] exchange error by 8 validation probes (not the descent's)"]
    assert "blocks of 6, 4 and 3 bands as 6, 4 and 3 (exact/exact/exact; sizes 0,0,0 from --refine-sketch)" in text
    assert "13 bands in the descent, 13.4 pairs per point, every k and q with unit weight" in text   # 8 x 6 x 7 / 25
    assert "every k and q with unit weight, no symmetry reduction; the estimate on the 4 left bands within 10 eV " \
           "of the gap x 4 occupied right bands, exact" in text
    assert "over k and the 4 left bands within 10 eV of the gap" in text and "near-gap bands only" in text
    assert "over all" not in lines[-1] and "of this fit on the validation probes" in lines[-1]
    assert "read as band-sharded chunks of the file, mixed on the devices" in text
    assert "orbitals at the points: plane-wave sum at every evaluation, sharded over k (at most 20 plane waves" in text
    assert ("  [refine] factorization: by the q owners, one Cholesky and two solves per q: a pair Gram with its "
            "factor and working copies fits an owner") in text
    assert "factorization by the q owners; the estimate once, at the result: 1 in" in text
    assert "q 8/8 (full grid)" in text and "probes 3+1 on" in text
    assert {c[0] for c in wfn.calls} == {"load"} and all(c[1:3] == (0, 7) for c in wfn.calls)
    assert (r["step"], r["sketch"], r["sketch_bands"], r["exact_bands"]) == ("face", (0, 0, 0), 13, 8)
    assert r["x_bands"].tolist() == [2, 3, 4, 5] and r["x_near_bands"] == 4 and r["x_signed"].shape == (8, 4)
    assert np.isnan(r["x_all"])                                             # no all-band figure on this path
    assert (r["q_eval"], r["n_q"], r["use_ibz"]) == (8, 8, False)
    assert r["probes"] == (3, 1) and r["validation_probes"] == (7, 1) and r["estimates"] == 1
    assert out.rows.shape == rows0.shape and t._is_closed(out.rows, out.lattice)
    assert r["j_end"] < 0.5 * r["j_start"] and r["evals"] >= r["iterates"] > 5

    # the stage's own problems (the sketched band axis is the original bands reordered; every q)
    q_key = (False, tuple(range(8)))
    problem = ctx.by_q_key[q_key][4]
    validation, exact = ctx.validation_by_q_key[q_key]
    assert (problem.left, problem.right, problem.n_occ) == ((0, 6), (6, 13), 10) and problem.sym_group is None
    assert (exact.left, exact.right, exact.n_occ) == ((0, 4), (4, 8), 8)    # 4 judged left bands, 4 occupied right
    c_descent, c_val = np.asarray(problem.couplings), np.asarray(validation.couplings)
    assert c_descent.shape == (8, 4, 8, 6, 7) and c_val.shape == (8, 8, 8, 6, 7)
    assert isinstance(exact.couplings, np.ndarray) and exact.couplings.shape == (8, 8, 8, 4, 4)
    # two probe sets: the head probe is carried exactly in both, the random ones are other draws
    np.testing.assert_allclose(c_val[:, 0], c_descent[:, 0], rtol=1e-10, atol=1e-12 * np.abs(c_val).max())
    assert np.abs(c_val[:, 1:4] - c_descent[:, 1:4]).max() > 1e-3 * np.abs(c_descent).max()
    # ... and the exact pairs carry the validation probes: judged left bands x occupied right bands
    np.testing.assert_allclose(exact.couplings, c_val[:, :, :, 2:6, :4], rtol=1e-10, atol=1e-12 * np.abs(c_val).max())

    # J is the kernel's on the descent's probes
    one = t._mesh((1, 1))
    lattice = np.asarray(out.lattice)
    host = problem._replace(couplings=c_descent)
    start = value_and_grad(host, rows0 * (lattice // np.asarray(t.BOX)), out.lattice, mesh=one,
                           use_ub=False, use_kconv=False, ibz=False)
    end = value_and_grad(host, out.rows, out.lattice, mesh=one, use_ub=False, use_kconv=False, ibz=False)
    np.testing.assert_allclose([r["j_start"], r["j_end"], r["j_v_end"], r["j_x_end"]],
                               [start.value, end.value, end.j_v, end.j_x], rtol=1e-10)
    # the estimate is the kernel's for the VALIDATION probes at the rows written, on the near-gap bands ...
    near = near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel)
    assert near.tolist() == [False, False, True, True, True, True]
    assert ctx.left_rel == t.LEFT and ctx.n_occ_rel == t.N_OCC              # the context keeps the original axis
    end_val = value_and_grad(validation._replace(couplings=c_val), out.rows, out.lattice, mesh=one,
                             use_ub=False, use_kconv=False, ibz=False)
    want = exchange_score(end_val.band_caps, near, q_weight_sum=8.0)
    for mine, theirs in (("x_near", "near_rms"), ("x_near_max", "near_max"), ("x_near_kmean", "near_kmean"),
                         ("x_near_resid", "near_resid"), ("x_near_sx", "near_sx")):
        assert abs(r[mine] - want[theirs]) <= 1e-8 * abs(want[theirs]), mine
    np.testing.assert_allclose(r["x_signed"], want["signed"][:, near], rtol=1e-8,
                               atol=1e-8 * np.abs(want["signed"]).max())
    np.testing.assert_allclose([r["j_v_validation"], r["j_x_validation"]], [end_val.j_v, end_val.j_x], rtol=1e-10)
    # ... which is the dense referee's exchange error of the fit for those couplings (projector by dense algebra)
    dense = t.band_referee(out.rows / lattice, couplings=c_val)[:, near]
    brute = exchange_score(dense, None, q_weight_sum=8.0)
    assert abs(r["x_near"] - brute["near_rms"]) <= 1e-7 * brute["near_rms"]
    np.testing.assert_allclose(r["x_signed"], 1e3 * 13.605693122994 / 8.0 * (dense[..., 1] - dense[..., 0]),
                               rtol=1e-7, atol=1e-7 * np.abs(brute["signed"]).max())
    # ... and not the in-sample figure of the probes the points were moved on
    in_sample = exchange_score(end.band_caps, near, q_weight_sum=8.0)
    assert abs(r["x_near"] - in_sample["near_rms"]) > 1e-3 * in_sample["near_rms"]

    # the context releases the device tables of the face step
    assert refine_face._STATE.get("sources")
    ctx.release()
    assert ctx.face is None and not refine_face._STATE and not ctx.by_q_key and not ctx.validation_by_q_key

    # each process its own k (a file that needs unfolding): the same bands, the same descent
    again, _, wfn_b, lines_b = _run(args, full=False, context=False, energy_scale=40.0)
    assert {c[0] for c in wfn_b.calls} == {"local"} and sorted(c[3][0] for c in wfn_b.calls) == list(range(8))
    assert "read as each process the window of its own k" in "\n".join(lines_b)
    np.testing.assert_allclose([again.receipt["j_start"], again.receipt["j_end"], again.receipt["x_near"]],
                               [r["j_start"], r["j_end"], r["x_near"]], rtol=1e-9)
    np.testing.assert_array_equal(again.rows, out.rows)


def test_face_stage_on_a_sketch_and_the_stop_rule(monkeypatch):
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_stage
    from centroid.refine_face import exchange_sums_face
    from centroid.refine_stage import STOP_CHECK_EVERY, exchange_score, near_gap_bands
    args = _args(refine_sketch="3,2,2", seed=1)
    out, ctx, wfn, lines = _run(args)
    r = out.receipt
    text = "\n".join(lines)
    assert "blocks of 6, 4 and 3 bands as 3, 2 and 2 (random combinations/random combinations/random combinations; " \
           "sizes 3,2,2 from --refine-sketch); 7 bands in the descent" in text
    assert (r["sketch"], r["sketch_bands"], r["exact_bands"]) == ((3, 2, 2), 7, 10)   # 6 judged + 4 occupied
    assert r["j_end"] < r["j_start"] and t._is_closed(out.rows, out.lattice)
    # the estimate is that of the exact pairs with the sketched fit of the validation probes, at the rows written
    q_key = (False, tuple(range(8)))
    problem = ctx.by_q_key[q_key][4]
    validation, exact = ctx.validation_by_q_key[q_key]
    assert (problem.left, problem.right, problem.n_occ) == ((0, 3), (3, 7), 5)
    assert np.shape(problem.couplings) == (8, 4, 8, 3, 4) and np.shape(validation.couplings) == (8, 8, 8, 3, 4)
    assert np.shape(exact.couplings) == (8, 8, 8, 6, 4)
    got = exchange_sums_face(validation, exact, out.rows, out.lattice, mesh=t._mesh((2, 2)))
    assert got.band_caps.shape == (8, 6, 3)
    assert abs(got.j_v - r["j_v_validation"]) < 1e-12 and abs(got.j_x - r["j_x_validation"]) < 1e-12
    assert near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel).all()   # here every left band is near the gap
    want = exchange_score(got.band_caps, None, q_weight_sum=8.0)
    assert abs(r["x_near"] - want["near_rms"]) <= 1e-10 * want["near_rms"] and r["x_near"] > 0.0
    assert r["x_signed"].shape == (8, 6) and r["estimates"] == 1
    # the exact pairs' "|c|^2" column does not depend on the sketch or the points: the exact exchange of the probes
    np.testing.assert_allclose(got.band_caps[..., 0], np.sum(np.abs(exact.couplings) ** 2, axis=(0, 1, 4)), rtol=1e-12)
    ctx.release()

    # --refine-stop-at: the estimate at every 5th accepted iterate; a bar far above it ends the descent there,
    # and the estimate of the result is that one
    assert STOP_CHECK_EVERY == 5
    stopped, _, _, lines_s = _run(_args(refine_sketch="3,2,2", seed=1, refine_stop_at=1e6), context=False)
    assert stopped.receipt["stop"] == "tolerance" and stopped.receipt["iterates"] == 5
    assert stopped.receipt["estimates"] == 1
    assert "the estimate at every 5th accepted iterate and at the result: 1 in" in "\n".join(lines_s)
    assert stopped.receipt["x_near"] <= 1e6 * 5.0
    # a bar never met: the descent runs to its rule, with an estimate at iterates 5, 10, ... and one at the result
    free, _, _, _ = _run(_args(refine_sketch="3,2,2", seed=1, refine_stop_at=1e-9), context=False)
    n_it = free.receipt["iterates"]
    assert free.receipt["stop"] != "tolerance" and n_it > 5
    assert free.receipt["estimates"] == n_it // 5 + (1 if n_it % 5 else 0)
    np.testing.assert_array_equal(free.rows, out.rows)                      # the checks do not move the descent
    assert abs(free.receipt["x_near"] - r["x_near"]) <= 1e-9 * r["x_near"]
    # the rule sizes the sketch when the flag is not given (K = 32: every block of this crystal stays exact)
    ruled, _, _, lines_r = _run(_args(), context=False)
    assert ruled.receipt["sketch"] == (32, 32, 64) and "sizes 32,32,64 by the rule)" in "\n".join(lines_r)
    # ... through the memory estimate when the card's limit is known (K = 32 is the smallest: nothing to lower)
    monkeypatch.setattr(refine_stage, "_device_limit", lambda deck: 80e9)
    carded, _, _, lines_c = _run(_args(), context=False)
    assert carded.receipt["sketch"] == (32, 32, 64) and "sizes 32,32,64 by the rule)" in "\n".join(lines_c)
    np.testing.assert_array_equal(carded.rows, ruled.rows)


def test_descent_evaluations_never_read_the_exact_bands(monkeypatch):
    """The exact bands are read when the validation probes are projected and when an estimate is made; an
    evaluation of the descent (``refine_face.value_and_grad_face``) must not touch them."""
    from centroid import refine_face, refine_stage
    state = dict(plain=False, plain_calls=0, estimates=0, exact_reads=0)
    real_bands, real_plain, real_sums = (refine_stage.face_bands, refine_face.value_and_grad_face,
                                         refine_face.exchange_sums_face)

    def guarded_bands(*a, **kw):
        bands = real_bands(*a, **kw)
        inner = bands.read_exact

        def read_exact(k):
            assert not state["plain"], "an evaluation of the descent read the exact bands"
            state["exact_reads"] += 1
            return inner(k)
        bands.read_exact = read_exact
        return bands

    def plain(*a, **kw):
        state["plain"], state["plain_calls"] = True, state["plain_calls"] + 1
        try:
            return real_plain(*a, **kw)
        finally:
            state["plain"] = False

    def sums(*a, **kw):
        state["estimates"] += 1
        before = state["exact_reads"]
        out = real_sums(*a, **kw)
        assert state["exact_reads"] - before == 8                           # every k once per estimate
        return out
    monkeypatch.setattr(refine_stage, "face_bands", guarded_bands)
    monkeypatch.setattr(refine_face, "value_and_grad_face", plain)
    monkeypatch.setattr(refine_face, "exchange_sums_face", sums)
    refine_face.release()                                                   # tables of earlier runs in this process
    out, ctx, _, _ = _run(_args(refine_sketch="3,2,2", seed=1))
    assert state["plain_calls"] == out.receipt["evals"] > 5 and state["estimates"] == 1
    assert state["exact_reads"] > 8                                         # the projection, then the estimate
    # nothing of the exact bands is in the step's device tables
    assert [src["reader"] for src in refine_face._STATE["sources"].values()] == [ctx.face.read_sketch]
    assert set(refine_face._STATE) <= {"sources", "q_tables", "last_route"}
    ctx.release()


def test_bands_kept_from_the_weight_sweep_serve_the_stage():
    """The stage as ``kmeans_cli`` drives it on the face step: ``keep_face_bands`` before the weight sweep, the
    sweep's band chunks shown to the mixer, the kept bands handed to ``prepare_refine_context``.  The context
    preparation and the stage then read nothing from the file, the bands are those of the intake, and the
    descent is the same."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face, refine_stage
    refine_face.release()
    for sketch, seed in (("3,2,2", 1), (None, 0)):
        args = _args(refine_sketch=sketch, seed=seed)
        read, ctx, wfn_r, lines_r = _run(args)
        bands = [(ctx.face.read_sketch(k).copy(), ctx.face.read_exact(k).copy()) for k in range(8)]
        ctx.release()
        assert {c[0] for c in wfn_r.calls} == {"load"}                      # the intake's own read of the file
        assert "read as band-sharded chunks of the file, mixed on the devices" in "\n".join(lines_r)

        kept, ctx, wfn_k, lines_k = _run(args, sweep=True)
        mark = wfn_k.calls.index(("context",))
        assert mark > 0 and all(c[0] == "load" for c in wfn_k.calls[:mark])  # the sweep's loads ...
        assert wfn_k.calls[mark + 1:] == []                                 # ... and nothing after them
        text = "\n".join(lines_k)
        named = "3,2,2" if sketch else "64,64,128"                          # sizes on the command line, or K = 64
        assert f"read as the bands the weight sweep kept (its band-sharded chunks, mixed on the devices there " \
               f"with sketch {named} in about" in text and "the file is not read again)" in text
        for k in range(8):
            np.testing.assert_allclose(ctx.face.read_sketch(k), bands[k][0], rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(ctx.face.read_exact(k), bands[k][1], rtol=1e-12, atol=1e-13)
        np.testing.assert_array_equal(kept.rows, read.rows)
        for name in ("j_start", "j_end", "x_near", "j_v_validation"):
            assert abs(kept.receipt[name] - read.receipt[name]) <= 1e-9 * abs(read.receipt[name]), name
        assert kept.receipt["sketch"] == read.receipt["sketch"] and kept.receipt["evals"] == read.receipt["evals"]
        ctx.release()
    # a file that needs unfolding: nothing is kept; each process reads the window of its own k, as before
    out, ctx, wfn, lines = _run(_args(refine_sketch="3,2,2", seed=1), full=False, sweep=True)
    assert wfn.calls[0] == ("context",) and {c[0] for c in wfn.calls[1:]} == {"local"}
    assert "read as each process the window of its own k" in "\n".join(lines) and "weight sweep" not in "\n".join(lines)
    ctx.release()
    # the kernel step keeps nothing and asks nothing of the file or the devices
    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh)
    assert refine_stage.keep_face_bands(_args(refine_step="kernel"), wfn, wfn.symmetry(), mesh,
                                        windows=(t.LEFT, t.RIGHT), deck=_deck()) is None and not wfn.calls


def test_the_input_files_memory_key_moves_the_step():
    """``memory_per_device_gb`` of the GW input file is the card of the step as it is the card of the estimate:
    with a card on which the Gram tiles of every k do not fit beside the stack (26 padded points on the 2 x 2
    mesh: 70304 bytes against 0.6 of the card) the tiles are rebuilt per q, on every process alike, and the
    descent is the one of the roomy card to round-off."""
    from centroid import refine_face
    args = _args(refine_sketch="3,2,2", seed=1)
    refine_face.release()
    roomy, ctx, _, lines = _run(args)
    assert ctx.card_bytes > 1e9 and refine_face._STATE["last_route"] == ("owners", False)
    assert not any("Gram tiles rebuilt per q" in line for line in lines)
    ctx.release()
    tight, ctx, _, lines = _run(args, deck=dict(_deck(), memory_per_device_gb=1.0e-4))
    assert ctx.card_bytes == 1.0e5 and refine_face._STATE["last_route"] == ("owners", True)
    assert any("factorization by the q owners; Gram tiles rebuilt per q" in line for line in lines)
    np.testing.assert_array_equal(tight.rows, roomy.rows)
    assert abs(tight.receipt["j_end"] - roomy.receipt["j_end"]) <= 1e-9 * roomy.receipt["j_end"]
    ctx.release()


def test_the_stage_on_the_whole_mesh_route(monkeypatch):
    """``--refine-face-route mesh`` and ``auto`` on a card that holds no whole matrix: the descent of the q
    owners (the same rows, J to round-off), the log naming the route, its solver and its q groups.  The solver
    is the stand-in of ``tests/unit/test_unit_centroid_face_step.py`` (this build has no distributed LU solve);
    without it the route refuses by name before a band is read, under ``--refine auto`` as well."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_face, refine_stage
    args = _args(refine_sketch="3,2,2", seed=1)
    refine_face.release()
    owners, ctx, _, lines = _run(args)
    assert any(line.startswith("  [refine] factorization: by the q owners, one Cholesky and two solves per q")
               for line in lines)
    ctx.release()
    # this build: no distributed LU solve.  The named route refuses; the policy refuses it under auto too
    with pytest.raises(ValueError, match="GATE refine_face_route.*does not resolve on this mesh"):
        _run(_args(refine_sketch="3,2,2", seed=1, refine_face_route="mesh"))
    mesh = t._mesh((2, 2))
    wfn = _Loader(mesh)
    for strict in (False, True):
        with pytest.raises(ValueError, match="GATE refine_face_route.*--refine-face-route mesh"):
            refine_stage.refine_policy(_args(refine_face_route="mesh"), wfn, _deck(), (t.LEFT, t.RIGHT), t.BOX,
                                       (None, None), 25, mesh, strict=strict)
    # 26 padded points on the 2 x 2 mesh: four matrices are 43264 bytes; a card of 60000 holds them not, and
    # nothing is read from the file before the refusal
    tight = dict(_deck(), memory_per_device_gb=6.0e-5)
    wfn = _Loader(mesh)
    with pytest.raises(ValueError, match="GATE refine_face_route.*the q owners are the only route here"):
        refine_stage.prepare_refine_context(args, wfn, wfn.symmetry(), t.BOX, n_points=25, group=t._group(),
                                            windows=(t.LEFT, t.RIGHT), deck=tight, mesh=mesh,
                                            log=SimpleNamespace(info=lambda s: None))
    assert not wfn.calls
    # with the stand-in solver: the route named, every q together
    monkeypatch.setattr(refine_face, "MESH_SOLVER", "native2d")
    named, ctx, _, lines = _run(_args(refine_sketch="3,2,2", seed=1, refine_face_route="mesh"))
    text = "\n".join(lines)
    assert ("  [refine] factorization: by the whole mesh, two LU solves per q (distrib_la solve_lu: native2d) "
            "(--refine-face-route mesh); 8 q in 1 group of at most 8") in text
    assert "factorization by the whole mesh (two LU solves per q by native2d, the q in 1 group); the estimate" in text
    assert refine_face._STATE["last_route"][0] == "mesh"
    np.testing.assert_array_equal(named.rows, owners.rows)
    for name in ("j_start", "j_end", "x_near", "j_v_validation"):
        assert abs(named.receipt[name] - owners.receipt[name]) <= 1e-9 * abs(owners.receipt[name]), name
    assert named.receipt["evals"] == owners.receipt["evals"]
    ctx.release()
    # auto on the tight card: the whole mesh, three q at a time (30000 bytes of faces, 8112 per q)
    auto, ctx, _, lines = _run(args, deck=tight)
    text = "\n".join(lines)
    assert ("by the whole mesh, two LU solves per q (distrib_la solve_lu: native2d): a pair Gram with its working "
            "copies does not fit a q owner; 8 q in 3 groups of at most 3") in text
    assert "factorization by the whole mesh (two LU solves per q by native2d, the q in 3 groups)" in text
    np.testing.assert_array_equal(auto.rows, owners.rows)
    assert abs(auto.receipt["j_end"] - owners.receipt["j_end"]) <= 1e-9 * owners.receipt["j_end"]
    assert abs(auto.receipt["x_near"] - owners.receipt["x_near"]) <= 1e-8 * owners.receipt["x_near"]
    ctx.release()


def test_face_options_and_its_memory_gate(monkeypatch):
    from tests.unit import test_unit_centroid_refine as t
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
    # the face step is the default, also for arguments that carry no refine_step; the kernel is named
    assert refine_stage.refine_step(SimpleNamespace()) == "face" and refine_stage.refine_step(_args()) == "face"
    assert refine_stage.refine_step(SimpleNamespace(refine_step=None)) == "face"
    assert refine_stage.refine_step(SimpleNamespace(refine_step="kernel")) == "kernel"
    # the descent's probes on the face step: --refine-probes when given (the parser's default is None), else 4;
    # the kernel step keeps its own adaptive count, which the face step does not touch
    count = lambda **kw: refine_stage.probe_count(SimpleNamespace(refine_step="face", **kw))
    assert (refine_stage.FACE_PROBES, refine_stage.VALIDATION_PROBES) == (4, 8)
    assert count() == 4 and count(refine_probes=None) == 4
    assert count(refine_probes=16) == 16 and count(refine_probes=6) == 6
    assert refine_stage.resolve_refine_probes(None, 8) == 8 and refine_stage.resolve_refine_probes(None, 4) == 16
    with pytest.raises(ValueError, match="GATE refine_options"):            # one probe: no random probe
        refine_stage.preflight(_args(refine_probes=1), wfn, _deck(), windows)
    with pytest.raises(ValueError, match="GATE refine_options.*n_points"):
        refine_stage.prepare_refine_context(_args(), wfn, wfn.symmetry(), t.BOX, group=(None, None), windows=windows,
                                            deck=_deck(), mesh=mesh, log=SimpleNamespace(info=lambda s: None))

    # the gate: the face step is judged by its own estimate, the kernel's is not consulted
    def never(**kw):
        raise AssertionError("the kernel's estimate judged the face step")
    monkeypatch.setattr(refine_stage, "device_bytes_estimate", never)
    monkeypatch.setattr(refine_stage, "_device_limit", lambda deck: 80e9)
    call = lambda n, strict=False, **kw: refine_stage.refine_policy(_args(**kw), wfn, _deck(), windows, t.BOX,
                                                                    (None, None), n, mesh, strict=strict)
    assert call(25) == (True, None)
    assert call(24000) == (True, None)          # four matrices of 24000 points (36.9 GB) fit a q owner of 80 GB

    # the refusal by the estimate: what the policy says of the sketch it was made with (the lowering itself is
    # test_face_sketch_is_lowered_until_the_step_fits; this crystal's windows are too narrow to need it)
    def refused(n, sizes, by_rule, holds):
        with monkeypatch.context() as m:
            m.setattr(refine_stage, "face_sketch_sizes", lambda *a, **k: (sizes, by_rule, None, 70e9))
            ok, why = call(n)
            with pytest.raises(ValueError, match="GATE refine_memory.*" + holds):
                call(n, strict=True)
        assert not ok
        return why
    head = "about 70 GB per card for 24000 points on 8 k with the face step (80 GB available) at band sketch "
    owner = "a q owner whole N x N matrices"
    assert refused(24000, (48, 48, 96), True, owner) == head + "48,48,96, the smallest with 1.5 pairs per point"
    assert refused(24000, (32, 32, 64), True, owner) == head + "32,32,64, the smallest of the rule"
    assert refused(24000, (64, 64, 128), False, owner) == head + "64,64,128, from --refine-sketch"
    # 200000 points: no whole matrix fits a card, and this build has no solver for the whole mesh.  The reason
    # names both, and --refine auto writes the unrefined selection
    ok, why = call(200000)
    assert not ok and why.startswith("200000 points on 8 k with the face step (80 GB per card, --refine-face-route "
                                     "auto): a pair Gram of 200000 points with its factor and working copies")
    assert "does not fit half of a q owner's card" in why and why.endswith("the q owners are the only route here")
    with pytest.raises(ValueError, match="GATE refine_memory.*the q owners are the only route here"):
        call(200000, strict=True)
    # with a solver for the whole mesh (the stand-in): 30000 points go to the mesh, three q at a time, and the
    # step is judged by that route's estimate (no whole matrix on a card); 200000 points have no room for one q
    from centroid import refine_face
    monkeypatch.setattr(refine_face, "MESH_SOLVER", "native2d")
    assert refine_face.route_verdict(30000, 8, mesh, "auto", 80e9) == ("mesh", 3, None)
    assert call(30000) == (True, None)
    why = refused(30000, (48, 48, 96), True, "the copies of one q group that the whole-mesh solve needs")
    assert why.endswith("at band sketch 48,48,96, the smallest with 1.5 pairs per point")
    ok, why = call(200000)
    assert not ok and "does not fit 50% of a card" in why


def test_refine_step_flags():
    """The parser (``kmeans_cli`` builds it without starting the runtime): the face step is the default, with
    the rule's sketch, the route chosen by fit, no early stop and its own probe default; ``--refine-step kernel``
    selects the kernel; the face options parse; unknown values and the prototype's ``--refine-q`` do not.  The
    driver's rows name the probes an estimate was made with."""
    from centroid import kmeans_cli
    from centroid.refine_stage import probe_count, refine_step
    p = kmeans_cli.build_parser()
    args = p.parse_args(["16"])
    assert (args.refine_step, args.refine_sketch, args.refine_face_route) == ("face", None, "auto")
    assert args.refine_probes is None and args.refine_stop_at == 0.0 and refine_step(args) == "face"
    assert probe_count(args) == 4
    args = p.parse_args(["16", "--refine-step", "kernel"])
    assert args.refine_step == "kernel" and refine_step(args) == "kernel" and args.refine_stop_at == 0.0
    # the exchange error row and the start rows: validation probes on the face step, the descent's on the kernel
    r = dict(x_near=3.21, x_near_max=7.5, x_near_bands=12)
    face = dict(r, step="face", validation_probes=(7, 1))
    assert kmeans_cli._estimate_source(face) == "8 validation probes"
    assert kmeans_cli._estimate_source(r) == "probe estimate"
    assert kmeans_cli._exchange_text(face, 5.0, 1, 1, True, False) == (
        "3.21 meV rms (max 7.50) over k and the 12 bands within 10 eV of the gap, estimated with 8 validation "
        "probes; 5 meV asked")
    assert kmeans_cli._exchange_text(r, 5.0, 1, 1, True, False) == (
        "3.21 meV rms (max 7.50) over k and the 12 bands within 10 eV of the gap, estimated from the probes; "
        "5 meV asked")
    help_text = p.format_help()
    assert "at the first checked iterate" in " ".join(help_text.split())
    assert "'face' (default)" in " ".join(help_text.split())
    # the TIMING rows of a run whose weight sweep fed the band sink: the feature weight with its two parts
    assert kmeans_cli.BAND_SINK_STAGES == (
        ("wavefunction setup", "setup.wfn_io"),
        ("feature weight", "setup.weight", (("band chunks read", "metric.load"),
                                            ("band sink: the refinement's bands mixed", "metric.band_sink"))))
    assert kmeans_cli.KMEANS_STAGES[0][0] == "WFN & feature weight"
    args = p.parse_args(["16", "--refine-step", "face", "--refine-sketch", "32,32,64", "--refine-face-route", "owners"])
    assert (args.refine_step, args.refine_sketch, args.refine_face_route) == ("face", "32,32,64", "owners")
    assert args.refine_probes is None and probe_count(args) == 4
    args = p.parse_args(["16", "--refine-step", "face", "--refine-probes", "16", "--refine-stop-at", "0.8"])
    assert args.refine_probes == 16 and probe_count(args) == 16 and args.refine_stop_at == 0.8
    for bad in (["--refine-step", "tiles"], ["--refine-face-route", "rows"], ["--refine-q", "3"], ["--refine-face"]):
        with pytest.raises(SystemExit):
            p.parse_args(["16"] + bad)


# ── the memory estimate and the sketch rule of the face step (were in tests/test_centroid_refine_policy.py) ─────────────
def test_face_memory_estimate_against_the_measured_cases():
    """The face step (``--refine-step face``) on CrI3 144/1018, 3 x 3 x 1 k, four 78 GB cards as a 2 x 2 mesh,
    4 probes, orbital grids (56, 56, 192): 6.9 GiB of grids per card for the 128 bands of sketch 32,32,64.
    Device peaks recorded per card: with sketch 32,32,64, 29.2 GB at 8748 points, 53.0 at 13122 and 48.2 at 15309
    (tiles rebuilt per q) (prototype: CRI3_FACE3, CRI3_FACE4); with sketch 64,64,128, 71.2 GB at 8748
    (CRI3_ASM2).  The estimate is within 2 GB of each.  With the rule's K lowered where it has to be, 8748,
    13122 and 15309 points are refined on these cards."""
    from centroid.refine_sketch import default_sketch, fitted_sketch
    from centroid.refine_stage import DEVICE_FRACTION, face_bytes_estimate
    card = 77.7e9                                                              # the device's limit in those runs
    grid = 3 * 56 * 56 * 192 * 2 * 16.0                                        # bytes of one band's grids on a card
    assert abs(128 * grid / 2 ** 30 - 6.9) < 0.05 and abs(256 * grid / 2 ** 30 - 13.8) < 0.05
    kw = dict(n_k=9, n_s=2, n_g=76500, n_q=9, n_probes=4, n_validation=8, n_judged=56, n_occ=130,
              mesh_shape=(2, 2), limit_bytes=card)

    def est(n, k=32, **over):                  # GB per card at K_L = K_O = k, K_V = 2 k: 4 k bands in the descent
        base = dict(kw, sketch=(k, 3 * k), n_sketch=4 * k, orbit_bytes=4 * k * grid)
        return face_bytes_estimate(n_points=n, **dict(base, **over)) / 1e9
    allowed = DEVICE_FRACTION * card / 1e9
    for points, k, measured, mine in ((8748, 32, 29.2, 28.0), (13122, 32, 53.0, 52.5), (15309, 32, 48.2, 49.3),
                                      (8748, 64, 71.2, 70.6)):
        assert abs(est(points, k) - mine) < 0.1 and abs(est(points, k) - measured) < 2.0, (points, k)
    assert est(15309) < est(13122)                                             # the tiles are rebuilt per q there
    # the owners' program goes through the pair values at the points (K^2 N), whatever the probe count
    assert est(8748, 64, n_probes=16) == est(8748, 64) and est(8748, n_probes=16) == est(8748)
    assert est(8748, 64) - est(8748, 32) > 40.0
    # the whole left window judged instead of the 56 near-gap bands: the descent's peak does not move
    assert est(13122, n_judged=144) == est(13122)
    # a small case is the probe projection's block budgets, as in the kernel's estimate
    assert 20.0 < est(200, orbit_bytes=1e8) < 26.0
    # one card (no measurement): it owns every q; the tiles are rebuilt per q
    assert abs(est(8748, mesh_shape=(1, 1)) - 45.7) < 0.2
    # the rule with its lowering on these cards: K by the rule, K used, GB per card at the K used
    for points, k_rule, k_used, gb in ((2187, 32, 32, None), (6912, 32, 32, None), (8748, 48, 48, 45.8),
                                       (13122, 48, 32, 52.5), (15309, 48, 32, 49.3), (17496, 64, 32, 58.3)):
        assert default_sketch(points, 9)[0] == k_rule
        sizes, lowered_from = fitted_sketch(points, 9, lambda s: est(points, s[0]) <= allowed)
        assert sizes == (k_used, k_used, 2 * k_used) and lowered_from == (k_rule if k_used < k_rule else None)
        assert est(points, k_used) <= allowed                                  # --refine auto keeps the refinement
        assert gb is None or abs(est(points, k_used) - gb) < 0.1, points
    assert est(13122, 48) > allowed and est(15309, 48) > allowed and est(17496, 48) > allowed
    # 21870 and 30000 points: the lowering stops at 1.5 pairs per point (K = 48), which does not fit, and
    # --refine auto then writes the unrefined set (K = 32 is not tried: 1.3 and 0.9 pairs per point)
    for points, k_rule in ((21870, 64), (30000, 80)):
        assert fitted_sketch(points, 9, lambda s: est(points, s[0]) <= allowed) == ((48, 48, 96), k_rule)
        assert est(points, 48) > allowed
    # the whole-mesh route (no run has measured it): no whole matrix on a card.  17496 points, nine q together:
    # the Gram program with its tiles rebuilt per q is the peak (30 tiles of 1.22 GB), where the owners held
    # five whole matrices; the solver's workspace counts when the solve is the peak; one q at a time needs less
    on_mesh = lambda n, k=32, group=9, **over: est(n, k, route="mesh", q_group=group, **over)
    assert abs(est(17496) - 58.3) < 0.1 and abs(on_mesh(17496) - 47.3) < 0.2
    assert on_mesh(17496, group=1) < on_mesh(17496, group=3) < on_mesh(17496)
    assert on_mesh(17496, solver_bytes=2.0e9) == on_mesh(17496)                # 33 GB of faces + 2 below the Gram's
    assert abs(on_mesh(17496, solver_bytes=24.5e9) - on_mesh(17496) - 20.9) < 0.2
    # ... but the pair values at the points stay with every card (n_k K_L K_R N: 72 N^2 bytes at 1.5 pairs per
    # point), and they alone pass these cards from about 30000 points
    assert on_mesh(21870, 48, group=6) > allowed and on_mesh(30000, 48, group=3) > allowed
    assert on_mesh(21870, 32, group=6) < allowed < est(21870, 32)


def test_face_sketch_is_lowered_until_the_step_fits(monkeypatch):
    """``face_sketch_sizes`` on a stand-in of 9 k, windows 100 / 300 bands with 60 occupied, 17496 points (the
    rule's K: 64): the K used is the largest of 64, 48, 32 whose estimate fits 85 % of the card, 32 when none
    does (the caller then gives the refinement up); sizes from ``--refine-sketch`` are never changed; without a
    card limit nothing is lowered."""
    from centroid.refine_stage import DEVICE_FRACTION, face_sketch_sizes
    n_k, n_g, box = 9, 600, (12, 12, 12)
    wfn = SimpleNamespace(occs=np.repeat([[1.0] * 60 + [0.0] * 240], n_k, axis=0), nspinor=2, ngkmax=n_g,
                          kvecs=lambda k: np.zeros((n_k, 3)),
                          box_index=lambda k: np.tile(np.arange(n_g, dtype=np.int32), (n_k, 1)))
    from tests.unit import test_unit_centroid_refine as t
    mesh = t._mesh((2, 2))
    windows, n = ((0, 100), (0, 300)), 17496
    args = lambda sketch=None: SimpleNamespace(refine_sketch=sketch, refine_probes=4, refine_step="face")
    call = lambda limit, sketch=None, **kw: face_sketch_sizes(args(sketch), wfn, windows, box, n, mesh, limit, **kw)
    assert call(None) == ((64, 64, 128), True, None, None)
    assert call(None, "8,8,16") == ((8, 8, 16), False, None, None)
    seen = set()
    for limit in 1e9 * np.geomspace(4.0, 400.0, 41):
        at = {k: call(limit, f"{k},{k},{2 * k}") for k in (32, 48, 64)}        # named sizes: the estimate, as asked
        assert all(v[:3] == ((k, k, 2 * k), False, None) for k, v in at.items())
        assert at[32][3] < at[48][3] < at[64][3]
        fitting = [k for k in (64, 48, 32) if at[k][3] <= DEVICE_FRACTION * limit]
        want = fitting[0] if fitting else 32
        sizes, by_rule, lowered_from, est = call(limit)
        assert (sizes, by_rule, lowered_from) == ((want, want, 2 * want), True, None if want == 64 else 64)
        assert est == at[want][3]
        seen.add((want, bool(fitting)))
    assert seen == {(64, True), (48, True), (32, True), (32, False)}           # every outcome was met
    # fewer judged left bands (the near-gap ones, known once the energies are read) never need more
    assert call(40e9, n_judged=10)[3] <= call(40e9)[3]
    # the floor: at 21870 points the rule's 64 may be lowered to 48 (1.5 pairs per point) and no further, so a
    # card that would hold K = 32 but not 48 gets 48 with its estimate above the allowance (the caller refuses)
    far = lambda limit, sketch=None: face_sketch_sizes(args(sketch), wfn, windows, box, 21870, mesh, limit)
    at48, at32 = far(60e9, "48,48,96")[3], far(60e9, "32,32,64")[3]
    assert at32 < at48
    limit = 0.5 * (at32 + at48) / DEVICE_FRACTION
    sizes, by_rule, lowered_from, est = far(limit)
    assert (sizes, by_rule, lowered_from) == ((48, 48, 96), True, 64) and est > DEVICE_FRACTION * limit
    assert far(limit, "32,32,64")[3] <= DEVICE_FRACTION * limit         # ... which K = 32 would have met
    # with a solver for the whole mesh (the stand-in), a card that holds no whole matrix (30 GB: four of 17496
    # points are 19.6 GB) is judged by the mesh route's estimate, four q at a time, which has no whole matrix
    # in it; a card that holds them keeps the owners' estimate
    from centroid import refine_face
    owners_30, owners_60 = call(30e9, "32,32,64")[3], call(60e9, "32,32,64")[3]
    monkeypatch.setattr(refine_face, "MESH_SOLVER", "native2d")
    assert refine_face.route_verdict(n, n_k, mesh, "auto", 30e9) == ("mesh", 4, None)
    assert refine_face.route_verdict(n, n_k, mesh, "auto", 60e9) == ("owners", 0, None)
    assert call(30e9, "32,32,64")[3] < owners_30 and call(60e9, "32,32,64")[3] == owners_60


# ── shared code the face branch changed: the card limit, the descent's stop hook ──────────────────────────────────────
def test_device_limit_is_one_number_on_every_process(monkeypatch):
    """``--refine auto`` picks the start and the weight of the whole selection, so every process must reach the
    same decision.  ``jax.devices()[0]`` is the first device of the RUN (process 0's): the other processes read
    no limit there, skipped the memory check and took another start than process 0.  Each process reads its own
    devices and all agree on the smallest limit."""
    import jax

    import common.collectives as collectives
    from centroid import refine_stage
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


@pytest.mark.parametrize("which", ["refine_points", "refine_points_scipy"])
def test_the_descent_ends_where_the_callers_criterion_holds(which):
    """``refine_descent.refine_points(met=...)`` (the log-J L-BFGS of the kernel step) and
    ``refine_points_scipy`` (SciPy's L-BFGS-B on J, the face step's): the hook is asked at every accepted iterate
    with its rows; the descent ends at the iterate where it holds, and the rows written are that iterate's.
    Without the hook the descent is what it was."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid import refine_descent
    refine_points = getattr(refine_descent, which)
    W, w = t._group()
    rows0, _ = t._orbits(t.REPS_BOX, t.BOX)

    def bowl(rows, lattice):
        d = np.sin(2 * np.pi * rows / np.asarray(lattice, dtype=np.float64))
        return float(np.sum(d ** 2)) + 1.0, 2 * np.pi * np.sin(4 * np.pi * rows / np.asarray(lattice, dtype=np.float64))

    seen = []

    def met(rows):
        seen.append(rows.copy())
        return len(seen) == 3

    kw = dict(fine_lattice=t.FINE, max_iters=60, stop=(5, 0.03))
    res = refine_points(bowl, rows0, t.BOX, W, w, t.AVEC, met=met, **kw)
    assert res.stop == "tolerance" and len(res.history) - 1 == 3
    np.testing.assert_array_equal(res.rows, seen[-1])                    # the written set is the iterate that met it
    free = refine_points(bowl, rows0, t.BOX, W, w, t.AVEC, **kw)
    assert free.stop != "tolerance" and len(free.history) - 1 > 3
    never = refine_points(bowl, rows0, t.BOX, W, w, t.AVEC, met=lambda rows: False, **kw)
    np.testing.assert_array_equal(never.rows, free.rows)                # a hook that never holds changes nothing
    assert never.stop == free.stop and never.n_evals == free.n_evals


def test_the_two_host_descents_on_one_objective():
    """The same reduced variables, start value, stop rule, cap and refusals in both host descents; they differ in
    what L-BFGS sees (J against log J) and in the line search.  On a smooth bowl both end by the rule well below
    the start; the cap refuses unless it is to be kept; a set whose every point is fixed is returned as it is."""
    from tests.unit import test_unit_centroid_refine as t
    from centroid.refine_descent import refine_points, refine_points_scipy
    W, w = t._group()
    rows0, _ = t._orbits(t.REPS_BOX, t.BOX)
    calls = []

    def bowl(rows, lattice):
        calls.append(1)
        d = np.sin(2 * np.pi * rows / np.asarray(lattice, dtype=np.float64))
        return float(np.sum(d ** 2)) + 1.0, 2 * np.pi * np.sin(4 * np.pi * rows / np.asarray(lattice, dtype=np.float64))

    kw = dict(fine_lattice=t.FINE, max_iters=60, stop=(5, 0.03))
    out = {}
    for name, descend in (("host", refine_points), ("scipy", refine_points_scipy)):
        del calls[:]
        res = descend(bowl, rows0, t.BOX, W, w, t.AVEC, **kw)
        out[name] = res
        assert res.stop == "rule" and res.value < res.value_start - 1.0     # 47.25 at the start, 46 at the bottom
        assert res.history[0] == res.value_start and res.history[-1] == res.value
        assert np.all(np.diff(res.history) <= 0.0)                          # no accepted iterate raises J
        window = res.history[-6] - res.history[-1]
        assert window < 0.03 * res.history[-6]                              # the rule, on the same history of J
        assert len(res.history) < 7 or res.history[-7] - res.history[-2] >= 0.03 * res.history[-7]
        assert t._is_closed(res.rows, res.lattice) and res.rows.shape == rows0.shape
        assert res.n_evals >= len(res.history) - 1 and res.n_evals >= len(calls)   # SciPy's count includes cache hits
        with pytest.raises(ValueError, match="GATE refine_not_converged"):
            descend(bowl, rows0, t.BOX, W, w, t.AVEC, fine_lattice=t.FINE, max_iters=2, stop=(5, 0.03))
        capped = descend(bowl, rows0, t.BOX, W, w, t.AVEC, fine_lattice=t.FINE, max_iters=2, stop=(5, 0.03),
                         accept_cap=True)
        assert capped.stop == "cap (kept: --refine auto)" and len(capped.history) - 1 == 2
    assert out["host"].value_start == out["scipy"].value_start              # one start, one objective


def test_the_face_step_descends_with_scipy_and_the_kernel_step_does_not(monkeypatch):
    """``refine_stage.FACE_DESCENT`` is ``"scipy"``: the face stage calls ``refine_descent.refine_points_scipy``
    once per start and never the log-J descent; ``"host"`` selects the other for a comparison.  From one start
    and the same couplings the two give the same J at the start and their own J at the end."""
    from centroid import refine_descent, refine_face, refine_stage
    assert refine_stage.FACE_DESCENT == "scipy"
    calls = dict(scipy=0, host=0)
    real = dict(scipy=refine_descent.refine_points_scipy, host=refine_descent.refine_points)

    def counted(name):
        def run(*a, **k):
            calls[name] += 1
            return real[name](*a, **k)
        return run
    monkeypatch.setattr(refine_descent, "refine_points_scipy", counted("scipy"))
    monkeypatch.setattr(refine_descent, "refine_points", counted("host"))
    args = _args(refine_sketch="3,2,2", seed=1)
    refine_face.release()
    by_scipy, ctx, _, _ = _run(args)
    assert calls == dict(scipy=1, host=0)
    ctx.release()
    monkeypatch.setattr(refine_stage, "FACE_DESCENT", "host")
    by_host, ctx, _, _ = _run(args)
    assert calls == dict(scipy=1, host=1)
    ctx.release()
    a, b = by_scipy.receipt, by_host.receipt
    assert a["j_start"] == b["j_start"] and a["j_end"] < 0.5 * a["j_start"] and b["j_end"] < 0.5 * b["j_start"]
    assert a["stop"] == b["stop"] == "rule"


# ── the stage behind a real loader (the hsuite H2- fixture: 9 raw k rows of a 5 x 5 x 1 grid, 9 bands) ───────────────
def _hsuite_h2(tmp_path, n_reps=4, seed=7):
    """``(wfn, sym, deck, fft_grid, mesh, (Rinv, tau), rows)``: the fixture copied to ``tmp_path`` with its GW
    input file, a real ``WfnLoader`` on an emulated 2 x 2 mesh, the atomic space group and an orbit-closed set
    of points on the FFT box (the orbits of ``n_reps`` random positions)."""
    import shutil
    from pathlib import Path

    import jax
    import symmetry_maps
    from gw.gw_config import read_lorrax_input
    from jax.sharding import Mesh
    from tests.hsuite import chain
    from wfn_loader import WfnLoader

    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("needs 4 virtual CPU devices")
    h2 = tmp_path / "h2"
    shutil.copytree(Path(__file__).resolve().parents[1] / "hsuite" / "fixture", h2)
    chain.ensure_auto_refine_deck(h2)
    deck = read_lorrax_input(str(h2 / "gnppm.in"))
    wfn = WfnLoader(str(h2 / "WFN.h5"))
    sym = wfn.symmetry()
    fft = tuple(int(v) for v in wfn.fft_grid)
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    wfn.adopt_mesh(mesh)
    _, Rinv, tau = symmetry_maps.recover_atomic_space_group(
        np.asarray(wfn.avec), np.asarray(wfn.atom_crys), np.asarray(wfn.atom_types))
    reps = np.random.default_rng(seed).random((n_reps, 3))
    rows, _ = symmetry_maps.unfold_orbits_on_lattice(
        symmetry_maps.snap_representatives_to_lattice(reps, fft, Rinv, tau), fft, Rinv, tau)
    return wfn, sym, deck, fft, mesh, (Rinv, tau), rows


def test_face_stage_behind_the_real_loader(tmp_path):
    """``--refine-step face`` end to end on a real wavefunction file that needs unfolding (each process reads the
    window of its own k through the loader): the context, the three probe projections of the kernel's probe
    module, the host descent on ``refine_face``, the validation estimate, the closure verdict of the result."""
    from centroid import refine_face
    from centroid.refine_stage import prepare_refine_context, refine_selection
    wfn, sym, deck, fft, mesh, group, rows = _hsuite_h2(tmp_path)
    windows = ((0, 5), (0, 7))
    lines = []
    log = SimpleNamespace(info=lines.append)
    args = SimpleNamespace(density_mode="scalar", refine="coulomb", refine_probes=None, refine_iterations=60, seed=42,
                           tolerance=5.0, refine_step="face", refine_sketch=None, refine_face_route="auto",
                           refine_stop_at=0.0)
    kw = dict(group=group, windows=windows, deck=deck, mesh=mesh, log=log)
    refine_face.release()
    ctx = prepare_refine_context(args, wfn, sym, fft, n_points=len(rows), **kw)
    assert ctx.face is not None and ctx.ibz_table is None and ctx.coarse_k_idx is None and ctx.sym_group is None
    assert ctx.kgrid_refine == ctx.kgrid_full == (5, 5, 1) and len(ctx.kpts) == len(ctx.q_all) == 25
    assert ctx.face.sizes == (32, 32, 64) and all(b[2] for b in ctx.face.blocks)       # 5, 3 and 4 bands: exact
    res = refine_selection(args, wfn, sym, rows, fft, accept_cap=True, context=ctx, **kw)
    r = res.receipt
    text = "\n".join(lines)
    assert "read as each process the window of its own k (unfolded by the loader), mixed on its device" in text
    assert "q 25/25 (full grid)" in text and "probes 3+1 on" in text
    assert "exchange error by 8 validation probes (not the descent's)" in text
    assert (r["step"], r["use_ibz"], r["q_eval"], r["n_q"], r["probes"]) == ("face", False, 25, 25, (3, 1))
    assert r["j_end"] < r["j_start"] and r["closed_wfn_ops"] is True and r["estimates"] == 1
    assert res.rows.shape == rows.shape and np.isfinite(r["x_near"]) and r["x_near"] > 0.0
    assert np.isnan(r["x_all"]) and r["x_signed"].shape == (25, r["x_near_bands"])
    ctx.release()
    assert not refine_face._STATE


def test_stop_at_on_the_kernel_step_runs_the_host_descent(tmp_path, monkeypatch):
    """``--refine-step kernel``: without ``--refine-stop-at`` it is the device descent of the other branch and
    nothing of the host descent runs.  With it (EXPERIMENT) the same kernel is descended on the host and the
    descent ends at the first accepted iterate whose estimate holds; the receipt says ``tolerance``."""
    from centroid import refine_descent, refine_stage
    from centroid.refine_stage import prepare_refine_context, refine_selection
    wfn, sym, deck, fft, mesh, group, rows = _hsuite_h2(tmp_path)
    windows = ((0, 5), (0, 7))
    log = SimpleNamespace(info=lambda s: None)
    kw = dict(group=group, windows=windows, deck=deck, mesh=mesh, log=log)
    args = lambda **over: SimpleNamespace(**dict(dict(density_mode="scalar", refine="auto", refine_probes=16,
                                                      refine_iterations=200, seed=42, tolerance=5.0,
                                                      refine_step="kernel"), **over))
    calls = dict(device=0, host=0)
    real_device, real_host = refine_descent.refine_points_device, refine_descent.refine_points

    def device(*a, **k):
        calls["device"] += 1
        return real_device(*a, **k)

    def host(*a, **k):
        calls["host"] += 1
        return real_host(*a, **k)
    monkeypatch.setattr(refine_descent, "refine_points_device", device)
    monkeypatch.setattr(refine_descent, "refine_points", host)

    ctx = prepare_refine_context(args(), wfn, sym, fft, n_points=len(rows), **kw)
    assert ctx.face is None
    plain = refine_selection(args(), wfn, sym, rows, fft, accept_cap=True, context=ctx, **kw)
    assert calls == dict(device=1, host=0) and plain.receipt["stop"] != "tolerance"
    assert plain.receipt["j_end"] < plain.receipt["j_start"] and "step" not in plain.receipt
    # a bar far above the estimate: the first accepted iterate meets it
    stopped = refine_selection(args(refine_stop_at=1e6), wfn, sym, rows, fft, accept_cap=True, context=ctx, **kw)
    assert calls == dict(device=1, host=1)
    assert stopped.receipt["stop"] == "tolerance" and stopped.receipt["iterates"] == 1
    assert stopped.receipt["j_end"] < stopped.receipt["j_start"] == pytest.approx(plain.receipt["j_start"], rel=1e-10)
    assert stopped.receipt["x_near"] <= 1e6 * 5.0 and np.isfinite(stopped.receipt["x_all"])
    # a bar never met: the host descent runs to its own end and the estimate is the kernel's at its rows
    free = refine_selection(args(refine_stop_at=1e-12), wfn, sym, rows, fft, accept_cap=True, context=ctx, **kw)
    assert calls == dict(device=1, host=2) and free.receipt["stop"] != "tolerance"
    assert free.receipt["j_end"] < 0.9 * free.receipt["j_start"]
    caps = refine_stage.near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel)
    assert free.receipt["x_near_bands"] == (int(np.count_nonzero(caps)) if caps is not None and caps.any() else 5)
    ctx.release()
