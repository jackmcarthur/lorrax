"""The refinement stage on the face step (``kmeans_cli --refine coulomb --refine-step face``), end to end.

``refine_stage.prepare_refine_context`` and ``refine_selection`` run here on the synthetic crystal of
``tests/test_centroid_coulomb_refine.py`` (8 k, 7 bands, C4v, an orbit-closed start of 25 points) behind a stand-in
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
    the descent's probes default to 4 on the face step and to the parser's 16 on the kernel.
(e) The flags (needs the runtime: skipped where ``kmeans_cli`` cannot be imported).
(f) The bands kept from the weight sweep (``keep_face_bands``, the sweep's calls on its mixer, ``kept=`` of the
    context) are the intake's; the context and the stage then read nothing from the file.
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


def _run(args, *, full=True, context=True, energy_scale=1.0, sweep=False):
    """The stage on the orbit-closed 25-point start: ``(result, context or None, loader, log lines)``.

    ``sweep``: as ``kmeans_cli`` does on the face step, ask ``keep_face_bands`` before the weight sweep, let
    the sweep feed the mixer, and hand the kept bands to the context (``loader.calls`` then ends with the
    marker ``("context",)`` followed by whatever the context preparation and the stage still read)."""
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
    if sweep:
        kept = refine_stage.keep_face_bands(args, wfn, sym, mesh, windows=(t.LEFT, t.RIGHT), deck=_deck())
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
    import test_centroid_coulomb_refine as t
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
        "  [refine] band sketch", "  [refine] orbitals at the points", "  [refine] face step",
        f"  [refine] J {r['j_start']:.6e} -> {r['j_end']:.6e} in {r['evals']} evaluations ({r['iterates']} iterates, "
        "stopped by", "  [refine] exchange error by 8 validation probes (not the descent's)"]
    assert "blocks of 6, 4 and 3 bands as 6, 4 and 3 (exact/exact/exact; sizes 0,0,0 from --refine-sketch)" in text
    assert "every k and q with unit weight, no symmetry reduction; the estimate on the 4 left bands within 10 eV " \
           "of the gap x 4 occupied right bands, exact" in text
    assert "over k and the 4 left bands within 10 eV of the gap" in text and "near-gap bands only" in text
    assert "over all" not in lines[-1] and "of this fit on the validation probes" in lines[-1]
    assert "read as band-sharded chunks of the file, mixed on the devices" in text
    assert "orbitals at the points: plane-wave sum at every evaluation, sharded over k (at most 20 plane waves" in text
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
                           use_nufft_psi=False, ibz=False)
    end = value_and_grad(host, out.rows, out.lattice, mesh=one, use_nufft_psi=False, ibz=False)
    np.testing.assert_allclose([r["j_start"], r["j_end"], r["j_v_end"], r["j_x_end"]],
                               [start.value, end.value, end.j_v, end.j_x], rtol=1e-10)
    # the estimate is the kernel's for the VALIDATION probes at the rows written, on the near-gap bands ...
    near = near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel)
    assert near.tolist() == [False, False, True, True, True, True]
    assert ctx.left_rel == t.LEFT and ctx.n_occ_rel == t.N_OCC              # the context keeps the original axis
    end_val = value_and_grad(validation._replace(couplings=c_val), out.rows, out.lattice, mesh=one,
                             use_nufft_psi=False, ibz=False)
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
    import test_centroid_coulomb_refine as t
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
    import test_centroid_coulomb_refine as t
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
    # the descent's probes: --refine-probes when given; else the parser's 16 on the kernel and 4 on the face step
    count = lambda **kw: refine_stage.probe_count(SimpleNamespace(**kw))
    assert (refine_stage.FACE_PROBES, refine_stage.VALIDATION_PROBES) == (4, 8)
    assert count(refine_probes=16, refine_probes_given=False, refine_step="face") == 4
    assert count(refine_probes=16, refine_probes_given=True, refine_step="face") == 16
    assert count(refine_probes=6, refine_probes_given=True, refine_step="face") == 6
    assert count(refine_probes=16, refine_probes_given=False, refine_step="kernel") == 16
    assert count(refine_probes=16, refine_probes_given=False) == 16 and count(refine_probes=12) == 12
    assert count(refine_probes=12, refine_step="face") == 12                # no record of the command line: as given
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
    # ... and only after the rule's K (K x 3 K x 8 >= 800000: 192) was lowered to its smallest
    assert why.endswith("at band sketch 32,32,64, the smallest of the rule")
    with pytest.raises(ValueError, match="GATE refine_memory"):
        call(200000, strict=True)
    # sizes named on the command line are never lowered
    named = refine_stage.refine_policy(_args(refine_sketch="3,2,2"), wfn, _deck(), windows, t.BOX, (None, None),
                                       200000, mesh, strict=False)
    assert not named[0] and named[1].endswith("at band sketch 3,2,2, from --refine-sketch")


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
    assert (args.refine_probes, args.refine_probes_given) == (16, False)
    args = p.parse_args(["16", "--refine-step", "face", "--refine-sketch", "32,32,64", "--refine-face-route", "owners"])
    assert (args.refine_step, args.refine_sketch, args.refine_face_route) == ("face", "32,32,64", "owners")
    from centroid.refine_stage import probe_count
    assert (args.refine_probes, args.refine_probes_given) == (16, False) and probe_count(args) == 4
    args = p.parse_args(["16", "--refine-step", "face", "--refine-probes", "16"])
    assert (args.refine_probes, args.refine_probes_given) == (16, True) and probe_count(args) == 16
    assert probe_count(p.parse_args(["16", "--refine-probes", "12"])) == 12
    for bad in (["--refine-step", "tiles"], ["--refine-face-route", "rows"], ["--refine-q", "3"], ["--refine-face"]):
        with pytest.raises(SystemExit):
            p.parse_args(["16"] + bad)
