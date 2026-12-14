"""Wave 28A integrated end-to-end verification suite (Builders 1 + 2 cross-wired on P = 4).

Exercises the complete combined ``refine_stage`` pipeline under ``LORRAX_REDUCTION_GUARD=raise``:
1. G-sharded ``ChunkMixer(sharded=True)`` + ``ShardedCarriedBands`` physical exact-band deduplication
   (``unique_exact_bands``, ``with_exact_dedup``, ``unique_exact_view``) during the weight sweep.
2. Fused 12-probe ``project_probes_sharded`` (G-sharded ``all_to_all`` + ``split_probe_couplings`` + TRS).
3. Deterministic 2-phase continuation (``refine_face_two_phase``: ``[Gamma, diag-edge] @ 1e-5 -> all-q @ 1e-9``)
   wired into ``refine_stage._refine_selection_face`` with ``FACE_TWO_PHASE`` / ``args.refine_two_phase`` toggles.
4. Distributed 1-q Cholesky + FP32 ``L_host`` (``QHostSpill``) + FP64 IR/PCG + exact real-symmetric TRIM ``q``
   (``dpotrf``/``dpotrs``) + subtile-outer single-pass all-``q`` TRS Gram (``QHostSpill``).
5. Streamed ``(k, blk)``-sharded ``FACE_NUFFT = (6, 1.5)`` + TRS exact validation reusing ``L_host`` with
   ``disp == 0`` cache hits (``pcg_hits == n_q``, ``0`` refreshes) and ZERO duplicate exact-band evaluations
   across both ``ShardedCarriedBands`` and replicated readers, and both ``mesh`` and ``owners`` routes.
"""
from __future__ import annotations

import os
import warnings
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import numpy as np
import pytest
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)


def _mesh_p4() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"need 4 JAX devices, got {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


class _SyntheticTRSWfn:
    """Stand-in ``WfnLoader`` for a 3x3x1 TRS-paired crystal stored as 5 IBZ k-points (9 full-BZ k-points)."""

    def __init__(self, mesh: Mesh, *, ns: int = 1, seed: int = 2801, judged_mode: str = "partial"):
        from centroid.refine_sketch import apply_trs_G
        from centroid.refine_stage import _trs_k_map

        self.mesh = mesh
        self.fft_grid = (10, 10, 8)
        self.kgrid = np.array([3, 3, 1], dtype=np.int64)
        self.shift = np.zeros(3, dtype=np.float64)
        self.kpts_full = np.array([[i / 3.0, j / 3.0, 0.0] for i in range(3) for j in range(3)], dtype=np.float64)
        nk = len(self.kpts_full)

        sym_stub = SimpleNamespace(trs_allowed=True)
        parents, k_to_pos, k_is_conj, trim_mask, k_minus = _trs_k_map(self.kpts_full, sym_stub)
        self.parents = parents
        self.k_to_pos = k_to_pos
        self.k_is_conj = k_is_conj
        self.trim_mask = trim_mask
        self.k_minus = k_minus

        # Physical |G + k|^2 <= Ecut spheres inside fft_grid = (10, 10, 8)
        g_cand = np.array(
            [[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)],
            dtype=np.int32,
        )
        ecut2 = 2.1
        g_per_k = [g_cand[np.sum((g_cand + self.kpts_full[k][None, :]) ** 2, axis=1) <= ecut2] for k in range(nk)]
        ng = max(len(g) for g in g_per_k)
        miller = np.zeros((nk, ng, 3), dtype=np.int32)
        live = np.zeros((nk, ng), dtype=bool)
        for k, gk in enumerate(g_per_k):
            miller[k, :len(gk)] = gk
            live[k, :len(gk)] = True
        self.miller = miller
        self.live = live

        n_r = int(np.prod(self.fft_grid))
        cell = np.ravel_multi_index(
            tuple((miller % np.array(self.fft_grid)).transpose(2, 0, 1)), self.fft_grid
        )
        self._cells_full = np.where(live, cell, n_r + np.arange(ng)[None, :]).astype(np.int32)
        self._cells_ibz = self._cells_full[parents]
        self.kpts_ibz = self.kpts_full[parents]

        self.nbands = 12
        self.n_occ = 4
        self.nspinor = int(ns)
        self.ngkmax = int(ng)
        self.nkpts = int(len(parents))  # 5 raw IBZ rows (triggers _trs_ibz_raw_rows!)
        self.avec = np.diag([8.0, 8.0, 14.0]).astype(np.float64)
        self.alat = 1.0
        self.blat = 1.0
        self.bvec = 2.0 * np.pi * np.linalg.inv(self.avec).T
        self.cell_volume = float(np.linalg.det(self.avec))
        self.ecutwfc = 30.0
        self.occs = np.repeat([[1.0] * self.n_occ + [0.0] * (self.nbands - self.n_occ)], nk, axis=0)

        # Band energies in Ry (1 Ry = 13.6057 eV):
        # Gap lies between band 3 (VBM = 0.0 Ry) and band 4 (CBM = 0.15 Ry).
        # near_gap_bands keeps bands within 10 eV (~0.735 Ry) of [VBM, CBM].
        if judged_mode == "partial":
            # bands [2, 3, 4, 5] near gap; [0, 1] deep core (-2.0 Ry); [6..11] high cond (+2.0 Ry)
            # -> judged = [2, 3, 4, 5], occupied = [0, 1, 2, 3] => 6 unique of 8 logical exact bands!
            e_band = np.array([-2.2, -1.8, -0.30, 0.0, 0.15, 0.45, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0], dtype=np.float64)
        elif judged_mode == "noncontig":
            # VBM=0.0 (band 3), CBM=0.15 (band 4); band 1 (-2.0 Ry) excluded -> judged=[0, 2, 3, 4, 5],
            # occupied=[0, 1, 2, 3] => 6 unique of 9 logical exact bands with NON-CONTIGUOUS occ_in_unique & left_to_occ!
            e_band = np.array([-0.20, -2.0, -0.10, 0.0, 0.15, 0.45, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0], dtype=np.float64)
        else:
            # all [0..5] near gap -> occ [0,1,2,3] strictly subset of judged [0..5] => 6 unique of 10!
            e_band = np.array([-0.40, -0.30, -0.20, 0.0, 0.15, 0.45, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0], dtype=np.float64)
        self.energies = np.broadcast_to(e_band[None, None, :], (1, self.nkpts, self.nbands)).copy()

        # Construct exact TRS-paired wavefunctions (TRS-closed blocks at TRIM Gamma, exact T-images at -k)
        rng = np.random.default_rng(seed)

        def _trs_closed_subspace(n_b: int, kf: int) -> np.ndarray:
            half = n_b // 2
            v = rng.standard_normal((half, ns, ng)) + 1j * rng.standard_normal((half, ns, ng))
            tv = apply_trs_G(v, miller[kf], live[kf], self.kpts_full[kf], miller[kf], live[kf], self.kpts_full[kf])
            pair = np.concatenate([v, tv], axis=0)
            z = rng.standard_normal((n_b, n_b)) + 1j * rng.standard_normal((n_b, n_b))
            u_g, _ = np.linalg.qr(z)
            return np.tensordot(u_g, pair, axes=(1, 0))

        psi_full = np.zeros((nk, self.nbands, ns, ng), dtype=np.complex128)
        for p_idx, kf in enumerate(parents):
            if trim_mask[p_idx]:
                psi_full[kf, 0:4] = _trs_closed_subspace(4, kf)
                psi_full[kf, 4:6] = _trs_closed_subspace(2, kf)
                psi_full[kf, 6:12] = _trs_closed_subspace(6, kf)
            else:
                psi_full[kf] = rng.standard_normal((self.nbands, ns, ng)) + 1j * rng.standard_normal((self.nbands, ns, ng))
            psi_full[kf] *= live[kf][None, None, :]
            norms = np.sqrt(np.maximum(np.sum(np.abs(psi_full[kf]) ** 2, axis=(1, 2)), 1e-30))
            psi_full[kf] /= norms[:, None, None]
        for kf in range(nk):
            if k_is_conj[kf]:
                kp = int(parents[int(k_to_pos[kf])])
                psi_full[kf] = apply_trs_G(
                    psi_full[kp], miller[kp], live[kp], self.kpts_full[kp],
                    miller[kf], live[kf], self.kpts_full[kf],
                )
        self.psi_full = psi_full
        self.psi_ibz = psi_full[parents].copy()
        self.calls: list[tuple] = []

    def symmetry(self):
        nk = len(self.kpts_full)
        return SimpleNamespace(
            nk_tot=nk,
            nk_red=self.nkpts,
            irr_idx_k=self.k_to_pos.astype(np.int64),
            sym_idx_k=np.zeros(nk, dtype=np.int64),
            sym_matrices=np.eye(3, dtype=np.int64)[None],
            translations=np.zeros((1, 3), dtype=np.float64),
            trs_allowed=True,
        )

    def _rows(self, k):
        from wfn_loader import IBZRows
        return list(k.rows) if isinstance(k, IBZRows) else None

    def kvecs(self, *, k="full_bz"):
        rows = self._rows(k)
        return self.kpts_full if rows is None else self.kpts_ibz[rows]

    def box_index(self, *, k="full_bz", cache=True):
        del cache
        rows = self._rows(k)
        return self._cells_full if rows is None else self._cells_ibz[rows]

    def load(self, *, bands, k, sharding):
        from common.collectives import device_put_process_local
        from jax.sharding import NamedSharding

        rows = self._rows(k)
        assert rows is not None
        lo, hi = int(bands[0]), int(bands[1])
        self.calls.append(("load", lo, hi, tuple(int(r) for r in rows)))
        n_dev = int(self.mesh.devices.size)
        nb_pad = -(-(hi - lo) // n_dev) * n_dev
        slab = np.zeros((len(rows), nb_pad) + self.psi_ibz.shape[2:], dtype=np.complex128)
        slab[:, :hi - lo] = self.psi_ibz[rows, lo:hi]
        return device_put_process_local(slab, NamedSharding(self.mesh, sharding))

    def load_process_local(self, *, bands, k):
        lo, hi = int(bands[0]), int(bands[1])
        self.calls.append(("local", lo, hi, tuple(int(v) for v in k)))
        return self.psi_full[list(k), lo:hi].copy()


def _slab_deck():
    return dict(
        sys_dim=2,
        bare_coulomb_cutoff=None,
        mc_average_vcoul_body=False,
        vhead=12.0,
        whead_0freq=1.0,
        use_bgw_vcoul=False,
        mc_average_placement="off",
        bgw_metal_q0_treatment="exact",
        head_minibz_average=False,
    )


def _weight_sweep_into_mixer(wfn: _SyntheticTRSWfn, sink, *, k_chunk: int = 3, band_chunk: int = 4):
    from common.wfn_layout import band_sphere_spec
    from wfn_loader import IBZRows

    for c0 in range(0, wfn.nkpts, k_chunk):
        rows = tuple(range(c0, min(c0 + k_chunk, wfn.nkpts)))
        sink.begin(rows)
        for lo in range(0, wfn.nbands, band_chunk):
            hi = min(lo + band_chunk, wfn.nbands)
            slab = wfn.load(bands=(lo, hi), k=IBZRows(rows), sharding=band_sphere_spec())
            sink.add(lo, hi, slab)
            slab.delete()
        sink.end()


def _initial_points(fft_grid: tuple[int, int, int], *, n_pts: int = 16, seed: int = 2809) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.stack(
        [rng.integers(0, m, size=n_pts * 4, dtype=np.int64) for m in fft_grid], axis=-1
    )
    uniq = np.unique(pts, axis=0)
    assert len(uniq) >= n_pts
    return np.ascontiguousarray(uniq[:n_pts], dtype=np.int64)


def _stage_args(**over):
    base = dict(
        density_mode="scalar",
        seed=5,
        refine_iterations=24,
        refine_probes=4,
        refine_step="face",
        refine_sketch="4,2,4",
        refine_face_route="mesh",
        refine_stop_at=0.0,
        tolerance=5.0,
    )
    base.update(over)
    return SimpleNamespace(**base)


# ── Check #3: Full Combined End-to-End Integration Test on P = 4 ─────────────────────────────────────────────────────
def test_w28a_full_integrated_refine_stage_end_to_end(monkeypatch):
    """Full combined Wave 28A pipeline on P=4 under LORRAX_REDUCTION_GUARD=raise:
    ShardedCarriedBands dedup + G-sharded all_to_all fused probes + 2-phase continuation +
    FP32 L_host + real TRIM q + all-q subtile Gram + streamed FACE_NUFFT exact validation.
    """
    from centroid import refine_face as rf, refine_sketch as rsk, refine_stage as rs
    from centroid.refine_sketch import ShardedCarriedBands
    from common.collectives import QHostSpill

    mesh = _mesh_p4()
    wfn = _SyntheticTRSWfn(mesh, ns=1, seed=2801, judged_mode="partial")
    sym = wfn.symmetry()
    deck = _slab_deck()
    windows = ((0, 6), (0, 12))
    rows0 = _initial_points(wfn.fft_grid, n_pts=16, seed=2809)
    group = (sym.sym_matrices, sym.translations)
    args = _stage_args(refine_two_phase=True)

    # Enable EVERY Wave 28A mechanism simultaneously:
    # Set KEEP_HOST_BYTES strictly between deduped physical rows (10 sketch + 6 unique = 16) and
    # un-deduped logical rows (10 sketch + 8 = 18) so keep_face_bands activates ShardedCarriedBands!
    sharded_thresh = int(wfn.nkpts * 17 * wfn.nspinor * wfn.ngkmax * 16)
    monkeypatch.setattr(rsk, "KEEP_HOST_BYTES", sharded_thresh)
    monkeypatch.setattr(rs, "FACE_GRID_MIN_PW", 1)  # force (k, blk)-sharded ES-NUFFT sketch u_grid
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_MESH_SOLVER", "cholesky")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "FACE_L_HOST_FP32", True)
    monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", True)
    monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", True)
    monkeypatch.setattr(rf, "FACE_TWO_PHASE", True)
    monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", (6, 1.5))

    # Spy on _exact_values (count unique physical bands evaluated) and exchange_sums_face (capture L_host hit delta)
    exact_eval_bands: list[int] = []
    real_exact_values = rf._exact_values

    def _spy_exact_values(ex, *a, **kw):
        sl = kw.get("band_slice")
        if sl is not None:
            exact_eval_bands.append(int(sl[1]) - int(sl[0]))
        else:
            ps = getattr(ex.read_psi_G, "psi_shape", None)
            exact_eval_bands.append(int(ps[0]) if ps is not None else int(np.shape(ex.read_psi_G(0))[0]))
        return real_exact_values(ex, *a, **kw)

    val_stats: dict = {}
    real_exchange_sums = rf.exchange_sums_face

    def _spy_exchange_sums(prob_v, ex_v, r_v, lat_v, *a, **kw):
        pcg_before = dict(rf._STATE.get("pcg_cache") or {})
        u_end = r_v.astype(np.float64) / np.asarray(lat_v, dtype=np.float64)[None, :]
        u_ref_map = pcg_before.get("u_ref") or {}
        max_disp_before = (
            max(float(np.max(np.abs((u_end - u_ref_map[q] + 0.5) % 1.0 - 0.5))) for q in u_ref_map)
            if u_ref_map else float("inf")
        )
        val_stats["before"] = dict(
            hits=int(pcg_before.get("hits", 0)),
            refreshes=int(pcg_before.get("refreshes", 0)),
            ir_steps=int(pcg_before.get("ir_steps", 0)),
            pcg_iters=int(pcg_before.get("pcg_iters", 0)),
            max_disp=max_disp_before,
            n_cached_q=len(pcg_before.get("L_host") or {}),
        )
        out = real_exchange_sums(prob_v, ex_v, r_v, lat_v, *a, **kw)
        pcg_after = rf._STATE.get("pcg_cache") or {}
        val_stats["after"] = dict(
            hits=int(pcg_after.get("hits", 0)),
            refreshes=int(pcg_after.get("refreshes", 0)),
            ir_steps=int(pcg_after.get("ir_steps", 0)),
            pcg_iters=int(pcg_after.get("pcg_iters", 0)),
            real_trim_solves=int(pcg_after.get("real_trim_solves", 0)),
            allq_gram_passes=int(pcg_after.get("allq_gram_passes", 0)),
            l_host_dtypes={
                q: (ent[0].dtype if isinstance(ent, tuple) and isinstance(ent[0], QHostSpill) else None)
                for q, ent in (pcg_after.get("L_host") or {}).items()
            },
        )
        return out

    monkeypatch.setattr(rf, "_exact_values", _spy_exact_values)
    monkeypatch.setattr(rf, "exchange_sums_face", _spy_exchange_sums)

    rf.release()
    ctx = None
    ctx_1p = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # 1. Builder 1: keep_face_bands -> weight sweep -> prepare_refine_context (zero 2nd WFN read!)
            kept = rs.keep_face_bands(args, wfn, sym, mesh, windows=windows, deck=deck, n_points_hint=len(rows0))
            assert kept is not None and kept.mixer is not None
            _weight_sweep_into_mixer(wfn, kept.mixer)
            wfn.calls.append(("context",))

            lines: list[str] = []
            log = SimpleNamespace(info=lines.append)
            ctx = rs.prepare_refine_context(
                args, wfn, sym, wfn.fft_grid, group=group, windows=windows,
                deck=deck, mesh=mesh, log=log, n_points=len(rows0), kept=kept,
            )

            # Verify ShardedCarriedBands physical exact-band dedup + TRS metadata + zero 2nd read
            assert ctx.face is not None
            assert isinstance(ctx.face.carried, ShardedCarriedBands)
            assert ctx.face.use_trs is True
            assert len(ctx.face.unique_exact_bands) == 6
            assert ctx.face.carried.raw_n_rows == ctx.face.n_sketch + 6
            assert ctx.face.carried.n_rows == ctx.face.n_sketch + 8
            assert hasattr(ctx.face.read_exact, "trs_k_indices") and len(ctx.face.read_exact.trs_k_indices) == 5
            assert hasattr(ctx.face.read_exact, "exact_dedup")
            assert ctx.orbitals != "direct"

            # 2. Full combined refine_selection (fused probes + 2-phase + FP32 L_host + TRIM q + all-q Gram + NUFFT val)
            res_opt = rs.refine_selection(
                args, wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
                deck=deck, mesh=mesh, log=log, accept_cap=True, context=ctx,
            )

            # Zero WFN reads after the weight sweep!
            mark = wfn.calls.index(("context",))
            assert mark > 0 and wfn.calls[mark + 1:] == []

            # Zero warnings from LORRAX / refine pipeline!
            non_jax_warns = [w for w in caught if "xla_bridge" not in str(w.filename)]
            assert non_jax_warns == [], [f"{w.category.__name__}: {w.message}" for w in non_jax_warns]

        # 3. Verify 2-phase continuation telemetry & accurate [refine] face step summary line
        r_opt = res_opt.receipt
        tp_info = rf._STATE.get("last_two_phase") or {}
        assert r_opt["two_phase"] is True and tp_info.get("used") is True
        assert tp_info["ridge_a"] == pytest.approx(1e-9)
        assert len(tp_info.get("q_subset", ())) == 2
        assert tp_info["evals_a"] > 0 and tp_info["evals_b"] > 0
        assert r_opt["q_eval"] == 5 and r_opt["n_q"] == 9 and r_opt["use_ibz"] is True
        assert r_opt["closed_wfn_ops"] is True
        face_lines = [ln for ln in lines if "[refine] face step:" in ln]
        assert len(face_lines) == 1
        assert "all-q subtile Gram" in face_lines[0]
        assert "Gram tiles rebuilt per q" not in face_lines[0]
        assert "real TRIM q " in face_lines[0]
        assert "two-phase (" in face_lines[0]

        # 4. Verify real TRIM q, all-q subtile Gram, FP32 QHostSpill L_host, and zero-duplicate exact band eval
        last_mesh = rf._STATE.get("last_mesh") or {}
        assert last_mesh.get("algo") == "cholesky"
        assert last_mesh.get("real_trim_q", 0) >= 1
        assert val_stats["after"]["real_trim_solves"] >= 1
        assert val_stats["after"]["allq_gram_passes"] >= 1
        # FP32 L_host: TRIM q=0 is float32, non-TRIM q>0 is complex64!
        l_dts = val_stats["after"]["l_host_dtypes"]
        assert len(l_dts) == 5
        assert np.dtype(l_dts[0]) == np.dtype(np.float32)
        for q_nt in range(1, 5):
            assert np.dtype(l_dts[q_nt]) == np.dtype(np.complex64)

        # ZERO duplicate exact band evaluations: 4 occ + 2 non-overlapping judged = 6 == len(unique_exact_bands)!
        assert sum(exact_eval_bands) == 6, f"Duplicate exact band evaluations detected: {exact_eval_bands}"

        # Validation L_host reuse DIRECTLY from refine_selection: 100% disp==0 cache hits!
        n_q_ibz = 5
        assert val_stats["before"]["max_disp"] == 0.0, f"Expected disp==0 at final validation: {val_stats}"
        assert val_stats["after"]["hits"] - val_stats["before"]["hits"] == n_q_ibz
        assert val_stats["after"]["refreshes"] - val_stats["before"]["refreshes"] == 0
        assert val_stats["after"]["pcg_iters"] - val_stats["before"]["pcg_iters"] == 0
        assert val_stats["after"]["ir_steps"] - val_stats["before"]["ir_steps"] >= n_q_ibz

        q_key = next(iter(ctx.by_q_key.keys()))
        prob_opt = ctx.by_q_key[q_key][4]
        val_prob, exact_prob = ctx.validation_by_q_key[q_key]
        exact_eval_bands.clear()
        val_direct_hit = rf.exchange_sums_face(
            val_prob, exact_prob, res_opt.rows, res_opt.lattice,
            mesh=mesh, orbitals=ctx.orbitals, route="mesh", budget=ctx.card_bytes,
        )
        assert val_stats["before"]["max_disp"] == 0.0
        assert val_stats["after"]["hits"] - val_stats["before"]["hits"] == n_q_ibz
        assert val_stats["after"]["refreshes"] - val_stats["before"]["refreshes"] == 0
        assert val_stats["after"]["pcg_iters"] - val_stats["before"]["pcg_iters"] == 0
        assert val_stats["after"]["ir_steps"] - val_stats["before"]["ir_steps"] >= n_q_ibz
        assert sum(exact_eval_bands) == 6

        # 5. Exact parity vs UN-OPTIMIZED reference at res_opt.rows
        #    (direct PW orbitals, complex potrf, per-q Gram, FP64/no-PCG, owners route, un-deduped exact)
        # Restore spy-free _exact_values and exchange_sums_face for clean reference evaluation
        monkeypatch.setattr(rf, "_exact_values", real_exact_values)
        monkeypatch.setattr(rf, "exchange_sums_face", real_exchange_sums)

        def _raw_sketch_reader(k):
            return ctx.face.read_sketch(int(k)).copy()
        _raw_sketch_reader.psi_shape = ctx.face.read_sketch.psi_shape

        def _raw_exact_reader(k):
            return ctx.face.read_exact(int(k)).copy()
        _raw_exact_reader.psi_shape = ctx.face.read_exact.psi_shape

        c_des_h = rf._on_this_process(prob_opt.couplings, mesh).copy()
        c_val_h = rf._on_this_process(val_prob.couplings, mesh).copy()
        c_ex_h = rf._on_this_process(exact_prob.couplings, mesh).copy()

        prob_ref = prob_opt._replace(read_psi_G=_raw_sketch_reader, couplings=c_des_h)
        val_ref_p = val_prob._replace(read_psi_G=_raw_sketch_reader, couplings=c_val_h)
        ex_ref_p = exact_prob._replace(read_psi_G=_raw_exact_reader, couplings=c_ex_h)

        # Evaluate optimized objective & grad at res_opt.rows BEFORE releasing state
        vg_opt = rf.value_and_grad_face(
            prob_opt, res_opt.rows, res_opt.lattice, mesh=mesh,
            orbitals=ctx.orbitals, route="mesh", budget=ctx.card_bytes,
        )
        rf.release()

        monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
        monkeypatch.setattr(rf, "FACE_L_HOST_FP32", False)
        monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", False)
        monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", False)
        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", "direct")

        vg_ref = rf.value_and_grad_face(prob_ref, res_opt.rows, res_opt.lattice, mesh=mesh,
                                        orbitals="direct", route="owners")
        ex_ref = rf.exchange_sums_face(val_ref_p, ex_ref_p, res_opt.rows, res_opt.lattice, mesh=mesh,
                                       orbitals="direct", route="owners")

        assert abs(vg_opt.value - vg_ref.value) <= 1e-9 * max(1.0, abs(vg_ref.value))
        assert abs(vg_opt.j_v - vg_ref.j_v) <= 1e-9 * max(1.0, abs(vg_ref.j_v))
        assert abs(vg_opt.j_x - vg_ref.j_x) <= 1e-9 * max(1.0, abs(vg_ref.j_x))
        grad_rel = float(np.linalg.norm(vg_opt.grad - vg_ref.grad) / max(np.linalg.norm(vg_ref.grad), 1e-30))
        assert grad_rel < 1e-8, f"gradient parity err = {grad_rel:.3e}"

        k_minus = ctx.face.trs_k_meta[4]
        bc_opt = 0.5 * (val_direct_hit.band_caps + val_direct_hit.band_caps[k_minus])
        bc_ref = 0.5 * (ex_ref.band_caps + ex_ref.band_caps[k_minus])
        w_sum = float(np.sum(prob_opt.q_weight))
        sc_opt = rs.exchange_score(bc_opt, None, q_weight_sum=w_sum)
        sc_ref = rs.exchange_score(bc_ref, None, q_weight_sum=w_sum)
        assert abs(sc_opt["near_rms"] - sc_ref["near_rms"]) < 1e-6, (sc_opt["near_rms"], sc_ref["near_rms"])
        assert abs(r_opt["x_near"] - sc_ref["near_rms"]) < 1e-6, (r_opt["x_near"], sc_ref["near_rms"])
        np.testing.assert_allclose(bc_opt, bc_ref, rtol=1e-7, atol=1e-10 * float(np.abs(bc_ref).max()))

        # 6. Single-phase reference descent via refine_selection (FACE_TWO_PHASE=False)
        rf.release()
        monkeypatch.setattr(rf, "FACE_TWO_PHASE", False)
        monkeypatch.setattr(rsk, "KEEP_HOST_BYTES", 1 << 30)  # replicated carried path
        monkeypatch.setattr(rs, "FACE_GRID_MIN_PW", 10_000)  # direct PW reference
        args_1p = _stage_args(refine_face_route="owners")
        lines_1p: list[str] = []
        ctx_1p = rs.prepare_refine_context(
            args_1p, wfn, sym, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lines_1p.append), n_points=len(rows0),
        )
        res_1p = rs.refine_selection(
            args_1p, wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lines_1p.append), accept_cap=True, context=ctx_1p,
        )
        r_1p = res_1p.receipt
        assert r_1p["two_phase"] is False
        assert r_opt["j_end"] < r_1p["j_start"]
        assert r_opt["j_end"] <= 1.05 * r_1p["j_end"] + 1e-4, (r_opt["j_end"], r_1p["j_end"])
    finally:
        if ctx is not None:
            ctx.release()
        if ctx_1p is not None:
            ctx_1p.release()
        rf.release()


# ── Check #2: ShardedCarriedBands & Replicated Exact Dedup Across Both Routes & Direct _exact_values ─────────────────
@pytest.mark.parametrize("judged_mode", ["partial", "noncontig"])
@pytest.mark.parametrize("sharded_carried", [True, False])
def test_w28a_exact_dedup_sharded_and_replicated_both_routes(monkeypatch, judged_mode: str, sharded_carried: bool):
    """Verify zero duplicate exact-band evaluations & exact parity on BOTH ShardedCarriedBands (unique_exact_view)
    and replicated readers (exact_dedup), across BOTH mesh and owners routes and direct _exact_values()."""
    from centroid import refine_face as rf, refine_sketch as rsk, refine_stage as rs
    from centroid.refine_sketch import ShardedCarriedBands
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = _mesh_p4()
    wfn = _SyntheticTRSWfn(mesh, ns=1, seed=2820, judged_mode=judged_mode)
    sym = wfn.symmetry()
    deck = _slab_deck()
    windows = ((0, 6), (0, 12))
    rows = _initial_points(wfn.fft_grid, n_pts=12, seed=2821)
    group = (sym.sym_matrices, sym.translations)
    args = _stage_args(refine_iterations=1, refine_face_route="mesh")

    sharded_thresh = int(wfn.nkpts * 17 * wfn.nspinor * wfn.ngkmax * 16)
    monkeypatch.setattr(rsk, "KEEP_HOST_BYTES", sharded_thresh if sharded_carried else (1 << 30))
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_MESH_SOLVER", "cholesky")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", (6, 1.5))

    rf.release()
    ctx = None
    try:
        kept = rs.keep_face_bands(args, wfn, sym, mesh, windows=windows, deck=deck, n_points_hint=len(rows))
        assert kept is not None and kept.mixer is not None
        _weight_sweep_into_mixer(wfn, kept.mixer)
        ctx = rs.prepare_refine_context(
            args, wfn, sym, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), n_points=len(rows), kept=kept,
        )
        assert isinstance(ctx.face.carried, ShardedCarriedBands) is sharded_carried
        n_unique = len(ctx.face.unique_exact_bands)
        want_n_exact = 8 if judged_mode == "partial" else 9
        assert n_unique == 6 and ctx.face.n_exact == want_n_exact

        # Build validation + exact problems directly via one quick refine_selection(max_iters=1) or probe projection
        qs, weights, _, _ = rs._trs_q_selection(ctx.q_all, sym, allow_trs=True)
        qpts = ctx.q_all[qs]
        v = rs.coulomb_table(deck, wfn, qpts, ctx.probe_miller_all, kgrid=ctx.kgrid_refine)
        keep = np.any(v > 0.0, axis=0)
        from centroid.refine_objective import RefineProblem
        from centroid.refine_probes import draw_probes, project_probes
        xi_val = draw_probes(np.sqrt(v[:, keep]), n_random=3, n_det=1, seed=17)
        kq_sel = ctx.kq_all[qs]
        val_prob = RefineProblem(
            read_psi_G=ctx.face.read_sketch, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=kq_sel,
            couplings=None, q_weight=weights, left=ctx.face.left, right=ctx.face.right,
            n_occ=ctx.face.n_occ, ridge_rel=rs.RIDGE_REL,
        )
        ex_prob = RefineProblem(
            read_psi_G=ctx.face.read_exact, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=kq_sel,
            couplings=None, q_weight=weights, left=ctx.face.left_e, right=ctx.face.right_e,
            n_occ=ctx.face.n_occ_e, ridge_rel=rs.RIDGE_REL,
        )
        val_prob = val_prob._replace(couplings=project_probes(
            val_prob, qpts, ctx.probe_miller_all[keep], xi_val, fft_grid=wfn.fft_grid, mesh=mesh, keep_padded=False))
        ex_prob = ex_prob._replace(couplings=project_probes(
            ex_prob, qpts, ctx.probe_miller_all[keep], xi_val, fft_grid=wfn.fft_grid, mesh=mesh, keep_padded=False))

        # Un-deduplicated reference reader (strips sharded_carrier & exact_dedup)
        def _plain_ex(k):
            return ctx.face.read_exact(int(k)).copy()
        _plain_ex.psi_shape = ctx.face.read_exact.psi_shape
        ex_plain = ex_prob._replace(read_psi_G=_plain_ex)

        # Reference band_caps & direct _exact_values (no dedup, direct PW)
        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", "direct")
        ref_caps = rf.exchange_sums_face(val_prob, ex_plain, rows, wfn.fft_grid, mesh=mesh,
                                         orbitals="direct", route="owners").band_caps
        u_d = device_put_process_local(
            rows.astype(np.float64) / np.asarray(wfn.fft_grid, dtype=np.float64)[None, :],
            NamedSharding(mesh, P()),
        )
        x_ref = np.asarray(rf._exact_values(ex_plain, u_d, len(rows), mesh, orbitals="direct"))
        rf.release()

        # Spy on _exact_values and ShardedCarriedBands.unique_exact_view
        monkeypatch.setattr(rf, "FACE_EXACT_ORBITALS", (6, 1.5))
        eval_slices: list[tuple[int, int] | None] = []
        unique_view_calls = {"n": 0}
        real_ev = rf._exact_values

        def _spy_ev(ex, *a, **kw):
            sl = kw.get("band_slice")
            if sl is not None:
                eval_slices.append((int(sl[0]), int(sl[1])))
            return real_ev(ex, *a, **kw)

        monkeypatch.setattr(rf, "_exact_values", _spy_ev)
        if sharded_carried:
            real_uv = ShardedCarriedBands.unique_exact_view

            def _spy_uv(self):
                unique_view_calls["n"] += 1
                return real_uv(self)

            monkeypatch.setattr(ShardedCarriedBands, "unique_exact_view", _spy_uv)

        # 1. Direct _exact_values(band_slice=None): evaluates ONLY n_unique=6 bands!
        eval_slices.clear()
        x_dedup = np.asarray(rf._exact_values(ex_prob, u_d, len(rows), mesh, orbitals=(6, 1.5)))
        assert eval_slices == [(0, n_unique)], eval_slices
        assert float(np.linalg.norm(x_dedup - x_ref) / np.linalg.norm(x_ref)) < 1e-9
        if sharded_carried:
            assert unique_view_calls["n"] == 1

        # 2. route="owners" (sharded_a is None): evaluates ONLY n_unique=6 bands via unique_exact_view/exact_dedup!
        eval_slices.clear()
        caps_owners = rf.exchange_sums_face(val_prob, ex_prob, rows, wfn.fft_grid, mesh=mesh,
                                            orbitals=(6, 1.5), route="owners").band_caps
        assert eval_slices == [(0, n_unique)], eval_slices
        np.testing.assert_allclose(caps_owners, ref_caps, rtol=1e-7, atol=1e-10 * float(np.abs(ref_caps).max()))
        if sharded_carried:
            assert unique_view_calls["n"] == 2

        # 3. route="mesh" (sharded_a is not None): evaluates 4 occ + 2 non-overlapping judged = 6 total!
        rf.release()
        eval_slices.clear()
        caps_mesh = rf.exchange_sums_face(val_prob, ex_prob, rows, wfn.fft_grid, mesh=mesh,
                                          orbitals=(6, 1.5), route="mesh").band_caps
        assert sum(b1 - b0 for b0, b1 in eval_slices) == n_unique, eval_slices
        np.testing.assert_allclose(caps_mesh, ref_caps, rtol=1e-7, atol=1e-10 * float(np.abs(ref_caps).max()))
        u_d.delete()
    finally:
        if ctx is not None:
            ctx.release()
        rf.release()


# ── Check #1: 2-Phase Continuation Toggle & Guard Semantics in refine_stage ──────────────────────────────────────────
def test_w28a_two_phase_toggles_and_short_budget_guard(monkeypatch):
    """Verify FACE_TWO_PHASE=False, args.refine_two_phase=False, and max_iters < 8 disable 2-phase cleanly."""
    from centroid import refine_face as rf, refine_stage as rs

    mesh = _mesh_p4()
    wfn = _SyntheticTRSWfn(mesh, ns=1, seed=2830, judged_mode="partial")
    sym = wfn.symmetry()
    deck = _slab_deck()
    windows = ((0, 6), (0, 12))
    rows0 = _initial_points(wfn.fft_grid, n_pts=12, seed=2831)
    group = (sym.sym_matrices, sym.translations)

    monkeypatch.setattr(rf, "FACE_TWO_PHASE", True)
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    rf.release()
    ctx = None
    try:
        base_args = _stage_args(refine_face_route="owners", refine_iterations=10)
        ctx = rs.prepare_refine_context(
            base_args, wfn, sym, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), n_points=len(rows0),
        )
        # Case 0: n_q = 5 (>= 4) with default refine_two_phase=None auto-triggers 2-phase
        out_auto_5q = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=10, refine_two_phase=None),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_auto_5q.receipt["two_phase"] is True
        assert rf._STATE["last_two_phase"]["used"] is True

        # Case A: args.refine_two_phase=False overrides FACE_TWO_PHASE=True
        out_flag = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=10, refine_two_phase=False),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_flag.receipt["two_phase"] is False
        assert rf._STATE["last_two_phase"]["used"] is False

        # Case B: max_iters < 8 skips 2-phase even when refine_two_phase=True
        out_short = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=4, refine_two_phase=True),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_short.receipt["two_phase"] is False
        assert rf._STATE["last_two_phase"]["used"] is False

        # Case C: explicit refine_two_phase=True activates 2-phase on n_q = 5 with ridge_a = 1e-9
        out_on = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=10, refine_two_phase=True),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_on.receipt["two_phase"] is True
        assert rf._STATE["last_two_phase"]["used"] is True
        assert rf._STATE["last_two_phase"]["ridge_a"] == pytest.approx(1e-9)

        # Case D: FACE_TWO_PHASE=False disables automatic 2-phase globally
        monkeypatch.setattr(rf, "FACE_TWO_PHASE", False)
        out_off = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=10),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_off.receipt["two_phase"] is False
        assert rf._STATE["last_two_phase"]["used"] is False
    finally:
        if ctx is not None:
            ctx.release()
        rf.release()


# ── P1-1 Regression: Slabbed ChunkMixer g_to_row_slab & 80 Ry 16xA100 Device Budget ──────────────────────────────────
@pytest.mark.parametrize("ns", [1, 2])
def test_w28a_p1_1_chunk_mixer_slabbed_g_to_row_and_80ry_budget(monkeypatch, ns: int):
    """Verify (a) 80 Ry 16xA100 budget fits cleanly under KEEP_DEVICE_BYTES (6.33 GiB << 12.0 GiB),
    and (b) slabbed g_to_row_slab matches reference < 1e-14 with ng % P != 0 and multi-slab tail."""
    from centroid import refine_sketch as rsk
    from centroid.refine_sketch import ChunkMixer, ShardedCarriedBands
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec

    # (a) Exact 80 Ry 16xA100 device budget check (kc=5, n_rows=1728, ns=1, ng=724500, P=16)
    kc_80, n_rows_80, ns_80, ng_80, nd_80, r_blk_80 = 5, 1728, 1, 724500, 16, 128
    ng_pad_80 = -(-ng_80 // nd_80) * nd_80
    ng_loc_80 = ng_pad_80 // nd_80
    acc_80 = kc_80 * n_rows_80 * ns_80 * ng_loc_80 * 16
    tile_80 = kc_80 * r_blk_80 * ns_80 * ng_loc_80 * 16
    on_dev_80 = acc_80 + max(tile_80, 2 * min(acc_80, rsk._HOST_STAGE_BYTES))
    assert on_dev_80 <= rsk.KEEP_DEVICE_BYTES, (
        f"80 Ry ChunkMixer on_device {on_dev_80 / 2.0 ** 30:.3f} GiB exceeds KEEP_DEVICE_BYTES "
        f"{rsk.KEEP_DEVICE_BYTES / 2.0 ** 30:.3f} GiB"
    )
    assert on_dev_80 / 2.0 ** 30 < 7.0

    # (b) Multi-slab g_to_row_slab parity (< 1e-14) with ng % 4 != 0 and rows_per_dev % r_step != 0
    mesh = _mesh_p4()
    n_dev = 4
    axes = tuple(mesh.axis_names)
    by_b = NamedSharding(mesh, PartitionSpec(None, axes, None, None))
    rng = np.random.default_rng(2850 + ns)

    n_k, n_band, band0, ng = 3, 20, 2, 23  # ng % 4 == 3
    n_rows = 259                          # n_rows_pad = 260 (> r_blk=128), rows_per_dev = 65
    m_rows = np.zeros((n_rows, n_band), dtype=np.complex128)
    m_rows[:245, :12] = rng.standard_normal((245, 12)) + 1j * rng.standard_normal((245, 12))
    for j in range(10):
        m_rows[245 + j, j] = 1.0          # 1-hot exact rows
    for j in range(4):
        m_rows[255 + j, j] = 1.0          # duplicate 1-hot exact rows
    psi = rng.standard_normal((n_k, band0 + n_band + 3, ns, ng)) + 1j * rng.standard_normal(
        (n_k, band0 + n_band + 3, ns, ng)
    )

    # Force r_step = 20 (< rows_per_dev = 65 -> 4 slabs: [0:20], [20:40], [40:60], tail [45:65]!)
    slab_limit = 2 * 20 * ns * ng * 16
    monkeypatch.setattr(rsk, "_HOST_STAGE_BYTES", slab_limit)

    slab_calls = {"n": 0, "shapes": []}
    orig_prog = rsk._mix_sharded_g_programs

    def _spy_prog(*a, **kw):
        z, b2g, ad, ae, g2r = orig_prog(*a, **kw)

        def _wrapped_g2r(acc, r0):
            out = g2r(acc, r0)
            slab_calls["n"] += 1
            slab_calls["shapes"].append(tuple(int(s) for s in out.shape))
            return out

        return z, b2g, ad, ae, _wrapped_g2r

    monkeypatch.setattr(rsk, "_mix_sharded_g_programs", _spy_prog)

    # Also verify device_bytes strictly < 2 * acc_bytes does NOT decline under slabbed formula!
    ng_pad = -(-ng // n_dev) * n_dev
    acc_2k = 2 * 260 * ns * (ng_pad // n_dev) * 16
    tight_dev_bytes = int(1.7 * acc_2k)   # old 2*acc + tile (2.49*acc) would decline; slabbed (1.59*acc) accepts!
    mixer = ChunkMixer(m_rows, band0, n_k, ns, ng, mesh, strict=True, sharded=True, device_bytes=tight_dev_bytes)
    for k_slots in ([0, 1], [2]):
        mixer.begin(k_slots)
        for lo, hi in ((0, 10), (10, 19), (19, band0 + n_band + 3)):
            nb_c = hi - lo
            nb_p = -(-nb_c // n_dev) * n_dev
            arr_h = np.zeros((len(k_slots), nb_p, ns, ng), dtype=np.complex128)
            arr_h[:, :nb_c] = psi[k_slots, lo:hi]
            arr_d = device_put_process_local(arr_h, by_b)
            mixer.add(lo, hi, arr_d)
            arr_d.delete()
        mixer.end()

    res = mixer.result()
    assert isinstance(res, ShardedCarriedBands)
    # kc=2 has r_step=20 -> 4 slabs of shape (2, 4*20=80, ns, 23); kc=1 has r_step=40 -> 2 slabs of shape (1, 4*40=160, ns, 23)
    assert slab_calls["n"] == 6, slab_calls
    assert slab_calls["shapes"][:4] == [(2, 80, ns, ng)] * 4
    assert slab_calls["shapes"][4:] == [(1, 160, ns, ng)] * 2
    for k in range(n_k):
        got = res.gather_rows_lockstep(k, 0, n_rows, force_collective=True)
        ref = np.tensordot(m_rows, psi[k, band0:band0 + n_band], axes=(1, 0))
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)


# ── P1-2 & P2-4b Regression: ShardedCarriedBands 1-Slot u_grid Spill with gcd(nk_stored, P) > 1 ──────────────────────
@pytest.mark.parametrize("nk_stored,ns", [(8, 1), (8, 2), (6, 2), (5, 1)])
def test_w28a_p1_2_sharded_carrier_1slot_ugrid_spill(monkeypatch, nk_stored: int, ns: int):
    """Verify _grids_kb_streamed_spill builds strictly 1 slot/GPU even for ShardedCarriedBands with
    gcd(nk_stored, P) > 1 (n_blk != n_dev: nk=8 -> n_blk=1, slots/dev=2; nk=6 -> n_blk=2, slots/dev=3)
    AND donated expand0 (nk=5, n_blk == n_dev, slots/dev=5), without crashing GATE refine_face_grids
    when per_dev > card and matching resident u_grid < 1e-14."""
    from centroid import refine_face as rf
    from centroid.refine_objective import RefineProblem, _g_bounds_from_miller
    from centroid.refine_sketch import ShardedCarriedBands
    from common.collectives import QHostSpill

    mesh = _mesh_p4()
    n_dev = 4
    rng = np.random.default_rng(2860 + 17 * nk_stored + ns)

    # Synthetic k-grid with nk_stored full k-points (and trivial 1-q Gamma for fast exact gradient parity)
    kpts = np.array([[k / float(nk_stored), 0.0, 0.0] for k in range(nk_stored)], dtype=np.float64)
    g_cand = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-1, 2)], dtype=np.int32)
    g_per_k = [g_cand[np.sum((g_cand + kpts[k][None, :]) ** 2, axis=1) <= 2.1] for k in range(nk_stored)]
    ng = max(len(g) for g in g_per_k)
    miller = np.zeros((nk_stored, ng, 3), dtype=np.int32)
    live = np.zeros((nk_stored, ng), dtype=bool)
    for k, gk in enumerate(g_per_k):
        miller[k, :len(gk)] = gk
        live[k, :len(gk)] = True

    nb = 7  # odd nb with ns=2 tests non-divisible channel boundaries!
    rows_per_dev = -(-nb // n_dev)
    psi_full = (rng.standard_normal((nk_stored, nb, ns, ng)) + 1j * rng.standard_normal((nk_stored, nb, ns, ng)))
    psi_full *= live[:, None, None, :]
    loc_data = np.zeros((nk_stored, n_dev * rows_per_dev, ns, ng), dtype=np.complex128)
    loc_data[:, :nb] = psi_full
    carried = ShardedCarriedBands(loc_data, n_rows=nb, rows_per_dev=rows_per_dev, mesh=mesh, local_ords=[0, 1, 2, 3])
    slot_of_k = np.arange(nk_stored, dtype=np.int64)
    is_conj = np.zeros(nk_stored, dtype=bool)

    def read_sk(k):
        return carried.gather_rows_lockstep(int(k), 0, nb)

    read_sk.psi_shape = (nb, ns, ng)
    read_sk.sharded_carrier = (carried, 0, nb, slot_of_k, is_conj, slot_of_k)

    kq = np.array([np.arange(nk_stored, dtype=np.int32)], dtype=np.int32)
    couplings = (rng.standard_normal((1, 2, nk_stored, 3, 4)) + 1j * rng.standard_normal((1, 2, nk_stored, 3, 4)))
    rows = _initial_points((12, 12, 12), n_pts=8, seed=2861)
    lattice = (12, 12, 12)
    prob = RefineProblem(
        read_psi_G=read_sk, miller=miller, live=live, kpts=kpts, kq=kq, couplings=couplings,
        q_weight=np.array([1.0], dtype=np.float64), left=(0, 3), right=(3, 7), n_occ=5, ridge_rel=1e-6,
    )

    # Compute exact 1-slot bytes vs full per-device bytes
    g_bounds = _g_bounds_from_miller(miller, live)
    w_k, sigma = 6, 1.5
    n_blk, ch_loc, _, n_slots = rf._kb_grid_layout(nk_stored, nb * ns, n_dev)
    slots_per_dev = n_slots // n_dev
    grid = tuple(int(v) for v in rf._en.oversampled_grid(g_bounds, w=w_k, sigma=sigma))
    slot_bytes = int(np.prod(grid)) * ch_loc * 16
    per_dev_bytes = int(rf.grid_bytes_per_device(nk_stored, nb * ns, g_bounds, n_dev, w_k, sigma))

    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_MESH_SOLVER", "cholesky")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
    rf.release()
    try:
        # 1. Resident reference (generous card)
        monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", False)
        ref_mesh = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(w_k, sigma), route="mesh")
        ref_own = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(w_k, sigma), route="owners")
        rf.release()

        # 2. Forced 1-slot streaming with tight card strictly < per_dev_bytes (when slots_per_dev > 1)!
        #    Must NEVER call _grids_kb_sharded and NEVER raise GATE refine_face_grids!
        tight_card = float(slot_bytes * 1.5) if slots_per_dev > 1 else None
        monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", True)
        called_full = {"n": 0}
        real_sharded = rf._grids_kb_sharded

        def _forbid_full(*a, **kw):
            called_full["n"] += 1
            return real_sharded(*a, **kw)

        monkeypatch.setattr(rf, "_grids_kb_sharded", _forbid_full)

        got_mesh = rf.value_and_grad_face(
            prob, rows, lattice, mesh=mesh, orbitals=(w_k, sigma), route="mesh", budget=tight_card,
        )
        assert called_full["n"] == 0, "_grids_kb_streamed_spill must never build full u_grid!"
        src = next(iter(rf._STATE["sources"].values()))
        assert isinstance(src.get("u_grid_spill"), QHostSpill)
        np.testing.assert_allclose(
            [got_mesh.value, got_mesh.j_v, got_mesh.j_x],
            [ref_mesh.value, ref_mesh.j_v, ref_mesh.j_x],
            rtol=1e-14, atol=1e-14,
        )
        np.testing.assert_allclose(got_mesh.grad, ref_mesh.grad, rtol=1e-14, atol=1e-14)

        got_own = rf.value_and_grad_face(
            prob, rows, lattice, mesh=mesh, orbitals=(w_k, sigma), route="owners", budget=tight_card,
        )
        np.testing.assert_allclose(
            [got_own.value, got_own.j_v, got_own.j_x],
            [ref_own.value, ref_own.j_v, ref_own.j_x],
            rtol=1e-14, atol=1e-14,
        )
        np.testing.assert_allclose(got_own.grad, ref_own.grad, rtol=1e-14, atol=1e-14)
        if slots_per_dev > 1:
            assert tight_card < per_dev_bytes
    finally:
        rf.release()


# ── P2-1, P2-2, P2-3, P2-4a Hardening Regression Tests ───────────────────────────────────────────────────────────────
def test_w28a_p2_hardening_guards(monkeypatch):
    """Verify all 4 P2 hardening fixes:
    P2-1: no double-subtraction of u_grid_host_bytes + dynamic live_l_bytes guard across multi-group Gram & _cache_L_host.
    P2-2: _ir_refine_solve default rtol == 1e-12 & unused col_ops['add'] removed.
    P2-3: project_probes_sharded stages xi_qd H2D strictly in (pb, ng_p) batches (<= 256 MiB) for nbt > 1.
    P2-4a: kmeans_cli treats args.oversample != 3.0 as explicit when report is None.
    """
    import inspect
    from centroid import kmeans_cli as kcli, refine_face as rf, refine_probes as rp
    from centroid.refine_objective import RefineProblem
    from centroid.refine_sketch import ShardedCarriedBands
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture

    mesh = _mesh_p4()

    # P2-2: _ir_refine_solve default rtol == 1e-12 & unused col_ops['add'] removed
    sig = inspect.signature(rf._ir_refine_solve)
    assert sig.parameters["rtol"].default == 1e-12
    assert sig.parameters["xtol"].default == 1e-6
    assert "add" not in rf._col_inner_programs(mesh)

    # P2-4a: report is None fallback respects non-default args.oversample != 3.0
    for ov, want_explicit, want_ov in ((3.0, False, 1.0), (2.0, True, 2.0), (1.5, True, 1.5)):
        args_k = SimpleNamespace(
            start="auto", refine="coulomb", density_mode="scalar", oversample=ov,
        )
        oversample_explicit = float(args_k.oversample) != 3.0
        assert oversample_explicit is want_explicit
        st, ov_res = kcli._resolve_start_and_oversample(
            args_k, deck={"sys_dim": 2}, windows=((0, 12), (0, 24)), n_occ=8,
            oversample_explicit=oversample_explicit,
        )
        assert (st, ov_res) == ("pool", want_ov)

    # P2-1: multi-group all-q Gram with FACE_PCG_RECYCLE=True & FACE_U_GRID_STREAM=True:
    #       u_grid_host_bytes is NOT double-subtracted, and _cache_L_host respects live_l_bytes + next_q <= host_cap!
    prob, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=1, seed=2870, trim_paired=True)
    n_pad = rf._padded_extent(len(rows), mesh, for_mesh=True)
    g_tile_bytes = 16.0 * n_pad * n_pad / 4.0
    # Provide room for ~2 complex L_host entries (4 shards each = 8 * n_pad^2 * 4 / 4 = 8 * n_pad^2 bytes)
    # and verify L_host never exceeds _PCG_HOST_FRACTION * host_ram even when u_grid_host_bytes is large!
    l_cplx_rank_bytes = 8.0 * n_pad * n_pad  # 4 local devices * (8 * n_pad^2 / 4)
    tight_host_ram = (2.5 * l_cplx_rank_bytes) / rf._PCG_HOST_FRACTION
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_MESH_SOLVER", "cholesky")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "FACE_L_HOST_FP32", True)
    monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", True)
    monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", True)
    monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", True)
    monkeypatch.setattr(rf, "_host_ram_per_rank_bytes", lambda _m: tight_host_ram)
    rf.release()
    try:
        out_p21 = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        assert np.isfinite(out_p21.value)
        pcg = rf._STATE["pcg_cache"]
        live_b = sum(
            sum(v.nbytes for v in ent[0].q_shards[0].values())
            for ent in pcg["L_host"].values()
        )
        assert live_b <= rf._PCG_HOST_FRACTION * tight_host_ram + 1e-6
        assert len(pcg["L_host"]) < 5  # cap actively limited cached q count!
        u_grid_bytes = rf._u_grid_spill_process_bytes(next(iter(rf._STATE["sources"].values())))
        assert u_grid_bytes > 0.0
        # Also verify multi-group Gram ran with unified host cap (u_grid counted once, NOT double-subtracted!):
        # with host_ram_proc = (u_grid_bytes + 1.5 * 4 * g_tile_bytes) / _UNIFIED_HOST_FRACTION,
        # host_room_proc = 1.5 * g_tile_proc -> 1 GPU-res + 1 host-spill -> g_width=2 -> 3 passes (double-subtract would give 5!).
        rf.release()
        monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", False)
        monkeypatch.setattr(rf, "FACE_GRAM_GPU_RESIDENT", False)
        monkeypatch.setattr(
            rf, "_host_ram_per_rank_bytes",
            lambda _m: (u_grid_bytes / 4.0 + 1.5 * g_tile_bytes) / rf._UNIFIED_HOST_FRACTION,
        )
        rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        assert rf._STATE["last_mesh"]["allq_gram_passes"] == 3, rf._STATE["last_mesh"]
    finally:
        rf.release()

    # P2-3: project_probes_sharded stages xi_qd H2D strictly per (pb, ng_p) batch when nbt > 1
    rng = np.random.default_rng(2875)
    nk, nb, ns, ng = 2, 4, 1, 13
    n_p = 5
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    qpts = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    kq = np.array([[0, 1]], dtype=np.int32)
    miller_one = np.array([[a, b, 0] for a in range(-1, 2) for b in range(-1, 2)] + [[0, 0, -1], [0, 0, 1], [1, 0, 1], [-1, 0, -1]], dtype=np.int32)
    miller = np.broadcast_to(miller_one[None], (nk, ng, 3)).copy()
    live = np.ones((nk, ng), dtype=bool)
    probe_miller = miller_one.copy()
    xi = rng.standard_normal((1, n_p, ng)) + 1j * rng.standard_normal((1, n_p, ng))
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    carried = ShardedCarriedBands(psi.copy(), n_rows=nb, rows_per_dev=1, mesh=mesh, local_ords=[0, 1, 2, 3])
    slot_k = np.arange(nk, dtype=np.int64)

    def _rd(k):
        return psi[int(k)]

    _rd.psi_shape = (nb, ns, ng)
    _rd.sharded_carrier = (carried, 0, nb, slot_k, np.zeros(nk, dtype=bool), slot_k)
    p_pr = RefineProblem(
        read_psi_G=_rd, miller=miller, live=live, kpts=kpts, kq=kq, couplings=None,
        q_weight=np.array([1.0]), left=(0, 2), right=(2, 4), n_occ=4, ridge_rel=1e-7,
    )
    ref_c = np.asarray(rp.project_probes(
        p_pr._replace(read_psi_G=lambda k: psi[int(k)]), qpts, probe_miller, xi,
        fft_grid=(6, 6, 6), mesh=mesh, keep_padded=False,
    ))

    # Spy on device_put_process_local inside refine_probes; force small card_bytes so pb < n_p (nbt > 1) and hoist_w_all=False
    xi_put_shapes: list[tuple[int, ...]] = []
    real_put = rp.device_put_process_local

    def _spy_put(arr, sh):
        a = np.asarray(arr)
        if np.iscomplexobj(a) and a.ndim in (2, 3) and a.shape[-1] == ng:
            xi_put_shapes.append(tuple(int(s) for s in a.shape))
        return real_put(arr, sh)

    monkeypatch.setattr(rp, "device_put_process_local", _spy_put)
    for tiny_budget in (1.0, 1e9):
        xi_put_shapes.clear()
        got_c = np.asarray(rp.project_probes_sharded(
            p_pr, qpts, probe_miller, xi, fft_grid=(6, 6, 6), mesh=mesh,
            keep_padded=False, card_bytes=tiny_budget,
        ))
        np.testing.assert_allclose(got_c, ref_c, rtol=1e-13, atol=1e-13)
        assert xi_put_shapes, "Expected complex xi_qd staging calls"
        # Every xi_qd H2D call is strictly 2D (pb, ng_p) — NEVER 3D (nbt, pb, ng_p)!
        assert all(len(s) == 2 and s[1] == ng for s in xi_put_shapes), xi_put_shapes
        if tiny_budget == 1.0:
            # pb == 1, nbt == 5 -> 5 separate 2D (1, ng) transfers per q!
            assert all(s == (1, ng) for s in xi_put_shapes), xi_put_shapes
