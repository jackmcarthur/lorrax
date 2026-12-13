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
    args = _stage_args()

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

        # 3. Verify 2-phase continuation telemetry
        r_opt = res_opt.receipt
        tp_info = rf._STATE.get("last_two_phase") or {}
        assert r_opt["two_phase"] is True and tp_info.get("used") is True
        assert len(tp_info.get("q_subset", ())) == 2
        assert tp_info["evals_a"] > 0 and tp_info["evals_b"] > 0
        assert r_opt["q_eval"] == 5 and r_opt["n_q"] == 9 and r_opt["use_ibz"] is True
        assert r_opt["closed_wfn_ops"] is True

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
        # Case A: args.refine_two_phase=False overrides FACE_TWO_PHASE=True
        out_flag = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=10, refine_two_phase=False),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_flag.receipt["two_phase"] is False
        assert rf._STATE["last_two_phase"]["used"] is False

        # Case B: max_iters < 8 skips 2-phase even when FACE_TWO_PHASE=True
        out_short = rs.refine_selection(
            _stage_args(refine_face_route="owners", refine_iterations=4),
            wfn, sym, rows0, wfn.fft_grid, group=group, windows=windows,
            deck=deck, mesh=mesh, log=SimpleNamespace(info=lambda _m: None), accept_cap=True, context=ctx,
        )
        assert out_short.receipt["two_phase"] is False
        assert rf._STATE["last_two_phase"]["used"] is False

        # Case C: FACE_TWO_PHASE=False disables 2-phase globally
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
