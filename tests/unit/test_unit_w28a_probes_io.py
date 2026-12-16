"""Wave 28A unit & parity tests covering all 4 Builder 1 deliverables:

1. G-sharded ``ChunkMixer(sharded=True)`` (``lax.all_to_all`` band -> G, sparse-support dense tiles,
   zero-GEMM 1-hot exact scatter, zero-support chunk skipping, exact ``< 1e-13`` parity for P=1 & P=4).
2. ``sys_dim < 3`` vacuum-slab default ``--start`` policy in ``kmeans_cli`` (defaults ``--start auto``
   with ``--refine coulomb`` and unoccupied bands to unpruned full-window ``pool`` ``oversample=1.0``,
   preserving explicit overrides and 3D bulk ``density`` behavior).
3. ``ShardedCarriedBands`` exact-band deduplication (``unique_exact_bands``, ``with_exact_dedup``,
   ``unique_exact_view``, ``narrow_view`` preservation, physical RAM reduction, bit-exact reads).
4. ``project_probes_sharded`` G-sharded ``all_to_all`` + GPU-direct staging + fused Call 1+2
   (``split_probe_couplings``) + exact spinless TRS Occ x Occ pairing (``< 1e-13`` exact parity across
   P=1 & P=4, ``ns=1`` TRS / non-TRS, ``ns=2`` spinor TRS, arbitrary complex phases at TRIM Gamma,
   ``ng % P != 0``, ``nq % P != 0``, ``lb_tot`` padding, ``keep_padded=True/False``, and streaming fallback).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

jax.config.update("jax_enable_x64", True)


def _make_mesh(n_dev: int) -> Mesh:
    devs = jax.devices()
    if len(devs) < n_dev:
        pytest.skip(f"need {n_dev} JAX devices, got {len(devs)}")
    if n_dev == 1:
        return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))
    if n_dev == 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs[:n_dev]).reshape(n_dev, 1), ("x", "y"))


def _mesh_gather(arr) -> np.ndarray:
    if isinstance(arr, jax.Array):
        return np.asarray(jax.device_get(arr))
    return np.asarray(arr)


# ── Deliverable 1: G-sharded ChunkMixer(sharded=True) ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n_dev", [1, 4])
@pytest.mark.parametrize("ns", [1, 2])
def test_chunk_mixer_sharded_g_parity_and_zero_skip(n_dev: int, ns: int, monkeypatch):
    """G-sharded ChunkMixer matches host matmul to < 1e-13 across multi-tile dense, 1-hot, duplicate 1-hot,
    zero rows, non-divisible ng & n_rows, and skips band_to_g on zero-support band chunks."""
    from centroid import refine_sketch as rs
    from centroid.refine_sketch import ChunkMixer, ShardedCarriedBands
    from common.collectives import device_put_process_local

    mesh = _make_mesh(n_dev)
    axes = tuple(mesh.axis_names)
    by_b = NamedSharding(mesh, PartitionSpec(None, axes, None, None))
    rng = np.random.default_rng(2810 + 17 * n_dev + ns)

    n_k, n_band, band0, ng = 3, 48, 5, 19   # ng % 4 != 0
    # n_rows = 143 (> 128 -> multi-tile with shifted win_start, and 143 % 4 != 0)
    n_rows = 143
    m_rows = np.zeros((n_rows, n_band), dtype=np.complex128)
    # Rows 0..19: dense support ONLY on bands [0, 16)
    m_rows[0:20, 0:16] = rng.standard_normal((20, 16)) + 1j * rng.standard_normal((20, 16))
    # Rows 20..23: identically zero rows
    # Rows 24..39: 1-hot exact rows on bands [0, 16)
    for j in range(16):
        m_rows[24 + j, j] = 1.0
    # Rows 40..47: duplicate 1-hot exact rows on bands [0, 8) (tests multi-layer _exact_layers!)
    for j in range(8):
        m_rows[40 + j, j] = 1.0
    # Rows 48..127: dense support ONLY on bands [32, 48) (leaving bands [16, 32) completely empty!)
    m_rows[48:128, 32:48] = rng.standard_normal((80, 16)) + 1j * rng.standard_normal((80, 16))
    # Rows 128..142: mixed tail tile (> 128) with BOTH dense rows and 1-hot rows on bands [32, 48)
    m_rows[128:135, 32:48] = rng.standard_normal((7, 16)) + 1j * rng.standard_normal((7, 16))
    for j in range(8):
        m_rows[135 + j, 36 + j] = 1.0

    psi_full = (rng.standard_normal((n_k, band0 + n_band + 6, ns, ng))
                + 1j * rng.standard_normal((n_k, band0 + n_band + 6, ns, ng)))

    mixer = ChunkMixer(m_rows, band0, n_k, ns, ng, mesh, strict=True, sharded=True)
    # Instrument band_to_g to verify zero-support chunk [band0+16, band0+32) skips GPU work!
    b2g_calls = {"n": 0}
    orig_prog = rs._mix_sharded_g_programs

    def _wrapped_prog(*a, **kw):
        z, b2g, ad, ae, g2r = orig_prog(*a, **kw)

        def _count_b2g(x):
            b2g_calls["n"] += 1
            return b2g(x)

        return z, _count_b2g, ad, ae, g2r

    monkeypatch.setattr(rs, "_mix_sharded_g_programs", _wrapped_prog)

    # Band chunks spanning before band0, active [0..16), empty [16..32), active [32..48), and past end
    chunks = [(0, 12), (12, 21), (21, 37), (37, 49), (49, 58)]
    for k_slots in ([0], [1, 2]):
        mixer.begin(k_slots)
        for lo, hi in chunks:
            nb_c = hi - lo
            nb_p = -(-nb_c // n_dev) * n_dev
            arr_h = np.zeros((len(k_slots), nb_p, ns, ng), dtype=np.complex128)
            arr_h[:, :nb_c] = psi_full[k_slots, lo:hi]
            arr_d = device_put_process_local(arr_h, by_b)
            mixer.add(lo, hi, arr_d)
            arr_d.delete()
        mixer.end()

    res = mixer.result()
    assert isinstance(res, ShardedCarriedBands)
    assert res.shape == (n_k, n_rows, ns, ng)
    # Only chunks touching [band0, band0+16) or [band0+32, band0+48) invoke band_to_g:
    # (0,12)->[5,12) active, (12,21)->[12,21) active, (21,37)->[21,37)=rel[16,32) ZERO-SUPPORT SKIPPED!,
    # (37,49)->rel[32,44) active, (49,58)->rel[44,48) active => 4 calls per k-chunk x 2 k-chunks = 8!
    assert b2g_calls["n"] == 8

    for k in range(n_k):
        got = res.gather_rows_lockstep(k, 0, n_rows, force_collective=(n_dev > 1))
        ref = np.tensordot(m_rows, psi_full[k, band0:band0 + n_band], axes=(1, 0))
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


# ── Deliverable 2: sys_dim < 3 vacuum-slab --start default ───────────────────────────────────────────────────────────
def test_vacuum_slab_default_start_policy():
    """Low-dimensional vacuum cells (sys_dim < 3) with unoccupied fit bands default --start auto to unpruned
    full-window pool (oversample=1.0), while explicit overrides and 3D bulk stay untouched."""
    from centroid.kmeans_cli import _resolve_start_and_oversample, _stage_total, _start_mode
    from centroid.production_output import kmeans_parameter_rows

    def _args(**kw):
        base = dict(start="auto", refine="coulomb", density_mode="scalar", oversample=2.0,
                    n_centroids=60000, n_centroids_default=False, seed=42, no_symmetries=False,
                    fit_window="0:1216,0:20032", input=None, tolerance=5.0, weight_power=5.0 / 6.0,
                    sketch_rows=0, sketch_block=0, sketch_gamma=0.5, starts=0,
                    refine_sketch=None, refine_tol=None)
        base.update(kw)
        return SimpleNamespace(**base)

    # 1. 2D / 1D / 0D vacuum cells with conduction bands in fit window -> ('pool', 1.0)
    for dim in (2, 1, 0):
        a = _args()
        st, ov = _resolve_start_and_oversample(
            a, deck={"sys_dim": dim}, windows=((0, 1216), (0, 20032)), n_occ=832, oversample_explicit=False)
        assert (st, ov) == ("pool", 1.0)
        assert _start_mode(a, deck={"sys_dim": dim}, windows=((0, 1216), (0, 20032)), n_occ=832) == "pool"
        # Unpruned pool + refine -> 3 stages (weight, k-means, refine; NO QRCP prune stage!)
        assert _stage_total(a, start_resolved=st, oversample=ov) == 3

        # Explicit --oversample CLI override is honored
        st2, ov2 = _resolve_start_and_oversample(
            a, deck={"sys_dim": dim}, windows=((0, 1216), (0, 20032)), n_occ=832, oversample_explicit=True)
        assert (st2, ov2) == ("pool", 2.0)
        assert _stage_total(a, start_resolved=st2, oversample=ov2) == 4

    # 2. Occupied-only window on 2D slab -> still ('density', 1.0)
    a_occ = _args()
    assert _resolve_start_and_oversample(
        a_occ, deck={"sys_dim": 2}, windows=((0, 832), (0, 832)), n_occ=832) == ("density", 1.0)

    # 3. Explicit --start density on 2D slab -> preserved!
    a_den = _args(start="density")
    assert _resolve_start_and_oversample(
        a_den, deck={"sys_dim": 2}, windows=((0, 1216), (0, 20032)), n_occ=832) == ("density", 1.0)

    # 4. Explicit --start pool on 2D slab -> keeps args.oversample!
    a_pool = _args(start="pool", oversample=2.5)
    assert _resolve_start_and_oversample(
        a_pool, deck={"sys_dim": 2}, windows=((0, 1216), (0, 20032)), n_occ=832) == ("pool", 2.5)

    # 5. 3D bulk (sys_dim == 3) and unknown (sys_dim is None) -> unchanged ('density', 1.0)!
    for deck in ({"sys_dim": 3}, {}, None):
        a_3d = _args()
        assert _resolve_start_and_oversample(
            a_3d, deck=deck, windows=((0, 1216), (0, 20032)), n_occ=832) == ("density", 1.0)

    # 6. Current density channel shares charge's unified start rule; --refine none stays ('pool', args.oversample)
    assert _resolve_start_and_oversample(
        _args(density_mode="current"), deck={"sys_dim": 2}, windows=((0, 1216), (0, 20032)), n_occ=832
    ) == ("pool", 1.0)
    assert _resolve_start_and_oversample(
        _args(density_mode="current"), deck={"sys_dim": 3}, windows=((0, 1216), (0, 20032)), n_occ=832
    ) == ("density", 1.0)
    assert _resolve_start_and_oversample(
        _args(refine="none"), deck={"sys_dim": 2}, windows=((0, 1216), (0, 20032)), n_occ=832
    ) == ("pool", 2.0)

    # 7. PARAMETERS table truthfully prints oversample = 1 (no prune) with source 'auto'
    rows = kmeans_parameter_rows(
        _args(), source=lambda _f: "default", start_resolved="pool", oversample_resolved=1.0,
    )
    by_name = {r.name: (r.value, r.source) for r in rows}
    assert by_name["start"] == ("pool", "default")
    assert by_name["oversample"] == ("1 (no prune)", "auto")


# ── Deliverable 3: ShardedCarriedBands exact-band deduplication ──────────────────────────────────────────────────────
def test_sharded_carried_bands_exact_dedup_and_narrow_view():
    """Verify unique_exact_bands, ShardedCarriedBands.with_exact_dedup, unique_exact_view, physical RAM savings,
    exact parity vs undeduped carrier, and narrow_view preservation across subset / partial / disjoint / empty."""
    from centroid.refine_sketch import (
        ChunkMixer, carried_rows, sketch_plan, unique_exact_bands,
    )
    from common.collectives import device_put_process_local

    # 1. Pure index-map edge cases
    u, jm, om, oij = unique_exact_bands(np.arange(0, 12), np.arange(0, 8))
    np.testing.assert_array_equal(u, np.arange(0, 12))
    np.testing.assert_array_equal(u[jm], np.arange(0, 12))
    np.testing.assert_array_equal(u[om], np.arange(0, 8))
    np.testing.assert_array_equal(oij, np.arange(0, 8))

    u2, jm2, om2, oij2 = unique_exact_bands(np.arange(4, 12), np.arange(0, 8))
    assert len(u2) == 12
    assert oij2 is None
    np.testing.assert_array_equal(u2[jm2], np.arange(4, 12))
    np.testing.assert_array_equal(u2[om2], np.arange(0, 8))

    u3, jm3, om3, oij3 = unique_exact_bands(np.arange(10, 14), np.arange(0, 6))
    assert len(u3) == 10
    assert oij3 is None
    np.testing.assert_array_equal(u3[jm3], np.arange(10, 14))
    np.testing.assert_array_equal(u3[om3], np.arange(0, 6))

    u4, jm4, om4, oij4 = unique_exact_bands(np.arange(0, 4), np.array([], dtype=np.int64))
    assert len(u4) == 4 and len(om4) == 0 and len(oij4) == 0

    # 2. End-to-end ShardedCarriedBands dedup + narrow_view + unique_exact_view on 2x2 mesh
    mesh = _make_mesh(4)
    by_b = NamedSharding(mesh, PartitionSpec(None, tuple(mesh.axis_names), None, None))
    rng = np.random.default_rng(2830)
    nk, nb, ns, ng = 3, 24, 1, 17
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))

    kept_blocks, _, _, _ = sketch_plan((0, 14), (0, 24), 10, (8, 8, 12), seed=7, real=True)
    targ_blocks, _, _, _ = sketch_plan((0, 14), (0, 24), 10, (4, 4, 8), seed=7, real=True)
    n_sk_kept = sum(int(m.shape[0]) for _, _, m in kept_blocks)  # 28

    for judged, occ in (
        (np.arange(0, 14, dtype=np.int64), np.arange(0, 10, dtype=np.int64)),   # occ subset judged
        (np.arange(6, 14, dtype=np.int64), np.arange(0, 10, dtype=np.int64)),   # partial overlap
        (np.arange(10, 14, dtype=np.int64), np.arange(0, 8, dtype=np.int64)),   # disjoint
    ):
        bands_full = np.concatenate([judged, occ])
        ub, jm, om, oij = unique_exact_bands(judged, occ)

        m_dedup = carried_rows(kept_blocks, nb, ub)
        m_full = carried_rows(kept_blocks, nb, bands_full)

        def _run_mix(m_mat):
            mx = ChunkMixer(m_mat, 0, nk, ns, ng, mesh, strict=True, sharded=True)
            mx.begin(range(nk))
            arr_d = device_put_process_local(np.ascontiguousarray(psi), by_b)
            mx.add(0, nb, arr_d)
            arr_d.delete()
            mx.end()
            return mx.result()

        c_dedup_raw = _run_mix(m_dedup)
        c_full = _run_mix(m_full)
        if len(ub) < len(bands_full):
            assert c_dedup_raw.host_bytes < c_full.host_bytes

        c_dedup = c_dedup_raw.with_exact_dedup(n_sk_kept, ub, jm, om, occ_in_judged=oij)
        assert c_dedup.shape == c_full.shape
        assert c_dedup.n_exact_unique == len(ub)
        assert c_dedup.local_data is c_dedup_raw.local_data  # zero-copy!

        for k in range(nk):
            got = c_dedup.gather_rows_lockstep(k, 0, c_dedup.n_rows, force_collective=True)
            ref = c_full.gather_rows_lockstep(k, 0, c_full.n_rows, force_collective=True)
            np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)
            u_got = c_dedup.unique_exact_view().gather_rows_lockstep(k, 0, len(ub), force_collective=True)
            np.testing.assert_allclose(u_got, psi[k, ub], rtol=1e-14, atol=1e-14)

        # Narrow view preserves exact dedup metadata and matches undeduped narrowed carrier bit-for-bit
        n_dedup, n_sk_d, ex_d = c_dedup.narrow_view(kept_blocks, targ_blocks, n_sk_kept)
        n_full, n_sk_f, ex_f = c_full.narrow_view(kept_blocks, targ_blocks, n_sk_kept)
        assert (n_sk_d, ex_d) == (n_sk_f, ex_f)
        assert n_dedup.n_exact_unique == len(ub)
        assert (n_dedup.occ_in_judged is None) == (oij is None)
        for k in range(nk):
            got_n = n_dedup.gather_rows_lockstep(k, 0, n_dedup.n_rows, force_collective=True)
            ref_n = n_full.gather_rows_lockstep(k, 0, n_full.n_rows, force_collective=True)
            np.testing.assert_allclose(got_n, ref_n, rtol=1e-14, atol=1e-14)
            u_n = n_dedup.unique_exact_view().gather_rows_lockstep(k, 0, len(ub), force_collective=True)
            np.testing.assert_allclose(u_n, psi[k, ub], rtol=1e-14, atol=1e-14)

        # to_k_sharded_device matches undeduped reference
        k_slots = np.arange(nk, dtype=np.int32)
        k_is_conj = np.zeros(nk, dtype=bool)
        d_dedup = n_dedup.to_k_sharded_device(
            k_slots, k_is_conj, k_slots, k_slots, None, None, None, ex_d, n_dedup.n_rows, mesh, force_collective=True)
        d_full = n_full.to_k_sharded_device(
            k_slots, k_is_conj, k_slots, k_slots, None, None, None, ex_f, n_full.n_rows, mesh, force_collective=True)
        np.testing.assert_allclose(_mesh_gather(d_dedup), _mesh_gather(d_full), rtol=1e-14, atol=1e-14)
        d_dedup.delete()
        d_full.delete()


# ── Deliverable 4: project_probes_sharded G-sharded all_to_all + GPU staging + fused + spinless TRS ─────────────────
def _build_synthetic_3x3_crystal(mesh, *, ns: int, has_trs: bool, n_band: int = 8,
                                 left: tuple[int, int] = (0, 7), right: tuple[int, int] = (7, 12),
                                 dedup_occ: bool = True, narrow_scale: bool = False, seed: int = 2840):
    """Build a synthetic 3x3x1 crystal (9 full-BZ k, 1 TRIM Gamma with arbitrary complex phase + 4 non-TRIM
    TRS pairs, nonzero Umklapp G_0, non-divisible ng=23, nq=5) with ShardedCarriedBands and brute ground truth."""
    from centroid.refine_probes import RefineProblem
    from centroid.refine_probes import draw_probes
    from centroid.refine_sketch import ChunkMixer, apply_trs_G, unique_exact_bands
    from common.collectives import device_put_process_local

    rng = np.random.default_rng(seed)
    # 3x3x1 k-grid in [-1/3, 0, +1/3] x [-1/3, 0, +1/3] x {0} -> 1 TRIM (Gamma) + 4 non-TRIM pairs
    k_list = [[i / 3.0, j / 3.0, 0.0] for i in (0, 1, 2) for j in (0, 1, 2)]
    kpts = np.asarray(k_list, dtype=np.float64)
    n_k = len(kpts)

    # 5 q-points (nq % 4 != 0!) including q=0 and non-zero q causing Umklapp shifts
    q_idx = [0, 1, 2, 3, 4]
    qpts = kpts[q_idx].copy()
    nq = len(qpts)
    kq = np.empty((nq, n_k), dtype=np.int32)
    for iq in range(nq):
        for ik in range(n_k):
            target = kpts[ik] + qpts[iq]
            diff = kpts - target[None, :]
            dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
            kq[iq, ik] = int(np.argmin(dist))

    # G-sphere with non-divisible ng = 23 (21 live + 2 dead padded slots, symmetric under -G - G_shift!)
    base_g = np.array([
        [0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1], [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
        [1, 0, 1], [-1, 0, -1], [0, 1, 1], [0, -1, -1],
        [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [1, 1, 1], [-1, -1, -1],
    ], dtype=np.int64)
    ng_live = len(base_g)
    ng = ng_live + 2   # 23 (not divisible by 4!)

    # Pair k with -k (mod Z^3)
    k_minus = np.empty(n_k, dtype=np.int64)
    for i in range(n_k):
        diff = kpts + kpts[i][None, :]
        dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
        k_minus[i] = int(np.argmin(dist))

    miller = np.zeros((n_k, ng, 3), dtype=np.int64)
    live = np.zeros((n_k, ng), dtype=bool)
    for i in range(n_k):
        # Shift Miller vectors for k > -k by -round(k + (-k)) so G -> -G - G_shift is an EXACT bijection!
        jm = int(k_minus[i])
        if i <= jm:
            miller[i, :ng_live] = base_g
        else:
            g_shift = np.rint(kpts[jm] + kpts[i]).astype(np.int64)
            # Permute order too so _trs_g_gather_map must actually gather non-trivially!
            perm = rng.permutation(ng_live)
            miller[i, :ng_live] = (-base_g - g_shift[None, :])[perm]
        live[i, :ng_live] = True

    # Build stored wavefunctions on either 5 TRS-IBZ slots or 9 full-BZ slots
    if has_trs:
        parents = []
        pos_of = {}
        slot_of_k = np.empty(n_k, dtype=np.int32)
        is_conj_of_k = np.zeros(n_k, dtype=bool)
        k_par_of_k = np.empty(n_k, dtype=np.int32)
        for i in range(n_k):
            jm = int(k_minus[i])
            rep_k = min(i, jm)
            if rep_k not in pos_of:
                pos_of[rep_k] = len(parents)
                parents.append(rep_k)
            slot_of_k[i] = pos_of[rep_k]
            is_conj_of_k[i] = (i > jm)
            k_par_of_k[i] = rep_k
        n_stored = len(parents)
        psi_stored = (rng.standard_normal((n_stored, n_band, ns, ng))
                      + 1j * rng.standard_normal((n_stored, n_band, ns, ng)))
        for s_i, kp in enumerate(parents):
            psi_stored[s_i, :, :, ~live[kp]] = 0.0
    else:
        n_stored = n_k
        slot_of_k = np.arange(n_k, dtype=np.int32)
        is_conj_of_k = np.zeros(n_k, dtype=bool)
        k_par_of_k = np.arange(n_k, dtype=np.int32)
        psi_stored = (rng.standard_normal((n_k, n_band, ns, ng))
                      + 1j * rng.standard_normal((n_k, n_band, ns, ng)))
        for i in range(n_k):
            psi_stored[i, :, :, ~live[i]] = 0.0

    # Construct full-BZ wavefunctions for brute-force reference
    psi_full = np.zeros((n_k, n_band, ns, ng), dtype=np.complex128)
    for i in range(n_k):
        raw = psi_stored[int(slot_of_k[i])]
        if bool(is_conj_of_k[i]):
            kp = int(k_par_of_k[i])
            psi_full[i] = apply_trs_G(raw, miller[kp], live[kp], kpts[kp], miller[i], live[i], kpts[i])
        else:
            psi_full[i] = raw * live[i][None, None, :]

    # Build ShardedCarriedBands with optional exact-band deduplication & row scaling
    judged = np.arange(left[0], left[1], dtype=np.int64)
    n_occ = right[1] - right[0]
    occ = np.arange(0, n_occ, dtype=np.int64)
    n_sk_pre = 2   # 2 dummy prefix rows so row_off > 0 is also exercised!
    ub, jm, om, oij = unique_exact_bands(judged, occ)
    if dedup_occ:
        m_mat = np.zeros((n_sk_pre + len(ub), n_band), dtype=np.complex128)
        m_mat[:n_sk_pre] = rng.standard_normal((n_sk_pre, n_band))
        for i, b in enumerate(ub):
            m_mat[n_sk_pre + i, b] = 1.0
    else:
        bands_cat = np.concatenate([judged, occ])
        m_mat = np.zeros((n_sk_pre + len(bands_cat), n_band), dtype=np.complex128)
        m_mat[:n_sk_pre] = rng.standard_normal((n_sk_pre, n_band))
        for i, b in enumerate(bands_cat):
            m_mat[n_sk_pre + i, b] = 1.0

    n_dev = int(mesh.devices.size)
    by_b = NamedSharding(mesh, PartitionSpec(None, tuple(mesh.axis_names), None, None))
    mx = ChunkMixer(m_mat, 0, n_stored, ns, ng, mesh, strict=True, sharded=True)
    mx.begin(range(n_stored))
    nb_pad = -(-n_band // n_dev) * n_dev
    arr_h = np.zeros((n_stored, nb_pad, ns, ng), dtype=np.complex128)
    arr_h[:, :n_band] = psi_stored
    arr_d = device_put_process_local(arr_h, by_b)
    mx.add(0, n_band, arr_d)
    arr_d.delete()
    mx.end()
    carried = mx.result()
    if dedup_occ:
        carried = carried.with_exact_dedup(n_sk_pre, ub, jm, om, occ_in_judged=oij)
    if narrow_scale:
        # Apply non-unit row_scale on first 2 prefix rows and keep exact rows at scale 1.0 (or 1.25 on row 0)
        rm = np.arange(carried.n_rows, dtype=np.int64) if carried.row_map is None else carried.row_map.copy()
        rs_arr = np.ones(carried.n_rows, dtype=np.float64) if carried.row_scale is None else carried.row_scale.copy()
        rs_arr[n_sk_pre] = 1.25   # test non-unit scale on first judged row!
        from centroid.refine_sketch import ShardedCarriedBands
        carried = ShardedCarriedBands(
            carried.local_data, n_rows=carried.n_rows, rows_per_dev=carried.rows_per_dev,
            mesh=carried.mesh, local_ords=carried.local_ords,
            row_map=rm, row_scale=rs_arr, raw_n_rows=carried.raw_n_rows,
            unique_exact_bands=carried.unique_exact_bands,
            judged_in_unique=carried.judged_in_unique,
            occ_in_unique=carried.occ_in_unique,
            occ_in_judged=carried.occ_in_judged,
            exact_unique_offset=carried.exact_unique_offset,
        )

    n_j, n_o = len(judged), len(occ)

    def read_psi_G(k):
        ki = int(k)
        sl = int(slot_of_k[ki])
        raw = carried.gather_rows_lockstep(sl, n_sk_pre, n_sk_pre + n_j + n_o)
        if bool(is_conj_of_k[ki]):
            kp = int(k_par_of_k[ki])
            return apply_trs_G(raw, miller[kp], live[kp], kpts[kp], miller[ki], live[ki], kpts[ki])
        return raw * live[ki][None, None, :]

    read_psi_G.psi_shape = (n_j + n_o, ns, ng)
    read_psi_G.sharded_carrier = (carried, n_sk_pre, n_j + n_o, slot_of_k, is_conj_of_k, k_par_of_k)

    # Probe sphere & colored probes
    probe_miller = base_g[:13].copy()
    sqrt_v = rng.uniform(0.3, 1.8, size=(nq, len(probe_miller)))
    xi = draw_probes(sqrt_v, n_random=6, n_det=2, seed=seed + 11)   # n_p = 8
    fft_grid = (16, 16, 12)

    problem = RefineProblem(
        read_psi_G=read_psi_G, miller=miller, live=live, kpts=kpts, kq=kq,
        couplings=None, q_weight=np.ones(nq, dtype=np.float64) / nq,
        left=(0, n_j), right=(n_j, n_j + n_o), n_occ=n_j + n_o,
    )
    return problem, qpts, probe_miller, xi, fft_grid


def _brute_couplings(problem, qpts, probe_miller, xi) -> np.ndarray:
    """Direct exact NumPy sum_G xi[q, p, G_p] c_{k,m}(G_l) c^*_{kp,n}(G_r) delta_{G_p + G_l + g0, G_r}."""
    miller = np.asarray(problem.miller, dtype=np.int64)
    live = np.asarray(problem.live, dtype=bool)
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    kq = np.asarray(problem.kq, dtype=np.int32)
    pm = np.asarray(probe_miller, dtype=np.int64)
    (l0, l1), (r0, r1) = problem.left, problem.right
    nl, nr = l1 - l0, r1 - r0
    nq, n_p, _ = xi.shape
    n_k = len(kpts)
    psi_all = [np.asarray(problem.read_psi_G(k), dtype=np.complex128) for k in range(n_k)]
    out = np.zeros((nq, n_p, n_k, nl, nr), dtype=np.complex128)
    for q in range(nq):
        for k in range(n_k):
            kp = int(kq[q, k])
            g0 = np.rint(kpts[k] + qpts[q] - kpts[kp]).astype(np.int64)
            gl_pos = np.flatnonzero(live[k])
            gr_pos = np.flatnonzero(live[kp])
            cl = psi_all[k][l0:l1, :, gl_pos]    # (nl, ns, ngl)
            cr = psi_all[kp][r0:r1, :, gr_pos]   # (nr, ns, ngr)
            gr_map = {tuple(int(v) for v in miller[kp, g]): idx for idx, g in enumerate(gr_pos)}
            for igp, gp in enumerate(pm):
                # Find (il, ir) with miller[k, gl_pos[il]] + gp + g0 == miller[kp, gr_pos[ir]]
                ls, rs = [], []
                for il, g in enumerate(gl_pos):
                    target = tuple(int(v) for v in (miller[k, g] + gp + g0))
                    ir = gr_map.get(target)
                    if ir is not None:
                        ls.append(il)
                        rs.append(ir)
                if ls:
                    # Pair coupling sum_{s, il->ir} cl[m, s, il] * conj(cr[n, s, ir])
                    rho_gp = np.einsum("msj,nsj->mn", cl[:, :, ls], np.conj(cr[:, :, rs]))
                    out[q, :, k] += xi[q, :, igp][:, None, None] * rho_gp[None]
    return out


@pytest.mark.parametrize("n_dev", [1, 4])
@pytest.mark.parametrize("case", [
    "spinless_trs_occ_subset",
    "spinless_trs_occ_eq_padded",
    "spinless_trs_streaming_gstrip",
    "spinless_no_trs",
    "spinor_trs",
    "partial_overlap_scaled",
])
def test_project_probes_sharded_exact_parity(n_dev: int, case: str, monkeypatch):
    """Exact < 1e-13 parity of G-sharded all_to_all + GPU-staged + spinless-TRS project_probes_sharded
    against direct brute-force couplings across P=1/4, TRS/non-TRS, spinors, streaming, G-strips, and padding."""
    from centroid import refine_probes as rp
    from centroid.refine_probes import project_probes_sharded

    rp.release_probe_caches()
    mesh = _make_mesh(n_dev)
    ns = 2 if case == "spinor_trs" else 1
    has_trs = case != "spinless_no_trs"
    keep_padded = (case == "spinless_trs_occ_eq_padded")
    if case == "spinless_trs_occ_eq_padded":
        left, right = (0, 5), (5, 10)
    elif case == "partial_overlap_scaled":
        left, right = (2, 7), (7, 12)
    else:
        left, right = (0, 7), (7, 12)

    problem, qpts, probe_miller, xi, fft_grid = _build_synthetic_3x3_crystal(
        mesh, ns=ns, has_trs=has_trs, n_band=8, left=left, right=right,
        dedup_occ=(case != "spinless_no_trs"),
        narrow_scale=(case == "partial_overlap_scaled"),
        seed=2840 + 31 * n_dev + len(case),
    )

    # Instrument _apply_trs_occ_pair_mesh to verify spinless TRS skipping actually triggers (and stays off for spinors/no-TRS)
    trs_copy_calls = {"n": 0}
    orig_trs_fn = rp._apply_trs_occ_pair_mesh

    def _count_trs(m):
        fn = orig_trs_fn(m)

        def _wrapped(*a):
            trs_copy_calls["n"] += 1
            return fn(*a)

        return _wrapped

    monkeypatch.setattr(rp, "_apply_trs_occ_pair_mesh", _count_trs)

    card_bytes = None
    if case == "spinless_trs_streaming_gstrip":
        # Tiny card budget forces BOTH hoist_cr_all=False and hoist_w_all=False
        card_bytes = 64 * 1024

    c_sh = project_probes_sharded(
        problem, qpts, probe_miller, xi, fft_grid=fft_grid, mesh=mesh,
        keep_padded=keep_padded, card_bytes=card_bytes,
    )
    c_got = _mesh_gather(c_sh)
    if keep_padded:
        nq = len(qpts)
        nq_pad = -(-nq // n_dev) * n_dev
        assert c_got.shape[0] == nq_pad
        if nq_pad > nq:
            np.testing.assert_array_equal(c_got[nq:], 0.0)
        c_got = c_got[:nq]
    c_sh.delete()

    c_ref = _brute_couplings(problem, qpts, probe_miller, xi)
    max_err = float(np.max(np.abs(c_got - c_ref)))
    assert max_err < 1e-13, f"{case} (P={n_dev}): max_err={max_err:.3e}"

    if case in ("spinless_trs_occ_subset", "spinless_trs_occ_eq_padded", "spinless_trs_streaming_gstrip"):
        # On 3x3x1 with 5 q-points and 4 non-TRIM pairs, 16 (q, k_dst) pairs are skipped & filled via GPU transpose!
        assert trs_copy_calls["n"] == 16
    elif case in ("spinless_no_trs", "spinor_trs"):
        assert trs_copy_calls["n"] == 0
    elif case == "partial_overlap_scaled":
        # right=(0..4), left=(2..6) -> right bands 0,1 are NOT in left, so r_of_l doesn't cover all right bands -> TRS skip disabled safely!
        assert trs_copy_calls["n"] == 0


def test_fused_probes_and_split_probe_couplings_parity():
    """Fusing Call 1 (8 val probes) + Call 2 (4 descent probes) via split_probe_couplings matches
    separate project_probes calls to < 1e-13 for both keep_padded=True and keep_padded=False."""
    from centroid.refine_probes import (
        draw_probes, project_probes, release_probe_caches, split_probe_couplings,
    )

    release_probe_caches()
    mesh = _make_mesh(4)
    problem, qpts, probe_miller, xi_val, fft_grid = _build_synthetic_3x3_crystal(
        mesh, ns=1, has_trs=True, n_band=8, left=(0, 6), right=(6, 10), dedup_occ=True, seed=2899,
    )
    rng = np.random.default_rng(2901)
    sqrt_v = rng.uniform(0.4, 1.5, size=(len(qpts), len(probe_miller)))
    xi_des = draw_probes(sqrt_v, n_random=3, n_det=1, seed=2902)   # 4 descent probes; xi_val has 8 probes
    xi_both = np.concatenate([xi_val, xi_des], axis=1)

    for keep_padded in (False, True):
        c_val_ref = project_probes(problem, qpts, probe_miller, xi_val, fft_grid=fft_grid, mesh=mesh,
                                   keep_padded=keep_padded)
        c_des_ref = project_probes(problem, qpts, probe_miller, xi_des, fft_grid=fft_grid, mesh=mesh,
                                   keep_padded=keep_padded)
        c_both = project_probes(problem, qpts, probe_miller, xi_both, fft_grid=fft_grid, mesh=mesh,
                                keep_padded=keep_padded)
        c_val, c_des = split_probe_couplings(c_both, int(xi_val.shape[1]), mesh, keep_padded=keep_padded)

        v_got, v_ref = _mesh_gather(c_val), _mesh_gather(c_val_ref)
        d_got, d_ref = _mesh_gather(c_des), _mesh_gather(c_des_ref)
        assert v_got.shape == v_ref.shape
        assert d_got.shape == d_ref.shape
        np.testing.assert_allclose(v_got, v_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(d_got, d_ref, rtol=1e-13, atol=1e-13)
        for arr in (c_val_ref, c_des_ref, c_val, c_des):
            arr.delete()


@pytest.mark.parametrize("ns", [1, 2])
def test_project_probes_sharded_multichunk_crc_and_gstrip_cl(ns: int, monkeypatch):
    """Force BOTH multi-chunk _stage_crc_kp (r_ch=1 < m_max_r) AND multi-strip _stage_cl_block
    (g_step_cl < n_g_sph with non-divisible tail) on 2x2 mesh and verify < 1e-13 exact parity."""
    from centroid import refine_probes as rp
    from centroid.refine_probes import project_probes_sharded

    rp.release_probe_caches()
    mesh = _make_mesh(4)
    problem, qpts, probe_miller, xi, fft_grid = _build_synthetic_3x3_crystal(
        mesh, ns=ns, has_trs=True, n_band=8, left=(0, 7), right=(7, 12), dedup_occ=True, seed=2950 + ns,
    )
    # 512 bytes forces r_ch = 1 (< m_max_r) and g_step_cl <= 8 (< ng=23, non-divisible tail 23 % g_step_cl != 0!)
    monkeypatch.setattr(rp, "_SHARDED_STAGE_BYTES", 512)
    c_sh = project_probes_sharded(
        problem, qpts, probe_miller, xi, fft_grid=fft_grid, mesh=mesh,
        keep_padded=False, card_bytes=None,
    )
    c_got = _mesh_gather(c_sh)
    c_sh.delete()
    c_ref = _brute_couplings(problem, qpts, probe_miller, xi)
    max_err = float(np.max(np.abs(c_got - c_ref)))
    assert max_err < 1e-13, f"multichunk/gstrip (ns={ns}): max_err={max_err:.3e}"

