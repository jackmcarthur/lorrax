"""R2-B6 regression tests: tangential HLO shrinkage, precompile cache closure, & retrace hygiene.

Verifies:
1. ``LineSelection.precompile_ahead`` hits ``_rsvd_face_kernel``'s ``@lru_cache``
   on live execution (exact ``k_cert`` match, zero dead compiles) and normalized
   cache keys deduplicate positional/keyword/default calls.
2. ``_rsvd_face_kernel`` folds 2-pass CGS into ``lax.fori_loop`` and absorbs
   ``v_init`` into iteration 0: ``<= 1e-12`` parity vs exact SVD/eigh AND
   dramatic HLO/custom-call shrinkage (compiled ``eigh`` 22 -> <= 6).
3. ``_rsvd_batch_kernel_impl`` strips the dead inlined ``n x n`` ``checked_local_eigh``
   fallback from its main Krylov HLO while preserving exact ``<= 1e-12`` Python
   fallback on both flat (all-unconverged) and mixed (partial-converged) batches.
4. ``tangential_local`` retrace elimination: power-of-2 bucketed ``pack_panels``
   (face & batch), aligned ``_batch_to_face_full``, no-op ``face_rows``, canonical
   ``_pad_columns`` sharding, dynamic ``(r, k)`` ``store_pole_rows``, plus
   ``common.q_store`` deduplication and updated constructor doc comment.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _count_compiles(monkeypatch) -> list[str]:
    from jax._src import compiler

    compiled: list[str] = []
    orig = compiler.compile_or_get_cached

    def _spy(*args, **kwargs):
        comp = args[1] if len(args) > 1 else kwargs.get("computation")
        name = getattr(comp, "name", None)
        if callable(name):
            name = name()
        compiled.append(str(name or comp))
        return orig(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_or_get_cached", _spy)
    return compiled


def _rand_unitary(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    z = rng.standard_normal((rows, cols)) + 1j * rng.standard_normal((rows, cols))
    q, _ = np.linalg.qr(z)
    return q


# ---------------------------------------------------------------------------
# 1. Precompile cache HIT on face rSVD & normalized cache keys
# ---------------------------------------------------------------------------

def test_r2_precompile_ahead_face_rsvd_cache_hit(mesh_2x2, monkeypatch):
    import distrib_la
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    # Choose n=128, cap=15 -> ell=47 rounded up to lcm(2,2)=2 -> 48, where
    # _rsvd_cert_width(48) = 16 != cap = 15, exercising both k_cert alignment
    # AND positional/keyword cache key normalization.
    n, cap, nq = 128, 15, 4
    ell = td._rsvd_oversampled_rank(n, cap, mesh=mesh_2x2, face_mode=True)
    assert ell is not None and ell == 48
    assert td._rsvd_cert_width(ell) != cap

    # Normalized cache keys: positional, keyword, and default k_cert share one entry.
    td._rsvd_face_kernel.cache_clear()
    k_def = td._rsvd_cert_width(ell)
    f_a = td._rsvd_face_kernel(mesh_2x2, n, ell)
    f_b = td._rsvd_face_kernel(mesh_2x2, n, ell, k_cert=k_def)
    f_c = td._rsvd_face_kernel(mesh_2x2, n, ell, td._RSVD_POWER_STEPS, k_def)
    assert f_a is f_b and f_b is f_c
    info_norm = td._rsvd_face_kernel.cache_info()
    assert info_norm.misses == 1 and info_norm.hits == 2

    # LineSelection.precompile_ahead (execution="face") must produce an exact
    # @lru_cache HIT and ZERO extra rSVD XLA compiles when live selection runs.
    recipe = {
        "line_direction_cap": cap,
        "direction_cutoff": 1e-3,
        "multiplet_relative_tolerance": 1e-6,
    }
    families = [{"name": "charge", "index": 0, "recipe": recipe, "logical_n": n, "rows": n, "cross": False}]
    sel = td.LineSelection(
        families,
        lambda v, _: v,
        mesh_xy=mesh_2x2,
        ordered=False,
        execution="face",
        nq=nq,
        eigh_backend="off",
        room=4 << 30,
    )

    td._rsvd_face_kernel.cache_clear()
    td.clear_precompile_cache()
    futs = sel.precompile_ahead()
    assert len(futs) == 1
    assert futs[0].result() is not None

    info_after_pre = td._rsvd_face_kernel.cache_info()
    assert info_after_pre.misses == 1

    rng = np.random.default_rng(20601)
    sv = 10.0 * (0.6 ** np.arange(n))
    w_host = np.stack([
        (_rand_unitary(rng, n, n) * sv[None, :]) @ _rand_unitary(rng, n, n).conj().T
        for _ in range(nq)
    ], axis=0).astype(np.complex128)
    w_face = device_put_process_local(w_host, NamedSharding(mesh_2x2, P(None, "x", "y")))
    ep = distrib_la.plan("eigh", mesh_2x2, n=n, backend="off")

    compiles = _count_compiles(monkeypatch)
    q_out, spectra = td._randomized_right_singular_vectors(
        w_face, 1e-3, eigh_plan=ep, column_extent=td.port_extent(mesh_2x2),
        multiplet_tol=1e-6, max_rank=cap,
    )
    assert q_out.shape[0] == nq and len(spectra) == nq
    info_after_live = td._rsvd_face_kernel.cache_info()
    assert info_after_live.misses == info_after_pre.misses, (
        f"Live _rsvd_face_kernel missed precompile cache: before={info_after_pre}, after={info_after_live}"
    )
    assert info_after_live.hits == info_after_pre.hits + 1
    rsvd_recompiles = [c for c in compiles if "_run" in c or "rsvd" in c.lower()]
    assert rsvd_recompiles == [], f"Unexpected live rSVD recompile after precompile_ahead: {rsvd_recompiles}"


# ---------------------------------------------------------------------------
# 2. _rsvd_face_kernel fori_loop CGS parity (<= 1e-12) & HLO shrinkage
# ---------------------------------------------------------------------------

def test_r2_face_rsvd_fori_loop_parity_and_hlo_shrinkage(mesh_2x2):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    n, ell, cap = 64, 24, 8
    rng = np.random.default_rng(20602)

    # 4 regimes: geometric decay, ill-conditioned (kappa=1e9), rank-4 with 2-fold multiplet, exact zero.
    w0 = (_rand_unitary(rng, n, n) * (10.0 * 0.65 ** np.arange(n))[None, :]) @ _rand_unitary(rng, n, n).conj().T
    w1 = (_rand_unitary(rng, n, n) * np.geomspace(1e3, 1e-6, n)[None, :]) @ _rand_unitary(rng, n, n).conj().T
    s2 = np.array([5.0, 2.5, 2.5, 0.8], dtype=np.float64)
    w2 = (_rand_unitary(rng, n, 4) * s2[None, :]) @ _rand_unitary(rng, n, 4).conj().T
    w3 = np.zeros((n, n), dtype=np.complex128)
    w_host = np.stack([w0, w1, w2, w3], axis=0).astype(np.complex128)
    w_face = device_put_process_local(w_host, NamedSharding(mesh_2x2, P(None, "x", "y")))

    face_src = inspect.getsource(td._rsvd_face_kernel)
    assert "for _ in range(2):" not in face_src
    assert "jax.lax.fori_loop(" in face_src

    td._rsvd_face_kernel.cache_clear()
    kern = td._rsvd_face_kernel(mesh_2x2, n, ell, k_cert=cap)
    comp_hlo = kern.lower(w_face).compile().as_text()
    eigh_calls = [
        ln for ln in comp_hlo.splitlines()
        if "custom-call(" in ln and any(t in ln.lower() for t in ("heev", "syev", "eigh"))
    ]
    dot_ops = [ln for ln in comp_hlo.splitlines() if "dot(" in ln]
    ag_ops = [ln for ln in comp_hlo.splitlines() if "all-gather(" in ln]
    # Before R2-B6: 22 compiled eigh calls, 81 dot ops, 179 all-gather ops (~20,254 lines).
    # After fori_loop CGS + folded half-steps: 6 eigh calls, ~33 dot ops, ~73 all-gather ops (~8,544 lines).
    assert len(eigh_calls) <= 6, f"Expected <= 6 compiled eigh calls (was 22), got {len(eigh_calls)}"
    assert len(dot_ops) <= 40, f"Expected <= 40 compiled dot ops (was 81), got {len(dot_ops)}"
    assert len(ag_ops) <= 85, f"Expected <= 85 compiled all-gather ops (was 179), got {len(ag_ops)}"

    s_dev, v_dev = kern(w_face)
    s_got = np.asarray(jax.device_get(s_dev), dtype=np.float64)
    v_got = np.asarray(jax.device_get(v_dev), dtype=np.complex128)
    assert np.all(np.isfinite(s_got)) and np.all(np.isfinite(v_got))

    for row_idx, k_chk in ((0, cap), (1, cap), (2, 4)):
        # Direct eigh(W^H W) + SVD reference parity <= 1e-12
        _, s_ref, vh_ref = np.linalg.svd(w_host[row_idx])
        lam_ref = np.linalg.eigvalsh(w_host[row_idx].conj().T @ w_host[row_idx])[::-1]
        np.testing.assert_allclose(s_got[row_idx, :k_chk], s_ref[:k_chk], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_got[row_idx, :k_chk] ** 2, np.maximum(lam_ref[:k_chk], 0.0), rtol=1e-11, atol=1e-11)
        v_act = v_got[row_idx, :, :k_chk]
        np.testing.assert_allclose(v_act.conj().T @ v_act, np.eye(k_chk), atol=1e-12)
        v_ref = vh_ref[:k_chk].conj().T
        sub_err = np.linalg.norm(v_ref - v_act @ (v_act.conj().T @ v_ref)) / np.linalg.norm(v_ref)
        assert sub_err <= 1e-12, f"row {row_idx}: subspace error {sub_err:.3e}"
    assert np.max(s_got[2, 4:]) < 1e-11
    assert np.all(s_got[3] == 0.0)


# ---------------------------------------------------------------------------
# 3. _rsvd_batch_kernel_impl strips dead inlined n x n eigh & falls back cleanly
# ---------------------------------------------------------------------------

def test_r2_batch_rsvd_strips_inlined_full_eigh_and_falls_back_cleanly(mesh_2x2):
    import distrib_la
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    n, cap = 96, 8
    ell = td._rsvd_oversampled_rank(n, cap)
    assert ell == 40
    batch_sh = NamedSharding(mesh_2x2, P(("x", "y"), None, None))
    rep_sh = NamedSharding(mesh_2x2, P())
    col_ext = lambda r: max(2, int(-(-r // 2) * 2))
    ep = distrib_la.plan("eigh", mesh_2x2, n=n, backend="off")

    rng = np.random.default_rng(20603)
    # (a) Main Krylov HLO (lowered AND compiled) has ZERO n x n eigh custom-calls!
    w_zero = device_put_process_local(np.zeros((4, n, n), dtype=np.complex128), batch_sh)
    rr4 = device_put_process_local(np.int32(4), rep_sh)
    td._rsvd_batch_kernel_impl.cache_clear()
    kern = td._rsvd_batch_kernel(mesh_2x2, n, ell, cap=cap)
    low = kern.lower(w_zero, rr4)
    n_pat = re.compile(rf"(?:,|\[){n},{n}\]")
    for tag, txt in (("lowered", low.as_text("hlo")), ("compiled", low.compile().as_text())):
        full_n_eigh = [
            ln for ln in txt.splitlines()
            if "custom-call(" in ln
            and any(t in ln.lower() for t in ("heev", "syev", "eigh"))
            and n_pat.search(ln)
        ]
        assert full_n_eigh == [], f"Found inlined {n}x{n} eigh in {tag} batch rSVD HLO: {full_n_eigh}"

    # (b) Flat non-converged spectrum: direct kernel returns NaN sentinel; Python falls back <= 1e-12.
    w_flat = np.empty((4, n, n), dtype=np.complex128)
    for q in range(4):
        u = _rand_unitary(rng, n, n)
        sv = 1.0 - 1e-7 * np.arange(n)
        w_flat[q] = (u * sv[None, :]) @ u.T
    w_flat_b = device_put_process_local(w_flat, batch_sh)
    s_raw, _ = kern(w_flat_b, rr4)
    assert np.all(np.isnan(np.asarray(jax.device_get(s_raw))))

    q_flat, s_flat = td._randomized_right_singular_vectors(
        w_flat_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=4, max_rank=cap,
    )
    q_ref, s_ref = distrib_la.right_singular_vectors(
        w_flat_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=4, max_rank=cap,
    )
    for q in range(4):
        np.testing.assert_allclose(s_flat[q], s_ref[q], rtol=1e-12, atol=1e-12)
        assert q_flat.shape == q_ref.shape

    # (c) Mixed batch (3 certified fast-decay rows + 1 slow-decay unconverged row):
    #     direct kernel returns finite on rows 0..2 and NaN on row 3; Python lazy
    #     per-row fallback refines row 3 to <= 1e-12 parity with exact Takagi closure.
    w_mix = np.empty((4, n, n), dtype=np.complex128)
    for q in range(4):
        u = _rand_unitary(rng, n, n)
        sv = (0.7 ** np.arange(n)) if q < 3 else np.concatenate([
            np.linspace(1.0, 0.90, cap), np.linspace(0.85, 0.65, n - cap),
        ])
        mat = (u * sv[None, :]) @ u.T
        w_mix[q] = 0.5 * (mat + mat.T)
    w_mix_b = device_put_process_local(w_mix, batch_sh)
    s_mix_raw, _ = kern(w_mix_b, rr4)
    s_mix_raw_h = np.asarray(jax.device_get(s_mix_raw))
    assert np.all(np.isfinite(s_mix_raw_h[:3]))
    assert np.all(np.isnan(s_mix_raw_h[3]))

    q_mix, s_mix = td._randomized_right_singular_vectors(
        w_mix_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=4, max_rank=cap,
    )
    q_mix_h = np.asarray(jax.device_get(q_mix))
    for q in range(4):
        _, s_svd, vh_svd = np.linalg.svd(w_mix[q])
        c = len(s_mix[q])
        np.testing.assert_allclose(s_mix[q], s_svd[:c], rtol=1e-12, atol=1e-12)
        v_ref = vh_svd[:c].conj().T
        v_q = q_mix_h[q, :, :c]
        sub_err = np.linalg.norm(v_ref - v_q @ (v_q.conj().T @ v_ref)) / np.linalg.norm(v_ref)
        assert sub_err <= 1e-12, f"mixed row {q}: subspace error {sub_err:.3e}"
        wq = w_mix[q] @ v_q
        vbar = v_q.conj()
        takagi_err = np.linalg.norm(wq - vbar @ (vbar.conj().T @ wq)) / np.linalg.norm(wq)
        assert takagi_err <= 1e-12, f"mixed row {q}: Takagi error {takagi_err:.3e}"


# ---------------------------------------------------------------------------
# 4. Retrace elimination in tangential_local & q_store deduplication
# ---------------------------------------------------------------------------

def test_r2_pack_panels_and_local_bucketing_retrace_hygiene(mesh_2x2, monkeypatch):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td, tangential_local as tl

    rng = np.random.default_rng(20604)
    b, n = 4, 16
    batch_sh = NamedSharding(mesh_2x2, P(("x", "y"), None, None))
    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh_2x2, P())

    # (a) pack_panels (BOTH face and batch layouts): 4 varying widths [10, 12, 14, 16]
    #     in the same power-of-2 rung (16) compile _pack_place ONCE and stay bit-exact!
    widths = [10, 12, 14, 16]
    total_w = sum(widths)
    extent = 32
    order = np.full((b, extent), total_w, dtype=np.int32)
    for slot in range(b):
        # Mix active columns across all 4 panels (with drops and varying offsets).
        cols = [0, 1, 5, 9, 10, 11, 15, 21, 22, 23, 28, 35, 36, 37, 45, 51]
        order[slot, :len(cols)] = np.roll(cols, slot)

    host_fields = [
        [
            (rng.standard_normal((b, n, w)) + 1j * rng.standard_normal((b, n, w))).astype(np.complex128)
            for w in widths
        ]
        for _ in range(2)
    ]
    # Exact NumPy reference
    ref_fields = []
    for f_panels in host_fields:
        joined = np.concatenate(f_panels, axis=2)
        out_ref = np.zeros((b, n, extent), dtype=np.complex128)
        for slot in range(b):
            for col_f in range(extent):
                src_j = int(order[slot, col_f])
                if src_j < total_w:
                    out_ref[slot, :, col_f] = joined[slot, :, src_j]
        ref_fields.append(out_ref)

    for layout, sh in (("face", face_sh), ("batch", batch_sh)):
        tl._pack_place.cache_clear()
        tl._pack_start.cache_clear()
        tl._pack_finish.cache_clear()
        tl._pad_columns.cache_clear()
        dev_fields = tuple(
            [device_put_process_local(arr, sh) for arr in f_panels]
            for f_panels in host_fields
        )
        packed = tl.pack_panels(dev_fields, order, widths, mesh_xy=mesh_2x2, layout=layout)
        # All 4 distinct widths [10, 12, 14, 16] snapped to bucket 16 -> 1 miss, 3 hits!
        pinfo = tl._pack_place.cache_info()
        assert pinfo.misses == 1 and pinfo.hits == 3, (
            f"pack_panels(layout={layout}) _pack_place cache: {pinfo}"
        )
        for got_d, ref_np in zip(packed, ref_fields):
            np.testing.assert_array_equal(np.asarray(jax.device_get(got_d)), ref_np)

    # Also verify non-pow2 py alignment helper preserves divisibility.
    assert tl._pack_face_bucket_width(12, 3) == 18
    assert tl._pack_face_bucket_width(15, 3) == 18
    assert tl._pack_face_bucket_width(10, 2) == 16
    assert tl._pack_face_bucket_width(6, 2) == 6

    # (b) _batch_to_face_full: width=15, width=16, width=None share ONE compile and stay bit-exact!
    arr_np = (rng.standard_normal((b, n, 16)) + 1j * rng.standard_normal((b, n, 16))).astype(np.complex128)
    arr_b = device_put_process_local(arr_np, batch_sh)
    tl.batch_to_face.cache_clear()
    compiles = _count_compiles(monkeypatch)
    f15 = tl.batch_to_face(mesh_2x2, real=b, width=15)(arr_b)
    f16 = tl.batch_to_face(mesh_2x2, real=b, width=16)(arr_b)
    fnone = tl.batch_to_face(mesh_2x2, real=None, width=None)(arr_b)
    assert len(compiles) == 1, f"batch_to_face width=15/16/None compiled {len(compiles)}x: {compiles}"
    exp15 = arr_np.copy()
    exp15[:, :, 15:] = 0.0
    np.testing.assert_array_equal(np.asarray(jax.device_get(f15)), exp15)
    np.testing.assert_array_equal(np.asarray(jax.device_get(f16)), arr_np)
    np.testing.assert_array_equal(np.asarray(jax.device_get(fnone)), arr_np)

    # (c) face_rows: width==shape[-1] and width=None share ONE compile.
    arr_f = device_put_process_local(arr_np, face_sh)
    tl.face_rows.cache_clear()
    compiles.clear()
    r1 = tl.face_rows(mesh_2x2, (2, 0), width=16)(arr_f)
    r2 = tl.face_rows(mesh_2x2, (1, 3), width=None)(arr_f)
    assert len(compiles) == 1, f"face_rows no-op width=16 vs None compiled {len(compiles)}x: {compiles}"
    np.testing.assert_array_equal(np.asarray(jax.device_get(r1)), arr_np[[2, 0]])
    np.testing.assert_array_equal(np.asarray(jax.device_get(r2)), arr_np[[1, 3]])

    # (d) _pad_columns: P(BATCH) and P(BATCH, None, None) share ONE cache key & compile.
    sh_short = NamedSharding(mesh_2x2, P(("x", "y")))
    arr_s = device_put_process_local(arr_np[:, :, :10], sh_short)
    arr_l = device_put_process_local(arr_np[:, :, :10], batch_sh)
    tl._pad_columns.cache_clear()
    compiles.clear()
    p_short = tl._pad_columns(arr_s.sharding, arr_s.shape, 16)(arr_s)
    p_long = tl._pad_columns(arr_l.sharding, arr_l.shape, 16)(arr_l)
    assert len(compiles) == 1, f"_pad_columns short/long P(BATCH) compiled {len(compiles)}x: {compiles}"
    assert tl._pad_columns.cache_info().hits == 1
    np.testing.assert_array_equal(np.asarray(jax.device_get(p_short)), np.asarray(jax.device_get(p_long)))

    # (e) store_pole_rows: varying per-round (r, k) blocks share ONE compile and stay bit-exact!
    p0_np = np.arange(1, 4 * 12 + 1, dtype=np.float64).reshape(4, 12)
    p1_np = np.arange(101, 101 + 4 * 10, dtype=np.float64).reshape(4, 10)
    a0_np = np.arange(12)[None, :] < np.array([[5], [7], [4], [8]])
    a1_np = np.arange(10)[None, :] < np.array([[6], [3], [9], [2]])
    p0_d, p1_d = device_put_process_local(p0_np, rep_sh), device_put_process_local(p1_np, rep_sh)
    a0_d, a1_d = device_put_process_local(a0_np, rep_sh), device_put_process_local(a1_np, rep_sh)

    tl.store_pole_rows.cache_clear()
    compiles.clear()
    po_a, co_a = tl.store_pole_rows(mesh_2x2, ((4, 8), (2, 10)), 10, (5, 3, 1, 4, 2, 0))((p0_d, p1_d), (a0_d, a1_d))
    po_b, co_b = tl.store_pole_rows(mesh_2x2, ((3, 6), (3, 7)), 10, (0, 2, 4, 1, 3, 5))((p0_d, p1_d), (a0_d, a1_d))
    assert len(compiles) == 1, f"store_pole_rows varying (r, k) compiled {len(compiles)}x: {compiles}"
    # Verify bit-exact parity for both block configurations.
    ref_pa = np.concatenate([
        np.pad(p0_np[:4, :8], ((0, 0), (0, 2)), constant_values=1.0),
        p1_np[:2, :10],
    ])[[5, 3, 1, 4, 2, 0]]
    ref_ca = np.concatenate([a0_np[:4].sum(axis=-1), a1_np[:2].sum(axis=-1)])[[5, 3, 1, 4, 2, 0]]
    np.testing.assert_array_equal(np.asarray(jax.device_get(po_a)), ref_pa)
    np.testing.assert_array_equal(np.asarray(jax.device_get(co_a)), ref_ca)
    ref_pb = np.concatenate([
        np.pad(p0_np[:3, :6], ((0, 0), (0, 4)), constant_values=1.0),
        np.pad(p1_np[:3, :7], ((0, 0), (0, 3)), constant_values=1.0),
    ])[[0, 2, 4, 1, 3, 5]]
    ref_cb = np.concatenate([a0_np[:3].sum(axis=-1), a1_np[:3].sum(axis=-1)])[[0, 2, 4, 1, 3, 5]]
    np.testing.assert_array_equal(np.asarray(jax.device_get(po_b)), ref_pb)
    np.testing.assert_array_equal(np.asarray(jax.device_get(co_b)), ref_cb)

    # (f) Deduplicated face q slice/pad helpers (now on common.q_store) & constructor doc comment.
    for old_name in ("_slice_face_q_3d", "_pad_face_q_3d", "_slice_face_q_4d", "_pad_face_q_4d"):
        assert not hasattr(td, old_name), f"{old_name} should be deduplicated onto common.q_store"
    # Exercise _slice_and_pad_face_real on both 3D and 4D face stacks.
    q3_pad, s3_pad = td._slice_and_pad_face_real(
        arr_f, 2, lambda sub: (sub.copy(), tuple(np.ones(2) for _ in range(int(sub.shape[0])))), mesh=mesh_2x2,
    )
    q3_h = np.asarray(jax.device_get(q3_pad))
    np.testing.assert_array_equal(q3_h[:2], arr_np[:2])
    assert np.all(q3_h[2:] == 0.0) and len(s3_pad) == 4 and s3_pad[2].size == 0

    arr4_np = np.stack([arr_np, 2.0 * arr_np], axis=1)
    arr4_f = device_put_process_local(arr4_np, NamedSharding(mesh_2x2, P(None, None, "x", "y")))
    q4_pad, s4_pad = td._slice_and_pad_face_real(
        arr4_f, 3, lambda sub: (sub.copy(), tuple((np.ones(2), np.ones(2)) for _ in range(int(sub.shape[0])))), mesh=mesh_2x2,
    )
    q4_h = np.asarray(jax.device_get(q4_pad))
    np.testing.assert_array_equal(q4_h[:3], arr4_np[:3])
    assert np.all(q4_h[3:] == 0.0) and len(s4_pad) == 4 and s4_pad[3][0].size == 0

    ctor_txt = (REPO_ROOT / "src/gw/tangential_constructor.py").read_text(encoding="utf-8")
    assert "N < 1024 dense eigh" in ctor_txt and "N >= 1024 subspace eigh" in ctor_txt
    assert "N < 4096" not in ctor_txt and "N >= 4096" not in ctor_txt
