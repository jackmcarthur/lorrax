"""Wave R2-B2 unit tests for ``gw.response_bank`` P0/P1 fixes and strangler split.

Covers:
1. P0-4: ``_integrate_block_passes`` places pass index ``p`` with replicated
   ``NamedSharding(mesh_xy, P())`` matching ``_passes_ahead``'s ``p_abstract``
   (never bare single-device ``jnp.int32(p)``).
2. P1-2a: ``_CoulombRootHolder`` multi-group (``G=3``) zero-duplicate spill &
   zero per-sample restore thrash for BOTH ``dyson_is_local=False`` and
   ``dyson_is_local=True`` with ``certify_trim=True`` (no 2x GPU peak in Group 1).
3. P1-2b: ``_OPERATOR_DIGESTS`` uses self-evicting weakrefs so ``jax.Array``,
   ``np.ndarray``, and ``VSource`` inputs are garbage-collected with zero leak.
4. Strangler decomposition parity: full symbol re-export identity across
   ``_bank_coulomb``, ``_bank_quadrature``, ``_bank_moments``, monkeypatch
   propagation, and 0 Rule 52A / raw-``id()`` / ``process_allgather`` hits.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from types import SimpleNamespace as NS
import weakref

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np


@dataclass(frozen=True, eq=False)
class _FakeBasis:
    n_packed: int
    n_logical: int
    n_canonical: int


def _make_psd_v(nq: int, n: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mats = []
    for _ in range(nq):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        mats.append(a @ a.conj().T + 0.5 * np.eye(n))
    return np.stack(mats, axis=0).astype(np.complex128)


def test_p0_4_integrate_block_passes_replicated_pass_scalar(cpu_mesh_2x2, monkeypatch):
    """P0-4: _integrate_block_passes passes replicated NamedSharding(mesh, P()) int32 for p."""
    from common import collectives
    from gw import response_bank as rb

    mesh = cpu_mesh_2x2
    rep0 = NamedSharding(mesh, P())
    carry_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    n_q, n_mu, n_nodes = 2, 4, 3

    seen_p_args: list[jax.Array] = []
    seen_ahead_p_abstracts: list[jax.ShapeDtypeStruct] = []
    bank_puts: list[tuple[int, np.ndarray]] = []

    def _make_pass_kernel():
        @jax.jit
        def _kern(t_d, w_d, fixed_x, f_d, u_d, ref_d, poly_d, raw, p_idx):
            del t_d, w_d, fixed_x, f_d, u_d, ref_d, poly_d
            return raw + (p_idx.astype(jnp.complex128) + 1.0)

        return jax.jit(
            _kern,
            in_shardings=(
                NamedSharding(mesh, P(None)),
                rep0,
                rep0,
                NamedSharding(mesh, P(None, None)),
                NamedSharding(mesh, P(None, None)),
                rep0,
                rep0,
                carry_sh,
                rep0,
            ),
            out_shardings=carry_sh,
        )

    pass_kern = _make_pass_kernel()
    fixed_scalar = collectives.device_put_process_local(np.float64(1.0), rep0)

    def _fake_response_stream(*_a, **_kw):
        return pass_kern, (fixed_scalar,)

    def _spy_compiled(kernel, args, *, ahead=False, **_kw):
        if ahead:
            seen_ahead_p_abstracts.append(args[-1])
        return kernel.lower(*args).compile()

    def _execute(kernel, args, _stage, runtime_bytes=0):
        del runtime_bytes
        p_arg = args[-1]
        seen_p_args.append(p_arg)
        # Must match _passes_ahead's replicated P() sharding, never SingleDeviceSharding!
        assert isinstance(p_arg, jax.Array)
        assert p_arg.dtype == jnp.int32
        assert p_arg.shape == ()
        assert p_arg.sharding == rep0, f"Expected replicated {rep0}, got {p_arg.sharding}"
        exe = kernel.lower(*args).compile()
        return exe(*args)

    class _FakeBank:
        shapes = [(2, 2), (2, 2)]

        def put(self, p, raw, outputs):
            del outputs
            bank_puts.append((int(p), np.asarray(jax.device_get(raw))))

    wfns = NS(green_parent=None)
    meta = NS(mu_basis=NS(n_packed=n_mu))
    blk0 = dict(
        f=np.ones((2, 2), dtype=np.float64),
        u=np.ones((2, 2), dtype=np.float64),
        refs=np.array([0.0, 1.0], dtype=np.float64),
        reference=1.0,
    )
    blk1 = dict(
        f=np.ones((2, 2), dtype=np.float64),
        u=np.ones((2, 2), dtype=np.float64),
        refs=np.array([0.0, 2.0], dtype=np.float64),
        reference=2.0,
    )
    rule_t = np.linspace(0.1, 0.3, n_nodes, dtype=np.complex128)
    rule_val = np.ones((1, 2, n_nodes), dtype=np.complex128)
    rules = dict(
        slots=1,
        band_ranges=None,
        blocks=[blk0, blk1],
    )
    group = dict(
        members=[0],
        count=2 * n_nodes,
        passes=[
            dict(block=0, rule=dict(t=rule_t, value=rule_val, derivative=rule_val), rows=[(0, 0)]),
            dict(block=1, rule=dict(t=rule_t, value=rule_val, derivative=rule_val), rows=[(0, 0)]),
        ],
    )
    receipt = dict(correlation_count=0)

    with monkeypatch.context() as mp:
        mp.setattr(rb, "response_stream", _fake_response_stream)
        mp.setattr(rb, "_compiled", _spy_compiled)
        mp.setattr(rb, "_stream_scratch", lambda *_a, **_kw: 0)
        res = rb._integrate_block_passes(
            wfns, meta, mesh, rules, group,
            q_ids=list(range(n_q)),
            execute=_execute,
            receipt=receipt,
            ordered=False,
            vertex=None,
            bank=_FakeBank(),
            outputs=[(0, 0), (1, 1)],
        )

    assert res is None
    assert len(seen_ahead_p_abstracts) == 2
    assert all(a.sharding == rep0 and a.dtype == jnp.int32 for a in seen_ahead_p_abstracts)
    # 2 passes x 2 block args = 4 dispatches, all with replicated P() int32 scalars
    assert len(seen_p_args) == 4
    assert [int(jax.device_get(x)) for x in seen_p_args] == [0, 0, 1, 1]
    assert len(bank_puts) == 2
    # Pass 0 adds (0+1) twice -> 2.0; Pass 1 adds (1+1) twice -> 4.0
    np.testing.assert_allclose(bank_puts[0][1], 2.0)
    np.testing.assert_allclose(bank_puts[1][1], 4.0)


def test_p1_2_coulomb_root_holder_distributed_multigroup_zero_duplicate_spill(cpu_mesh_2x2, monkeypatch):
    """P1-2: dyson_is_local=False across G=3 streamed groups creates at most 1 HostSpill (zero 2x leak)."""
    from common import collectives
    from gw import response_bank as rb

    mesh = cpu_mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 4
    h_np = _make_psd_v(nq, n, seed=2101)
    h_dev = collectives.device_put_process_local(h_np, face)
    hi_dev = collectives.device_put_process_local(h_np, face)

    token = "r2_test_dist_v"
    basis = _FakeBasis(n_packed=n, n_logical=n, n_canonical=n)
    meta = NS(mu_basis=basis)
    bank_io = {"coulomb": {"operator": token, "path": None}}
    cache_key = (token, (0, nq), n, n, basis, mesh)

    spill_calls: list[object] = []
    restore_calls: list[tuple[object, bool]] = []
    orig_spill = collectives.spill_to_host
    orig_restore = collectives.restore_from_host

    def _spy_spill(arr, *, delete=True):
        sp = orig_spill(arr, delete=delete)
        spill_calls.append(sp)
        return sp

    def _spy_restore(sp, *, consume=False):
        restore_calls.append((sp, bool(consume)))
        return orig_restore(sp, consume=consume)

    saved_roots = dict(rb._COULOMB_ROOTS)
    rb._COULOMB_ROOTS.clear()
    rb._COULOMB_ROOTS[cache_key] = (h_dev, hi_dev, [n] * nq)

    def _fake_coulomb_batch(*_a, **_kw):
        entry = rb._COULOMB_ROOTS[cache_key]
        h_e = entry[0]
        if collectives.is_host_spill(h_e):
            h_e = collectives.restore_from_host(h_e, consume=False)
        return h_e, None, list(entry[2])

    dyson = NS(pair=lambda _layout: None, place=lambda x: x)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
            mp.setattr(collectives, "spill_to_host", _spy_spill)
            mp.setattr(collectives, "restore_from_host", _spy_restore)
            mp.setattr(rb, "_predict_roots_staged", lambda *_a, **_kw: False)

            # --- SC Map 1: starts with resident GPU roots, runs G=3 streamed groups ---
            # Keep face roots resident on first load (don't pre-spill in __init__ for map-1 simulation)
            holder1 = rb._CoulombRootHolder(
                meta=meta, config=None, bank_io=bank_io, mesh_xy=mesh,
                n_q=nq, n=n, dyson=dyson, dyson_is_local=False,
                coulomb_batch_fn=_fake_coulomb_batch,
                spill_cache_fn=lambda *, keep_sqrt=False: None,
                predict_staged_fn=lambda *_a, **_kw: False,
                q_span_slice_fn=rb._q_span_slice,
            )

            # Group 1: load on GPU, 3 samples read face roots
            holder1.ensure_for_dyson()
            assert len(spill_calls) == 0 and len(restore_calls) == 0
            for _ in range(3):
                h_s, owned = holder1.get_face_root_span(0, nq)
                assert not owned
                np.testing.assert_allclose(np.asarray(jax.device_get(h_s)), h_np)

            # Before Group 2: vacate spills face roots ONCE and updates _COULOMB_ROOTS
            holder1.vacate_for_chi0()
            assert len(spill_calls) == 1
            canonical_spill = spill_calls[0]
            assert rb._COULOMB_ROOTS[cache_key][0] is canonical_spill
            assert holder1._face_gpu is None and holder1._face_spill is canonical_spill

            # Group 2: restore ONCE, 3 samples read without extra restores
            holder1.ensure_for_dyson()
            assert len(restore_calls) == 1 and restore_calls[0] == (canonical_spill, False)
            g2_gpu = holder1._face_gpu
            assert isinstance(g2_gpu, jax.Array) and not g2_gpu.is_deleted()
            for _ in range(3):
                h_s, owned = holder1.get_face_root_span(0, nq)
                assert h_s is g2_gpu and not owned
                np.testing.assert_allclose(np.asarray(jax.device_get(h_s)), h_np)

            # Before Group 3: vacate MUST delete g2_gpu and REUSE canonical_spill (ZERO new HostSpill!)
            holder1.vacate_for_chi0()
            assert len(spill_calls) == 1, f"Duplicate HostSpill created on Group 3! spills={len(spill_calls)}"
            assert g2_gpu.is_deleted()
            assert rb._COULOMB_ROOTS[cache_key][0] is canonical_spill
            assert not canonical_spill.is_deleted()

            # Group 3: restore ONCE from the SAME canonical_spill
            holder1.ensure_for_dyson()
            assert len(restore_calls) == 2 and restore_calls[1] == (canonical_spill, False)
            g3_gpu = holder1._face_gpu
            for _ in range(3):
                h_s, owned = holder1.get_face_root_span(0, nq)
                assert h_s is g3_gpu and not owned
                np.testing.assert_allclose(np.asarray(jax.device_get(h_s)), h_np)

            # Teardown: deletes transient g3_gpu, preserves canonical_spill in _COULOMB_ROOTS
            holder1.release_held_spans()
            assert g3_gpu.is_deleted()
            assert not canonical_spill.is_deleted()
            assert rb._COULOMB_ROOTS[cache_key][0] is canonical_spill

            # --- SC Map 2: starts from ALREADY-spilled _COULOMB_ROOTS[cache_key][0] -> 0 spills across G=3! ---
            spill_calls.clear()
            restore_calls.clear()
            holder2 = rb._CoulombRootHolder(
                meta=meta, config=None, bank_io=bank_io, mesh_xy=mesh,
                n_q=nq, n=n, dyson=dyson, dyson_is_local=False,
                coulomb_batch_fn=_fake_coulomb_batch,
                spill_cache_fn=lambda *, keep_sqrt=False: None,
                predict_staged_fn=lambda *_a, **_kw: False,
                q_span_slice_fn=rb._q_span_slice,
            )
            for g in range(3):
                if g > 0:
                    holder2.vacate_for_chi0()
                holder2.ensure_for_dyson()
                h_s, owned = holder2.get_face_root_span(0, nq)
                assert not owned
                np.testing.assert_allclose(np.asarray(jax.device_get(h_s)), h_np)
            holder2.release_held_spans()
            assert len(spill_calls) == 0, f"Map 2 re-spilled already-canonical HostSpill: {len(spill_calls)}"
            assert len(restore_calls) == 3  # 1 restore per group, 0 per sample!
            assert rb._COULOMB_ROOTS[cache_key][0] is canonical_spill
            assert not canonical_spill.is_deleted()
    finally:
        for entry in list(rb._COULOMB_ROOTS.values()):
            for item in entry[:2]:
                collectives.release_host_spill(item)
        rb._COULOMB_ROOTS.clear()
        rb._COULOMB_ROOTS.update(saved_roots)


def test_p1_2_coulomb_root_holder_local_certify_trim_no_2x_gpu_no_restore_thrash(cpu_mesh_2x2, monkeypatch):
    """P1-2: dyson_is_local=True + certify_trim=True avoids 2x GPU in Group 1 and per-sample restore thrash in Groups 2..G."""
    from common import collectives
    from distrib_la import batch_layout
    from gw import response_bank as rb

    mesh = cpu_mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 4
    h_np = _make_psd_v(nq, n, seed=2102)
    h_dev = collectives.device_put_process_local(h_np, face)
    hi_dev = collectives.device_put_process_local(h_np, face)

    token = "r2_test_local_trim_v"
    basis = _FakeBasis(n_packed=n, n_logical=n, n_canonical=n)
    meta = NS(mu_basis=basis)
    bank_io = {"coulomb": {"operator": token, "path": None}}
    cache_key = (token, (0, nq), n, n, basis, mesh)

    spill_calls: list[object] = []
    restore_calls: list[tuple[object, bool]] = []
    orig_spill = collectives.spill_to_host
    orig_restore = collectives.restore_from_host

    def _spy_spill(arr, *, delete=True):
        sp = orig_spill(arr, delete=delete)
        spill_calls.append(sp)
        return sp

    def _spy_restore(sp, *, consume=False):
        restore_calls.append((sp, bool(consume)))
        return orig_restore(sp, consume=consume)

    saved_roots = dict(rb._COULOMB_ROOTS)
    rb._COULOMB_ROOTS.clear()
    rb._COULOMB_ROOTS[cache_key] = (h_dev, hi_dev, [n] * nq)

    def _fake_coulomb_batch(*_a, **_kw):
        entry = rb._COULOMB_ROOTS[cache_key]
        return entry[0], None, list(entry[2])

    dyson = NS(
        pair=lambda layout: (object() if layout == "batch" else None),
        place=lambda h: batch_layout(h, mesh),
    )
    planned_spans = [(0, nq, nq)]
    expected_batch = np.asarray(jax.device_get(batch_layout(h_dev, mesh)))

    trim_measured: dict[int, float] = {}
    on_face_calls = 0

    def _on_face_roots(face_h):
        nonlocal on_face_calls
        on_face_calls += 1
        assert isinstance(face_h, jax.Array) and not face_h.is_deleted()
        # Measure TRIM root once while face_h is already live on GPU
        for iq in (0, 2):
            row = np.asarray(jax.device_get(rb._parent_row(face_h, iq, mesh)))
            trim_measured[iq] = float(np.linalg.norm(row - np.swapaxes(row, -1, -2)))

    try:
        with monkeypatch.context() as mp:
            mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
            mp.setattr(collectives, "spill_to_host", _spy_spill)
            mp.setattr(collectives, "restore_from_host", _spy_restore)

            holder = rb._CoulombRootHolder(
                meta=meta, config=None, bank_io=bank_io, mesh_xy=mesh,
                n_q=nq, n=n, dyson=dyson, dyson_is_local=True,
                certify_trim=True, tr_odd_census=False,
                coulomb_batch_fn=_fake_coulomb_batch,
                spill_cache_fn=lambda *, keep_sqrt=False: None,
                predict_staged_fn=lambda *_a, **_kw: False,
                q_span_slice_fn=rb._q_span_slice,
            )

            # --- Group 1 ---
            holder.ensure_for_dyson(planned_spans, on_face_roots=_on_face_roots)
            assert on_face_calls == 1 and set(trim_measured) == {0, 2}
            # ZERO 2x GPU in Group 1: face roots already spilled & deleted; only placed batch span live!
            assert holder._face_gpu is None
            assert h_dev.is_deleted()
            assert len(spill_calls) == 1
            face_spill = spill_calls[0]
            assert rb._COULOMB_ROOTS[cache_key][0] is face_spill
            span_gpu_g1 = holder._held_spans[(0, nq, nq)]
            assert isinstance(span_gpu_g1, jax.Array) and not span_gpu_g1.is_deleted()

            for _ in range(3):
                got = holder.get_held_span(0, nq, nq)
                assert got is span_gpu_g1
                np.testing.assert_allclose(np.asarray(jax.device_get(got)), expected_batch)
            assert len(restore_calls) == 0

            # --- Group 2 ---
            holder.vacate_for_chi0()
            # Spilled placed span ONCE (face already spilled -> 0 extra face spill)
            assert len(spill_calls) == 2
            span_spill = spill_calls[1]
            assert span_gpu_g1.is_deleted()
            assert holder._held_spans[(0, nq, nq)] is None

            holder.ensure_for_dyson(planned_spans, on_face_roots=_on_face_roots)
            assert on_face_calls == 1  # Not re-run
            assert holder._face_gpu is None  # Face roots stay spilled on host!
            # 3 samples in Group 2: span restored ONCE, face restored ZERO times!
            for s in range(3):
                got = holder.get_held_span(0, nq, nq)
                np.testing.assert_allclose(np.asarray(jax.device_get(got)), expected_batch)
                if s == 0:
                    span_gpu_g2 = got
                else:
                    assert got is span_gpu_g2
            assert len(restore_calls) == 1
            assert restore_calls[0] == (span_spill, False)
            assert all(sp is not face_spill for sp, _ in restore_calls)

            # --- Group 3 ---
            holder.vacate_for_chi0()
            # ZERO new spills on Group 3: reuses existing span_spill & face_spill!
            assert len(spill_calls) == 2, f"Unexpected re-spill in Group 3: {len(spill_calls)}"
            assert span_gpu_g2.is_deleted()

            holder.ensure_for_dyson(planned_spans, on_face_roots=_on_face_roots)
            for s in range(3):
                got = holder.get_held_span(0, nq, nq)
                np.testing.assert_allclose(np.asarray(jax.device_get(got)), expected_batch)
                if s == 0:
                    span_gpu_g3 = got
                else:
                    assert got is span_gpu_g3
            assert len(restore_calls) == 2
            assert restore_calls[1] == (span_spill, False)
            assert all(sp is not face_spill for sp, _ in restore_calls)

            # --- Teardown ---
            holder.release_held_spans()
            assert span_gpu_g3.is_deleted()
            assert span_spill.is_deleted()
            assert not holder._held_spans and not holder._held_span_spills
            # Canonical face spill stays alive in _COULOMB_ROOTS for moments / constructor / next SC map
            assert rb._COULOMB_ROOTS[cache_key][0] is face_spill
            assert not face_spill.is_deleted()
    finally:
        for entry in list(rb._COULOMB_ROOTS.values()):
            for item in entry[:2]:
                collectives.release_host_spill(item)
        rb._COULOMB_ROOTS.clear()
        rb._COULOMB_ROOTS.update(saved_roots)


def test_p1_2_operator_digest_weakref_gc_zero_gpu_array_leak(cpu_mesh_2x2):
    """P1-2: _OPERATOR_DIGESTS never strongly pins jax.Array, np.ndarray, or VSource."""
    from common import collectives
    from gw import response_bank as rb
    from gw.v_source import VSource

    mesh = cpu_mesh_2x2
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 2, 4
    mat_np = _make_psd_v(nq, n, seed=2103)

    saved_digests = dict(rb._OPERATOR_DIGESTS)
    rb._OPERATOR_DIGESTS.clear()
    try:
        # 1) Face-sharded jax.Array: cached while alive, immediately GC'd and auto-evicted on del!
        arr_dev = collectives.device_put_process_local(mat_np, face)
        arr_id = id(arr_dev)
        arr_ref = weakref.ref(arr_dev)

        dig_uncached = rb.operator_digest(arr_dev, mesh, cache=False)
        assert arr_id not in rb._OPERATOR_DIGESTS

        dig_cached = rb.operator_digest(arr_dev, mesh, cache=True)
        assert dig_cached == dig_uncached
        assert arr_id in rb._OPERATOR_DIGESTS
        assert rb._OPERATOR_DIGESTS[arr_id][0] is arr_dev
        assert rb._OPERATOR_DIGESTS[arr_id][1] == dig_cached
        # Second call hits cache and returns identical digest
        assert rb.operator_digest(arr_dev, mesh, cache=True) == dig_cached

        del arr_dev
        gc.collect()
        assert arr_ref() is None, "_OPERATOR_DIGESTS leaked strong reference to jax.Array!"
        assert arr_id not in rb._OPERATOR_DIGESTS, "_OPERATOR_DIGESTS failed to auto-evict GC'd jax.Array!"

        # 2) Non-resident VSource (QHostSpill): also GC'd and auto-evicted!
        tmp_dev = collectives.device_put_process_local(mat_np, face)
        h_spill = collectives.spill_to_host(tmp_dev, delete=True)
        v_src = VSource.of(h_spill, mesh_xy=mesh)
        v_id = id(v_src)
        v_ref = weakref.ref(v_src)
        dig_src = rb.operator_digest(v_src, mesh, cache=True)
        assert dig_src == dig_uncached
        assert v_id in rb._OPERATOR_DIGESTS and rb._OPERATOR_DIGESTS[v_id][0] is v_src
        del v_src
        gc.collect()
        assert v_ref() is None, "_OPERATOR_DIGESTS leaked strong reference to VSource!"
        assert v_id not in rb._OPERATOR_DIGESTS
        collectives.release_host_spill(h_spill)

        # 3) Plain numpy array (replicated): also GC'd and auto-evicted!
        arr_host = mat_np.copy()
        host_id = id(arr_host)
        host_ref = weakref.ref(arr_host)
        rb._cache_operator_digest(rb._OPERATOR_DIGESTS, arr_host, dig_uncached)
        assert rb._OPERATOR_DIGESTS[host_id][0] is arr_host
        del arr_host
        gc.collect()
        assert host_ref() is None
        assert host_id not in rb._OPERATOR_DIGESTS
    finally:
        rb._OPERATOR_DIGESTS.clear()
        rb._OPERATOR_DIGESTS.update(saved_digests)


def test_r2_response_bank_strangler_reexports_monkeypatch_and_lint_clean(cpu_mesh_2x2, monkeypatch):
    """Strangler decomposition re-exports every baseline symbol, preserves monkeypatches, and clears lints."""
    import sys
    from gw import _bank_coulomb, _bank_moments, _bank_quadrature, response_bank as rb

    # 1) Exhaustive symbol re-export parity + object identity with owning submodules
    coulomb_syms = (
        "DIGEST_CHUNK_BYTES", "_chunk_digests", "resource_digest", "_HASH_BY_GENERATION",
        "authenticate_coulomb", "_COULOMB_OPERATORS", "_OPERATOR_DIGESTS", "_WeakDigestEntry",
        "_cache_operator_digest", "_operator_token", "_operator_digest_program",
        "_WHOLE_PARENT_MATRICES", "_quantize_room", "_LocalCoulombProgram",
        "_build_local_coulomb_cached", "_coulomb_algebra", "_coulomb_algebra_cached",
        "_select_coulomb_program", "_coulomb_pack", "_COULOMB_ROOTS", "release_coulomb_cache",
        "_spill_coulomb_cache_gpu", "_predict_roots_staged", "_bucket_coulomb_eigh_room",
        "_coulomb_recon_1q_program", "_should_stage_coulomb_roots", "_coulomb_roots_staged_1q",
        "_coulomb_batch", "_coulomb_keep_mask_program", "_BoundQ0KeepMask",
        "_coulomb_keep_mask_kernel", "_coulomb_canonical_pack", "_packed_v",
        "compile_coulomb_roots_ahead", "_coulomb_roots", "_CoulombRootHolder",
        "_PHOTON_V_HOST", "photon_bare_operator", "_read_photon_bare_operator",
    )
    quadrature_syms = (
        "_RESPONSE_WEIGHTS_CACHE", "_replicated_to_host", "response_weights",
        "_stream_variant", "_resolve_stream_program", "_response_stream_kernel",
        "response_stream", "stream_weights", "bank_points", "response_sample_weights",
        "response_occupation_envelope", "authenticate_sample_plan",
        "_PREWARM_LOCK", "_PREWARM_THREAD", "_prewarm_response_imports", "_wait_response_imports",
        "parent_span", "_parent_layer", "response_groups", "_REFUSED", "_IDLE_SPECULATION_SPAN",
        "_attempt_cost", "_rule_round", "_gather_group_rules", "_response_fit_refusal",
        "RESPONSE_HOLD_PAD_EV", "response_support", "RESPONSE_BLOCKS", "response_blocks",
        "_block_quadrature", "response_quadrature", "_group_stream_arguments",
        "_block_pass_arguments", "_unit_node_poly", "_direct_placed", "_integrate_block_passes",
        "_GROUP_ZERO_TILE_BYTES", "_group_zeros", "_group_zeros_program", "_group_carry",
        "_passes_ahead", "_choose_tangential_subtile_2d", "integrate_response_group",
        "_stream_executable", "_direct_passes", "stream_segments",
        "_photon_plans", "_photon_canonical", "_stream_scratch", "_stream_workspace",
        "sample_q_width", "_should_defer_line_route", "response_group_size",
        "response_bank_residence", "_sample_members",
    )
    moment_syms = (
        "EVEN_MOMENT_TERMS", "ODD_MOMENT_TERMS", "_MOMENT_PASS_PLANS",
        "_charge_moment_passes", "_effective_moment_band_ranges", "_moment_band_ranges",
        "_build_charge_moment_kernel", "_charge_moment_kernel", "exact_bare_moments",
        "_odd_moment_ratios", "_anti_hermitian_ratios", "_bank_strict_diagnostics",
        "_check_bare_hermitian", "_record_odd_moments", "_moment_phase",
        "_moment_batch_major", "_run_priced", "_moment_batch_split", "_DirectMomentCarrier",
        "_batch_totals", "ordered_moments", "streamed_moment_totals", "compute_moment_bank",
    )
    core_syms = (
        "response_algebra", "_dyson_room", "_VARIANTS", "_LocalDysonVariant",
        "_local_batch_dyson_ws", "_RoutedProgramMixin", "_LocalOrFaceProgram", "_Decided",
        "_dyson_plan", "_response_programs", "PhotonEndpoints", "prepare_photon_carriers",
        "_tt_only", "photon_static_contact", "_bank_context", "operator_digest",
        "dense_layout", "_reserve", "response_dense_workspace", "_compiled",
        "_COMPILED_TRACED_CONTEXTS", "_program_compiled", "_bank_execution",
        "_receipt", "_finish_receipt", "_self_negative", "_census_scalars",
        "_reciprocity_rows_kernel", "_reciprocity_census_batch", "_trim_field_program",
        "_reciprocity_census", "_resolve_reciprocity", "_symmetric_part", "_tr_odd_census",
        "_unitary_inversion", "_photon_rows_order", "_photon_mirror_zeros",
        "_photon_mirror_mix", "_minus_q_mirror_photon", "_minus_q_mirror",
        "_spill_line_panels", "_release_line_panels", "_widest", "_pad_columns",
        "_contiguous_runs", "_concat_axis1", "_MappedRowWindow", "_RowWindow",
        "_MemberRows", "_parent_row", "_parent_row_program", "_q_span_slice_program",
        "_q_span_slice", "_conj_array", "_shift_by_constant_program", "_shift_by_constant",
        "_expand_sample_axis", "_squeeze_sample_axis", "_take_axis0", "_member_rows",
        "_MemberPair", "_member_block", "_member_block_program", "MIRROR_TILE_STACKS",
        "_batch_to_face_stack", "_concat_axis0", "_dyson_ordered_pair_kernel",
        "_dyson_phase", "produce_sample_bank", "_produce_sample_bank_impl",
        "_PHOTON_SECTOR_BLOCKS", "_photon_norm_program", "_photon_sample_norms",
        "compute_photon_bank",
    )

    for sym in coulomb_syms:
        assert getattr(rb, sym) is getattr(_bank_coulomb, sym), f"coulomb mismatch: {sym}"
    for sym in quadrature_syms:
        assert getattr(rb, sym) is getattr(_bank_quadrature, sym), f"quadrature mismatch: {sym}"
    for sym in moment_syms:
        assert getattr(rb, sym) is getattr(_bank_moments, sym), f"moments mismatch: {sym}"
    for sym in core_syms:
        assert hasattr(rb, sym), f"missing core symbol: {sym}"

    # 2) Monkeypatching gw.response_bank.* is observed by extracted submodules
    called_compile: list[tuple] = []
    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.mesh_platform", lambda _m: "CPU")
        mp.setattr(rb, "_compiled", lambda *a, **k: called_compile.append(a))
        mp.setattr(rb, "_coulomb_algebra", lambda *a, **k: "fake_alg")
        mp.setattr("common.gpu_utils.shared_device_room", lambda _lbl: 8 << 30)
        rb.compile_coulomb_roots_ahead(
            NS(mu_basis=NS(n_packed=4, n_logical=4)),
            NS(backend=NS(linalg="local")),
            cpu_mesh_2x2,
            2,
        )
    assert len(called_compile) == 1 and called_compile[0][0] == "fake_alg"

    # 3) Zero Rule 52A direct slices, zero raw id() tuple cache keys, zero process_allgather across all 4 files
    root = Path(__file__).resolve().parents[2]
    lint_dir = str(root / "tools" / "lint")
    if lint_dir not in sys.path:
        sys.path.insert(0, lint_dir)
    from test_collective_temp_and_slice_lint import scan_trailing_slice_on_collective
    from test_no_device_array_global_caches import scan_raw_id_module_cache_keys
    from test_startup_hygiene_lint import scan_process_allgather

    for rel in (
        "src/gw/response_bank.py",
        "src/gw/_bank_coulomb.py",
        "src/gw/_bank_quadrature.py",
        "src/gw/_bank_moments.py",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        assert scan_trailing_slice_on_collective(src, rel) == [], f"Rule 52A hit in {rel}"
        assert scan_raw_id_module_cache_keys(src, rel) == [], f"raw id() cache key hit in {rel}"
        assert scan_process_allgather(src, rel) == [], f"process_allgather hit in {rel}"
