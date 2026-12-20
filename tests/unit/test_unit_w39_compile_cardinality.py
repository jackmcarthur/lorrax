"""Wave 39 XLA compile-cardinality & staged SPMD reshard regression guards:

1. ``restart_bundle._slice_band_submatrix_fn`` on ``P(('x','y'), None, None)`` lowers
   via staged ``all_to_all`` inside ``shard_map`` (zero involuntary replication /
   zero ``all-gather``) with exact bit-for-bit parity to ``arr[:, :nb, :nb]``.
2. ``tangential_directions.port_extent`` coarsens to powers of 2 for ``<= 128``
   (matching ``_pack_bucket_width``) and 2 rungs/octave for ``128 < n < 1024``,
   while leaving ``runtime.padding.ladder_extent`` untouched.
3. ``_rsvd_batch_kernel`` and ``_rsvd_face_kernel`` share ONE compiled core across
   distinct ``(k_cert, cert_floor)`` while preserving distinct wrapper identity,
   ``.lower(...)`` arity, and numerical parity.
4. ``tangential_ordered_batch._pow2_bucket`` collapses distinct ``(far, complement, kept)``
   counts to powers of 2 (floor 8, clamped to ``width`` when ``v <= width``).
5. ``distrib_la._result_check._in_phase`` preserves ``fn.__name__`` (including through
   ``functools.partial``), and ``tangential_execution.face_program`` bypasses
   ``checked_program`` when ``first_eighs == ()``.
6. ``lxkit.collectives`` folds ``keepdims=True`` ``expand_dims`` inside JIT (zero
   separate ``broadcast_in_dim`` compile), ``host_spill._dynamic_slice_dim`` reuses
   1 compiled program across offsets with named JITs, and ``q_store``/``host_spill``/
   ``tangential_store`` eliminate anonymous ``jax.jit(lambda ...)`` calls.
"""
from __future__ import annotations

import ast
import functools
import inspect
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
# 1. P0: Staged all_to_all trim in restart_bundle._slice_band_submatrix_fn
# ---------------------------------------------------------------------------

def test_w39_slice_band_submatrix_staged_all_to_all_and_parity(mesh_2x2):
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local, gather_to_host
    from file_io import restart_bundle as rb

    rng = np.random.default_rng(3901)
    nk, nb, nb_pad = 16, 9, 10  # Fe-like odd nb=9 padded to mesh-divisible 10 on 2x2
    arr_host = (
        rng.standard_normal((nk, nb_pad, nb_pad))
        + 1j * rng.standard_normal((nk, nb_pad, nb_pad))
    ).astype(np.complex128)
    arr_host[:, nb:, :] = 0.0
    arr_host[:, :, nb:] = 0.0

    in_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    out_spec = P(("x", "y"), None, None)
    arr_dev = device_put_process_local(arr_host, in_sh)

    rb._slice_band_submatrix_fn.cache_clear()
    fn = rb._slice_band_submatrix_fn(mesh_2x2, out_spec, nb)

    hlo_text = fn.lower(arr_dev).compile().as_text()
    assert "all-to-all" in hlo_text, "Expected staged all-to-all in lowered HLO"
    assert "all-gather(" not in hlo_text, (
        "Unexpected all-gather (involuntary replication) in _slice_band_submatrix_fn HLO"
    )

    out_dev = fn(arr_dev)
    assert out_dev.shape == (nk, nb, nb)
    assert out_dev.sharding.is_equivalent_to(NamedSharding(mesh_2x2, out_spec), 3)
    got = np.asarray(gather_to_host(out_dev))
    np.testing.assert_array_equal(got, arr_host[:, :nb, :nb])


# ---------------------------------------------------------------------------
# 2. P1: Coarsened port_extent vs untouched ladder_extent
# ---------------------------------------------------------------------------

def test_w39_port_extent_coarsened_and_ladder_extent_untouched(mesh_2x2):
    from jax.sharding import PartitionSpec as P

    from gw.tangential_directions import port_extent
    from gw.tangential_local import _pack_bucket_width
    from runtime.padding import ladder_extent, padded_axis

    ext = port_extent(mesh_2x2)

    assert ext(0) == 0
    for r in range(1, 5):
        assert ext(r) == 4
    for r in range(5, 9):
        assert ext(r) == 8
    for r in range(9, 17):
        assert ext(r) == 16
    for r in range(17, 33):
        assert ext(r) == 32
    for r in range(33, 65):
        assert ext(r) == 64
    for r in range(65, 129):
        assert ext(r) == 128

    # Matches _pack_bucket_width for all r <= 128 so pack_panels skips jit_pad_cols.
    for r in range(1, 129):
        w = int(ext(r))
        assert _pack_bucket_width(w) == w, f"r={r}: port_extent={w} != _pack_bucket_width({w})"
    for r in range(9, 129):
        assert int(ext(r)) == _pack_bucket_width(r)

    # 2 rungs/octave for 128 < n < 1024
    expected_mid = (
        (129, 192), (192, 192),
        (193, 256), (256, 256),
        (257, 384), (384, 384),
        (385, 512), (512, 512),
        (513, 768), (768, 768),
        (769, 1024), (1023, 1024),
    )
    for n_in, want in expected_mid:
        assert int(ext(n_in)) == want, f"port_extent({n_in})={ext(n_in)}, expected {want}"

    # >= 1024 delegates to ladder_extent
    for n_hi in (1024, 1100, 1500, 2048):
        want_hi = padded_axis(
            ladder_extent(n_hi), mesh_2x2, name="tangential_port",
            specs=((P("x", "y"), 0), (P("x", "y"), 1)),
        ).carrier
        assert int(ext(n_hi)) == want_hi

    # runtime.padding.ladder_extent itself is completely untouched
    assert ladder_extent(10) == 10
    assert ladder_extent(12) == 12
    assert ladder_extent(20) == 20
    assert ladder_extent(48) == 48
    assert ladder_extent(150) == 160


# ---------------------------------------------------------------------------
# 3. P1: Traced (k_cert, cert_floor) in _rsvd_batch_kernel & _rsvd_face_kernel
# ---------------------------------------------------------------------------

def test_w39_rsvd_kernels_share_one_core_across_k_cert_and_cert_floor(mesh_2x2, monkeypatch):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    rng = np.random.default_rng(3903)
    n, ell = 32, 12
    sv = 5.0 * (0.6 ** np.arange(n))
    w_host = np.stack([
        (_rand_unitary(rng, n, n) * sv[None, :]) @ _rand_unitary(rng, n, n).conj().T
        for _ in range(4)
    ], axis=0).astype(np.complex128)

    batch_sh = NamedSharding(mesh_2x2, P(("x", "y"), None, None))
    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh_2x2, P())
    w_batch = device_put_process_local(w_host, batch_sh)
    w_face = device_put_process_local(w_host[:1], face_sh)
    rr_all = device_put_process_local(np.int32(4), rep_sh)

    # (a) Batch kernel: distinct wrappers per (cap, tau), shared ONE compiled core
    td._rsvd_batch_kernel_impl.cache_clear()
    fn1 = td._rsvd_batch_kernel(mesh_2x2, n, ell, cap=4, tau=1e-3, multiplet_tol=1e-6)
    fn2 = td._rsvd_batch_kernel(mesh_2x2, n, ell, cap=4, tau=1e-3, multiplet_tol=1e-5)
    fn3 = td._rsvd_batch_kernel(mesh_2x2, n, ell, cap=8, tau=1e-3, multiplet_tol=1e-5)
    fn4 = td._rsvd_batch_kernel(mesh_2x2, n, ell, cap=4, tau=1e-4, multiplet_tol=1e-5)
    assert fn1 is fn2 and fn3 is not fn1 and fn4 is not fn1
    assert fn1._core is fn2._core is fn3._core is fn4._core
    assert td._rsvd_batch_kernel_impl._core_cache_info().misses == 1

    # 2-arg .lower(w_dev, rr_all) arity preserved
    assert fn1.lower(w_batch, rr_all) is not None

    # Execute fn1 (warms core), then fn3 & fn4 must incur ZERO extra XLA compiles
    s1, _ = fn1(w_batch, rr_all)
    compiles_batch = _count_compiles(monkeypatch)
    s3, _ = fn3(w_batch, rr_all)
    s4, _ = fn4(w_batch, rr_all)
    assert compiles_batch == [], f"Unexpected batch rSVD recompile across (cap, tau): {compiles_batch}"
    s_ref = np.linalg.svd(w_host[0], compute_uv=False)
    np.testing.assert_allclose(np.asarray(jax.device_get(s1))[0, :4], s_ref[:4], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(jax.device_get(s3))[0, :8], s_ref[:8], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(jax.device_get(s4))[0, :4], s_ref[:4], rtol=1e-10, atol=1e-10)

    # (b) Face kernel: distinct wrappers per (k_cert, cert_floor), shared ONE compiled core
    td._rsvd_face_kernel.cache_clear()
    f1 = td._rsvd_face_kernel(mesh_2x2, n, ell, k_cert=4, cert_floor=1e-4)
    f2 = td._rsvd_face_kernel(mesh_2x2, n, ell, k_cert=8, cert_floor=1e-5)
    assert f2 is not f1 and f1._core is f2._core
    assert td._rsvd_face_kernel._core_cache_info().misses == 1

    # 1-arg .lower(w_face) arity preserved
    assert f1.lower(w_face) is not None

    sf1, _ = f1(w_face)
    compiles_face = _count_compiles(monkeypatch)
    sf2, _ = f2(w_face)
    assert compiles_face == [], f"Unexpected face rSVD recompile across (k_cert, cert_floor): {compiles_face}"
    np.testing.assert_allclose(np.asarray(jax.device_get(sf1))[0, :4], s_ref[:4], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.device_get(sf2))[0, :8], s_ref[:8], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. P1: Pow2 bucketing in tangential_ordered_batch._pow2_bucket
# ---------------------------------------------------------------------------

def test_w39_tangential_ordered_batch_pow2_bucket():
    from gw.tangential_ordered_batch import _pow2_bucket

    # Floor 8, clamped to width when v <= width
    assert _pow2_bucket(1, 64) == 8
    assert _pow2_bucket(7, 64) == 8
    assert _pow2_bucket(4, 6) == 6
    assert {_pow2_bucket(v, 64) for v in range(9, 17)} == {16}
    assert {_pow2_bucket(v, 64) for v in range(17, 33)} == {32}
    assert {_pow2_bucket(v, 48) for v in range(33, 49)} == {48}

    # Above width: power of 2 aligned through column_extent when supplied
    align4 = lambda x: ((int(x) + 3) // 4) * 4
    assert _pow2_bucket(50, 48, align4) == 64
    assert _pow2_bucket(65, 48, align4) == 128
    assert _pow2_bucket(130, 64, align4) == 256
    # Distinct (far, complement, kept) tuples collapse onto one bucketed triple
    triples = {
        tuple(_pow2_bucket(v, 64, align4) for v in raw)
        for raw in ((70, 52, 40), (95, 60, 48), (112, 64, 55), (125, 49, 36))
    }
    assert triples == {(128, 64, 64)}


# ---------------------------------------------------------------------------
# 5. P2: _in_phase preserves fn.__name__ & face_program zero-check fast path
# ---------------------------------------------------------------------------

def test_w39_in_phase_name_and_face_program_zero_check_fast_path(mesh_2x2):
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local, gather_to_host
    from distrib_la._result_check import _in_phase
    from gw import tangential_execution as te

    def my_named_stage(x, scale=2.0):
        return x * scale

    assert _in_phase(my_named_stage, "first").__name__ == "my_named_stage"
    assert _in_phase(functools.partial(my_named_stage, scale=3.0), "first").__name__ == "my_named_stage"

    x_host = np.arange(1 * 4 * 4, dtype=np.float64).reshape(1, 4, 4)
    x_dev = device_put_process_local(x_host, NamedSharding(mesh_2x2, P(None, "x", "y")))

    fp = te.face_program(functools.partial(my_named_stage, scale=3.0), mesh_2x2, outputs="matrices")
    prog = fp.checked(x_dev)
    assert isinstance(prog, te._DirectFaceProgram)
    assert prog.first_eighs == ()

    ex, run = prog.compiled(x_dev)
    assert prog.runner(ex) is ex
    out1 = np.asarray(gather_to_host(run(x_dev)))
    out2 = np.asarray(gather_to_host(fp(x_dev)))
    np.testing.assert_array_equal(out1, 3.0 * x_host)
    np.testing.assert_array_equal(out2, 3.0 * x_host)


# ---------------------------------------------------------------------------
# 6. P2: lxkit keepdims inside JIT, host_spill slice reuse, & zero jit(lambda)
# ---------------------------------------------------------------------------

def test_w39_lxkit_keepdims_and_host_spill_slice_reuse(mesh_2x2, monkeypatch):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common import host_spill as hs
    from common.collectives import device_put_process_local, gather_to_host
    from lxkit import collectives as lx_coll

    rng = np.random.default_rng(3906)
    x_host = (rng.standard_normal((4, 8)) + 1j * rng.standard_normal((4, 8))).astype(np.complex128)
    x_dev = device_put_process_local(x_host, NamedSharding(mesh_2x2, P("x", "y")))

    lx_coll._SUM_PROGRAMS.clear()
    lx_coll._NORM_PROGRAMS.clear()
    compiles = _count_compiles(monkeypatch)
    s_kd = lx_coll.ordered_sum(x_dev, axis=1, keepdims=True)
    n_kd = lx_coll.ordered_norm(x_dev, axis=1, keepdims=True)

    assert s_kd.shape == (4, 1) and n_kd.shape == (4, 1)
    np.testing.assert_allclose(np.asarray(gather_to_host(s_kd)), np.sum(x_host, axis=1, keepdims=True), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(gather_to_host(n_kd)), np.linalg.norm(x_host, axis=1, keepdims=True), rtol=1e-13)
    # No separate eager broadcast_in_dim compile after shard_map
    assert len(compiles) == 2, f"Expected 2 fused compiles (sum + norm), got {len(compiles)}: {compiles}"
    headers = [c.splitlines()[0] if c else "" for c in compiles]
    assert not any("broadcast_in_dim" in h for h in headers), f"Eager broadcast_in_dim module leaked: {headers}"
    assert not any("<lambda>" in h for h in headers), f"Anonymous lambda compiled: {headers}"

    # host_spill._dynamic_slice_dim reuses ONE compiled executable across offsets
    hs._DYNAMIC_SLICE_DIM_CACHE.clear()
    arr = jax.device_put(np.arange(16, dtype=np.float64).reshape(8, 2), jax.local_devices()[0])
    c_slice = _count_compiles(monkeypatch)
    sl0 = hs._dynamic_slice_dim(arr, 0, 0, 2)
    sl1 = hs._dynamic_slice_dim(arr, 0, 2, 2)
    sl2 = hs._dynamic_slice_dim(arr, 0, 4, 2)
    assert len(c_slice) == 1, f"Expected 1 compile across offsets, got {c_slice}"
    assert "<lambda>" not in c_slice[0]
    np.testing.assert_array_equal(np.asarray(sl0), np.arange(4, dtype=np.float64).reshape(2, 2))
    np.testing.assert_array_equal(np.asarray(sl1), np.arange(4, 8, dtype=np.float64).reshape(2, 2))
    np.testing.assert_array_equal(np.asarray(sl2), np.arange(8, 12, dtype=np.float64).reshape(2, 2))


def test_w39_ast_zero_jit_lambdas_and_sigma_drain_slab_forwarding():
    for rel in (
        "src/common/q_store.py",
        "src/common/host_spill.py",
        "src/file_io/tangential_store.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Lambda):
                fn_src = ast.unparse(node.func)
                assert not fn_src.endswith("jit") and fn_src != "_sharded_jit", (
                    f"{rel}:{node.lineno}: anonymous {fn_src}(lambda ...)"
                )

    from gw.mpa import sigma_tangential as st

    drain_src = inspect.getsource(st._drain_and_compile_windows)
    assert "defer_slab_finish=amortized" in drain_src
    assert "_slab_amortized" in drain_src
    assert "_slab_anti_acc" in drain_src and "_slab_reg_acc" in drain_src

    # Verify warm_mesh_cliques is hoisted out of @lru_cache _slice_band_submatrix_fn
    from file_io import restart_bundle as rb
    assert "warm_mesh_cliques" not in inspect.getsource(rb._slice_band_submatrix_fn)
    assert "warm_mesh_cliques" in inspect.getsource(rb._load_matrix_submatrix)
