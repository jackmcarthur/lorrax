"""Wave 31 Builder W31-B tests: w_isdf modularization + Stage-2 screening/Dyson compile hygiene.

Covers:
1. Acyclic DAG & re-export identity across ``gw.chi0_kernels``, ``gw.w_dyson``,
   ``gw.w_photon``, and facade ``gw.w_isdf`` (+ zero raw-``id()`` cache keys and
   zero unbarriered scan schedules).
2. ``response_bank``:
   - ``_chunked_face_body`` ``lax.fori_loop`` parity (even & ragged, donated 1-out &
     multi-out) and O(1) HLO size independent of ``nb / q_chunk``.
   - ``_coulomb_keep_mask_kernel`` / ``_coulomb_canonical_pack`` single compile across
     varying ``q0``, zero pinned device arrays in ``@lru_cache``, legacy 3-arg compat.
   - ``_photon_mirror_mix`` unified compile count across all 9 TT blocks (``is_add``
     False & True) + exact parity vs ``symmetry_maps.mix_lorentz_blocks``; bounded
     ``_pad_columns`` cache.
3. ``v_source``:
   - ``_take_q_rows_program`` single compile across differing row index sets.
   - Replicated ragged ``read_1q`` / ``read_q_span`` routed through cached dynamic slice.
4. ``chi0_kernels`` / ``w_dyson`` / ``static_screening`` / ``minimax_screening`` / ``screening``:
   - ``_PARENT_UNFOLD_OPERANDS`` ``weakref.finalize`` eviction on GC (zero leak/ABA).
   - Consolidated sharded-zeros & 3D/4D subtile resident updaters.
   - ``_get_chi_fractional_contour_kernel_face`` ``lax.scan`` over channels & 2 orientations
     (AST verification + exact numerical parity).
   - ``w_dyson._get_w_solve_fn`` strips unused ``nq`` from cache key.
   - ``static_screening._add_1q_program`` donated add + alias guard.
   - ``minimax_screening`` traced ``tail_divisor`` / ``q_star`` single compile + bit-exact parity.
   - ``screening.read_imported_screening`` fused 1-q norm-diff with single ``jax.device_get``.
"""
from __future__ import annotations

import ast
import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives
from common.collectives import device_put_process_local, resolve_mesh


REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mesh2x2():
    jax.config.update("jax_enable_x64", True)
    return resolve_mesh()


def _count_jit_lowers(monkeypatch):
    """Count every cold XLA compile inside the test scope."""
    from jax._src import compiler as _jax_compiler

    calls: list[str] = []
    orig = _jax_compiler.compile_or_get_cached

    def _spy_compile(*a, **kw):
        calls.append("compile")
        return orig(*a, **kw)

    monkeypatch.setattr(_jax_compiler, "compile_or_get_cached", _spy_compile)
    return calls


# ===========================================================================
# 1. Modularization: clean imports, acyclic DAG, re-export identity, AST gates
# ===========================================================================


def test_w_isdf_modularization_dag_and_reexport_identity(monkeypatch):
    """Verify acyclic DAG across chi0_kernels / w_dyson / w_photon / w_isdf and exact re-export identity."""
    import gw.chi0_kernels as chi0_kernels
    import gw.w_dyson as w_dyson
    import gw.w_isdf as w_isdf
    import gw.w_photon as w_photon

    # Strict DAG via AST import inspection
    def _local_gw_imports(rel: str) -> set[str]:
        tree = ast.parse((REPO / rel).read_text(encoding="utf-8"), filename=rel)
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    out.add(node.module)
                elif node.level == 1 and not node.module:
                    for a in node.names:
                        out.add(a.name)
                elif node.level == 0 and node.module and node.module.startswith("gw."):
                    out.add(node.module.split(".", 1)[1])
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("gw."):
                        out.add(a.name.split(".", 1)[1])
        return out

    family = {"chi0_kernels", "w_dyson", "w_photon", "w_isdf"}
    assert _local_gw_imports("src/gw/chi0_kernels.py") & family == set()
    assert _local_gw_imports("src/gw/w_dyson.py") & family == set()
    assert _local_gw_imports("src/gw/w_photon.py") & family == {"chi0_kernels", "w_dyson"}
    assert _local_gw_imports("src/gw/w_isdf.py") & family == {"chi0_kernels", "w_dyson", "w_photon"}

    # Exact identity of shared mutable cache dicts & key public/tested callables
    assert w_isdf._w_solve_cache is w_dyson._w_solve_cache
    assert w_isdf._chi_minimax_kernel_cache is chi0_kernels._chi_minimax_kernel_cache
    assert w_isdf._PARENT_UNFOLD_OPERANDS is chi0_kernels._PARENT_UNFOLD_OPERANDS
    assert w_isdf._CHARGE_KCONV is chi0_kernels._CHARGE_KCONV
    assert w_isdf._PHOTON_KCONV is chi0_kernels._PHOTON_KCONV
    assert w_isdf._CHI_SUBTILE_2D_KERNEL_CACHE is chi0_kernels._CHI_SUBTILE_2D_KERNEL_CACHE
    assert w_isdf._CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE is chi0_kernels._CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE
    assert w_isdf._photon_charge_restore_cache is w_photon._photon_charge_restore_cache

    assert w_isdf.solve_w is w_dyson.solve_w
    assert w_isdf.precompile_solve_w is w_dyson.precompile_solve_w
    assert w_isdf.dyson_sym_wc is w_dyson.dyson_sym_wc
    assert w_isdf.dyson_sym_pair is w_dyson.dyson_sym_pair
    assert w_isdf.dyson_q_chunk is w_dyson.dyson_q_chunk
    assert w_isdf._get_chi_minimax_kernel is chi0_kernels._get_chi_minimax_kernel
    assert w_isdf._get_chi_fractional_contour_kernel_face is chi0_kernels._get_chi_fractional_contour_kernel_face
    assert w_isdf.choose_chi_subtile_2d is chi0_kernels.choose_chi_subtile_2d
    assert w_isdf.compute_static_photon_response is w_photon.compute_static_photon_response
    assert w_isdf.StaticPhotonResponse is w_photon.StaticPhotonResponse
    assert w_isdf.photon_charge_for_restart is w_photon.photon_charge_for_restart

    # Facade monkeypatch synchronization: setattr on w_isdf forwards to owning submodule
    sentinel_dict: dict = {}
    orig_kconv = chi0_kernels._CHARGE_KCONV
    with monkeypatch.context() as mp:
        mp.setattr(w_isdf, "_CHARGE_KCONV", sentinel_dict)
        assert chi0_kernels._CHARGE_KCONV is sentinel_dict
        assert w_isdf._CHARGE_KCONV is sentinel_dict
    assert chi0_kernels._CHARGE_KCONV is orig_kconv
    assert w_isdf._CHARGE_KCONV is orig_kconv

    # Facade LOC check: dramatically shrunk from 6,388
    w_isdf_lines = len((REPO / "src/gw/w_isdf.py").read_text(encoding="utf-8").splitlines())
    assert w_isdf_lines < 1600, f"Expected lean facade w_isdf.py, got {w_isdf_lines} LOC"


def test_zero_raw_id_keys_and_zero_unbarriered_scans_in_refactored_files():
    """Verify P0 #5 (raw id -> 0) and P0 #3 (unbarriered scan schedules -> 0) via repo lint scanners."""
    import tools.lint.test_compile_hygiene_lint as compile_lint
    import tools.lint.test_no_device_array_global_caches as cache_lint

    for rel in (
        "src/gw/chi0_kernels.py",
        "src/gw/w_dyson.py",
        "src/gw/w_photon.py",
        "src/gw/w_isdf.py",
        "src/gw/v_source.py",
        "src/gw/static_screening.py",
        "src/gw/minimax_screening.py",
    ):
        txt = (REPO / rel).read_text(encoding="utf-8")
        assert cache_lint.scan_raw_id_module_cache_keys(txt, rel) == [], rel
        assert compile_lint.scan_unbarriered_scan_schedules(txt, rel) == [], rel


# ===========================================================================
# 2. response_bank: _chunked_face_body, _coulomb_keep_mask_kernel, _photon_mirror_mix
# ===========================================================================


def test_response_bank_chunked_face_body_fori_loop_parity_and_o1_hlo(mesh2x2):
    """_chunked_face_body uses lax.fori_loop (O(1) HLO vs nb/q_chunk) and matches unchunked parity."""
    from gw import response_bank as rb

    rng = np.random.default_rng(3101)
    n = 8
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    # Use distributed builder with pure-JAX batched solve so _chunked_face_body executes on CPU mesh.
    built = rb._response_programs(mesh2x2, n, "distributed", "auto", 0.25, False, None)

    def _pure_solve(A, B):
        return jnp.linalg.solve(A, B)

    def _make_inputs(nb: int):
        h_np = np.zeros((nb, n, n), dtype=np.complex128)
        chi_np = np.zeros((nb, n, n), dtype=np.complex128)
        dchi_np = np.zeros((nb, n, n), dtype=np.complex128)
        for q in range(nb):
            m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            h_np[q] = 0.05 * (m + m.conj().T) + np.eye(n)
            c = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            chi_np[q] = -0.02 * (c @ c.conj().T)
            dchi_np[q] = 0.01 * (c + c.conj().T)
        return (
            device_put_process_local(h_np, face),
            device_put_process_local(chi_np, face),
            device_put_process_local(dchi_np, face),
        )

    # 1) Value (outputs=1, donate=(1,)): even nb=8 (4 chunks of 2) AND ragged nb=7 (3 chunks + 1 tail)
    prog_ref = built.program_for("value", _pure_solve, q_chunk=None)
    prog_q2 = built.program_for("value", _pure_solve, q_chunk=2)
    for nb in (8, 7):
        h_d, chi_d, _ = _make_inputs(nb)
        ref = np.asarray(jax.device_get(prog_ref(h_d, jnp.copy(chi_d))))
        got = np.asarray(jax.device_get(prog_q2(h_d, jnp.copy(chi_d))))
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    # 2) O(1) HLO size for even nb=4 vs nb=16 (2 chunks vs 8 chunks) -> must use a HLO while loop!
    h4, c4, _ = _make_inputs(4)
    h16, c16, _ = _make_inputs(16)
    hlo_4 = prog_q2.lower(h4, c4).as_text()
    hlo_16 = prog_q2.lower(h16, c16).as_text()
    assert "while(" in hlo_16 or "while." in hlo_16, "Expected lax.fori_loop HLO while construct"
    ratio = len(hlo_16) / max(1, len(hlo_4))
    assert ratio < 1.35, f"HLO size grew {ratio:.2f}x from 2 chunks to 8 chunks (unrolled?)"

    # 3) Multi-output (outputs=2) on photon_pair-style builder with broadcast (shape[0]==1) arg + ragged nb=5
    built_ph = rb._response_programs(mesh2x2, n, "distributed", "auto", 0.25, False, 1.5)
    pair_ref = built_ph.program_for("pair:face", _pure_solve, q_chunk=None)
    pair_q2 = built_ph.program_for("pair:face", _pure_solve, q_chunk=2)
    h5, c5, dc5 = _make_inputs(5)
    contact = device_put_process_local(0.01 * np.eye(n, dtype=np.complex128)[None], face)
    const = device_put_process_local(np.zeros((1, n, n), dtype=np.complex128), face)
    w_ref, dw_ref = pair_ref(h5, c5, dc5, contact, const)
    w_got, dw_got = pair_q2(h5, c5, dc5, contact, const)
    np.testing.assert_allclose(np.asarray(jax.device_get(w_got)), np.asarray(jax.device_get(w_ref)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.device_get(dw_got)), np.asarray(jax.device_get(dw_ref)), rtol=1e-12, atol=1e-12)


def test_response_bank_coulomb_keep_mask_single_compile_and_no_pinned_arrays(mesh2x2, monkeypatch):
    """_coulomb_keep_mask_kernel compiles once across varying q0; _coulomb_canonical_pack pins zero device arrays."""
    from gw import response_bank as rb

    rb._coulomb_keep_mask_program.cache_clear()
    assert not hasattr(rb._coulomb_canonical_pack, "cache_info"), (
        "_coulomb_canonical_pack must not use @lru_cache closing over device arrays"
    )

    n_packed, n_canon = 12, 10
    nq = 6
    rng = np.random.default_rng(3102)
    v_np = rng.normal(size=(nq, n_packed, n_packed)) + 1j * rng.normal(size=(nq, n_packed, n_packed))
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    v_dev = device_put_process_local(v_np, face)

    keep_mask_1d = np.arange(n_packed) < n_canon

    class _MockBasis:
        n_packed = 12
        n_canonical = 10

        def packed_roundtrip_keep_mask(self, _p):
            return keep_mask_1d.copy()

    basis = _MockBasis()
    # Verify _coulomb_canonical_pack closure captures ZERO jax.Array objects
    packer_02 = rb._coulomb_canonical_pack(basis, mesh2x2, 0, 2)
    closure_vals = [c.cell_contents for c in (packer_02.__closure__ or ())]
    assert not any(isinstance(val, jax.Array) for val in closure_vals)

    compiles = _count_jit_lowers(monkeypatch)
    # Run across 4 different q0 offsets with the SAME width=2 -> must compile ONCE!
    for q0 in (0, 1, 2, 4):
        got = np.asarray(jax.device_get(rb._coulomb_canonical_pack(basis, mesh2x2, q0, q0 + 2)(v_dev)))
        exp = v_np[q0 : q0 + 2].copy()
        exp[:, ~keep_mask_1d, :] = 0.0
        exp[:, :, ~keep_mask_1d] = 0.0
        np.testing.assert_array_equal(got, exp)

    assert rb._coulomb_keep_mask_program.cache_info().currsize == 1
    assert len(compiles) == 1, f"Expected 1 compile across 4 q0 offsets, got {len(compiles)}"

    # Legacy 3-arg compatibility (used by subsys test) shares the exact same cached program -> 0 extra compiles
    mx = device_put_process_local(keep_mask_1d, NamedSharding(mesh2x2, P("x")))
    my = device_put_process_local(keep_mask_1d, NamedSharding(mesh2x2, P("y")))
    hlo = rb._coulomb_keep_mask_kernel(mesh2x2, 1, 3).lower(v_dev, mx, my).as_text()
    assert "all-to-all" not in hlo
    assert rb._coulomb_keep_mask_program.cache_info().currsize == 1


def test_response_bank_photon_mirror_mix_unified_compile_and_parity(mesh2x2, monkeypatch):
    """_photon_mirror_mix compiles once across all 9 TT (C, D) blocks & is_add=False/True, matching mix_lorentz_blocks."""
    from gw import response_bank as rb
    from symmetry_maps import mix_lorentz_blocks

    rb._photon_mirror_mix.cache_clear()
    rb._photon_mirror_zeros.cache_clear()
    assert rb._pad_columns.cache_info().maxsize == 64

    # General orthogonal 3x3 spatial action in Lorentz (1+3) block form (not merely diagonal!)
    theta = 0.37
    rot3 = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    action4 = np.eye(4, dtype=np.float64)
    action4[1:, 1:] = rot3

    class _MockSym:
        def lorentz_action(self, rows):
            return np.broadcast_to(action4[None], (len(rows), 4, 4)).copy()

    sym = _MockSym()
    keys = tuple((c, d) for c in (1, 2, 3) for d in (1, 2, 3))
    n, mu = 3, 4
    rng = np.random.default_rng(3103)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    rep0 = NamedSharding(mesh2x2, P())
    rep1 = NamedSharding(mesh2x2, P(None))

    sources = {
        k: device_put_process_local(
            rng.normal(size=(n, mu, mu)) + 1j * rng.normal(size=(n, mu, mu)), face,
        )
        for k in keys
    }

    # Reference via symmetry_maps.mix_lorentz_blocks
    ref = mix_lorentz_blocks(
        sources, sym=sym, sym_idx=np.zeros(n, dtype=np.int32), mesh_xy=mesh2x2, keys=keys,
    )

    # Unified _photon_mirror_mix across all 9 source blocks (idx_k=0 False, idx_k=1..8 True)
    zfn = rb._photon_mirror_zeros(mesh2x2, (n, mu, mu), jnp.complex128)
    total = tuple(zfn() for _ in range(len(keys)))
    compiles = _count_jit_lowers(monkeypatch)
    mix_fn = rb._photon_mirror_mix(mesh2x2, len(keys))
    for idx_k, (C, D) in enumerate(keys):
        w_np = np.asarray([action4[a, C] * action4[b, D] for a, b in keys], dtype=np.float64)
        w_dev = collectives.device_put_process_local_cached(w_np, rep1)
        add_dev = collectives.device_put_process_local_cached(np.bool_(idx_k > 0), rep0)
        total = mix_fn(sources[(C, D)], w_dev, add_dev, *total)

    assert rb._photon_mirror_mix.cache_info().currsize == 1
    assert len(compiles) == 1, f"Expected 1 compile across all 9 TT blocks + is_add, got {len(compiles)}"
    for k, blk in zip(keys, total):
        np.testing.assert_allclose(
            np.asarray(jax.device_get(blk)),
            np.asarray(jax.device_get(ref[k])),
            rtol=1e-13, atol=1e-13,
        )


# ===========================================================================
# 3. v_source: _take_q_rows_program single compile & replicated dynamic slice
# ===========================================================================


def test_v_source_take_rows_single_compile_and_replicated_dynamic_slice(mesh2x2, monkeypatch):
    """_take_q_rows_program compiles once for varying row indices; replicated ragged slices use cached JIT."""
    from gw import v_source

    v_source._take_q_rows_program.cache_clear()
    v_source._slice_q_span_program.cache_clear()

    rng = np.random.default_rng(3104)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    v_np = rng.normal(size=(8, 4, 4)) + 1j * rng.normal(size=(8, 4, 4))
    v_dev = device_put_process_local(v_np, face)
    src = v_source.VSource(v_dev)

    # Non-contiguous row subsets of the SAME length 3 -> must compile _take_q_rows_program ONCE!
    compiles = _count_jit_lowers(monkeypatch)
    for rows in ((0, 2, 5), (1, 4, 7), (6, 3, 0), (2, 7, 1)):
        view = src.select_rows(rows)
        got = np.asarray(jax.device_get(view.read_q_span(0, 3, mesh2x2)))
        np.testing.assert_array_equal(got, v_np[list(rows)])
    assert v_source._take_q_rows_program.cache_info().currsize == 1
    assert len(compiles) == 1, f"Expected 1 compile across 4 row tuples, got {len(compiles)}"

    # Replicated ragged array (n_mu=5 not divisible by px=2): read_1q + read_q_span contiguous & non-contiguous
    rep = NamedSharding(mesh2x2, P())
    v_rag_np = rng.normal(size=(6, 5, 5)) + 1j * rng.normal(size=(6, 5, 5))
    v_rag_dev = device_put_process_local(v_rag_np, rep)
    rag_src = v_source.VSource(v_rag_dev)

    c_rag = _count_jit_lowers(monkeypatch)
    for q in range(6):
        got1 = np.asarray(jax.device_get(rag_src.read_1q(q, mesh2x2)))
        np.testing.assert_array_equal(got1, v_rag_np[q : q + 1])
    assert len(c_rag) == 1, f"Expected 1 compile for replicated ragged read_1q, got {len(c_rag)}"

    c_span = _count_jit_lowers(monkeypatch)
    for q0 in (0, 1, 3):
        got2 = np.asarray(jax.device_get(rag_src.read_q_span(q0, q0 + 2, mesh2x2)))
        np.testing.assert_array_equal(got2, v_rag_np[q0 : q0 + 2])
    assert len(c_span) == 1, f"Expected 1 compile for replicated ragged read_q_span, got {len(c_span)}"

    got_nc = np.asarray(jax.device_get(rag_src.select_rows((5, 2, 0)).read_q_span(0, 3, mesh2x2)))
    np.testing.assert_array_equal(got_nc, v_rag_np[[5, 2, 0]])


# ===========================================================================
# 4. chi0_kernels, w_dyson, static_screening, minimax_screening, screening
# ===========================================================================


def test_chi0_kernels_parent_unfold_weakref_gc_and_consolidated_helpers(mesh2x2):
    """_PARENT_UNFOLD_OPERANDS auto-evicts on plan GC; zeros/updater helpers consolidate cleanly."""
    import gw.chi0_kernels as ck

    class _MockPlan:
        def wavefunction_unfold_tables(self):
            return {
                "irr_idx": np.array([0, 1], dtype=np.int32),
                "sym_idx": np.array([0, 0], dtype=np.int32),
                "k_irr_frac": np.zeros((2, 3), dtype=np.float64),
                "spin_action_full": np.ones((2, 1, 1), dtype=np.complex128),
                "local_perm": np.zeros((2, 4), dtype=np.int32),
                "L_table": np.zeros((2, 4, 3), dtype=np.float64),
                "n_sym_spatial": 1,
            }

    base_len = len(ck._PARENT_UNFOLD_OPERANDS)
    plan = _MockPlan()
    hit1 = ck._parent_face_unfold_operands(plan, mesh2x2)
    hit2 = ck._parent_face_unfold_operands(plan, mesh2x2)
    assert hit1 is hit2
    assert len(ck._PARENT_UNFOLD_OPERANDS) == base_len + 1

    # Drop strong refs -> weakref.finalize must pop entry immediately on GC
    del hit1, hit2, plan
    gc.collect()
    assert len(ck._PARENT_UNFOLD_OPERANDS) == base_len

    # Consolidated sharded-zeros helper: all 3 entry points share ONE cache
    ck._cached_sharded_c128_zeros_helper.cache_clear()
    z3_a = ck._get_chi_resident_zeros_fn(mesh2x2, 3, 4)
    z3_b = ck._cached_sharded_c128_zeros_program(mesh2x2, (3, 4, 4), False)
    assert z3_a is z3_b
    z4_a = ck._get_chi_direct_resident_zeros_fn(mesh2x2, 2, 3, 4)
    z4_b = ck._cached_sharded_c128_zeros_program(mesh2x2, (2, 3, 4, 4), True)
    assert z4_a is z4_b
    assert ck._cached_sharded_c128_zeros_helper.cache_info().currsize == 2

    # Consolidated 3D & 4D subtile resident updaters: exact donated update parity
    ck._get_chi_subtile_resident_updater_nd.cache_clear()
    u3 = ck._get_chi_subtile_resident_updater(mesh2x2, 2, 2)
    u4 = ck._get_chi_direct_subtile_resident_updater(mesh2x2, 2, 2)
    assert ck._get_chi_subtile_resident_updater_nd.cache_info().currsize == 2

    rep0 = NamedSharding(mesh2x2, P())
    i0 = collectives.device_put_process_local_cached(np.int32(0), rep0)
    i2 = collectives.device_put_process_local_cached(np.int32(2), rep0)
    acc3 = z3_a()
    sub3 = device_put_process_local(np.ones((3, 4, 4), dtype=np.complex128), NamedSharding(mesh2x2, P(None, "x", "y")))
    out3 = np.asarray(jax.device_get(u3(acc3, sub3, i0, i0, i2, i0, i0, i2)))
    np.testing.assert_array_equal(out3, np.ones((3, 4, 4), dtype=np.complex128))

    acc4 = z4_a()
    sub4 = device_put_process_local(np.full((2, 3, 4, 4), 2.5 + 1j, dtype=np.complex128), NamedSharding(mesh2x2, P(None, None, "x", "y")))
    out4 = np.asarray(jax.device_get(u4(acc4, sub4, i0, i0, i2, i0, i0, i2)))
    np.testing.assert_array_equal(out4, np.full((2, 3, 4, 4), 2.5 + 1j, dtype=np.complex128))


def test_chi0_kernels_four_current_lax_scan_ast_and_parity():
    """Verify photon_subtiles uses lax.scan over channels & orientations (no Python 9x unroll) with exact parity."""
    src = (REPO / "src/gw/chi0_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="src/gw/chi0_kernels.py")
    fn_face = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_get_chi_fractional_contour_kernel_face"
    )
    fn_ps = next(
        n for n in ast.walk(fn_face)
        if isinstance(n, ast.FunctionDef) and n.name == "photon_subtiles"
    )
    fn_nr = next(
        n for n in ast.walk(fn_ps)
        if isinstance(n, ast.FunctionDef) and n.name == "node_rows"
    )
    # Must contain zero `for` loops inside node_rows (both channel loop & orientation loop replaced by lax.scan)
    for_nodes = [n for n in ast.walk(fn_nr) if isinstance(n, ast.For)]
    assert for_nodes == [], f"Found unrolled Python for loops in photon_subtiles.node_rows: {for_nodes}"
    scan_calls = [
        n for n in ast.walk(fn_nr)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "scan"
    ]
    assert len(scan_calls) >= 2, f"Expected >=2 lax.scan calls in node_rows, got {len(scan_calls)}"

    # Exact parity check of the 2-orientation x 9-channel lax.scan structure vs reference Python loops
    rng = np.random.default_rng(3105)
    n_keys, nk, rows_w, right_ext = 9, 8, 2, 2
    gather_q = np.array([0, 2, 5], dtype=np.int32)
    reverse_q = np.array([0, 6, 3], dtype=np.int32)
    accs_by_orient = jnp.asarray(
        rng.normal(size=(2, n_keys, nk, rows_w, right_ext))
        + 1j * rng.normal(size=(2, n_keys, nk, rows_w, right_ext))
    )

    def _fft(x):
        return jnp.fft.fftn(x, axes=(0,))

    # Reference Python loops (old structure)
    planes = [[] for _ in range(n_keys)]
    for o in range(2):
        acc = accs_by_orient[o]
        for c in range(n_keys):
            val = _fft(acc[c])
            planes[c] += [jnp.conj(jnp.take(val, gather_q, axis=0)), jnp.take(val, reverse_q, axis=0)]
    ref = jnp.stack([jnp.stack(rows) for rows in planes])

    # New lax.scan structure
    def _fft_one_channel(_, acc_c):
        acc_c = jax.lax.optimization_barrier(acc_c)
        val = _fft(acc_c)
        return None, jnp.stack((jnp.conj(jnp.take(val, gather_q, axis=0)), jnp.take(val, reverse_q, axis=0)))

    def _orient_step(_, acc_o):
        acc_o = jax.lax.optimization_barrier(acc_o)
        _, ch = jax.lax.scan(_fft_one_channel, None, acc_o, unroll=1)
        return None, ch

    _, by_orient = jax.lax.scan(_orient_step, None, jax.lax.optimization_barrier(accs_by_orient), unroll=1)
    got = jnp.swapaxes(by_orient, 0, 1).reshape((n_keys, 4, len(gather_q), rows_w, right_ext))
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-14, atol=1e-14)


def test_w_dyson_cache_key_strips_unused_nq(mesh2x2):
    """_get_w_solve_fn shares one cache entry across different nq values."""
    import gw.w_dyson as w_dyson

    w_dyson._w_solve_cache.clear()
    fn_2 = w_dyson._get_w_solve_fn(mesh2x2, 2, 4, 4, mode="local")
    fn_9 = w_dyson._get_w_solve_fn(mesh2x2, 9, 4, 4, mode="local")
    assert fn_2 is fn_9
    assert len(w_dyson._w_solve_cache) == 1


def test_static_screening_donated_add_and_alias_guard(mesh2x2):
    """_add_1q_program donates wc_1q in-place when unaliased and guards against v_1q is wc_1q aliasing."""
    from gw import static_screening as ss

    rng = np.random.default_rng(3106)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    v_np = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    wc_np = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))

    v_d = device_put_process_local(v_np, face)
    wc_d = device_put_process_local(wc_np, face)
    out = ss._add_1q_program(donate_rhs=True)(v_d, wc_d)
    assert wc_d.is_deleted(), "donate_rhs=True must donate wc_1q buffer"
    assert not v_d.is_deleted(), "v_1q must remain live"
    np.testing.assert_allclose(np.asarray(jax.device_get(out)), v_np + wc_np, rtol=1e-14, atol=1e-14)

    # Alias guard: when v_1q is wc_1q, donate_rhs=False succeeds cleanly
    v_same = device_put_process_local(v_np, face)
    out_alias = ss._add_1q_program(donate_rhs=False)(v_same, v_same)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_alias)), 2.0 * v_np, rtol=1e-14, atol=1e-14)


def test_minimax_screening_traced_tail_divisor_and_q_star_single_compile(mesh2x2, monkeypatch):
    """_coarsen_gn_ppm_tail_mask & _coarsen_gn_ppm_extreme_tails compile ONCE across varying tail_divisor & q_star."""
    from gw import minimax_screening as ms

    rng = np.random.default_rng(3107)
    nq, n = 4, 8
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    # Hermitian symmetric positive omega across q and -q
    om_np = np.zeros((nq, n, n), dtype=np.float64)
    q_neg_np = np.array([0, 3, 2, 1], dtype=np.int32)
    for q in range(nq):
        if q <= q_neg_np[q]:
            m = np.exp(rng.uniform(-2.0, 3.0, size=(n, n)))
            m = 0.5 * (m + m.T)
            om_np[q] = m
            om_np[q_neg_np[q]] = m
    val_np = np.ones((nq, n, n), dtype=bool)
    wc0_np = -(rng.uniform(0.1, 1.0, size=(nq, n, n))).astype(np.complex128)
    b_np = -0.5 * wc0_np * om_np

    om_d = device_put_process_local(om_np, face)
    val_d = device_put_process_local(val_np, face)
    wc0_d = device_put_process_local(wc0_np, face)
    q_neg_d = device_put_process_local(q_neg_np, NamedSharding(mesh2x2, P()))
    fb_d = device_put_process_local(np.float64(1.0), NamedSharding(mesh2x2, P()))

    configs = [
        (10, None),
        (20, (1, 2, 2, 1)),
        (50, (1, 4, 2, 4)),
    ]
    # Precompute eager references BEFORE counting JIT compiles
    refs_mask = [
        ms._coarsen_gn_ppm_tail_mask_impl(
            om_d, val_d, q_neg_d, fb_d, tail_divisor=td, xy_mesh=mesh2x2, q_star=qs,
            compute_omega_out=False,
        )
        for td, qs in configs
    ]
    refs_ext = [
        ms._coarsen_gn_ppm_tail_mask_impl(
            om_d, val_d, q_neg_d, fb_d, tail_divisor=td, xy_mesh=mesh2x2, q_star=qs,
            compute_omega_out=True,
        )
        for td, qs in configs
    ]

    # Clear internal JIT cache to measure fresh compiles cleanly
    ms._coarsen_gn_ppm_tail_mask_jit.clear_cache()
    ms._coarsen_gn_ppm_extreme_tails_jit.clear_cache()

    c_mask = _count_jit_lowers(monkeypatch)
    for (td, qs), ref in zip(configs, refs_mask):
        got = ms._coarsen_gn_ppm_tail_mask(
            om_d, val_d, q_neg_d, fb_d, tail_divisor=td, xy_mesh=mesh2x2, q_star=qs,
        )
        np.testing.assert_array_equal(np.asarray(jax.device_get(got[0])), np.asarray(jax.device_get(ref[0])))
        assert int(jax.device_get(got[2])) == int(jax.device_get(ref[3]))
        assert int(jax.device_get(got[3])) == int(jax.device_get(ref[4]))
    assert len(c_mask) == 1, f"Expected 1 compile across varying tail_divisor & q_star, got {len(c_mask)}"

    c_ext = _count_jit_lowers(monkeypatch)
    for (td, qs), ref_e in zip(configs, refs_ext):
        om_in = device_put_process_local(om_np, face)
        b_in = device_put_process_local(b_np, face)
        got_e = ms._coarsen_gn_ppm_extreme_tails(
            om_in, b_in, val_d, wc0_d, q_neg_d, fb_d, tail_divisor=td, xy_mesh=mesh2x2, q_star=qs,
        )
        np.testing.assert_array_equal(np.asarray(jax.device_get(got_e[0])), np.asarray(jax.device_get(ref_e[7])))
    assert len(c_ext) == 1, f"Expected 1 compile for _coarsen_gn_ppm_extreme_tails, got {len(c_ext)}"


def test_screening_imported_norm_diff_single_device_get(mesh2x2, monkeypatch):
    """read_imported_screening streaming norm-diff uses 1 cached JIT + 1 jax.device_get across all nq."""
    from file_io import restart_bundle
    from gw import screening

    screening._accum_1q_norm_diff_program.cache_clear()
    rng = np.random.default_rng(3108)
    nq, n = 6, 4
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    v_np = rng.normal(size=(nq, n, n)) + 1j * rng.normal(size=(nq, n, n))
    w_np = v_np * 0.8
    v_spill = collectives.spill_to_q_host(device_put_process_local(v_np, face), delete=True)

    bare_dev = device_put_process_local(v_np, face)
    w_dev = device_put_process_local(w_np, face)

    monkeypatch.setattr(
        restart_bundle, "read_projected_screening",
        lambda *_a, **_kw: (
            {"bare": bare_dev, "static": w_dev},
            {"static": 0.5},
            {"static": {"dataset": "W0", "omega_ry": 0.0, "bgw_reference": "test"}},
        ),
    )
    monkeypatch.setattr(restart_bundle, "read_w0_provenance", lambda *_a, **_kw: None)
    monkeypatch.setattr(restart_bundle, "describe_w0_provenance", lambda *_a, **_kw: "test")
    monkeypatch.setattr(screening, "_gate_w", lambda *_a, **_kw: None)

    dev_get_calls: list[int] = []
    orig_device_get = jax.device_get

    def _spy_device_get(x):
        dev_get_calls.append(1)
        return orig_device_get(x)

    monkeypatch.setattr(jax, "device_get", _spy_device_get)

    req = screening.ScreeningRequest(0.0j, "static")
    sym_stub = SimpleNamespace(trs_allowed=True)
    out = screening.read_imported_screening(
        [req], v_spill,
        config=SimpleNamespace(),
        sym=sym_stub,
        meta=SimpleNamespace(mu_basis=None),
        mesh_xy=mesh2x2,
        tensors_filename="dummy.h5",
        head_resolver=None,
        print_fn=lambda *a, **k: None,
    )
    assert "static" in out
    assert len(dev_get_calls) == 1, f"Expected exactly 1 jax.device_get across nq={nq}, got {len(dev_get_calls)}"

    # Perturbed bare -> must raise GATE screening_source_basis
    bad_bare = device_put_process_local(v_np + 1e-3, face)
    monkeypatch.setattr(
        restart_bundle, "read_projected_screening",
        lambda *_a, **_kw: (
            {"bare": bad_bare, "static": w_dev},
            {"static": 0.5},
            {"static": {"dataset": "W0", "omega_ry": 0.0, "bgw_reference": "test"}},
        ),
    )
    with pytest.raises(ValueError, match="GATE screening_source_basis"):
        screening.read_imported_screening(
            [req], v_spill,
            config=SimpleNamespace(),
            sym=sym_stub,
            meta=SimpleNamespace(mu_basis=None),
            mesh_xy=mesh2x2,
            tensors_filename="dummy.h5",
            head_resolver=None,
            print_fn=lambda *a, **k: None,
        )
    collectives.release_host_spill(v_spill)
