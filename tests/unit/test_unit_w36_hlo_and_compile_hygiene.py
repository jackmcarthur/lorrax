"""Wave 36 HLO-bloat & GW compile-hygiene regression guards:

1. ``_SUBSPACE_EIGH_MIN_N >= 1024`` in ``gw.tangential_directions``.
2. Single-loop ``_rsvd_batch_kernel_impl`` parity (well-conditioned, ill-conditioned,
   rank-deficient, exact zero, NaN-poisoned row) + HLO custom-call / dilation /
   Cholesky count sanity proving the 3 unrolled copies collapsed into ONE loop.
3. Zero module-level ``@jax.jit`` / ``jax.jit(lambda ...)`` across the edited
   tangential & sigma modules, cached ``line_panel_states`` (zero eager
   ``jit_conj``/``jit_where``), and dynamic-index reuse in ``tangential_local``.
4. ``sigma_tangential`` realizer ``@lru_cache`` hit on repeat & matching-shape
   panels + folded identical-shape segment loops with ``< 1e-12`` NumPy parity.
5. ``jax_compile_cache._pool()`` thread cap ``max(1, min(4, cores // local_ranks))``
   on simulated 4-rank / 8-rank nodes and single-rank hosts.
"""
from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import runtime  # noqa: F401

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


# ---------------------------------------------------------------------------
# 1. _SUBSPACE_EIGH_MIN_N threshold
# ---------------------------------------------------------------------------

def test_w36_subspace_eigh_min_n_raised():
    from gw import tangential_directions as td

    assert td._SUBSPACE_EIGH_MIN_N >= 1024
    assert td._SUBSPACE_EIGH_MIN_N == 1024
    assert td._subspace_bucket(512, 32) is None
    assert td._subspace_bucket(1024, 32) == (32, 64)


# ---------------------------------------------------------------------------
# 2. _rsvd_batch_kernel parity + single-loop HLO size sanity
# ---------------------------------------------------------------------------

def test_w36_rsvd_batch_kernel_parity_and_single_loop_hlo(mesh_2x2):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    rng = np.random.default_rng(3601)
    n, ell, cap = 64, 12, 6
    batch_sh = NamedSharding(mesh_2x2, P(("x", "y"), None, None))
    rep_sh = NamedSharding(mesh_2x2, P())

    def _rand_unitary(rows: int, cols: int) -> np.ndarray:
        z = rng.standard_normal((rows, cols)) + 1j * rng.standard_normal((rows, cols))
        q, _ = np.linalg.qr(z)
        return q

    # Row 0: well-conditioned geometric decay
    s0 = 10.0 * (0.65 ** np.arange(n))
    w0 = (_rand_unitary(n, n) * s0[None, :]) @ _rand_unitary(n, n).conj().T

    # Row 1: ill-conditioned spectrum (kappa ~ 1e9)
    s1 = np.geomspace(1e3, 1e-6, n)
    w1 = (_rand_unitary(n, n) * s1[None, :]) @ _rand_unitary(n, n).conj().T

    # Row 2: rank-deficient (rank 3 << ell = 12)
    s2_true = np.array([5.0, 2.0, 0.7], dtype=np.float64)
    w2 = (_rand_unitary(n, 3) * s2_true[None, :]) @ _rand_unitary(n, 3).conj().T

    # Row 3: exact zero matrix
    w3 = np.zeros((n, n), dtype=np.complex128)

    w_host = np.stack([w0, w1, w2, w3], axis=0).astype(np.complex128)
    w_dev = device_put_process_local(w_host, batch_sh)
    rr_all = device_put_process_local(np.int32(4), rep_sh)

    td._rsvd_batch_kernel_impl.cache_clear()
    kernel = td._rsvd_batch_kernel(mesh_2x2, n, ell, cap=cap)

    # Single-loop HLO size sanity: source & lowered StableHLO must have ONE
    # _extract_and_certify / 2*ell dilation and folded Krylov fori_loop.
    src = inspect.getsource(td._rsvd_batch_kernel_impl)
    assert src.count("_extract_and_certify(") == 2  # 1 def + 1 call
    assert src.count("_krylov_round(") == 2         # 1 def + 1 call
    assert src.count("checked_local_eigh(") == 3    # 1 gram + 1 dilation + 1 fallback
    assert "jax.lax.fori_loop(" in src and "jax.lax.while_loop(" in src

    lowered = kernel.lower(w_dev, rr_all)
    stablehlo_text = lowered.as_text()
    assert "stablehlo.while" in stablehlo_text
    hlo_text = lowered.as_text("hlo")
    # Dilation matrices have distinct size 2*ell = 24 (vs m_krylov = 48 and n = 64).
    # Before collapse: 3 copies of 24x24 dilation eigh (6 on GPU with Jacobi retry).
    # After collapse: 1 copy on CPU (<= 2 on GPU with Jacobi retry).
    dil_pat = re.compile(rf"(?:,|\[){2 * ell},{2 * ell}\]")
    dil_eigh_calls = [
        ln for ln in hlo_text.splitlines()
        if "custom-call(" in ln
        and any(tok in ln.lower() for tok in ("heev", "syev", "eigh"))
        and dil_pat.search(ln)
    ]
    assert 1 <= len(dil_eigh_calls) <= 2, (
        f"Expected 1 dilation eigh (<=2 with Jacobi retry), found {len(dil_eigh_calls)}: {dil_eigh_calls}"
    )
    # Before collapse at q_blocks=4: 27 batched_chol_qr2 (54 cholesky/potrf ops).
    # After collapse: 11 batched_chol_qr2 (22 cholesky/potrf ops).
    chol_ops = re.findall(r'\bcholesky\(|custom_call_target="[^"]*potrf', hlo_text)
    assert 1 <= len(chol_ops) <= 26, (
        f"Expected 1..26 cholesky/potrf ops after loop collapse, got {len(chol_ops)}"
    )

    # Numerical parity across all 4 regimes (well-conditioned, ill-conditioned, rank-deficient, zero).
    s_dev, v_dev = kernel(w_dev, rr_all)
    s_got = np.asarray(jax.device_get(s_dev), dtype=np.float64)
    v_got = np.asarray(jax.device_get(v_dev), dtype=np.complex128)
    assert np.all(np.isfinite(s_got)) and np.all(np.isfinite(v_got))

    for row_idx, n_check in ((0, cap), (1, cap), (2, 3)):
        _, s_ref, vh_ref = np.linalg.svd(w_host[row_idx])
        np.testing.assert_allclose(s_got[row_idx, :n_check], s_ref[:n_check], rtol=1e-10, atol=1e-10)
        v_ref = vh_ref[:n_check].conj().T
        v_q = v_got[row_idx, :, :n_check]
        sub_err = np.linalg.norm(v_ref - v_q @ (v_q.conj().T @ v_ref)) / np.linalg.norm(v_ref)
        assert sub_err < 1e-10, f"row {row_idx}: subspace error {sub_err:.3e}"
    # Rank-deficient trailing singular values & zero matrix are exact zero within roundoff.
    assert np.max(s_got[2, 3:]) < 1e-10
    assert np.all(s_got[3] == 0.0)

    # Synthetic tail slot (real_rows = 3) must be zeroed cleanly.
    rr_3 = device_put_process_local(np.int32(3), rep_sh)
    s3_dev, v3_dev = kernel(w_dev, rr_3)
    s3_got = np.asarray(jax.device_get(s3_dev), dtype=np.float64)
    v3_got = np.asarray(jax.device_get(v3_dev), dtype=np.complex128)
    assert np.all(s3_got[3] == 0.0) and np.all(v3_got[3] == 0.0)

    # NaN-poisoned matrix row must never hang or poison healthy sibling rows.
    w_nan = w_host.copy()
    w_nan[3, 0, 0] = np.nan
    s_nan_dev, _ = kernel(device_put_process_local(w_nan, batch_sh), rr_all)
    s_nan = np.asarray(jax.device_get(s_nan_dev), dtype=np.float64)
    assert np.all(np.isnan(s_nan[3]))
    np.testing.assert_allclose(s_nan[0, :cap], s0[:cap], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. AST hygiene + zero jit_<lambda> + cached line_panel_states & tangential_local
# ---------------------------------------------------------------------------

def test_w36_ast_no_module_level_jit_or_inline_jit_lambda():
    edited_files = (
        "src/gw/tangential_directions.py",
        "src/gw/tangential_local.py",
        "src/gw/tangential_constructor.py",
        "src/gw/mpa/sigma_tangential.py",
        "src/common/jax_compile_cache.py",
    )
    for rel in edited_files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        # Zero module-level @jax.jit decorators or name = jax.jit(...) assignments.
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    assert "jit" not in ast.unparse(dec), f"{rel}:{stmt.lineno}: module-level @{ast.unparse(dec)}"
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                if isinstance(stmt.value, ast.Call):
                    assert "jit" not in ast.unparse(stmt.value.func), f"{rel}:{stmt.lineno}: top-level jit assign"
        # Zero inline jax.jit(lambda ...) calls anywhere in the file.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Lambda):
                fn_src = ast.unparse(node.func)
                assert not fn_src.endswith("jit"), f"{rel}:{node.lineno}: inline {fn_src}(lambda ...)"


def test_w36_cached_line_panel_states_and_tangential_local_reuse(mesh_2x2, monkeypatch):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td, tangential_local as tl

    rng = np.random.default_rng(3602)
    b, n, r = 4, 8, 4
    panels_np = (rng.standard_normal((b, 5, n, r)) + 1j * rng.standard_normal((b, 5, n, r))).astype(np.complex128)
    recipe = {"z_ry": [0.35 + 0.14j], "distinct_id": np.array([0], dtype=np.int64)}
    counts = np.full(b, r, dtype=np.int64)

    batch4_sh = NamedSharding(mesh_2x2, P(("x", "y"), None, None, None))
    panels_b = device_put_process_local(panels_np, batch4_sh)

    td._line_panel_conj_select.cache_clear()
    td._round_kernels.cache_clear()
    compiles = _count_compiles(monkeypatch)

    # All-False mask: q2 is o directly, zero conj/where compile.
    orig_f, _, _ = td.line_panel_states(
        panels_b, counts, recipe, sid=0, ordered=False, mesh_xy=mesh_2x2,
        conj_q_mask=[False, False, False, False],
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(orig_f[1][1])), panels_np[:, 1], atol=1e-15)
    after_false = len(compiles)

    # Mixed mask, all-True mask, and conjugate_direction='conj_q' all share ONE cached selector compile.
    orig_mix, _, _ = td.line_panel_states(
        panels_b, counts, recipe, sid=0, ordered=False, mesh_xy=mesh_2x2,
        conj_q_mask=[True, False, True, False],
    )
    q2_mix = np.asarray(jax.device_get(orig_mix[1][1]))
    np.testing.assert_allclose(q2_mix[0], np.conj(panels_np[0, 0]), atol=1e-15)
    np.testing.assert_allclose(q2_mix[1], panels_np[1, 1], atol=1e-15)
    np.testing.assert_allclose(q2_mix[2], np.conj(panels_np[2, 0]), atol=1e-15)
    np.testing.assert_allclose(q2_mix[3], panels_np[3, 1], atol=1e-15)
    after_mix = len(compiles)
    assert after_mix == after_false + 1, f"Expected 1 cached selector compile, got {compiles[after_false:]}"

    orig_all, _, _ = td.line_panel_states(
        panels_b, counts, recipe, sid=0, ordered=False, mesh_xy=mesh_2x2,
        conj_q_mask=[True, True, True, True],
    )
    orig_dir, _, _ = td.line_panel_states(
        panels_b, counts, recipe, sid=0, ordered=False, mesh_xy=mesh_2x2,
        conjugate_direction="conj_q",
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(orig_all[1][1])), np.conj(panels_np[:, 0]), atol=1e-15)
    np.testing.assert_allclose(np.asarray(jax.device_get(orig_dir[1][1])), np.conj(panels_np[:, 0]), atol=1e-15)
    assert len(compiles) == after_mix, f"Unexpected recompile on all-True / conj_q: {compiles[after_mix:]}"
    assert not any("<lambda>" in name for name in compiles), f"Anonymous lambda compiled: {compiles}"

    # tangential_local: dynamic-index reuse in face_rows, canonical_factors, store_pole_rows, batch_to_face
    assert (tl._pack_bucket_width(6), tl._pack_bucket_width(10), tl._pack_bucket_width(20), tl._pack_bucket_width(48)) == (6, 16, 32, 64)

    batch3_sh = NamedSharding(mesh_2x2, P(("x", "y"), None, None))
    face3_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh_2x2, P())
    arr_np = (rng.standard_normal((b, n, 8)) + 1j * rng.standard_normal((b, n, 8))).astype(np.complex128)
    arr_b = device_put_process_local(arr_np, batch3_sh)
    arr_f = device_put_process_local(arr_np, face3_sh)

    tl.batch_to_face.cache_clear()
    compiles.clear()
    f_full_a = tl.batch_to_face(mesh_2x2, real=b, width=8)(arr_b)
    f_full_b = tl.batch_to_face(mesh_2x2, real=None, width=8)(arr_b)
    np.testing.assert_allclose(np.asarray(jax.device_get(f_full_a)), arr_np, atol=1e-15)
    np.testing.assert_allclose(np.asarray(jax.device_get(f_full_b)), arr_np, atol=1e-15)
    assert len(compiles) == 1, f"batch_to_face real=B vs real=None compiled {len(compiles)}x: {compiles}"

    tl.face_rows.cache_clear()
    compiles.clear()
    for slot in range(b):
        row = tl.face_rows(mesh_2x2, (slot,))(arr_f)
        np.testing.assert_allclose(np.asarray(jax.device_get(row)), arr_np[slot:slot + 1], atol=1e-15)
    assert len(compiles) == 1, f"face_rows single-slot loop compiled {len(compiles)}x: {compiles}"

    compiles.clear()
    for perm in ((0, 1, 1, 1), (3, 2, 1, 0), (2, 0, 3, 1)):
        got = tl.face_rows(mesh_2x2, perm)(arr_f)
        np.testing.assert_allclose(np.asarray(jax.device_get(got)), arr_np[list(perm)], atol=1e-15)
    assert len(compiles) == 1, f"face_rows distinct permutations compiled {len(compiles)}x: {compiles}"

    tl.canonical_factors.cache_clear()
    compiles.clear()
    for order in ((0, 1, 2, 3), (3, 1, 0, 2)):
        got = tl.canonical_factors(mesh_2x2, order)(arr_f)
        np.testing.assert_allclose(
            np.asarray(jax.device_get(got)), arr_np[list(order)].reshape(b, n, 1, 8), atol=1e-15
        )
    assert len(compiles) == 1, f"canonical_factors permutations compiled {len(compiles)}x: {compiles}"

    tl.store_pole_rows.cache_clear()
    compiles.clear()
    p_dev = device_put_process_local(np.arange(1, b * 6 + 1, dtype=np.float64).reshape(b, 6), rep_sh)
    a_dev = device_put_process_local(np.ones((b, 6), dtype=bool), rep_sh)
    for order in ((0, 1, 2, 3), (3, 2, 1, 0)):
        po, co = tl.store_pole_rows(mesh_2x2, ((b, 6),), 6, order)((p_dev,), (a_dev,))
        np.testing.assert_allclose(np.asarray(jax.device_get(po)), np.asarray(jax.device_get(p_dev))[list(order)])
        assert np.all(np.asarray(jax.device_get(co)) == 6)
    assert len(compiles) == 1, f"store_pole_rows permutations compiled {len(compiles)}x: {compiles}"


# ---------------------------------------------------------------------------
# 4. sigma_tangential realizer cache hit & folded segments parity
# ---------------------------------------------------------------------------

def test_w36_sigma_tangential_realizer_cache_and_folded_segments(mesh_2x2, monkeypatch):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from ffi import lg_project as lg_ffi
    from gw.mpa import sigma_tangential as st

    # Identical-shape segments fold into ONE (q_seg, n_grp) group.
    seg_shapes, seg_tbls = st._pack_xla_segments((
        (0, 2, (0, 1, 2, 3)),
        (2, 5, (0, 1)),
        (5, 9, (2, 3)),
    ))
    assert seg_shapes == ((4, 1), (2, 2))
    assert len(seg_tbls) == 4
    assert seg_tbls[2].shape == (2, 2) and seg_tbls[3].shape == (2, 2)

    # Lazy weight evaluators preserve names and exact values.
    assert st._tangential_weights.__name__ == "_tangential_weights"
    assert st._tangential_omega0_weights.__name__ == "_tangential_omega0_weights"

    # Build a small 2x2 LG fixture with non-trivial spatial + antiunitary stabilizers.
    m = 8
    rot_id = np.eye(3, dtype=np.int64)
    rot_inv = -np.eye(3, dtype=np.int64)
    rot_z = np.diag([1, 1, -1]).astype(np.int64)
    rotations = np.stack([rot_id, rot_z, rot_inv, -rot_z], axis=0)
    # Local permutations preserving each 2x2 shard [0..3] / [4..7].
    p_id = np.arange(m, dtype=np.int32)
    p_sw = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32)
    packed_perm = np.stack([p_id, p_sw, p_id, p_sw], axis=0)
    local_x = np.stack([
        np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32),
        np.array([1, 0, 3, 2, 1, 0, 3, 2], dtype=np.int32),
        np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32),
        np.array([1, 0, 3, 2, 1, 0, 3, 2], dtype=np.int32),
    ], axis=0)
    local_y = local_x.copy()
    wraps = np.zeros((4, m, 3), dtype=np.int32)
    wraps[1, :, 0] = 1
    wraps[3, :, 0] = -1

    # Grid (4, 1, 1): q_full = [0, 1, 2, 3] -> q=0,2 are TRIM (4 ops), q=1,3 have 2 ops (id, rot_z).
    # Panel (0, 2) has counts [4, 2] -> seg_shapes ((2, 1), (1, 1)).
    # Panel (2, 4) ALSO has counts [4, 2] -> same seg_shapes ((2, 1), (1, 1)) with different q_frac!
    header = {
        "grid": (4, 1, 1),
        "q_irr_full_idx": np.array([0, 1, 2, 3], dtype=np.int32),
        "representation": "scalar-trs-even-s",
        "nspinor": 1,
        "q_order": "canonical-full-flat",
        "q_shift": np.zeros(3, dtype=np.float64),
        "n_mu_logical": m,
        "qirr": {
            "n_sym_spatial": 2,
            "sym_perm": packed_perm,
            "L_table": wraps,
        },
        "recipe": {"operator_realization": "little-group-reynolds-v1"},
        "operations": {
            "rows": np.array([0, 1, 2, 3], dtype=np.int32),
            "antiunitary": np.array([False, False, True, True], dtype=bool),
            "typing_source": "synthetic-unit",
            "rotation": rotations,
            "authorized_rows": np.array([0, 1, 2, 3], dtype=np.int32),
        },
    }
    _axis_stub = SimpleNamespace(
        pack_permutations_host=lambda p, require_local=False: np.asarray(p, dtype=np.int32),
        pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, dtype=np.int32),
    )
    meta = SimpleNamespace(
        mu_basis=SimpleNamespace(
            n_packed=m,
            n_logical=m,
            mesh_xy=mesh_2x2,
            active_mask=np.ones(m, dtype=bool),
            layout=SimpleNamespace(axis=_axis_stub),
        )
    )
    tables = {
        "certificates": {
            "x": {"is_local": True, "local_perm": local_x},
            "y": {"is_local": True, "local_perm": local_y},
        },
        "policy": SimpleNamespace(trs_measured=True, kgrid=(4, 1, 1)),
        "packed_perm": packed_perm,
        "wraps": wraps,
    }

    rng = np.random.default_rng(3603)
    plus_np = (rng.standard_normal((2, m, m)) + 1j * rng.standard_normal((2, m, m))).astype(np.complex128)
    part_np = (rng.standard_normal((2, m, m)) + 1j * rng.standard_normal((2, m, m))).astype(np.complex128)
    face_sh = NamedSharding(mesh_2x2, P(None, "x", "y"))
    plus_d = device_put_process_local(plus_np, face_sh)
    part_d = device_put_process_local(part_np, face_sh)

    st._compiled_traced_lg_kernel.cache_clear()
    st._CLOSED_LG_REALIZER_CACHE.clear()
    compiles = _count_compiles(monkeypatch)
    with lg_ffi.xla_reference():
        r_p0 = st._tangential_panel_realizer(
            meta, header, (0, 2), mesh_xy=mesh_2x2, tables=tables, traced_tables=True,
        )
        r_p0_repeat = st._tangential_panel_realizer(
            meta, header, (0, 2), mesh_xy=mesh_2x2, tables=tables, traced_tables=True,
        )
        r_p1 = st._tangential_panel_realizer(
            meta, header, (2, 4), mesh_xy=mesh_2x2, tables=tables, traced_tables=True,
        )
        assert r_p0._kernel_fn is r_p0_repeat._kernel_fn
        assert r_p0._kernel_fn is r_p1._kernel_fn
        assert st._compiled_traced_lg_kernel.cache_info().hits >= 2

        lg_p0 = tuple(
            device_put_process_local(a, NamedSharding(mesh_2x2, sp))
            for a, sp in zip(r_p0.lg_tables_host, r_p0.lg_tables_specs)
        )
        lg_p1 = tuple(
            device_put_process_local(a, NamedSharding(mesh_2x2, sp))
            for a, sp in zip(r_p1.lg_tables_host, r_p1.lg_tables_specs)
        )
        w_t0, wt_t0 = [np.asarray(jax.device_get(x)) for x in r_p0(plus_d, part_d, lg_p0)]
        after_p0 = len(compiles)
        w_t1, wt_t1 = [np.asarray(jax.device_get(x)) for x in r_p1(plus_d, part_d, lg_p1)]
        assert len(compiles) == after_p0, f"Panel 1 recompiled shared XLA realizer: {compiles[after_p0:]}"

        # Parity between traced and closed realizers + direct NumPy LG average (< 1e-12).
        r_closed = st._tangential_panel_realizer(
            meta, header, (0, 2), mesh_xy=mesh_2x2, tables=tables, traced_tables=False,
        )
        w_c0, wt_c0 = [np.asarray(jax.device_get(x)) for x in r_closed(plus_d, part_d)]
        np.testing.assert_allclose(w_t0, w_c0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(wt_t0, wt_c0, rtol=1e-12, atol=1e-12)

        # Direct NumPy reference for Panel 0 (q=0 has ops [0,1,2,3], q=1 has ops [0,1]).
        qfracs = [np.array([0.0, 0.0, 0.0]), np.array([0.25, 0.0, 0.0])]
        stabs = [[0, 1, 2, 3], [0, 1]]
        for qi, (qf, ops) in enumerate(zip(qfracs, stabs)):
            acc_w = np.zeros((m, m), dtype=np.complex128)
            acc_wt = np.zeros((m, m), dtype=np.complex128)
            for op in ops:
                anti = op >= 2
                ph = np.exp(2j * np.pi * (wraps[op] @ qf))
                px = np.conj(ph) if anti else ph
                py = ph if anti else np.conj(ph)
                perm_op = packed_perm[op]
                src_w = part_np[qi] if anti else plus_np[qi]
                src_wt = plus_np[qi] if anti else part_np[qi]
                acc_w += (px[:, None] * src_w[np.ix_(perm_op, perm_op)] * py[None, :]) / len(ops)
                acc_wt += (np.conj(py)[None, :] * src_wt[np.ix_(perm_op, perm_op)] * np.conj(px)[:, None]) / len(ops)
            if qi == 0:  # q=0 is fixed under q == -q
                avg = 0.5 * (acc_w + acc_wt)
                acc_w = acc_wt = avg
            np.testing.assert_allclose(w_t0[qi], acc_w, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(wt_t0[qi], acc_wt, rtol=1e-12, atol=1e-12)

    st._compiled_traced_lg_kernel.cache_clear()
    st._CLOSED_LG_REALIZER_CACHE.clear()


# ---------------------------------------------------------------------------
# 5. jax_compile_cache._pool() thread cap on simulated 4-rank nodes
# ---------------------------------------------------------------------------

def test_w36_compile_pool_thread_cap_on_4rank_node(monkeypatch):
    import runtime as rt
    from common import jax_compile_cache as jcc

    assert jcc.COMPILE_THREADS_MAX == 4

    for env_key in jcc._LOCAL_RANK_ENV_VARS:
        monkeypatch.delenv(env_key, raising=False)
    for env_key in ("SLURM_STEP_NUM_NODES", "SLURM_NNODES", "SLURM_STEP_NUM_TASKS",
                    "SLURM_NTASKS", "SLURM_NPROCS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        monkeypatch.delenv(env_key, raising=False)

    saved_pool = jcc._STATE._pool
    saved_n_proc = jcc._STATE.n_proc
    created_pools = []

    def _reset_pool():
        if jcc._STATE._pool is not None and jcc._STATE._pool is not saved_pool:
            created_pools.append(jcc._STATE._pool)
        jcc._STATE._pool = None

    try:
        jcc._STATE._pool = None
        jcc._STATE.n_proc = 4

        # Perlmutter 4-rank GPU node, 16 physical cores/rank -> min(4, 16 // 4) = 4
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 16)
        monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4")
        assert jcc._compile_pool_workers() == 4
        pool = jcc._pool()
        assert pool._max_workers == 4

        # 4-rank node with 8 cores -> min(4, 8 // 4) = 2 (never 8!)
        _reset_pool()
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 8)
        assert jcc._compile_pool_workers() == 2
        assert jcc._pool()._max_workers == 2

        # OpenMPI 4-rank node with 12 cores -> 3
        _reset_pool()
        monkeypatch.delenv("SLURM_NTASKS_PER_NODE", raising=False)
        monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "4")
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 12)
        assert jcc._compile_pool_workers() == 3

        # PMI 4-rank node with 4 cores -> 1
        _reset_pool()
        monkeypatch.delenv("OMPI_COMM_WORLD_LOCAL_SIZE", raising=False)
        monkeypatch.setenv("PMI_LOCAL_SIZE", "4")
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 4)
        assert jcc._compile_pool_workers() == 1

        # Multi-node SLURM_TASKS_PER_NODE="4(x4)" with 8 cores -> 2
        _reset_pool()
        monkeypatch.delenv("PMI_LOCAL_SIZE", raising=False)
        monkeypatch.setenv("SLURM_TASKS_PER_NODE", "4(x4)")
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 8)
        assert jcc._compile_pool_workers() == 2

        # 8-rank node with 7 cores -> floors safely at 1
        _reset_pool()
        monkeypatch.setenv("SLURM_TASKS_PER_NODE", "8")
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 7)
        assert jcc._compile_pool_workers() == 1

        # Single-rank host (no launcher env vars, n_proc=1): capped at COMPILE_THREADS_MAX=4
        _reset_pool()
        monkeypatch.delenv("SLURM_TASKS_PER_NODE", raising=False)
        jcc._STATE.n_proc = 1
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 16)
        assert jcc._compile_pool_workers() == 4
        monkeypatch.setattr(rt, "_physical_cores_in_affinity", lambda: 2)
        assert jcc._compile_pool_workers() == 2
    finally:
        if jcc._STATE._pool is not None and jcc._STATE._pool is not saved_pool:
            created_pools.append(jcc._STATE._pool)
        for p in created_pools:
            p.shutdown(wait=False)
        jcc._STATE._pool = saved_pool
        jcc._STATE.n_proc = saved_n_proc
