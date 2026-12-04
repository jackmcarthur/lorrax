"""Worker 4 regression tests: P0 OOM fixes, AOT window/placement caches,
stacked tau brackets, local little-group realizer parity, debug-sync gating,
and phdf5 collective metadata / rank-0 read_whole / pinned_buf settlement.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

# Initialize multi-process JAX distributed stack BEFORE any jax.devices() query
# when launched under srun/MPI (e.g., P=4 GPU pytest on nid001685).
_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    if jax.device_count() < 4:
        pytest.skip("requires 4 devices for 2x2 mesh tests")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a, NamedSharding(mesh, spec))


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def test_gflat_to_rmu_indivisible_nb_stays_sharded():
    """P0 OOM fix: nb_total % P != 0 must pad before sharding and stay band-sharded."""
    from common.wfn_layout import band_sphere_spec
    from common.wfn_transforms import gflat_to_rmu

    mesh = _mesh_2x2()
    grid = (5, 4, 3)
    n_rtot = int(np.prod(grid))
    nk, nb_total, ns, ngk, n_rmu = 2, 5, 2, 11, 7  # nb_total=5 not divisible by P=4
    rng = np.random.default_rng(42)
    psi_host = (rng.standard_normal((nk, nb_total, ns, ngk))
                + 1j * rng.standard_normal((nk, nb_total, ns, ngk)))
    gidx = np.stack([rng.choice(n_rtot, ngk, replace=False) for _ in range(nk)]).astype(np.int32)
    rmu = np.column_stack(np.unravel_index(
        rng.choice(n_rtot, n_rmu, replace=False), grid)).astype(np.int32)

    psi_dev = _put(mesh, psi_host, P())
    out = gflat_to_rmu(psi_dev, gidx, rmu, mesh=mesh, fft_grid=grid, norm="ortho")

    assert out.shape == (nk, 8, ns, n_rmu)
    assert out.sharding.is_equivalent_to(NamedSharding(mesh, band_sphere_spec()), 4)

    expected = np.zeros((nk, nb_total, ns, n_rmu), dtype=np.complex128)
    for k in range(nk):
        cells = np.column_stack(np.unravel_index(gidx[k], grid))
        exp_mat = np.exp(2j * np.pi * (cells / np.asarray(grid)) @ rmu.T)
        expected[k] = np.einsum("bsg,gm->bsm", psi_host[k], exp_mat) / np.sqrt(n_rtot)

    got = _gather(out)
    np.testing.assert_allclose(got[:, :nb_total], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got[:, nb_total:], 0.0)


def test_sector_sigma_hermitian_part_sharded_transpose_xy():
    """P0 OOM fix: sector_sigma hermitisation keeps P(None,'x','y') via transpose_xy."""
    from common.collectives import xy_tile_mesh
    from gw.mpa.sector_sigma import _hermitian_part_program

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7)
    a_host = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    a_dev = _put(mesh, a_host, P(None, "x", "y"))

    prog = _hermitian_part_program(xy_tile_mesh(a_dev), a_dev.ndim)
    hlo = prog.lower(a_dev).as_text()
    assert "collective_permute" in hlo or "collective-permute" in hlo
    assert "all_gather" not in hlo and "all-gather" not in hlo

    got = prog(a_dev)
    assert got.sharding.is_equivalent_to(sh, 3)
    expected = 0.5 * (a_host + np.swapaxes(a_host.conj(), -1, -2))
    np.testing.assert_allclose(_gather(got), expected, rtol=1e-14, atol=1e-14)


def test_run_window_executes_cached_aot_directly(monkeypatch):
    """P1 fix: DeviceOmegaAccumulator.run_window executes the cached AOT executable."""
    from gw import ppm_accumulators as PA

    mesh = _mesh_2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    def tau_kernel(x, t, _active):
        return x * jnp.exp(-1j * t)

    omega = _put(mesh, np.array([0.2, 0.7]), P())
    acc = PA.DeviceOmegaAccumulator.grid(omega, shape=(2, 4, 4), sharding=sh, omega_axis=0)
    x = _put(mesh, np.ones((4, 4), np.complex128) * (1.5 - 0.5j), P("x", "y"))
    t_pad = _put(mesh, np.array([0.3 + 0.1j], np.complex128), P())
    coeff = _put(mesh, np.array([[0.4 + 0.2j, -0.1 + 0.5j]], np.complex128), P())
    n_act = _put(mesh, np.int32(1), P())
    cnt = _put(mesh, np.int32(0), P())

    compiled = acc.run_window(tau_kernel, (x,), t_pad, coeff, n_act, cnt, compile_only=True)
    calls = []
    matched_key = next(k for k, v in PA._WINDOW_COMPILED.items() if v is compiled)

    def counted(*args):
        calls.append(True)
        return compiled(*args)

    monkeypatch.setitem(PA._WINDOW_COMPILED, matched_key, counted)
    out = acc.run_window(tau_kernel, (x,), t_pad, coeff, n_act, cnt, compile_only=False)
    assert len(calls) == 1
    expected = np.broadcast_to(
        (1.5 - 0.5j) * np.exp(-1j * (0.3 + 0.1j)) * np.array([0.4 + 0.2j, -0.1 + 0.5j])[:, None, None],
        (2, 4, 4))
    np.testing.assert_allclose(_gather(out), expected, rtol=1e-13, atol=1e-13)


def test_prepare_green_operands_caches_placement_and_format(monkeypatch):
    """P1 fix: prepare_green_operands caches placement compile and preserves output formats."""
    from gw import subtile_stream as S
    from lxkit import memory

    mesh = _mesh_2x2()
    rng = np.random.default_rng(11)
    p = rng.standard_normal((2, 2, 4, 4)) + 1j * rng.standard_normal((2, 2, 4, 4))
    left = _put(mesh, p, P(None, None, "x", "y"))
    right = _put(mesh, p.transpose(0, 3, 1, 2), P(None, "x", None, "y"))
    faces = (left, right)
    monkeypatch.setattr(memory, "room", lambda **_: 1 << 40)

    seen_abstract = []

    def build(layout, abstract):
        seen_abstract.append((layout, abstract))
        dummy = jax.jit(lambda x: x[0]).lower(abstract).compile()
        return layout, [dummy], 0

    S._GREEN_PLACEMENT_COMPILED.clear()
    layout1, prep1, _ = S.prepare_green_operands(
        faces, mesh, build, label="w4-cache", _force_layout="axis")
    n_after_1 = len(S._GREEN_PLACEMENT_COMPILED)
    assert n_after_1 == 1
    layout2, prep2, _ = S.prepare_green_operands(
        faces, mesh, build, label="w4-cache", _force_layout="axis")
    assert layout1 == layout2 == "axis"
    assert len(S._GREEN_PLACEMENT_COMPILED) == n_after_1

    for abs_leaf, conc_leaf in zip(jax.tree.leaves(seen_abstract[0][1]), jax.tree.leaves(prep1)):
        assert getattr(abs_leaf, "format", abs_leaf.sharding) == getattr(conc_leaf, "format", conc_leaf.sharding)


def test_ppm_tau_stacked_bracket_finish_matches_unstacked():
    """P1 fix: stacked BandProjector.finish matches unstacked per-bracket finishes."""
    from common.contract_bands import contract_bands_block_reshard

    mesh = _mesh_2x2()
    n_parent, nb, n_rmu, ns = 2, 4, 4, 2
    project = contract_bands_block_reshard(
        mesh, channels="none", layout="axis",
        face_shape=(n_parent, nb, n_rmu, ns),
        right_face_shape=(n_parent, nb, n_rmu, ns))
    rng = np.random.default_rng(19)
    accs = tuple(
        _put(mesh,
             rng.standard_normal((1, 4 * n_parent, nb, nb))
             + 1j * rng.standard_normal((1, 4 * n_parent, nb, nb)),
             P(None, ("x", "y")))
        for _ in range(3))

    @jax.jit
    def unstacked(xs):
        return jax.lax.with_sharding_constraint(
            jnp.stack([project.finish(a) for a in xs]),
            NamedSharding(mesh, P(None, None, "x", "y")))

    @jax.jit
    def stacked(xs):
        return jax.lax.with_sharding_constraint(
            project.finish(jnp.concatenate(xs, axis=0), stacked=True),
            NamedSharding(mesh, P(None, None, "x", "y")))

    np.testing.assert_allclose(_gather(stacked(accs)), _gather(unstacked(accs)), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("trs_measured", [True, False])
def test_local_little_group_realizer_matches_reference(trs_measured):
    """P1 fix: optimized local _tangential_panel_realizer matches reference on TRIM + non-TRIM q."""
    from gw.mpa.sigma import _tangential_panel_realizer, _tangential_panel_tables
    from gw.qgrid_symmetry import tangential_operator_realizer
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    from symmetry_maps import build_qgrid_trs_policy

    mesh = _mesh_2x2()
    grid = (4, 4, 4)
    nsp = 2
    eye = np.eye(3, dtype=np.int32)
    rotations = np.stack([eye, -eye, -eye, eye], axis=0)
    m = 8
    id_perm = np.arange(m, dtype=np.int32)
    inv_perm = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int32)
    sym_perm = np.stack([id_perm, inv_perm, id_perm, inv_perm], axis=0)
    rng = np.random.default_rng(101)
    L_inv = rng.integers(-1, 2, size=(m, 3), dtype=np.int32)
    L_zero = np.zeros((m, 3), dtype=np.int32)
    L_table = np.stack([L_zero, L_inv, L_zero, L_inv], axis=0)

    qids = np.array([0, 2 * 16, 1 * 16], dtype=np.int32)
    qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :]
    n_full = int(np.prod(grid))
    irr_idx_q = np.zeros(n_full, dtype=np.int32)
    sym_idx_q = np.zeros(n_full, dtype=np.int32)
    active = np.array([0, 1, 2, 3], dtype=np.int32) if trs_measured else np.array([0, 1, 3], dtype=np.int32)

    class _IdentityAxis:
        def pack_permutations_host(self, arr, require_local=False):
            return np.asarray(arr, dtype=np.int32)
        def pack_host(self, arr, axis=1, fill_value=0):
            return np.asarray(arr, dtype=np.int32)

    meta = SimpleNamespace(
        mu_basis=SimpleNamespace(
            mesh_xy=mesh, n_logical=m, n_packed=m,
            active_mask=np.ones(m, dtype=bool),
            layout=SimpleNamespace(axis=_IdentityAxis())))
    header = dict(
        recipe=dict(operator_realization=shared_real_pole_v1_r3b["operator_realization"]),
        representation="scalar-trs-even-s" if trs_measured else "scalar-ordered-ph",
        nspinor=2, q_order="canonical-full-flat", q_shift=np.zeros(3),
        grid=grid, n_mu_logical=m, n_q_irr=len(qids), q_irr_full_idx=qids,
        qirr=dict(n_sym_spatial=nsp, irr_idx_q=irr_idx_q, sym_idx_q=sym_idx_q,
                  q_irr_frac=qfrac, sym_perm=sym_perm, L_table=L_table),
        operations=dict(rows=np.arange(2 * nsp, dtype=np.int32),
                        antiunitary=np.arange(2 * nsp) >= nsp,
                        rotation=rotations, authorized_rows=active,
                        typing_source="test"),
    )

    policy = build_qgrid_trs_policy(
        trs_measured=trs_measured, irr_idx_q=irr_idx_q, sym_idx_q=sym_idx_q,
        q_irr_full_idx=qids, kgrid=grid, n_sym_spatial=nsp,
        active_symmetry_rows=active, context="test")
    tables = _tangential_panel_tables(meta, header, (0, len(qids)), mesh_xy=mesh)
    tables["policy"] = policy

    fast = _tangential_panel_realizer(meta, header, (0, len(qids)), mesh_xy=mesh, tables=tables)
    ref_lg = tangential_operator_realizer(meta, header, q_full_idx=qids, mesh_xy=mesh)

    plus_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    trans_h = np.swapaxes(plus_h, -1, -2).copy()
    plus = _put(mesh, plus_h, P(None, "x", "y"))
    trans = _put(mesh, trans_h, P(None, "x", "y"))

    got_w, got_wt = fast(plus, trans)
    rw, rwt = ref_lg(plus, trans)
    ref_w, _ = policy.project_fixed_q(rw, qids, transposed_partner=rwt, measure=False)
    ref_wt, _ = policy.project_fixed_q(rwt, qids, transposed_partner=rw, measure=False)

    np.testing.assert_allclose(_gather(got_w), _gather(ref_w), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(got_wt), _gather(ref_wt), rtol=1e-13, atol=1e-13)


def test_synthesize_tangential_parents_axis_and_face_no_sendrecv_parity():
    """P1 fix: synthesize_tangential_parents on axis & face avoids transpose_xy SendRecv with exact parity."""
    from distrib_la import gemm_plan
    from gw.mpa.sigma import _tangential_factor_specs, synthesize_tangential_parents

    mesh = _mesh_2x2()
    nq, mu, cols = 3, 8, 6
    rng = np.random.default_rng(202)
    b = rng.standard_normal((nq, mu, 1, cols)) + 1j * rng.standard_normal((nq, mu, 1, cols))
    poles2 = (1.0 + rng.uniform(0.1, 2.0, size=(nq, cols))) ** 2
    intervals = np.array([[0, 6], [1, 5], [2, 2]], dtype=np.int32)
    e_ref, t_node = 0.25, 0.4 + 0.15j

    expected = np.zeros((nq, mu, mu), dtype=np.complex128)
    for q in range(nq):
        for c in range(*intervals[q]):
            w = np.sqrt(poles2[q, c])
            wt = np.exp(-1j * (w - e_ref) * t_node) / (2.0 * w)
            v = b[q, :, 0, c]
            expected[q] += wt * np.outer(v, v.conj())

    p_dev = _put(mesh, poles2, P())
    iv_dev = _put(mesh, intervals, P())
    for layout in ("axis", "face"):
        specs = _tangential_factor_specs(layout)
        bx = _put(mesh, b, specs[0])
        by = _put(mesh, b, specs[1])
        gemm = gemm_plan(mesh, m=mu, k=cols, n=mu, nq=nq, dtype=np.complex128,
                         layout=layout, enable_active_range=True, warmup=False)

        @jax.jit
        def synth(x, y, p, iv):
            return synthesize_tangential_parents(
                x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm,
                layout=layout, active_range=True)

        hlo = synth.lower(bx, by, p_dev, iv_dev).as_text()
        if layout == "face":
            assert "collective_permute" not in hlo and "collective-permute" not in hlo
        else:
            # Axis layout runs 1 active GEMM + transpose_xy (overlapped by WINDOW_PAIRING).
            assert "collective_permute" in hlo or "collective-permute" in hlo
        got_p, got_t = synth(bx, by, p_dev, iv_dev)
        np.testing.assert_allclose(_gather(got_p), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_gather(got_t), expected.swapaxes(-1, -2), rtol=1e-12, atol=1e-12)


def test_sc_iteration_debug_norm_is_gated():
    """P2 fix: SC projected Dirac-current G=0 diagnostic must be gated behind DEBUG logging."""
    src = Path(__file__).resolve().parents[1] / "src" / "gw" / "sc_iteration.py"
    text = src.read_text()
    tree = ast.parse(text)
    found_gated = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            seg = ast.get_source_segment(text, node) or ""
            if "SC projected Dirac-current G=0 diagnostic" in seg and "isEnabledFor" in seg:
                found_gated = True
                break
    assert found_gated, "Expected SC projected Dirac-current G=0 diagnostic to be gated by log.isEnabledFor"


def test_phdf5_coll_metadata_read_whole_contiguous_and_chunked():
    """P2 fix: phdf5 collective metadata + rank-0 read_whole + MPI_Bcast on contiguous, scalar, and chunked datasets."""
    import h5py
    from common.collectives import barrier
    from ffi import io as phdf5_io
    from ffi.common import ffi_loader

    mesh = _mesh_2x2()
    rank = jax.process_index()
    # Use a deterministic shared path reachable by all ranks on this node.
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"w4_phdf5_read_whole_p{jax.process_count()}.h5"
    scalar_val = np.float64(3.141592653589793)
    vec_val = np.arange(129, dtype=np.float64) * 1.25
    chunked_val = (np.arange(32, dtype=np.float64).reshape(4, 8)
                   + 1j * np.arange(32, dtype=np.float64).reshape(4, 8))
    if rank == 0:
        with h5py.File(path, "w") as f:
            f.create_dataset("scalar", data=scalar_val)
            f.create_dataset("contig", data=vec_val)
            f.create_dataset("chunked", data=chunked_val, chunks=(2, 4))
    barrier("w4_phdf5_created")
    try:
        ctx = phdf5_io.open_file(str(path), mesh=mesh, mode="r")
        try:
            got_s = ffi_loader.phdf5_read_whole(ctx, "scalar", shape=(), dtype_name="float64")
            got_v = ffi_loader.phdf5_read_whole(ctx, "contig", shape=vec_val.shape, dtype_name="float64")
            got_c = ffi_loader.phdf5_read_whole(ctx, "chunked", shape=chunked_val.shape, dtype_name="complex128")
            np.testing.assert_allclose(got_s, scalar_val, rtol=0, atol=0)
            np.testing.assert_array_equal(got_v, vec_val)
            np.testing.assert_array_equal(got_c, chunked_val)
        finally:
            phdf5_io.close_file(ctx)
    finally:
        barrier("w4_phdf5_done")
        if rank == 0:
            path.unlink(missing_ok=True)
