"""Sprint 2 Worker 4 regression tests:
- Chunked fori_loop _tangential_panel_realizer parity (including large >16 panels) & bounded HLO
- _device_window_runner(overlap=True) parity on odd/even n_active with 2 (not 3) tau_kernel copies
- SlabIO _read_sm_cached / _get_read_multi_sm cache-key stability, small-dest zero-compile allocs
- staged_reshard memoization for shard_local_slice_pad / shard_local_update
- dynamic_sigma fused _on_shell_ev_bundle_fn parity & sharding alignment
- mpa.sigma._branches fused jit parity
- runtime._StartupFacts lazy linalg & fused nccl_warmup
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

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


def _put(mesh: Mesh, arr: np.ndarray, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a, NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


@pytest.mark.parametrize("n_parents", [3, 20])
@pytest.mark.parametrize("trs_measured", [True, False])
def test_chunked_realizer_matches_reference_and_bounds_hlo(n_parents, trs_measured):
    """Chunked lax.fori_loop _tangential_panel_realizer matches reference for small and >16 panels."""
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
    rng = np.random.default_rng(202 + n_parents)
    L_inv = rng.integers(-1, 2, size=(m, 3), dtype=np.int32)
    L_zero = np.zeros((m, 3), dtype=np.int32)
    L_table = np.stack([L_zero, L_inv, L_zero, L_inv], axis=0)

    qids = (np.array([0, 2 * 16, 1 * 16], dtype=np.int32) if n_parents == 3
            else np.arange(n_parents, dtype=np.int32))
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
    # Bounded HLO (chunked fori_loop instead of Python unrolling) even at n_parents=20.
    hlo_lines = len(fast.lower(plus, trans).as_text().splitlines())
    assert hlo_lines < 900, f"expected compact chunked HLO, got {hlo_lines} lines"


@pytest.mark.parametrize("n_active", [0, 1, 2, 3, 4, 5])
def test_window_runner_overlap_odd_even_parity_and_two_kernel_copies(n_active):
    """_device_window_runner(overlap=True) matches overlap=False bit-exactly with only 2 tau_kernel copies."""
    from gw.ppm_accumulators import _device_window_runner

    mesh = _mesh_2x2()
    shd = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())
    nk, nb, n_omega, cap = 2, 4, 3, 6

    def tau_kernel(base, t, _active):
        # Distinct sentinel op so we can count how many times tau_kernel is traced in HLO.
        return base * jnp.sinh(t * 0.1 + 0.25)

    run_seq = _device_window_runner(tau_kernel, shd, False, None, overlap=False, omega_axis=0)
    run_ovl = _device_window_runner(tau_kernel, shd, False, None, overlap=True, omega_axis=0)

    rng = np.random.default_rng(77 + n_active)
    base = _put(mesh, rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb)),
                P(None, "x", "y"))
    t_nodes = _put(mesh, np.linspace(0.1, 1.1, cap, dtype=np.float64), P())
    coeff = _put(mesh, rng.standard_normal((cap, n_omega)) + 1j * rng.standard_normal((cap, n_omega)), P())
    n_act = _put(mesh, np.int32(n_active), P())
    act_cnt = _put(mesh, np.int32(0), P())

    tot0 = _put(mesh, np.zeros((n_omega, nk, nb, nb), dtype=np.complex128), P(None, None, "x", "y"))
    tot1 = _put(mesh, np.zeros((n_omega, nk, nb, nb), dtype=np.complex128), P(None, None, "x", "y"))

    if n_active == 3:
        hlo = run_ovl.lower(tot1, (base,), t_nodes, coeff, n_act, act_cnt).as_text()
        assert hlo.count("sinh") == 2, f"expected 2 tau_kernel copies in overlap HLO, got {hlo.count('sinh')}"

    out_seq = run_seq(tot0, (base,), t_nodes, coeff, n_act, act_cnt)
    out_ovl = run_ovl(tot1, (base,), t_nodes, coeff, n_act, act_cnt)
    np.testing.assert_allclose(_gather(out_ovl), _gather(out_seq), rtol=1e-14, atol=1e-14)


def test_slab_io_cache_keys_and_small_zero_dests():
    """SlabIO _read_sm_cached / _get_read_multi_sm reuse jits across shapes; small dests skip jit."""
    from file_io._slab_io_ffi import (
        _commit_zeros, _get_destinations, _get_read_multi_sm, _get_read_sm,
        _local_address, _piece_counter,
    )

    mesh = _mesh_2x2()
    spec = P(None, "x", "y")
    s1 = jax.ShapeDtypeStruct((2, 4, 4), jnp.complex128)
    s2 = jax.ShapeDtypeStruct((4, 8, 8), jnp.complex128)

    sm1 = _get_read_sm(mesh, spec, mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1),
                       axis_flat=(0, 1), out_struct=s1)
    sm2 = _get_read_sm(mesh, spec, mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1),
                       axis_flat=(0, 1), out_struct=s2)
    assert sm1 is sm2, "_get_read_sm must reuse one jit across distinct out_structs"

    ms1 = _get_read_multi_sm(mesh, spec, mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1),
                             axis_flat=(0, 1), out_structs=(s1, s2))
    ms2 = _get_read_multi_sm(mesh, spec, mesh_shape=(2, 2), axis_count_per_dim=(0, 1, 1),
                             axis_flat=(0, 1), out_structs=(s1, jax.ShapeDtypeStruct((8, 8, 8), jnp.complex128)))
    assert ms1 is ms2, "_get_read_multi_sm must reuse one jit for equal (n, big)"

    # Small destinations (<4 MiB) return fresh donatable buffers without jit compilation.
    alloc = _get_destinations(mesh, (spec,), ((4, 8, 8),), (jnp.complex128,))
    assert not hasattr(alloc, "lower"), "small read destination should use local tile alloc, not jit"
    (d1,) = alloc()
    (d2,) = alloc()
    assert _local_address(d1) != _local_address(d2), "donatable destinations must be distinct buffers"
    np.testing.assert_array_equal(_gather(d1), np.zeros((4, 8, 8), dtype=np.complex128))

    c0 = _piece_counter(mesh)
    assert int(_gather(c0)) == 0
    cz = _commit_zeros(NamedSharding(mesh, P(("x", "y"),)), int(mesh.size))
    np.testing.assert_array_equal(_gather(cz), np.zeros((int(mesh.size),), dtype=np.int32))


def test_staged_reshard_local_factories_memoized():
    """shard_local_slice_pad and shard_local_update reuse memoized executables on repeat calls."""
    from common.staged_reshard import shard_local_slice_pad, shard_local_update

    mesh = _mesh_2x2()
    spec = P(None, "x", "y")
    f1 = shard_local_slice_pad(mesh, spec=spec, axis=1, mesh_axis="x", local_size=4)
    f2 = shard_local_slice_pad(mesh, spec=spec, axis=1, mesh_axis="x", local_size=4)
    assert f1 is f2

    u1 = shard_local_update(mesh, spec=spec)
    u2 = shard_local_update(mesh, spec=spec)
    assert u1 is u2


def test_dynamic_sigma_fused_ev_bundle_parity():
    """_on_shell_ev_bundle_fn matches legacy _ev_tensor_fns bit-for-bit and aligns sharding."""
    from common.units import RYD_TO_EV
    from gw.dynamic_sigma import _ev_tensor_fns, _on_shell_ev_bundle_fn

    mesh = _mesh_2x2()
    pair_shd = NamedSharding(mesh, P(None, None, "x", "y"))
    face_shd = NamedSharding(mesh, P(None, "x", "y"))
    rep_shd = NamedSharding(mesh, P())
    rng = np.random.default_rng(314)

    c_ry = _put(mesh, rng.standard_normal((2, 4, 4, 4)) + 1j * rng.standard_normal((2, 4, 4, 4)),
                P(None, None, "x", "y"))
    x_ry = _put(mesh, rng.standard_normal((4, 4, 4)) + 1j * rng.standard_normal((4, 4, 4)), P())
    vh_ry = _put(mesh, rng.standard_normal((4, 4, 4)) + 1j * rng.standard_normal((4, 4, 4)),
                 P(None, "x", "y"))
    ht_ry = _put(mesh, rng.standard_normal((4, 4, 4)) + 1j * rng.standard_normal((4, 4, 4)),
                 P(None, "x", "y"))

    total_fn, c_fn = _ev_tensor_fns(pair_shd)
    b0 = _on_shell_ev_bundle_fn(pair_shd, face_shd, face_shd, False)
    tot, c_ev, x_ev, h_ev = b0(c_ry, x_ry, vh_ry)
    assert x_ev.sharding == face_shd
    np.testing.assert_array_equal(_gather(tot), _gather(total_fn(c_ry, x_ry, RYD_TO_EV * vh_ry)))
    np.testing.assert_array_equal(_gather(c_ev), _gather(c_fn(c_ry)))
    np.testing.assert_array_equal(_gather(x_ev), _gather(RYD_TO_EV * x_ry))
    np.testing.assert_array_equal(_gather(h_ev), _gather(RYD_TO_EV * vh_ry))

    b1 = _on_shell_ev_bundle_fn(pair_shd, face_shd, face_shd, True)
    tot_t, c_ev_t, x_ev_t, h_ev_t, vh_ev, ht_ev = b1(c_ry, x_ry, vh_ry, ht_ry)
    ref_h = RYD_TO_EV * vh_ry + RYD_TO_EV * ht_ry
    np.testing.assert_array_equal(_gather(tot_t), _gather(total_fn(c_ry, x_ry, ref_h)))
    np.testing.assert_array_equal(_gather(h_ev_t), _gather(ref_h))
    np.testing.assert_array_equal(_gather(vh_ev), _gather(RYD_TO_EV * vh_ry))
    np.testing.assert_array_equal(_gather(ht_ev), _gather(RYD_TO_EV * ht_ry))


def test_mpa_branches_fused_jit_parity():
    """Fused _insulator_branch_arrays and _metal_branch_arrays match eager expressions."""
    from gw.mpa.sigma import _insulator_branch_arrays, _metal_branch_arrays

    rng = np.random.default_rng(55)
    enk = jnp.asarray(rng.standard_normal((8, 12)))
    occ = jnp.asarray((rng.random((8, 12)) > 0.5).astype(np.float64))
    ef = 0.25

    ec, hv, cm, vm = _insulator_branch_arrays(enk, occ, ef)
    np.testing.assert_array_equal(np.asarray(ec), np.asarray(enk - ef))
    np.testing.assert_array_equal(np.asarray(hv), np.asarray(-(enk - ef)))
    np.testing.assert_array_equal(np.asarray(cm), np.asarray(~(occ > 0.5)))
    np.testing.assert_array_equal(np.asarray(vm), np.asarray(occ > 0.5))

    f = jnp.asarray(np.clip(rng.random((8, 12)), 0.0, 1.0))
    ec2, hv2, cm2, vm2, cw, vw = _metal_branch_arrays(enk, f, ef)
    np.testing.assert_array_equal(np.asarray(ec2), np.asarray(enk - ef))
    np.testing.assert_array_equal(np.asarray(hv2), np.asarray(-(enk - ef)))
    np.testing.assert_array_equal(np.asarray(cm2), np.asarray(f != 1.0))
    np.testing.assert_array_equal(np.asarray(vm2), np.asarray(f != 0.0))
    np.testing.assert_array_equal(np.asarray(cw), np.asarray(1.0 - f))
    np.testing.assert_array_equal(np.asarray(vw), np.asarray(f))


def test_runtime_startup_facts_lazy_linalg_and_fused_nccl_warmup():
    """_StartupFacts defers linalg probe until read; dict() does not fire it; nccl_warmup works."""
    calls = []
    f = runtime._StartupFacts(backend="gpu", process_count=4)
    f.set_lazy("linalg", lambda: (calls.append(1), {"eigh": ["native"]})[1])

    assert isinstance(f, dict)
    assert "linalg" in f
    # dict(f) (used by common.production_report.devices) skips deferred fields.
    plain = dict(f)
    assert "linalg" not in plain
    assert calls == []

    # Direct read materializes once and caches.
    assert f.get("linalg") == {"eigh": ["native"]}
    assert f["linalg"] == {"eigh": ["native"]}
    assert calls == [1]

    # Overwriting clears any pending lazy resolver.
    f.set_lazy("linalg", lambda: (calls.append(2), {"eigh": ["cusolvermp"]})[1])
    f["linalg"] = {"eigh": ["custom"]}
    assert f["linalg"] == {"eigh": ["custom"]}
    assert calls == [1]

    # Live mesh nccl_warmup succeeds cleanly.
    mesh = _mesh_2x2()
    runtime.nccl_warmup(mesh)
