"""Wave 6 Lane A verification & microbenchmark suite:
- Native fused shard-local little-group projector FFI (`lorrax_lg_project`) on GPU & CPU host
  vs exact XLA reference (`ffi.lg_project.xla_reference()`) and exact NumPy (<= 1e-13 C128,
  <= 1e-5 C64) across general / Gamma / TRIM / paired-TRIM / unpaired-TRIM / antiunitary /
  fixed_q_trs / partner_is_untransposed / non-square shards / non-multiple-of-32 tiles.
- Sigma `ppm_tau_kernel` tau-invariant `_support_band_interval` hoisting & parity.
- Sigma `synthesize_tangential_parents(..., raw_partner=True)` + `lorrax_lg_project` fusion
  parity and HLO structure (1 active_gemm, 1 collective-permute, 1 lorrax_lg_project, 0 while).
- `lrx_kconv` Mode 7 identity / diagonal / anti-diagonal / dense spin-rotation fast-paths
  (NS = 1, 2, 4) vs `ffi.fft.xla_reference()` (<= 1e-12).
- Before vs After microbenchmarks of `project_little_group_operator` and Mode 7 on P=4 GPU.
"""
from __future__ import annotations

import os
import time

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


def _mesh_1x4() -> Mesh:
    devs = np.asarray(_STACK.mesh.devices.flat if _STACK is not None else jax.devices()[:4])
    if devs.size < 4:
        pytest.skip("requires 4 devices for 1x4 mesh tests")
    return Mesh(devs.reshape(1, 4), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a,
                                    NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _is_cuda_mesh(mesh: Mesh) -> bool:
    from lxkit import device_vendor
    return device_vendor(mesh.devices.flat[0]) == "cuda"


def _numpy_lg_reference(plus_h, partner_h, *, qids, qfrac, rotations, perm,
                        wraps, active, kgrid, nsp, fixed_q_trs):
    from symmetry_maps import self_negative_q_mask
    grid = np.asarray(kgrid, dtype=np.int64)
    denom = int(np.lcm.reduce(grid))
    coords = np.stack(np.unravel_index(qids, tuple(grid)), axis=1)
    scaled = coords * (denom // grid)[None, :]
    w_ref = np.zeros(plus_h.shape, dtype=np.complex128)
    wt_ref = np.zeros(partner_h.shape, dtype=np.complex128)
    p64 = plus_h.astype(np.complex128)
    t64 = partner_h.astype(np.complex128)
    for p, pt in enumerate(scaled):
        rows = active[np.all((rotations[active] @ pt - pt) % denom == 0, axis=1)]
        scale = 1.0 / float(rows.size)
        for s in rows:
            s = int(s)
            anti = s >= nsp
            ph = np.exp(2j * np.pi * (wraps[s] @ qfrac[p]))
            pr = perm[s]
            src_w = t64[p] if anti else p64[p]
            src_wt = p64[p] if anti else t64[p]
            gw = src_w[np.ix_(pr, pr)]
            gwt = src_wt[np.ix_(pr, pr)]
            if anti:
                w_ref[p] += scale * (np.conj(ph)[:, None] * gw * ph[None, :])
                wt_ref[p] += scale * (ph[:, None] * gwt * np.conj(ph)[None, :])
            else:
                w_ref[p] += scale * (ph[:, None] * gw * np.conj(ph)[None, :])
                wt_ref[p] += scale * (np.conj(ph)[:, None] * gwt * ph[None, :])
    if fixed_q_trs:
        fm = np.asarray(self_negative_q_mask(qids, kgrid=tuple(grid)), dtype=bool)
        avg = 0.5 * (w_ref + wt_ref)
        w_ref = np.where(fm[:, None, None], avg, w_ref)
        wt_ref = np.where(fm[:, None, None], avg, wt_ref)
    return w_ref.astype(plus_h.dtype), wt_ref.astype(plus_h.dtype)


def _make_octahedral_group(m: int, px: int, py: int, seed: int, *,
                           unpaired_trim: bool = False):
    """Build a 16-op (8 spatial + 8 TR) shard-local symmetry group on a (4,4,4) grid."""
    rng = np.random.default_rng(seed)
    signs = np.array([[sx, sy, sz]
                      for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], dtype=np.int32)
    sp_rots = np.array([np.diag(s) for s in signs], dtype=np.int32)
    rotations = np.concatenate([sp_rots, -sp_rots], axis=0)
    nsp = len(sp_rots)
    assert m % px == 0 and m % py == 0
    block = int(np.gcd(m // px, m // py))
    n_blk = m // block

    def _local_perm():
        return np.concatenate([b * block + rng.permutation(block)
                               for b in range(n_blk)]).astype(np.int32)

    sym_perm = np.empty((2 * nsp, m), dtype=np.int32)
    sym_perm[0] = np.arange(m, dtype=np.int32)
    for s in range(1, nsp):
        sym_perm[s] = _local_perm()
    if unpaired_trim:
        # Distinct antiunitary perms break paired-TRIM pairing and force mode 0/4 on TRIM q.
        for s in range(nsp):
            sym_perm[s + nsp] = _local_perm()
    else:
        sym_perm[nsp:] = sym_perm[:nsp]

    wraps = rng.integers(-2, 3, size=(2 * nsp, m, 3), dtype=np.int32)
    wraps[0] = 0
    if not unpaired_trim:
        wraps[nsp:] = wraps[:nsp]
    return rotations, sym_perm, wraps, nsp


# ---------------------------------------------------------------------------
# 1. Native FFI lorrax_lg_project parity, edge cases & HLO verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fixed_q_trs", [False, True])
@pytest.mark.parametrize("trs_ops", [True, False])
@pytest.mark.parametrize("unpaired_trim", [False, True])
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_lg_project_ffi_parity_all_modes(fixed_q_trs, trs_ops, unpaired_trim, dtype):
    """lorrax_lg_project matches XLA reference and NumPy across all 6 modes on 2x2 mesh."""
    from ffi import lg_project
    from symmetry_maps import project_little_group_operator

    mesh = _mesh_2x2()
    assert lg_project.is_lg_project_available(mesh), "lorrax_lg_project FFI must be built & usable"

    grid = (4, 4, 4)
    m = 74  # ml = nl = 37 (non-multiple of 32!)
    rotations, sym_perm, wraps, nsp = _make_octahedral_group(
        m, px=2, py=2,
        seed=601 + 10 * int(fixed_q_trs) + 3 * int(trs_ops) + int(unpaired_trim),
        unpaired_trim=unpaired_trim)
    # Gamma (mode 2), TRIM X/M/L (mode 1 or 0/4), lines & general (mode 0/4), identity-only q
    coords = np.array([
        [0, 0, 0], [2, 0, 0], [2, 2, 0], [2, 2, 2],
        [1, 0, 0], [1, 1, 0], [1, 2, 3], [3, 1, 2],
    ], dtype=np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfrac = coords / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.arange(2 * nsp, dtype=np.int32) if trs_ops else np.arange(nsp, dtype=np.int32)

    rng = np.random.default_rng(777 + int(fixed_q_trs))
    plus_h = (rng.standard_normal((len(qids), m, m))
              + 1j * rng.standard_normal((len(qids), m, m))).astype(dtype)
    partner_h = (rng.standard_normal((len(qids), m, m))
                 + 1j * rng.standard_normal((len(qids), m, m))).astype(dtype)
    plus = _put(mesh, plus_h, P(None, "x", "y"))
    partner = _put(mesh, partner_h, P(None, "x", "y"))

    kw = dict(q_full_idx=qids, q_irr_frac=qfrac, sym_mats_k=rotations,
              sym_perm=sym_perm, L_table=wraps, active_symmetry_rows=active,
              kgrid=grid, n_sym_spatial=nsp, mesh=mesh, fixed_q_trs=fixed_q_trs)

    ffi_w, ffi_wt = project_little_group_operator(plus, transposed_partner=partner, **kw)
    with lg_project.xla_reference():
        xla_w, xla_wt = project_little_group_operator(plus, transposed_partner=partner, **kw)

    ref_w, ref_wt = _numpy_lg_reference(
        plus_h, partner_h, qids=qids, qfrac=qfrac, rotations=rotations,
        perm=sym_perm, wraps=wraps, active=active, kgrid=grid, nsp=nsp,
        fixed_q_trs=fixed_q_trs)

    tol = 1e-13 if dtype == np.complex128 else 1e-5
    np.testing.assert_allclose(_gather(ffi_w), ref_w, rtol=tol, atol=tol)
    np.testing.assert_allclose(_gather(ffi_wt), ref_wt, rtol=tol, atol=tol)
    np.testing.assert_allclose(_gather(ffi_w), _gather(xla_w), rtol=tol, atol=tol)
    np.testing.assert_allclose(_gather(ffi_wt), _gather(xla_wt), rtol=tol, atol=tol)


def test_lg_project_ffi_nonsquare_shards_and_hlo():
    """lorrax_lg_project handles non-square local shards (ml != nl) and emits 1 custom call."""
    from ffi import lg_project
    from symmetry_maps import project_little_group_operator, qgrid_trs

    mesh = _mesh_1x4()
    assert lg_project.is_lg_project_available(mesh)
    grid = (4, 4, 4)
    m = 52  # px=1 -> ml=52, py=4 -> nl=13 (non-square, non-multiple of 32)
    rotations, sym_perm, wraps, nsp = _make_octahedral_group(m, px=1, py=4, seed=808)
    coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 2, 3]], dtype=np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfrac = coords / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.arange(2 * nsp, dtype=np.int32)
    for arr in (qids, qfrac, rotations, sym_perm, wraps, active):
        arr.flags.writeable = False

    rng = np.random.default_rng(809)
    plus_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    partner_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    plus = _put(mesh, plus_h, P(None, "x", "y"))
    partner = _put(mesh, partner_h, P(None, "x", "y"))

    ffi_w, ffi_wt = project_little_group_operator(
        plus, transposed_partner=partner, q_full_idx=qids, q_irr_frac=qfrac,
        sym_mats_k=rotations, sym_perm=sym_perm, L_table=wraps,
        active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp,
        mesh=mesh, fixed_q_trs=True)
    ref_w, ref_wt = _numpy_lg_reference(
        plus_h, partner_h, qids=qids, qfrac=qfrac, rotations=rotations,
        perm=sym_perm, wraps=wraps, active=active, kgrid=grid, nsp=nsp,
        fixed_q_trs=True)
    np.testing.assert_allclose(_gather(ffi_w), ref_w, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(ffi_wt), ref_wt, rtol=1e-13, atol=1e-13)

    # Check HLO of the cached fast callable: 1 lorrax_lg_project, 0 while loops.
    proj_fn = list(qgrid_trs._LITTLE_GROUP_FAST_CACHE.values())[-1][1]
    hlo = proj_fn.lower(plus, partner).as_text()
    assert "lorrax_lg_project" in hlo, f"expected lorrax_lg_project custom call in HLO:\n{hlo[:1000]}"
    assert hlo.count("lorrax_lg_project") == 1
    assert "while(" not in hlo, "FFI little-group projector should have zero XLA while loops"


@pytest.mark.parametrize("fixed_q_trs", [False, True])
@pytest.mark.parametrize("identity_only", [False, True])
def test_lg_project_partner_is_untransposed_parity(fixed_q_trs, identity_only):
    """partner_is_untransposed=True fuses transpose_xy's swapaxes & diag select to <= 1e-13."""
    from jax import shard_map
    from common.collectives import transpose_xy
    from ffi import lg_project
    from symmetry_maps import project_little_group_operator

    mesh = _mesh_2x2()
    grid = (4, 4, 4)
    m = 36  # ml = nl = 18
    rotations, sym_perm, wraps, nsp = _make_octahedral_group(m, px=2, py=2, seed=909)
    coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 2, 3]], dtype=np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfrac = coords / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.array([0], dtype=np.int32) if identity_only else np.arange(2 * nsp, dtype=np.int32)

    rng = np.random.default_rng(910 + int(fixed_q_trs))
    plus_h = rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m))
    plus = _put(mesh, plus_h, P(None, "x", "y"))

    # Standard transposed partner via transpose_xy
    transposed = transpose_xy(plus, mesh)
    # Raw partner: off-diagonal ppermute ONLY (no swapaxes, no diagonal select)
    p = int(mesh.shape["x"])
    offdiag = [(i * p + j, j * p + i) for i in range(p) for j in range(p) if i != j]
    raw_partner = shard_map(
        lambda t: jax.lax.ppermute(t, ("x", "y"), offdiag),
        mesh=mesh, in_specs=P(None, "x", "y"), out_specs=P(None, "x", "y"),
        check_vma=False)(plus)

    kw = dict(q_full_idx=qids, q_irr_frac=qfrac, sym_mats_k=rotations,
              sym_perm=sym_perm, L_table=wraps, active_symmetry_rows=active,
              kgrid=grid, n_sym_spatial=nsp, mesh=mesh, fixed_q_trs=fixed_q_trs)

    ref_w, ref_wt = project_little_group_operator(
        plus, transposed_partner=transposed, partner_is_untransposed=False, **kw)
    ffi_w, ffi_wt = project_little_group_operator(
        plus, transposed_partner=raw_partner, partner_is_untransposed=True, **kw)
    with lg_project.xla_reference():
        xla_w, xla_wt = project_little_group_operator(
            plus, transposed_partner=raw_partner, partner_is_untransposed=True, **kw)

    np.testing.assert_allclose(_gather(ffi_w), _gather(ref_w), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(ffi_wt), _gather(ref_wt), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(xla_w), _gather(ref_w), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(xla_wt), _gather(ref_wt), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Sigma synthesize_tangential_parents(raw_partner=True) + lg_project HLO
# ---------------------------------------------------------------------------

def test_synthesize_raw_partner_plus_lg_project_parity_and_hlo():
    """Fused raw_partner=True + lorrax_lg_project matches transpose_xy path with 0 swapaxes/select."""
    from distrib_la import gemm_plan
    from ffi import lg_project
    from gw.mpa.sigma import _tangential_factor_specs, synthesize_tangential_parents
    from symmetry_maps import project_little_group_operator

    mesh = _mesh_2x2()
    assert lg_project.is_lg_project_available(mesh)
    grid = (4, 4, 4)
    nq, mu, cols = 4, 16, 8
    rotations, sym_perm, wraps, nsp = _make_octahedral_group(mu, px=2, py=2, seed=1010)
    coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 2, 3]], dtype=np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfrac = coords / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.arange(2 * nsp, dtype=np.int32)
    for arr in (qids, qfrac, rotations, sym_perm, wraps, active):
        arr.flags.writeable = False

    rng = np.random.default_rng(1011)
    b = rng.standard_normal((nq, mu, 1, cols)) + 1j * rng.standard_normal((nq, mu, 1, cols))
    poles2 = (1.0 + rng.uniform(0.1, 2.0, size=(nq, cols))) ** 2
    intervals = np.array([[0, 8], [1, 6], [0, 4], [2, 5]], dtype=np.int32)
    e_ref, t_node = 0.15, 0.4 + 0.12j

    specs = _tangential_factor_specs("axis")
    bx = _put(mesh, b, specs[0])
    by = _put(mesh, b, specs[1])
    p_dev = _put(mesh, poles2, P())
    iv_dev = _put(mesh, intervals, P())
    gemm = gemm_plan(mesh, m=mu, k=cols, n=mu, nq=nq, dtype=np.complex128,
                     layout="axis", enable_active_range=True, warmup=False)

    lg_kw = dict(q_full_idx=qids, q_irr_frac=qfrac, sym_mats_k=rotations,
                 sym_perm=sym_perm, L_table=wraps, active_symmetry_rows=active,
                 kgrid=grid, n_sym_spatial=nsp, mesh=mesh, fixed_q_trs=True)

    @jax.jit
    def ref_prog(x, y, p, iv):
        plus, transp = synthesize_tangential_parents(
            x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm,
            layout="axis", active_range=True, raw_partner=False)
        return project_little_group_operator(
            plus, transposed_partner=transp, partner_is_untransposed=False, **lg_kw)

    @jax.jit
    def fused_prog(x, y, p, iv):
        plus, raw_p = synthesize_tangential_parents(
            x, y, p, iv, e_ref, t_node, mesh_xy=mesh, gemm=gemm,
            layout="axis", active_range=True, raw_partner=True)
        return project_little_group_operator(
            plus, transposed_partner=raw_p, partner_is_untransposed=True, **lg_kw)

    hlo_fused = fused_prog.lower(bx, by, p_dev, iv_dev).as_text()
    hlo_ref = ref_prog.lower(bx, by, p_dev, iv_dev).as_text()
    assert "collective_permute" in hlo_fused or "collective-permute" in hlo_fused
    assert hlo_fused.count("lorrax_lg_project") == 1
    assert hlo_fused.count("stablehlo.transpose") < hlo_ref.count("stablehlo.transpose")
    assert hlo_fused.count("stablehlo.select") < hlo_ref.count("stablehlo.select")
    if _is_cuda_mesh(mesh):
        assert hlo_fused.count("lorrax_active_gemm") == 1
        assert "while(" not in hlo_fused

    rw, rwt = ref_prog(bx, by, p_dev, iv_dev)
    fw, fwt = fused_prog(bx, by, p_dev, iv_dev)
    np.testing.assert_allclose(_gather(fw), _gather(rw), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(fwt), _gather(rwt), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Sigma ppm_tau_kernel tau-invariant band-interval hoisting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("energy_windows", [False, True])
@pytest.mark.parametrize("sel_kind", ["bool", "float", "complex"])
@pytest.mark.parametrize("band_range", [None, (0, 6), (3, 12), (10, 12)])
def test_support_band_interval_matches_phase_band_interval(energy_windows, sel_kind, band_range):
    """_support_band_interval matches _phase_band_interval(_weighted_tau_phases) identically."""
    from gw.greens_function_kernel import _phase_band_interval, _weighted_tau_phases
    from gw.ppm_tau_kernel import _support_band_interval

    rng = np.random.default_rng(1212 + int(energy_windows))
    nk, nb = 6, 12
    enk = jnp.asarray(np.sort(rng.uniform(-2.0, 4.0, size=(nk, nb)), axis=-1))
    if sel_kind == "bool":
        sel = jnp.asarray(rng.random((nk, nb)) > 0.35)
        sel = sel.at[0].set(False)  # all-dead row
    elif sel_kind == "float":
        w = np.where(rng.random((nk, nb)) > 0.35, rng.standard_normal((nk, nb)), 0.0)
        w[0] = 0.0
        sel = jnp.asarray(w, dtype=jnp.float64)
    else:
        w = np.where(rng.random((nk, nb)) > 0.35,
                     rng.standard_normal((nk, nb)) + 1j * rng.standard_normal((nk, nb)), 0.0j)
        w[0] = 0.0j
        sel = jnp.asarray(w, dtype=jnp.complex128)

    e_min = -0.5 if energy_windows else None
    e_max = 2.5 if energy_windows else None
    t_val = 0.3 + 0.05j

    lo_got, hi_got = _support_band_interval(
        enk, sel, energy_windows=energy_windows, E_min=e_min, E_max=e_max,
        band_range=band_range)

    phases = _weighted_tau_phases(
        enk, 1j * t_val, e_ref=0.2,
        mask=sel if sel_kind == "bool" else None,
        band_weight=None if sel_kind == "bool" else sel,
        E_min=e_min, E_max=e_max)
    lo_ref, hi_ref = _phase_band_interval(phases)
    if band_range is not None:
        lo_ref = jnp.maximum(lo_ref, band_range[0])
        hi_ref = jnp.minimum(hi_ref, band_range[1])
    lo_ref = jnp.minimum(lo_ref, hi_ref)

    np.testing.assert_array_equal(np.asarray(lo_got), np.asarray(lo_ref))
    np.testing.assert_array_equal(np.asarray(hi_got), np.asarray(hi_ref))


# ---------------------------------------------------------------------------
# 4. Mode 7 (lorrax_mathdx_kconv_klead_unfold) spin-rotation fast-paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kgrid", [(4, 4, 4), (8, 8, 8)])
@pytest.mark.parametrize("ns", [1, 2, 4])
@pytest.mark.parametrize("spin_kind", ["identity", "neg_identity", "diagonal", "antidiag", "mixed"])
def test_mode7_spin_fastpaths_vs_xla_reference(kgrid, ns, spin_kind):
    """Mode 7 identity / diagonal / anti-diagonal / mixed spin fast-paths match XLA <= 1e-12."""
    from ffi import fft as F
    from symmetry_maps import UnfoldLoadTables, device_load_tables

    mesh = _mesh_2x2()
    if not _is_cuda_mesh(mesh):
        pytest.skip("Mode 7 mathdx spin fast-paths are CUDA-only")
    if spin_kind == "antidiag" and ns != 2:
        pytest.skip("anti-diagonal 2x2 fast-path is specific to NS=2")
    if kgrid == (8, 8, 8) and ns == 4 and spin_kind not in ("identity", "mixed"):
        pytest.skip("keep 8x8x8 NS=4 matrix compact; covered by identity and mixed")

    nk = int(np.prod(kgrid))
    n_parent = 6
    mx, my = 8, 8  # global centroid extent (4 local per rank on 2x2)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ml, nl = mx // px, my // py
    rng = np.random.default_rng(1400 + 100 * int(kgrid[0]) + 10 * ns + hash(spin_kind) % 97)

    row = rng.integers(0, n_parent, size=(nk,), dtype=np.int32)
    trs = rng.integers(0, 2, size=(nk,), dtype=np.int32)
    lsrc = rng.integers(-1, ml * ns, size=(nk, mx * ns)).astype(np.int32)
    rsrc = rng.integers(-1, nl * ns, size=(nk, my * ns)).astype(np.int32)
    # Inject all-negative (-1) slots for a pair to exercise the all-zero vmask skip!
    lsrc[0, :ns] = -1
    rsrc[1, :ns] = -1

    mph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, mx * ns))).astype(np.complex128)
    nph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, my * ns))).astype(np.complex128)

    # Construct spin U[k, ns, ns] according to spin_kind
    spin = np.zeros((nk, ns, ns), dtype=np.complex128)
    eye = np.eye(ns, dtype=np.complex128)
    if spin_kind == "identity":
        spin[:] = eye
    elif spin_kind == "neg_identity":
        spin[:] = -eye
    elif spin_kind == "diagonal":
        ang = rng.uniform(-np.pi, np.pi, size=(nk, ns))
        for k in range(nk):
            spin[k] = np.diag(np.exp(1j * ang[k]))
    elif spin_kind == "antidiag":
        ang = rng.uniform(-np.pi, np.pi, size=(nk, 2))
        for k in range(nk):
            spin[k, 0, 1] = np.exp(1j * ang[k, 0])
            spin[k, 1, 0] = np.exp(1j * ang[k, 1])
    else:  # mixed: identity + neg_identity + diagonal + antidiag (NS=2) + dense unitary
        for k in range(nk):
            r = k % 5
            if r == 0:
                spin[k] = eye
            elif r == 1:
                spin[k] = -eye
            elif r == 2:
                spin[k] = np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, size=ns)))
            elif r == 3 and ns == 2:
                a0, a1 = rng.uniform(-np.pi, np.pi, size=2)
                spin[k] = np.array([[0.0, np.exp(1j * a0)], [np.exp(1j * a1), 0.0]])
            else:
                z = rng.standard_normal((ns, ns)) + 1j * rng.standard_normal((ns, ns))
                q, _ = np.linalg.qr(z)
                spin[k] = q

    tables = UnfoldLoadTables(
        row=row, trs=trs, lsrc=lsrc, rsrc=rsrc,
        mph=mph, nph=nph, spin=spin, n_parent=n_parent,
        mesh_shape=(px, py), conj_trs=0)
    load_dev = device_load_tables(tables, mesh)
    store_rows = np.arange(0, nk, max(1, nk // 8), dtype=np.int32)

    gp_h = (rng.standard_normal((n_parent, mx, ns, my, ns))
            + 1j * rng.standard_normal((n_parent, mx, ns, my, ns)))
    gt_h = (rng.standard_normal((n_parent, mx, ns, my, ns))
            + 1j * rng.standard_normal((n_parent, mx, ns, my, ns)))
    w_h = rng.standard_normal((nk, mx, my)) + 1j * rng.standard_normal((nk, mx, my))
    gp = _put(mesh, gp_h, P(None, "x", None, "y", None))
    gt = _put(mesh, gt_h, P(None, "x", None, "y", None))
    w_r = _put(mesh, w_h, P(None, "x", "y"))

    conv_ffi = F.make_kconv_klead_unfold(mesh, kgrid, tables, store_rows=store_rows, norm="ortho", mult=-0.25)
    with F.xla_reference():
        conv_xla = F.make_kconv_klead_unfold(mesh, kgrid, tables, store_rows=store_rows, norm="ortho", mult=-0.25)

    out_ffi = conv_ffi(gp, gt, w_r, load=load_dev)
    out_xla = conv_xla(gp, gt, w_r, load=load_dev)
    g_ffi, g_xla = _gather(out_ffi), _gather(out_xla)
    rel = float(np.max(np.abs(g_ffi - g_xla)) / max(float(np.max(np.abs(g_xla))), 1e-30))
    assert rel <= 1e-12, f"Mode 7 NS={ns} {spin_kind} rel error {rel:.3e} > 1e-12"


# ---------------------------------------------------------------------------
# 5. Microbenchmarks: project_little_group_operator Before vs After & Mode 7
# ---------------------------------------------------------------------------

def test_w6_microbenchmark_lg_project_and_mode7():
    """Measure Before (XLA) vs After (lorrax_lg_project FFI + raw_partner) on realistic WARM_DIST scale."""
    from jax import shard_map
    from common.collectives import transpose_xy
    from ffi import fft as F, lg_project
    from symmetry_maps import UnfoldLoadTables, device_load_tables, project_little_group_operator, qgrid_trs

    mesh = _mesh_2x2()
    assert lg_project.is_lg_project_available(mesh)
    grid = (6, 6, 6)
    nsp = 24  # 48 total ops (Oh + TR)
    rng = np.random.default_rng(20261204)
    # Build 24 spatial ops (signed permutations of 3 axes: 8 sign flips x 3 cyclic perms)
    perms3 = ([0, 1, 2], [1, 2, 0], [2, 0, 1])
    signs = [[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    sp_rots = []
    for p3 in perms3:
        for sg in signs:
            mat = np.zeros((3, 3), dtype=np.int32)
            for row_i, col_i in enumerate(p3):
                mat[row_i, col_i] = sg[row_i]
            sp_rots.append(mat)
    sp_rots = np.asarray(sp_rots, dtype=np.int32)
    rotations = np.concatenate([sp_rots, -sp_rots], axis=0)

    m = 512 if _is_cuda_mesh(mesh) else 128
    base = np.arange(m, dtype=np.int32)
    sym_perm = np.stack([np.bitwise_xor(base, i % 16).astype(np.int32) for i in range(nsp)] * 2, axis=0)
    wraps = rng.integers(-1, 2, size=(2 * nsp, m, 3), dtype=np.int32)
    wraps[0] = 0
    wraps[nsp:] = wraps[:nsp]

    # 16 representative IBZ q points (Gamma, TRIMs, high-sym lines, general)
    coords = np.array([
        [0, 0, 0], [3, 0, 0], [3, 3, 0], [3, 3, 3],
        [1, 0, 0], [2, 0, 0], [1, 1, 0], [2, 2, 0],
        [1, 1, 1], [2, 2, 2], [3, 1, 0], [3, 2, 0],
        [3, 1, 1], [3, 2, 2], [2, 1, 0], [2, 1, 3],
    ], dtype=np.int32)
    qids = np.ravel_multi_index(coords.T, grid).astype(np.int32)
    qfrac = coords / np.asarray(grid, dtype=np.float64)[None, :]
    active = np.arange(2 * nsp, dtype=np.int32)
    for arr in (qids, qfrac, rotations, sym_perm, wraps, active):
        arr.flags.writeable = False

    plus = _put(mesh, rng.standard_normal((len(qids), m, m)) + 1j * rng.standard_normal((len(qids), m, m)),
                P(None, "x", "y"))
    partner = transpose_xy(plus, mesh)

    p = int(mesh.shape["x"])
    offdiag = [(i * p + j, j * p + i) for i in range(p) for j in range(p) if i != j]

    @jax.jit
    def xla_end2end(pl):
        pt = transpose_xy(pl, mesh)
        with lg_project.xla_reference():
            return project_little_group_operator(
                pl, transposed_partner=pt, q_full_idx=qids, q_irr_frac=qfrac,
                sym_mats_k=rotations, sym_perm=sym_perm, L_table=wraps,
                active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp,
                mesh=mesh, fixed_q_trs=True)

    @jax.jit
    def ffi_only(pl, pt):
        return project_little_group_operator(
            pl, transposed_partner=pt, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=rotations, sym_perm=sym_perm, L_table=wraps,
            active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp,
            mesh=mesh, fixed_q_trs=True)

    @jax.jit
    def xla_only(pl, pt):
        with lg_project.xla_reference():
            return project_little_group_operator(
                pl, transposed_partner=pt, q_full_idx=qids, q_irr_frac=qfrac,
                sym_mats_k=rotations, sym_perm=sym_perm, L_table=wraps,
                active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp,
                mesh=mesh, fixed_q_trs=True)

    @jax.jit
    def ffi_end2end(pl):
        rp = shard_map(
            lambda t: jax.lax.ppermute(t, ("x", "y"), offdiag),
            mesh=mesh, in_specs=P(None, "x", "y"), out_specs=P(None, "x", "y"),
            check_vma=False)(pl)
        return project_little_group_operator(
            pl, transposed_partner=rp, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=rotations, sym_perm=sym_perm, L_table=wraps,
            active_symmetry_rows=active, kgrid=grid, n_sym_spatial=nsp,
            mesh=mesh, fixed_q_trs=True, partner_is_untransposed=True)

    # Warmup & check exact parity
    w_x, wt_x = xla_only(plus, partner)
    w_f, wt_f = ffi_only(plus, partner)
    w_xe, wt_xe = xla_end2end(plus)
    w_fe, wt_fe = ffi_end2end(plus)
    jax.block_until_ready((w_x, wt_x, w_f, wt_f, w_xe, wt_xe, w_fe, wt_fe))
    np.testing.assert_allclose(_gather(w_f), _gather(w_x), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(wt_f), _gather(wt_x), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(w_fe), _gather(w_xe), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_gather(wt_fe), _gather(wt_xe), rtol=1e-13, atol=1e-13)

    n_iters = 30 if _is_cuda_mesh(mesh) else 5

    def _bench(fn, *args):
        t0 = time.perf_counter()
        out = None
        for _ in range(n_iters):
            out = fn(*args)
        jax.block_until_ready(out)
        return 1e3 * (time.perf_counter() - t0) / n_iters

    ms_xla = _bench(xla_only, plus, partner)
    ms_ffi = _bench(ffi_only, plus, partner)
    ms_xla_e2e = _bench(xla_end2end, plus)
    ms_ffi_e2e = _bench(ffi_end2end, plus)

    hlo_xla = len(xla_only.lower(plus, partner).as_text().splitlines())
    hlo_ffi = len(ffi_only.lower(plus, partner).as_text().splitlines())

    if jax.process_index() == 0:
        print(
            f"\n[W6 BENCH lg_project] B={len(qids)} M={m} ops={2*nsp} "
            f"(cuda={_is_cuda_mesh(mesh)}):\n"
            f"  project_only : XLA={ms_xla:.3f} ms ({hlo_xla} HLO lines) -> "
            f"FFI={ms_ffi:.3f} ms ({hlo_ffi} HLO lines) | {ms_xla / ms_ffi:.2f}x speedup\n"
            f"  end2end(+xy) : XLA+transpose_xy={ms_xla_e2e:.3f} ms -> "
            f"FFI+raw_partner={ms_ffi_e2e:.3f} ms | {ms_xla_e2e / ms_ffi_e2e:.2f}x speedup"
        )
    assert np.isfinite(ms_ffi) and ms_ffi > 0

    if _is_cuda_mesh(mesh):
        # Mode 7 NS=2 identity/diagonal vs dense microbenchmark on 8x8x8
        kgrid7 = (8, 8, 8)
        nk7 = int(np.prod(kgrid7))
        n_par7, mx7, my7, ns7 = 32, 64, 64, 2
        ml7, nl7 = mx7 // 2, my7 // 2
        pr7 = rng.integers(0, n_par7, size=(nk7,), dtype=np.int32)
        trs7 = rng.integers(0, 2, size=(nk7,), dtype=np.int32)
        ls7 = np.tile(np.arange(ml7 * ns7, dtype=np.int32), (nk7, 2))
        rs7 = np.tile(np.arange(nl7 * ns7, dtype=np.int32), (nk7, 2))
        mph7 = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk7, mx7 * ns7)))
        nph7 = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk7, my7 * ns7)))
        gp7 = _put(mesh, rng.standard_normal((n_par7, mx7, ns7, my7, ns7))
                   + 1j * rng.standard_normal((n_par7, mx7, ns7, my7, ns7)),
                   P(None, "x", None, "y", None))
        gt7 = _put(mesh, rng.standard_normal((n_par7, mx7, ns7, my7, ns7))
                   + 1j * rng.standard_normal((n_par7, mx7, ns7, my7, ns7)),
                   P(None, "x", None, "y", None))
        w7 = _put(mesh, rng.standard_normal((nk7, mx7, my7))
                  + 1j * rng.standard_normal((nk7, mx7, my7)), P(None, "x", "y"))
        srows7 = np.arange(n_par7, dtype=np.int32)

        def _m7_time(spin_arr):
            tab = UnfoldLoadTables(
                row=pr7, trs=trs7, lsrc=ls7, rsrc=rs7,
                mph=mph7, nph=nph7, spin=spin_arr, n_parent=n_par7,
                mesh_shape=(2, 2), conj_trs=0)
            ld = device_load_tables(tab, mesh)
            conv = F.make_kconv_klead_unfold(mesh, kgrid7, tab, store_rows=srows7, norm="ortho", mult=-0.1)

            def _run(a, b, w, l):
                return conv(a, b, w, load=l)

            fn = jax.jit(_run)
            jax.block_until_ready(fn(gp7, gt7, w7, ld))
            return _bench(fn, gp7, gt7, w7, ld)

        spin_id = np.broadcast_to(np.eye(2, dtype=np.complex128), (nk7, 2, 2)).copy()
        spin_diag = np.zeros((nk7, 2, 2), dtype=np.complex128)
        for k in range(nk7):
            spin_diag[k] = np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, size=2)))
        spin_dense = np.zeros((nk7, 2, 2), dtype=np.complex128)
        for k in range(nk7):
            z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
            spin_dense[k], _ = np.linalg.qr(z)
        ms_id = _m7_time(spin_id)
        ms_diag = _m7_time(spin_diag)
        ms_dense = _m7_time(spin_dense)
        if jax.process_index() == 0:
            print(
                f"[W6 BENCH Mode 7 NS=2] 8x8x8 mx={mx7} my={my7}: "
                f"identity={ms_id:.3f} ms, diagonal={ms_diag:.3f} ms, dense={ms_dense:.3f} ms"
            )
