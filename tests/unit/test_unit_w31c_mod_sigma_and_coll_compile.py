"""Wave 31C unit tests: mpa/sigma modularization DAG & Stage-2/collectives JAX compile hygiene."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _count_jit_compiles(fn):
    """Return compiled executable count for a jax.jit callable across JAX versions."""
    if hasattr(fn, "_cache_size"):
        return int(fn._cache_size())
    raise AssertionError(f"Cannot inspect cache size on {fn!r}")


def _closure_jax_arrays(obj, _seen=None) -> list:
    """Recursively collect any pinned ``jax.Array`` held inside closure cells of ``obj``."""
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return []
    _seen.add(oid)
    found = []
    if isinstance(obj, jax.Array):
        return [obj]
    target = getattr(obj, "__wrapped__", None)
    if target is not None:
        found.extend(_closure_jax_arrays(target, _seen))
    closure = getattr(obj, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            found.extend(_closure_jax_arrays(val, _seen))
    return found


# ---------------------------------------------------------------------------
# 1. Modularization DAG, re-export identity, and runtime stage-cache hook
# ---------------------------------------------------------------------------


def test_w31c_sigma_modularization_dag_and_reexports():
    """Verify strictly acyclic DAG, live-dict re-export identity, and runtime clear_w_loads hook."""
    import runtime
    from gw.mpa import sigma, sigma_pole_source, sigma_synthesis_tau, sigma_tangential

    # A) AST import DAG check:
    #    sigma_tangential: leaf (imports none of the other 3)
    #    sigma_pole_source: leaf (imports none of the other 3)
    #    sigma_synthesis_tau: imports ONLY sigma_tangential
    #    sigma: facade + driver (imports all 3)
    mod_files = {
        "sigma": REPO_ROOT / "src/gw/mpa/sigma.py",
        "sigma_tangential": REPO_ROOT / "src/gw/mpa/sigma_tangential.py",
        "sigma_pole_source": REPO_ROOT / "src/gw/mpa/sigma_pole_source.py",
        "sigma_synthesis_tau": REPO_ROOT / "src/gw/mpa/sigma_synthesis_tau.py",
    }
    siblings = set(mod_files)

    def _intra_edges(mod_name: str) -> set[str]:
        tree = ast.parse(mod_files[mod_name].read_text(encoding="utf-8"), filename=mod_name)
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                m = node.module or ""
                if node.level == 1 and m in siblings:
                    deps.add(m)
                elif m.startswith("gw.mpa.") and m.split(".")[-1] in siblings:
                    deps.add(m.split(".")[-1])
        deps.discard(mod_name)
        return deps

    assert _intra_edges("sigma_tangential") == set()
    assert _intra_edges("sigma_pole_source") == set()
    assert _intra_edges("sigma_synthesis_tau") == {"sigma_tangential"}
    assert _intra_edges("sigma") == {"sigma_tangential", "sigma_pole_source", "sigma_synthesis_tau"}

    # B) Re-export identity across facade and leaf/submodule owners (including live dicts!)
    assert sigma._W_LOADS is sigma_tangential._W_LOADS
    assert sigma._W_LOAD_TRS is sigma_tangential._W_LOAD_TRS
    assert sigma._WINDOW_AHEAD is sigma_tangential._WINDOW_AHEAD
    assert sigma._SYNTHESIS_PROGRAMS is sigma_tangential._SYNTHESIS_PROGRAMS
    assert sigma._SYNTHESIS_TAU is sigma_synthesis_tau._SYNTHESIS_TAU
    assert sigma.clear_w_loads is sigma_tangential.clear_w_loads
    assert sigma.WSynthesis is sigma_tangential.WSynthesis
    assert sigma.synthesize_tangential_parents is sigma_tangential.synthesize_tangential_parents
    assert sigma.tangential_static_wc is sigma_tangential.tangential_static_wc
    assert sigma.MemoryPoleSource is sigma_pole_source.MemoryPoleSource
    assert sigma._SpilledPole4DSubtileSource is sigma_pole_source._SpilledPole4DSubtileSource
    assert sigma._POLE_SOURCE_TYPES is sigma_pole_source._POLE_SOURCE_TYPES
    assert sigma.SynthesisTau is sigma_synthesis_tau.SynthesisTau
    assert sigma._build_scalar_windowed_synthesis_tau is sigma_synthesis_tau._build_scalar_windowed_synthesis_tau
    assert sigma._on_shell_reduce is sigma_synthesis_tau._on_shell_reduce

    # C) runtime.release_stage_caches() targets gw.mpa.sigma_tangential.clear_w_loads
    assert ("gw.mpa.sigma_tangential", "clear_w_loads") in runtime._STAGE_CACHE_HOOK_SPECS
    sentinel_key = ("__w31c_test_sentinel__",)
    sigma_tangential._W_LOADS[sentinel_key] = "dummy"
    try:
        invoked = runtime.release_stage_caches()
        assert "gw.mpa.sigma_tangential.clear_w_loads" in invoked
        assert sentinel_key not in sigma_tangential._W_LOADS
        assert sentinel_key not in sigma._W_LOADS
    finally:
        sigma_tangential._W_LOADS.pop(sentinel_key, None)


# ---------------------------------------------------------------------------
# 2. P1 #8: sigma / sigma_tangential / sigma_synthesis_tau compile hygiene
# ---------------------------------------------------------------------------


def test_w31c_on_shell_unfold_pins_no_jax_arrays_and_matches_reference():
    """_on_shell_unfold_fn keeps anti as host ndarray (0 pinned jax.Array) with exact parity."""
    from gw.mpa import sigma

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, None, "x", "y"))

    class _HashableSym:
        nk_tot = 2
        nk_red = 1
        irr_idx_k = np.array([0, 0], dtype=np.int32)
        sym_idx_k = np.array([0, 1], dtype=np.int32)
        sym_mats_k = np.stack([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)], axis=0)

    sym_real = _HashableSym()

    sigma._on_shell_unfold_fn.cache_clear()
    fn = sigma._on_shell_unfold_fn(sym_real, sh)
    pinned = _closure_jax_arrays(fn)
    assert pinned == [], f"_on_shell_unfold_fn pinned device arrays: {pinned}"

    rng = np.random.default_rng(3101)
    pair_np = rng.normal(size=(2, 1, 4, 4)) + 1j * rng.normal(size=(2, 1, 4, 4))
    pair_dev = jax.device_put(pair_np, sh)
    out = np.asarray(fn(pair_dev))
    assert out.shape == (2, 2, 4, 4)
    # k=0 is identity; k=1 is TRS -> transpose + slot swap: out[0, 1] = pair[1, 0].T, out[1, 1] = pair[0, 0].T
    np.testing.assert_allclose(out[0, 0], pair_np[0, 0], atol=1e-13)
    np.testing.assert_allclose(out[1, 0], pair_np[1, 0], atol=1e-13)
    np.testing.assert_allclose(out[0, 1], pair_np[1, 0].T, atol=1e-13)
    np.testing.assert_allclose(out[1, 1], pair_np[0, 0].T, atol=1e-13)


def test_w31c_tangential_raw_partner_and_panel_slice_single_compile():
    """_raw_partner_move_fn and _slice_axis0_panel_program compile once across calls/panels."""
    from gw.mpa import sigma_tangential as st

    mesh = _mesh2x2()

    # A) _raw_partner_move_fn compiles once for repeated concrete calls and works inside @jax.jit
    st._raw_partner_move_fn.cache_clear()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(3102)
    a1 = jax.device_put(rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4)), sh3)
    a2 = jax.device_put(rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4)), sh3)
    move = st._raw_partner_move_fn(mesh)
    r1 = move(a1)
    n_after_first = _count_jit_compiles(move)
    r2 = move(a2)
    assert _count_jit_compiles(move) == n_after_first
    # Also works cleanly when nested inside an outer jax.jit
    outer = jax.jit(lambda x: st._raw_partner_move_fn(mesh)(x))
    np.testing.assert_allclose(np.asarray(outer(a1)), np.asarray(r1), atol=0.0)
    assert r2.shape == a2.shape

    # B) _slice_axis0_panel_program compiles ONCE across lo = 0, 2, 4 for equal-width panels
    st._slice_axis0_panel_program.cache_clear()
    sh_x = NamedSharding(mesh, P(None, "x", None, None))
    sh_p = NamedSharding(mesh, P())
    x_np = rng.normal(size=(6, 4, 1, 8)) + 1j * rng.normal(size=(6, 4, 1, 8))
    p_np = rng.normal(size=(6, 8))
    x_dev = jax.device_put(x_np, sh_x)
    p_dev = jax.device_put(p_np, sh_p)

    fn_x = st._slice_axis0_panel_program(x_dev.sharding, 2)
    fn_p = st._slice_axis0_panel_program(p_dev.sharding, 2)
    for lo in (0, 2, 4):
        got_x = np.asarray(fn_x(x_dev, np.int32(lo)))
        got_p = np.asarray(fn_p(p_dev, np.int32(lo)))
        np.testing.assert_array_equal(got_x, x_np[lo : lo + 2])
        np.testing.assert_array_equal(got_p, p_np[lo : lo + 2])
    assert _count_jit_compiles(fn_x) == 1
    assert _count_jit_compiles(fn_p) == 1


def test_w31c_synthesis_tau_reuses_cached_windowed_closures_before_rebuild():
    """_cached_windowed_reuse finds cached reuse metadata in _SYNTHESIS_TAU without rebuilding."""
    from gw.mpa import sigma_synthesis_tau as sst

    spatial_key = ("__w31c_test_spatial__", 1)
    synth_key = ("__w31c_test_synth__", 1)
    sentinel_price = {"new": 1024.0, "R": 2, "nu_eff": 4, "passes": 2}
    sentinel_lg = ()
    built_calls = []

    def _spatial_for(orient):
        built_calls.append(orient)
        return lambda *a: a

    reuse = (sentinel_price, sentinel_lg, _spatial_for)
    w_syn = SimpleNamespace(key=synth_key, branch_orientation=lambda sp: "pair")
    st = sst.SynthesisTau(
        sst._SpatialPriceCarrier(sentinel_price),
        w_syn,
        None,
        None,
        0,
        "sigma.synthesis.window",
        SimpleNamespace(),
        spatial_key,
        (),
        row_spatial_for=_spatial_for,
        _windowed_reuse=reuse,
    )
    cache_key = (spatial_key, synth_key)
    try:
        assert sst._cached_windowed_reuse(spatial_key, synth_key) is None
        tau1 = st.window_kernel("cond")
        assert built_calls == ["pair"]
        hit = sst._cached_windowed_reuse(spatial_key, synth_key)
        assert hit is reuse
        # Second SynthesisTau with same key hits _SYNTHESIS_TAU directly with zero extra builds
        st2 = sst.SynthesisTau(
            sst._SpatialPriceCarrier(hit[0]),
            w_syn,
            None,
            None,
            0,
            "sigma.synthesis.window",
            SimpleNamespace(),
            spatial_key,
            (),
            row_spatial_for=hit[2],
            _windowed_reuse=hit,
        )
        assert st2.window_kernel("cond") is tau1
        assert built_calls == ["pair"]
    finally:
        sst._SYNTHESIS_TAU.pop(cache_key, None)


# ---------------------------------------------------------------------------
# 3. P0 #3: subtile_stream.py optimization_barrier on scan schedule
# ---------------------------------------------------------------------------


def test_w31c_subtile_stream_scan_schedule_has_opt_barrier():
    """subtile_stream.py wraps chunk schedule jnp.arange(chunk, ...) in optimization_barrier."""
    src = (REPO_ROOT / "src/gw/subtile_stream.py").read_text(encoding="utf-8")
    assert "optimization_barrier(jnp.arange(chunk, dtype=jnp.int32))" in src


# ---------------------------------------------------------------------------
# 4. P2 #13: sigma_dispatch dynamic-slice + fused moveaxis/select compiles once
# ---------------------------------------------------------------------------


def test_w31c_sigma_dispatch_kset_slab_single_compile_and_parity(monkeypatch):
    """sigma_result_on_kset compiles once across multiple i0 slabs for both KStarMap and custom select."""
    from gw import sigma_dispatch as sd
    from symmetry_maps.maps import KStarMap

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(3103)

    # Shape (n_omega=6, nk_full=4, nb=4, nb=4); force step=2 so 3 slabs run (i0 = 0, 2, 4).
    cube_np = rng.normal(size=(6, 4, 4, 4)) + 1j * rng.normal(size=(6, 4, 4, 4))
    cube_dev = jax.device_put(cube_np, sh)
    kstar = KStarMap(
        irr_idx=np.array([0, 0, 1, 1], dtype=np.int32),
        sym_idx=np.array([0, 1, 0, 1], dtype=np.int32),
        n_sym_spatial=2,
    )
    expected_np = cube_np[:, kstar._rows, :, :]

    # Force per-slab step == 2 by making a tiny fake Result stub and overriding 2**30 chunking via nbytes proxy
    # Test the cached helpers directly first across i0 = 0, 2, 4 -> strictly 1 compile!
    sd._slice_select_k_slab_fn.cache_clear()
    sd._slice_moveaxis_to_0_fn.cache_clear()
    sd._moveaxis_from_0_fn.cache_clear()

    rep = NamedSharding(mesh, P())
    rows_dev = sd.device_put_process_local_cached(np.asarray(kstar._rows, dtype=np.int32), rep)
    fused_fn = sd._slice_select_k_slab_fn(sh, 1, 2)
    parts_fused = [
        fused_fn(cube_dev, sd.device_put_process_local_cached(np.int32(i0), rep), rows_dev)
        for i0 in (0, 2, 4)
    ]
    assert _count_jit_compiles(fused_fn) == 1
    got_fused = np.asarray(sd._concat_axis0_fn(sh)(*parts_fused))
    np.testing.assert_allclose(got_fused, expected_np, atol=0.0)

    # Custom callable path: _slice_moveaxis_to_0_fn + _moveaxis_from_0_fn compile once across i0 = 0, 2, 4
    moved_sh = sd._moved_axis0_sharding(sh, 1)
    to0_fn = sd._slice_moveaxis_to_0_fn(moved_sh, 1, 2)
    from0_fn = sd._moveaxis_from_0_fn(sh, 1)
    parts_custom = []
    for i0 in (0, 2, 4):
        p = to0_fn(cube_dev, sd.device_put_process_local_cached(np.int32(i0), rep))
        parts_custom.append(from0_fn(p[jnp.asarray(kstar._rows)]))
    assert _count_jit_compiles(to0_fn) == 1
    assert _count_jit_compiles(from0_fn) == 1
    got_custom = np.asarray(sd._concat_axis0_fn(sh)(*parts_custom))
    np.testing.assert_allclose(got_custom, expected_np, atol=0.0)

    # End-to-end through sigma_result_on_kset with both KStarMap.select and a custom lambda
    res = sd.SigmaResult(
        v_h_kij_ry=np.zeros((4, 4, 4)),
        sigma_x_kij_ry=np.zeros((4, 4, 4)),
        sigma_xc_kij_ry=np.zeros((4, 4, 4)),
        sigma_c_omega_kij_ry=cube_dev,
        kset=sd.SIGMA_KSET_FULL_BZ,
    )
    out_kstar = sd.sigma_result_on_kset(
        res, kset=sd.SIGMA_KSET_STAR_WEDGE, nk=kstar.nk_irr, select_rows=kstar.select
    )
    np.testing.assert_allclose(np.asarray(out_kstar.sigma_c_omega_kij_ry), expected_np, atol=0.0)

    out_lambda = sd.sigma_result_on_kset(
        res,
        kset=sd.SIGMA_KSET_STAR_WEDGE,
        nk=kstar.nk_irr,
        select_rows=lambda a: a[jnp.asarray(kstar._rows)] if isinstance(a, jax.Array) else a[kstar._rows],
    )
    np.testing.assert_allclose(np.asarray(out_lambda.sigma_c_omega_kij_ry), expected_np, atol=0.0)


# ---------------------------------------------------------------------------
# 5. P2 #16 & P3 #21: cohsex_sigma and ppm_accumulators cache hygiene
# ---------------------------------------------------------------------------


def test_w31c_cohsex_lorentz_q0_and_pad_cached_and_ppm_acc_bounded():
    """cohsex_sigma caches make_lorentz_q0_product & pad helpers; ppm_accumulators bounds caches."""
    from gw import cohsex_sigma as cs
    from gw import ppm_accumulators as pa
    from runtime.padding import PaddedAxis

    cs.make_lorentz_q0_product.cache_clear()
    fn1 = cs.make_lorentz_q0_product(8)
    fn2 = cs.make_lorentz_q0_product(8)
    assert fn1 is fn2
    assert cs.make_lorentz_q0_product.cache_info().maxsize == 16

    win = PaddedAxis(name="sigma_band", logical=3, carrier=4, divisor=2)
    cs._pad_to_axis_fn.cache_clear()
    pad_fn = cs._pad_to_axis_fn(win, 1)
    assert cs._pad_to_axis_fn(win, 1) is pad_fn
    rng = np.random.default_rng(3104)
    arr = jnp.asarray(rng.normal(size=(2, 6, 1, 4)))
    out = np.asarray(pad_fn(arr))
    assert out.shape == (2, 4, 1, 4)
    np.testing.assert_array_equal(out[:, :3], np.asarray(arr)[:, :3])
    np.testing.assert_array_equal(out[:, 3:], 0.0)

    assert pa._window_pick_program.cache_info().maxsize == 64
    assert pa._zeros_program.cache_info().maxsize == 64


# ---------------------------------------------------------------------------
# 6. P2 #17: ppm_sigma unified +/- and dynamic b_lo window helpers
# ---------------------------------------------------------------------------


def test_w31c_ppm_sigma_unified_binop_and_dynamic_window_helpers():
    """ppm_sigma _residue_program, _on_shell_binop_fn, _window_rotation_fn, _window_block_fn compile once."""
    from common.collectives import device_put_process_local_cached
    from gw import ppm_sigma as ps

    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(3105)

    # A) Unified _residue_program compiles ONCE for both +1.0 ("cond") and -1.0 ("val")
    ps._residue_program.cache_clear()
    b_np = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    d_np = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    b_dev = jax.device_put(b_np, sh3)
    d_dev = jax.device_put(d_np, sh3)
    res_fn = ps._residue_program()
    r_plus = np.asarray(res_fn(b_dev, d_dev, device_put_process_local_cached(np.float64(1.0), rep)))
    r_minus = np.asarray(res_fn(b_dev, d_dev, device_put_process_local_cached(np.float64(-1.0), rep)))
    assert _count_jit_compiles(res_fn) == 1
    np.testing.assert_allclose(r_plus, b_np + d_np, atol=0.0)
    np.testing.assert_allclose(r_minus, b_np - d_np, atol=0.0)

    # B) Unified _on_shell_binop_fn compiles ONCE for both add (+1) and sub (-1)
    ps._on_shell_binop_fn.cache_clear()
    x_np = rng.normal(size=(2, 2, 4, 4)) + 1j * rng.normal(size=(2, 2, 4, 4))
    y_np = rng.normal(size=(2, 2, 4, 4)) + 1j * rng.normal(size=(2, 2, 4, 4))
    x_dev = jax.device_put(x_np, sh4)
    y_dev = jax.device_put(y_np, sh4)
    binop = ps._on_shell_binop_fn(mesh)
    got_add = np.asarray(binop(x_dev, y_dev, ps._on_shell_sign(mesh, sub=False)))
    got_sub = np.asarray(binop(x_dev, y_dev, ps._on_shell_sign(mesh, sub=True)))
    assert _count_jit_compiles(binop) == 1
    np.testing.assert_allclose(got_add, x_np + y_np, atol=0.0)
    np.testing.assert_allclose(got_sub, x_np - y_np, atol=0.0)

    # C) _window_rotation_fn & _window_rotation_nmu_fn compile ONCE across distinct b_lo values
    ps._window_rotation_fn.cache_clear()
    ps._window_rotation_nmu_fn.cache_clear()
    sh_nmu = NamedSharding(mesh, P(None, "x", None, "y"))
    sh_mun = NamedSharding(mesh, P(None, None, "x", "y"))
    nk, nb, ns, nmu, na = 2, 8, 1, 6, 2
    nmu_np = rng.normal(size=(nk, nb, ns, nmu)) + 1j * rng.normal(size=(nk, nb, ns, nmu))
    mun_np = rng.normal(size=(nk, ns, nmu, nb)) + 1j * rng.normal(size=(nk, ns, nmu, nb))
    nmu_dev = jax.device_put(nmu_np, sh_nmu)
    mun_dev = jax.device_put(mun_np, sh_mun)
    u_np = rng.normal(size=(nk, na, na)) + 1j * rng.normal(size=(nk, na, na))
    keep_np = np.ones((nb,), dtype=np.float64)
    keep_np[0] = 0.5

    for b_lo in (0, 2, 5):
        out_nmu, out_mun = ps._rotate_faces(nmu_dev, mun_dev, u_np, b_lo, keep_np)
        out_nmu1, out_mun1 = ps._rotate_faces(nmu_dev, None, u_np, b_lo, keep_np)
        assert out_mun1 is None
        ref_nmu = nmu_np * keep_np[None, :, None, None]
        ref_mun = mun_np * keep_np[None, None, None, :]
        ref_nmu[:, b_lo : b_lo + na] = np.einsum("kmsu,kmi->kisu", nmu_np[:, b_lo : b_lo + na], u_np)
        ref_mun[..., b_lo : b_lo + na] = np.einsum("ksum,kmi->ksui", mun_np[..., b_lo : b_lo + na], u_np)
        np.testing.assert_allclose(np.asarray(out_nmu), ref_nmu, atol=1e-13)
        np.testing.assert_allclose(np.asarray(out_mun), ref_mun, atol=1e-13)
        np.testing.assert_allclose(np.asarray(out_nmu1), ref_nmu, atol=1e-13)

    rot2 = ps._window_rotation_fn(na, sh_nmu, sh_mun, nmu_np.shape, mun_np.shape)
    rot1 = ps._window_rotation_nmu_fn(na, sh_nmu, nmu_np.shape)
    assert _count_jit_compiles(rot2) == 1
    assert _count_jit_compiles(rot1) == 1

    # D) _window_block_fn compiles ONCE across distinct b_lo values for 3D and 4D band-sharded inputs
    ps._window_block_fn.cache_clear()
    sig4_np = rng.normal(size=(2, 2, 8, 8)) + 1j * rng.normal(size=(2, 2, 8, 8))
    sig3_np = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
    sig4_dev = jax.device_put(sig4_np, sh4)
    sig3_dev = jax.device_put(sig3_np, sh3)
    blk4 = ps._window_block_fn(mesh, 3, 4)
    blk3 = ps._window_block_fn(mesh, 3, 3)
    for b_lo in (0, 2, 5):
        blo_dev = device_put_process_local_cached(np.int32(b_lo), rep)
        np.testing.assert_allclose(np.asarray(blk4(sig4_dev, blo_dev)), sig4_np[..., b_lo : b_lo + 3, b_lo : b_lo + 3], atol=0.0)
        np.testing.assert_allclose(np.asarray(blk3(sig3_dev, blo_dev)), sig3_np[..., b_lo : b_lo + 3, b_lo : b_lo + 3], atol=0.0)
    assert _count_jit_compiles(blk4) == 1
    assert _count_jit_compiles(blk3) == 1


# ---------------------------------------------------------------------------
# 7. P1 #12: collectives.py unmeshed stream cache, transpose_xy, _psum_kernel
# ---------------------------------------------------------------------------


def test_w31c_collectives_unmeshed_stream_transpose_xy_and_psum_key(monkeypatch):
    """stream_q_host_subtile_4d (mesh=None), transpose_xy (concrete vs traced), and _psum_kernel key."""
    from common import collectives as coll

    mesh = _mesh2x2()
    rng = np.random.default_rng(3106)

    # A) stream_q_host_subtile_4d with mesh=None uses bounded cached zeros & upd_4d JITs
    coll._get_unmeshed_stream_zeros_fn.cache_clear()
    coll._get_unmeshed_stream_upd_4d_fn.cache_clear()
    dev0 = jax.devices()[0]
    arr_np = rng.normal(size=(3, 6, 8)).astype(np.float64)
    arr_dev = jax.device_put(arr_np, dev0)
    spill = coll.spill_to_q_host(arr_dev, delete=False)

    from jax.sharding import SingleDeviceSharding

    # Force the chunked path on CPU even for a small array (so mesh=None zero_fn & upd_4d_fn run)
    sh_4d = SingleDeviceSharding(dev0)
    monkeypatch.setattr(coll, "_pinned_burst_cap", lambda: 64)
    monkeypatch.setattr(coll, "_is_cpu_devices", lambda _devs: False)
    out1 = np.asarray(coll.stream_q_host_subtile_4d(spill, 1, 4, 2, 4, sh_4d, consume=False))
    out2 = np.asarray(coll.stream_q_host_subtile_4d(spill, 0, 4, 0, 4, sh_4d, consume=False))
    np.testing.assert_array_equal(out1, arr_np[None, :, 1:5, 2:6])
    np.testing.assert_array_equal(out2, arr_np[None, :, 0:4, 0:4])
    assert coll._get_unmeshed_stream_zeros_fn.cache_info().hits >= 1
    assert coll._get_unmeshed_stream_upd_4d_fn.cache_info().hits >= 1
    assert coll._get_unmeshed_stream_zeros_fn.cache_info().maxsize == 32
    assert coll._get_unmeshed_stream_upd_4d_fn.cache_info().maxsize == 32

    # B) transpose_xy: concrete cached JIT (1 compile across calls) == traced shard_map inside outer @jax.jit
    coll._transpose_xy_jit.cache_clear()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    z1_np = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    z2_np = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    z1 = jax.device_put(z1_np, sh3)
    z2 = jax.device_put(z2_np, sh3)

    t1 = coll.transpose_xy(z1, mesh)
    fn_c = coll._transpose_xy_jit(3, mesh, False)
    c_after_1 = _count_jit_compiles(fn_c)
    t2 = coll.transpose_xy(z2, mesh)
    assert _count_jit_compiles(fn_c) == c_after_1

    traced_fn = jax.jit(lambda x: coll.transpose_xy(x, mesh), out_shardings=sh3)
    np.testing.assert_allclose(np.asarray(t1), np.swapaxes(z1_np, -1, -2), atol=0.0)
    np.testing.assert_allclose(np.asarray(t2), np.swapaxes(z2_np, -1, -2), atol=0.0)
    np.testing.assert_allclose(np.asarray(traced_fn(z1)), np.asarray(t1), atol=0.0)

    # bool_ dtype concrete vs traced parity
    m_np = rng.normal(size=(2, 4, 4)) > 0.0
    m_dev = jax.device_put(m_np, sh3)
    m_conc = np.asarray(coll.transpose_xy(m_dev, mesh))
    m_traced = np.asarray(jax.jit(lambda x: coll.transpose_xy(x, mesh), out_shardings=sh3)(m_dev))
    np.testing.assert_array_equal(m_conc, np.swapaxes(m_np, -1, -2))
    np.testing.assert_array_equal(m_traced, m_conc)

    # C) _psum_kernel keys by _stream_mesh_key(mesh) (no raw id(mesh)) and produces exact sums!
    coll._PSUM_KERNELS.clear()
    mesh_a = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    k_a = coll._psum_kernel(2, mesh_a)
    k_b = coll._psum_kernel(2, mesh_a)
    assert k_a is k_b
    assert list(coll._PSUM_KERNELS.keys()) == [(2, coll._stream_mesh_key(mesh_a))]
    coll_src = (REPO_ROOT / "src/common/collectives.py").read_text(encoding="utf-8")
    assert "(int(ndim), id(mesh))" not in coll_src
