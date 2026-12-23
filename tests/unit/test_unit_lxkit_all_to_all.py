"""Unit tests for canonical ``lxkit.all_to_all`` (2D factoring + ROCm ppermute-ring).

Runs cleanly on the default 4-device CPU host mesh set by ``lxkit.testing``
(never silently skipping under plain ``pytest``), plus ``AbstractMesh`` jaxpr
inspection up to ``64x64`` (``P = 4096``):
1. Bit-exact equality vs ``jax.lax.all_to_all`` across all 36 tiled ``(axes, s, c)``
   combinations on ``(2, 2)`` (and asymmetric ``(1, 4)`` / ``(4, 1)``), both
   ``_force_ring=True`` and 2D-factored native ``_force_ring=False``.
2. Bit-exact equality for ``tiled=False`` across ALL 9 ``(s, c)`` pairs (both
   ``c < s``, ``c == s``, and ``c > s``) for 1D and 2D axes.
3. Edge cases: pytrees, ``p = 1`` single-device mesh, degenerate ``(1, 4)`` /
   ``(4, 1)`` 2D meshes, negative axes, out-of-bounds axis ``ValueError``,
   ``axis_index_groups`` passthrough, and ``check_vma=True``.
4. Dispatch policy via ``AbstractMesh`` jaxpr inspection across ``(1, 8)``,
   ``(2, 8)`` (rectangular ROCm), ``(4, 4)``, ``(8, 8)``, ``(16, 16)``, and
   ``(64, 64)`` (also verifying ``lax.rem`` eliminates ``jit[remainder]`` bloat).
5. Subprocess stdlib-only import isolation check.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
    ).strip()

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

import lxkit
from lxkit import collectives as lx_coll


def _mesh_2d(px: int, py: int) -> Mesh:
    devs = jax.devices()
    assert len(devs) >= px * py, f"need {px * py} CPU devices, got {len(devs)}"
    return Mesh(np.array(devs[: px * py]).reshape(px, py), ("x", "y"))


def test_tiled_bit_exact_all_axes_and_dims():
    """All 36 (axes, split_axis, concat_axis) combos are bit-exact with lax.all_to_all."""
    mesh = _mesh_2d(2, 2)
    rng = np.random.default_rng(1234)
    base = (
        rng.standard_normal((2, 2, 8, 12, 16))
        + 1j * rng.standard_normal((2, 2, 8, 12, 16))
    ).astype(np.complex128)
    spec = P("x", "y", None, None, None)
    arr = jax.device_put(base, NamedSharding(mesh, spec))

    # Bundle all 36 (axes, s, c) comparisons inside ONE shard_map compile per mode!
    combos = [(axes, s, c) for axes in (("x", "y"), ("y", "x"), "x", "y") for s in range(3) for c in range(3)]

    def _run_all(mode: str):
        def _body(a):
            a0 = a[0, 0]
            outs = []
            for axes, s, c in combos:
                if mode == "ref":
                    r = jax.lax.all_to_all(a0, axes, split_axis=s, concat_axis=c, tiled=True)
                elif mode == "ring":
                    r = lxkit.all_to_all(
                        a0, axes, split_axis=s, concat_axis=c, tiled=True,
                        _factor_min_p=4, _force_ring=True,
                    )
                else:
                    r = lxkit.all_to_all(
                        a0, axes, split_axis=s, concat_axis=c, tiled=True,
                        _factor_min_p=4, _force_ring=False,
                    )
                outs.append(r[None, None])
            return tuple(outs)

        out_specs = tuple(spec for _ in combos)
        return shard_map(_body, mesh=mesh, in_specs=spec, out_specs=out_specs, check_vma=False)(arr)

    refs = _run_all("ref")
    rings = _run_all("ring")
    f2ds = _run_all("2d_native")
    for (axes, s, c), r_arr, t_ring, t_2d in zip(combos, refs, rings, f2ds):
        r_np, tr_np, t2_np = np.asarray(r_arr), np.asarray(t_ring), np.asarray(t_2d)
        assert r_np.shape == tr_np.shape and np.array_equal(r_np, tr_np), f"ring mismatch {axes} {s}->{c}"
        assert r_np.shape == t2_np.shape and np.array_equal(r_np, t2_np), f"2d mismatch {axes} {s}->{c}"


def test_untiled_bit_exact_all_split_concat_pairs():
    """tiled=False matches jax.lax.all_to_all bit-exactly across all 9 (s, c) pairs."""
    mesh = _mesh_2d(2, 2)
    rng = np.random.default_rng(77)
    spec = P("x", "y", None, None, None)

    for axes, p_sz in ((("x", "y"), 4), (("y", "x"), 4), ("x", 2), ("y", 2)):
        for s in range(3):
            shape = [3, 5, 7]
            shape[s] = p_sz
            base = (
                rng.standard_normal((2, 2, *shape))
                + 1j * rng.standard_normal((2, 2, *shape))
            ).astype(np.complex128)
            arr = jax.device_put(base, NamedSharding(mesh, spec))
            out_specs = (spec, spec, spec)

            def _ref(a):
                a0 = a[0, 0]
                return tuple(
                    jax.lax.all_to_all(a0, axes, split_axis=s, concat_axis=c, tiled=False)[None, None]
                    for c in range(3)
                )

            def _tst(a):
                a0 = a[0, 0]
                return tuple(
                    lxkit.all_to_all(
                        a0, axes, split_axis=s, concat_axis=c, tiled=False,
                        _factor_min_p=4, _force_ring=True,
                    )[None, None]
                    for c in range(3)
                )

            refs = shard_map(_ref, mesh=mesh, in_specs=spec, out_specs=out_specs, check_vma=False)(arr)
            tsts = shard_map(_tst, mesh=mesh, in_specs=spec, out_specs=out_specs, check_vma=False)(arr)
            for c, (r_a, t_a) in enumerate(zip(refs, tsts)):
                assert np.asarray(r_a).shape == np.asarray(t_a).shape
                assert np.array_equal(np.asarray(r_a), np.asarray(t_a)), f"tiled=False mismatch {axes} {s}->{c}"


def test_edge_cases_pytree_degenerate_mesh_vma_bounds_and_groups():
    """Verify pytrees, (1, 4)/(4, 1) meshes, p=1, check_vma=True, bounds errors, and groups."""
    mesh = _mesh_2d(2, 2)
    rng = np.random.default_rng(99)
    spec = P("x", "y", None, None)

    # 1. Pytree support + check_vma=True
    a0 = jax.device_put(rng.standard_normal((2, 2, 4, 8)), NamedSharding(mesh, spec))
    a1 = jax.device_put(rng.standard_normal((2, 2, 8, 4)), NamedSharding(mesh, spec))
    ref_t = shard_map(
        lambda x, y: jax.lax.all_to_all((x[0, 0], y[0, 0]), ("x", "y"), 0, 1, tiled=True),
        mesh=mesh, in_specs=(spec, spec), out_specs=(P("x", "y"), P("x", "y")), check_vma=True,
    )
    tst_t = shard_map(
        lambda x, y: lxkit.all_to_all(
            (x[0, 0], y[0, 0]), ("x", "y"), 0, 1, tiled=True, _factor_min_p=4, _force_ring=True
        ),
        mesh=mesh, in_specs=(spec, spec), out_specs=(P("x", "y"), P("x", "y")), check_vma=True,
    )
    r0, r1 = ref_t(a0, a1)
    t0, t1 = tst_t(a0, a1)
    assert np.array_equal(np.asarray(r0), np.asarray(t0))
    assert np.array_equal(np.asarray(r1), np.asarray(t1))

    # 2. Degenerate (1, 4) and (4, 1) 2D meshes with ("x", "y") and negative axes
    for px, py in ((1, 4), (4, 1)):
        m_deg = _mesh_2d(px, py)
        arr = jax.device_put(rng.standard_normal((px, py, 8, 12)), NamedSharding(m_deg, spec))
        r_deg = np.asarray(shard_map(
            lambda x: jax.lax.all_to_all(x[0, 0], ("x", "y"), -2, -1, tiled=True)[None, None],
            mesh=m_deg, in_specs=spec, out_specs=spec, check_vma=True,
        )(arr))
        t_deg = np.asarray(shard_map(
            lambda x: lxkit.all_to_all(
                x[0, 0], ("x", "y"), -2, -1, tiled=True, _factor_min_p=4, _force_ring=True
            )[None, None],
            mesh=m_deg, in_specs=spec, out_specs=spec, check_vma=True,
        )(arr))
        assert np.array_equal(r_deg, t_deg)

    # 3. p=1 single-device mesh
    m1 = _mesh_2d(1, 1)
    arr1 = jax.device_put(rng.standard_normal((1, 1, 6, 4)), NamedSharding(m1, spec))
    t1_out = np.asarray(shard_map(
        lambda x: lxkit.all_to_all(
            x[0, 0], ("x", "y"), 0, 1, tiled=True, _factor_min_p=1, _force_ring=True
        )[None, None],
        mesh=m1, in_specs=spec, out_specs=spec, check_vma=True,
    )(arr1))
    assert np.array_equal(np.asarray(arr1), t1_out)

    # 4. axis_index_groups passthrough on (1, 4) mesh
    m14 = _mesh_2d(1, 4)
    arr_g = jax.device_put(rng.standard_normal((1, 4, 8, 4)), NamedSharding(m14, spec))
    groups = [[0, 1], [2, 3]]
    r_g = np.asarray(shard_map(
        lambda x: jax.lax.all_to_all(x[0, 0], "y", 0, 1, axis_index_groups=groups, tiled=True)[None, None],
        mesh=m14, in_specs=spec, out_specs=spec, check_vma=False,
    )(arr_g))
    t_g = np.asarray(shard_map(
        lambda x: lxkit.all_to_all(
            x[0, 0], "y", 0, 1, axis_index_groups=groups, tiled=True, _force_ring=True
        )[None, None],
        mesh=m14, in_specs=spec, out_specs=spec, check_vma=False,
    )(arr_g))
    assert np.array_equal(r_g, t_g)

    # 5. Out-of-bounds split_axis / concat_axis raises ValueError (no silent modulo wrap)
    with pytest.raises(ValueError, match="out of bounds"):
        shard_map(
            lambda x: lxkit.all_to_all(
                x[0, 0], "x", split_axis=2, concat_axis=0, tiled=True, _force_ring=True
            )[None, None],
            mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False,
        )(a0)


def test_jaxpr_lowering_policy_rocm_vs_cuda_up_to_p4096(monkeypatch):
    """Verify jaxpr lowering policy across 4x4, 2x8, 8x8, 16x16, and 64x64 via AbstractMesh."""
    spec = P("x", "y", None, None)

    def _prims(fn, px: int, py: int, s_dim: int = 64):
        amesh = AbstractMesh((px, py), ("x", "y"))
        aval = jax.ShapeDtypeStruct(
            (px, py, s_dim, 4), jnp.float64, sharding=NamedSharding(amesh, spec)
        )
        jaxpr = jax.make_jaxpr(
            shard_map(fn, mesh=amesh, in_specs=spec, out_specs=spec, check_vma=False)
        )(aval)
        names = []

        def _walk(jpr):
            for eq in jpr.eqns:
                names.append(eq.primitive.name)
                for p in eq.params.values():
                    if hasattr(p, "eqns"):
                        _walk(p)
                    elif hasattr(p, "jaxpr"):
                        _walk(p.jaxpr)

        _walk(jaxpr.jaxpr)
        return names

    # 1. ROCm 1D p=8 (>= 6): 7 ppermutes, 0 all_to_all, 0 jit[remainder] sub-calls!
    monkeypatch.setattr(lx_coll, "_is_rocm_vendor", lambda: True)
    prims_rocm_1d = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], "y", split_axis=0, concat_axis=1, tiled=True)[None, None],
        1, 8,
    )
    assert prims_rocm_1d.count("ppermute") == 7
    assert prims_rocm_1d.count("all_to_all") == 0
    assert prims_rocm_1d.count("pjit") == 0, "lax.rem must avoid jit[remainder] bloat"

    # 2. ROCm 4x4 (P=16, max=4 < 6): stays fast native all_to_all
    prims_rocm_4x4 = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], ("x", "y"), split_axis=0, concat_axis=1, tiled=True)[None, None],
        4, 4,
    )
    assert prims_rocm_4x4.count("all_to_all") == 1
    assert prims_rocm_4x4.count("ppermute") == 0

    # 3. ROCm rectangular 2x8 (P=16, max=8 >= 6): factors 2D -> 1 native 'x' + 7 ring 'y'!
    prims_rocm_2x8 = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], ("x", "y"), split_axis=0, concat_axis=1, tiled=True)[None, None],
        2, 8,
    )
    assert prims_rocm_2x8.count("all_to_all") == 1
    assert prims_rocm_2x8.count("ppermute") == 7

    # 4. ROCm 16x16 (P=256) and 64x64 (P=4096): 30 and 126 ppermutes, 0 all_to_all!
    prims_rocm_16 = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], ("x", "y"), split_axis=0, concat_axis=1, tiled=True)[None, None],
        16, 16, s_dim=256,
    )
    assert prims_rocm_16.count("ppermute") == 30
    assert prims_rocm_16.count("all_to_all") == 0

    prims_rocm_64 = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], ("x", "y"), split_axis=0, concat_axis=1, tiled=True)[None, None],
        64, 64, s_dim=4096,
    )
    assert prims_rocm_64.count("ppermute") == 126
    assert prims_rocm_64.count("all_to_all") == 0
    assert prims_rocm_64.count("pjit") == 0

    # 5. CUDA 1D p=16: native all_to_all (0 ppermute); CUDA 2D 8x8 (P=64): 2 native 1D all_to_all!
    monkeypatch.setattr(lx_coll, "_is_rocm_vendor", lambda: False)
    prims_cuda_1d = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], "y", split_axis=0, concat_axis=1, tiled=True)[None, None],
        1, 16,
    )
    assert prims_cuda_1d.count("all_to_all") == 1
    assert prims_cuda_1d.count("ppermute") == 0

    prims_cuda_8x8 = _prims(
        lambda a: lxkit.all_to_all(a[0, 0], ("x", "y"), split_axis=0, concat_axis=1, tiled=True)[None, None],
        8, 8,
    )
    assert prims_cuda_8x8.count("all_to_all") == 2
    assert prims_cuda_8x8.count("ppermute") == 0


def test_lxkit_import_stays_stdlib_only_after_adding_all_to_all():
    """Importing lxkit and inspecting lxkit.all_to_all must never import jax."""
    repo = Path(__file__).resolve().parents[2]
    code = (
        "import sys, lxkit\n"
        "fn = lxkit.all_to_all\n"
        "assert callable(fn)\n"
        "assert 'jax' not in sys.modules, 'import lxkit.all_to_all pulled in jax!'\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "services" / "lxkit" / "src")
    subprocess.check_call([sys.executable, "-c", code], env=env)
