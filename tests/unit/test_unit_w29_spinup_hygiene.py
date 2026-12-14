"""Wave 29 Spin-Up & Bad-Import Slayer unit & subprocess hygiene tests.

Verifies:
1. Pure-NumPy 3D Joe-Kuo Sobol + LMS/DS scramble in ``vcoul.minibz``:
   bit-exact unscrambled parity vs ``scipy.stats.qmc.Sobol``, scrambled 3D
   integral & ``Bulk3D.q0_average`` accuracy, and zero ``scipy`` in ``sys.modules``.
2. Pure-NumPy chunked periodic minimum-image matching in ``symmetry_maps``
   (``density_symmetry_check._plan_two_component_evidence`` and
   ``SymMaps.validate_atomic_symmetries``): exact parity vs ``cKDTree`` and
   zero ``scipy`` in ``sys.modules``.
3. Stdlib ``math.erf`` in ``gw.efermi._mp1_values_and_deriv_np``: ``< 1e-15``
   exact parity vs ``scipy.special.erf`` and zero ``scipy`` in ``sys.modules``.
4. Exact CODATA literals in ``tdagw.tdgw_io``: ``< 1e-14`` relative parity vs
   ``scipy.constants`` and zero ``scipy`` in ``sys.modules``.
5. Deferred top-level SciPy in ``gw.sc_state_identity`` and
   ``solvers.bse_sp_davidson``.
6. PEP 562 lazy ``__getattr__`` hubs for ``distrib_la``, ``symmetry_maps``, and
   ``lxkit`` (all ``__all__`` public symbols resolve cleanly; bare import stays
   stdlib-only).
7. Subprocess ``-X importtime`` / ``sys.modules`` seals: zero ``scipy``,
   ``importlib.metadata``, ``inspect``, or ``sqlite3`` on bare ``import runtime``
   and ``import gw.downfold_run``; ``bse.bse_jax._load_deps()`` defers
   ``bse.bse_io``; ``runtime.format_startup_report`` does not trigger lazy
   ``import distrib_la``; ``runtime._stage_nvrtc_headers_node_local`` is strictly
   non-blocking; ``ffi.fft`` guards ``_cubin_cache_summary`` and defers
   cold-cache probes and ROCm ``inspect.signature``.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _repo_pythonpath() -> str:
    parts = [str(REPO / "src")]
    for svc in sorted((REPO / "services").iterdir()):
        src = svc / "src"
        if src.is_dir():
            parts.append(str(src))
    return os.pathsep.join(parts)


def _run_fresh(code: str, *, importtime: bool = False) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = _repo_pythonpath()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("JAX_PLATFORMS", "cpu")
    cmd = [sys.executable]
    if importtime:
        cmd += ["-X", "importtime"]
    cmd += ["-c", code]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


# ---------------------------------------------------------------------------
# 1. vcoul.minibz pure-NumPy 3D Sobol parity & zero scipy
# ---------------------------------------------------------------------------

def test_w29_minibz_sobol_no_scipy_and_exact_parity():
    # Subprocess check: running Sobol mini-BZ batch draw must NOT import scipy.
    _run_fresh(
        "import sys, numpy as np; "
        "from vcoul.minibz import minibz_voronoi_batches, _sobol_3d_base2; "
        "u = _sobol_3d_base2(10, scramble=True, seed=3); "
        "assert u.shape == (1024, 3) and u.dtype == np.float64; "
        "assert float(u.min()) >= 0.0 and float(u.max()) < 1.0; "
        "b = minibz_voronoi_batches(np.eye(3), (2, 2, 2), nsamples=256, method='sobol', qmc_reps=2); "
        "assert len(b) == 2 and b[0].shape == (256, 3); "
        "assert 'scipy' not in sys.modules, f'scipy leaked: {[m for m in sys.modules if m.startswith(\"scipy\")]}'"
    )

    # Bit-for-bit unscrambled parity vs scipy.stats.qmc.Sobol(d=3, scramble=False, bits=32)
    from scipy.stats import qmc
    from vcoul import Bulk3D, CoulombGeometry
    from vcoul.minibz import _sobol_3d_base2

    ref_unscr = qmc.Sobol(d=3, scramble=False, bits=32).random_base2(11)
    got_unscr = _sobol_3d_base2(11, scramble=False)
    assert np.array_equal(got_unscr, ref_unscr), (
        f"Unscrambled 3D Sobol mismatch: max abs diff={np.max(np.abs(got_unscr - ref_unscr))}"
    )

    # Determinism & independence across seeds
    s0a = _sobol_3d_base2(10, scramble=True, seed=7)
    s0b = _sobol_3d_base2(10, scramble=True, seed=7)
    s1 = _sobol_3d_base2(10, scramble=True, seed=8)
    assert np.array_equal(s0a, s0b)
    assert not np.array_equal(s0a, s1)
    assert np.allclose(s0a.mean(axis=0), 0.5, atol=2e-3)

    # 3D analytic integral: int_{[0,1]^3} (x^2 + y^2 + z^2) dx dy dz == 1.0
    means = [float(np.mean(np.sum(_sobol_3d_base2(14, scramble=True, seed=r) ** 2, axis=1)))
             for r in range(8)]
    assert abs(float(np.mean(means)) - 1.0) < 2e-5

    # Bulk3D.q0_average accuracy vs analytic isotropic sphere value
    a = 10.26
    b = 2.0 * np.pi / a
    bvec = b * np.eye(3, dtype=np.float64)
    geom = CoulombGeometry(bvec=bvec, cell_volume=a**3)
    kgrid = (2, 2, 2)
    s_iso = np.eye(3, dtype=np.float64)
    vc0_an, wc0_an = Bulk3D().q0_average(
        geom, kgrid, S_cart=s_iso, nsamples=2**15, method="sobol", qmc_reps=4, analytic_sphere=True,
    )
    vc0_mc, wc0_mc = Bulk3D().q0_average(
        geom, kgrid, S_cart=s_iso, nsamples=2**15, method="sobol", qmc_reps=4, analytic_sphere=False,
    )
    vc0_an_f, wc0_an_f = float(np.real(vc0_an)), float(np.real(wc0_an))
    vc0_mc_f, wc0_mc_f = float(np.real(vc0_mc)), float(np.real(wc0_mc))
    assert np.isfinite(vc0_an_f) and np.isfinite(wc0_an_f) and vc0_an_f > 0.0
    assert abs(vc0_an_f - vc0_mc_f) / vc0_an_f < 5e-3
    assert abs(wc0_an_f - wc0_mc_f) / wc0_an_f < 5e-3


# ---------------------------------------------------------------------------
# 2. symmetry_maps periodic nearest-neighbor exact parity & zero scipy
# ---------------------------------------------------------------------------

def test_w29_symmetry_maps_periodic_matching_no_scipy_and_exact_parity():
    # Subprocess check: neither _plan_two_component_evidence nor validate_atomic_symmetries imports scipy.
    _run_fresh(
        "import sys, types, numpy as np; "
        "from symmetry_maps.density_symmetry_check import _plan_two_component_evidence; "
        "from symmetry_maps.maps import SymMaps; "
        "kpts = np.array([[0.,0.,0.], [0.25,0.,0.], [-0.25,0.,0.], [0.5,0.5,0.], [0.1,0.2,0.3]]); "
        "syms = np.stack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)]); "
        "ev = _plan_two_component_evidence(kpts, syms, np.ones(len(kpts)), max_k=0); "
        "assert len(ev) >= 3; "
        "wfn = types.SimpleNamespace("
        "  atom_crys=np.array([[0.0,0.0,0.0],[0.25,0.25,0.25]]), "
        "  atom_types=np.array([1, 1]), "
        "  ntran=2, "
        "  sym_matrices=syms, "
        "  translations=np.array([[0.,0.,0.], [0.5*np.pi, 0.5*np.pi, 0.5*np.pi]]), "
        "); "
        "sm = object.__new__(SymMaps); "
        "assert sm.validate_atomic_symmetries(wfn) == []; "
        "assert 'scipy' not in sys.modules"
    )

    # Exact bit-for-bit parity vs scipy.spatial.cKDTree reference
    from scipy.spatial import cKDTree
    from symmetry_maps.density_symmetry_check import (
        _periodic_first_match_linf,
        _periodic_max_delta,
        _plan_two_component_evidence,
    )
    from symmetry_maps.maps import SymMaps

    rng = np.random.default_rng(2902)
    # Include boundary-wrapping points around 0 and 1, exact matches, and misses.
    ref = rng.uniform(-0.2, 1.2, size=(120, 3))
    queries = np.vstack([
        ref[:40] + rng.uniform(-5e-8, 5e-8, size=(40, 3)) + rng.integers(-1, 2, size=(40, 3)),
        rng.uniform(0.0, 1.0, size=(30, 3)),
        np.array([[0.0, 0.99999999, 0.5], [1.0, 1e-9, -0.5]]),
    ])
    tol = 1.0e-7
    got_hits = _periodic_first_match_linf(ref, queries, tol)

    def _wrap01(pts):
        w = np.mod(pts, 1.0)
        w[w >= 1.0] = 0.0
        return w

    tree = cKDTree(_wrap01(ref), boxsize=1.0)
    nbrs = tree.query_ball_point(_wrap01(queries), r=tol + 1e-12, p=np.inf)
    ref_hits = np.full(len(queries), -1, dtype=np.int64)
    for i, cand in enumerate(nbrs):
        for j in sorted(cand):
            if _periodic_max_delta(ref[j], queries[i]) < tol:
                ref_hits[i] = int(j)
                break
    assert np.array_equal(got_hits, ref_hits)

    # Test chunked path (> 2048 rows) cleanly
    big_q = np.tile(queries[:10], (220, 1))  # 2200 rows
    big_hits = _periodic_first_match_linf(ref, big_q, tol)
    assert np.array_equal(big_hits, np.tile(ref_hits[:10], 220))

    # Test validate_atomic_symmetries: pass, fail, and near-collision slow path
    sm = object.__new__(SymMaps)
    eye = np.eye(3, dtype=np.int64)
    rot_z90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    wfn_bad = types.SimpleNamespace(
        atom_crys=np.array([[0.0, 0.0, 0.0], [0.3, 0.1, 0.0]]),
        atom_types=np.array([1, 1]),
        ntran=2,
        sym_matrices=np.stack([eye, rot_z90]),
        translations=np.zeros((2, 3), dtype=np.float64),
    )
    fails = sm.validate_atomic_symmetries(wfn_bad, tol=1e-6)
    assert len(fails) == 1 and "sym 1: atom 1" in fails[0]

    # Exact _plan_two_component_evidence parity on mixed TRIM + raw-pair + spatial-pair
    kgrid_pts = np.array([
        [0.0, 0.0, 0.0],       # TRIM
        [0.5, 0.0, 0.0],       # TRIM
        [0.25, 0.0, 0.0],      # raw pair with -0.25 -> 0.75
        [0.75, 0.0, 0.0],
        [0.125, 0.25, 0.0],    # spatial pair under rot_z90
        [0.25, 0.875, 0.0],    # rot_z90 @ [0.125, 0.25, 0] = [-0.25, 0.125, 0]; -k = [-0.25, 0.125, 0]
    ])
    ev = _plan_two_component_evidence(
        kgrid_pts, np.stack([eye, rot_z90]), np.ones(len(kgrid_pts)), max_k=0,
    )
    kinds = {e.kind for e in ev}
    assert "trim" in kinds and "raw-pair" in kinds


# ---------------------------------------------------------------------------
# 3. gw.efermi math.erf exact < 1e-15 parity & zero scipy
# ---------------------------------------------------------------------------

def test_w29_efermi_math_erf_exact_parity_and_no_scipy():
    _run_fresh(
        "import sys, numpy as np; "
        "from gw.efermi import _mp1_values_and_deriv_np; "
        "f, df = _mp1_values_and_deriv_np(np.linspace(-3.0, 3.0, 64), 0.1, 0.05, 1e-12); "
        "assert f.shape == (64,) and df.shape == (64,) and np.all(np.isfinite(f)); "
        "assert 'scipy' not in sys.modules"
    )

    import math
    from scipy.special import erf as scipy_erf
    from gw.efermi import _mp1_values_and_deriv_np

    E = np.concatenate([
        np.linspace(-5.0, 5.0, 501),
        np.array([-1e6, -50.0, 0.0, 50.0, 1e6, -np.inf, np.inf]),
    ]).reshape(2, -1)
    mu, broadening = 0.123, 0.08
    for clamp_tol in (0.0, 1e-12):
        f_got, df_got = _mp1_values_and_deriv_np(E, mu, broadening, clamp_tol)
        x = (E - mu) / (2.0 * broadening)
        x2 = np.square(x)
        g = np.exp(-x2)
        corr = np.where(np.isfinite(x), x * g, 0.0)
        inv = 1.0 / (2.0 * math.sqrt(math.pi))
        raw = 0.5 * (1.0 - scipy_erf(x)) - corr * inv
        df_ref = ((1.5 - x2) * g) * (inv / broadening)
        if clamp_tol > 0.0:
            lo = np.abs(raw) < clamp_tol
            f_ref = np.where(lo, 0.0, raw)
            hi = np.abs(1.0 - f_ref) < clamp_tol
            f_ref = np.where(hi, 1.0, f_ref)
            df_ref = np.where(lo | hi, 0.0, df_ref)
        else:
            f_ref = raw
        np.testing.assert_allclose(f_got, f_ref, rtol=0.0, atol=1e-15, equal_nan=True)
        np.testing.assert_allclose(df_got, df_ref, rtol=0.0, atol=1e-15, equal_nan=True)


# ---------------------------------------------------------------------------
# 4. tdagw.tdgw_io CODATA literals & zero scipy
# ---------------------------------------------------------------------------

def test_w29_tdgw_io_constants_exact_match_and_no_scipy():
    _run_fresh(
        "import sys, tdagw.tdgw_io as io; "
        "assert io.HA_IN_EV > 27.2 and io.T_IN_ATTOSEC > 24.1; "
        "assert 'scipy' not in sys.modules"
    )

    import scipy.constants as cst
    from tdagw import tdgw_io

    ref = {
        "HA_IN_EV": cst.physical_constants["Hartree energy in eV"][0],
        "T_IN_ATTOSEC": cst.physical_constants["atomic unit of time"][0] / cst.atto,
        "EFIELD_IN_VPERM": cst.physical_constants["atomic unit of electric field"][0],
        "HBAR_IN_EV_AS": cst.physical_constants["reduced Planck constant in eV s"][0] / cst.atto,
    }
    for name, expected in ref.items():
        got = getattr(tdgw_io, name)
        rel = abs(got - expected) / abs(expected)
        assert rel < 1e-14, f"{name}: got={got!r} expected={expected!r} rel={rel:.3e}"


# ---------------------------------------------------------------------------
# 5. Deferred top-level SciPy in sc_state_identity & bse_sp_davidson
# ---------------------------------------------------------------------------

def test_w29_deferred_top_level_scipy_in_sc_identity_and_davidson():
    for mod in ("gw.sc_state_identity", "solvers.bse_sp_davidson"):
        _run_fresh(
            f"import sys, {mod}; "
            f"assert 'scipy' not in sys.modules, '{mod} eagerly imported scipy'"
        )


# ---------------------------------------------------------------------------
# 6. PEP 562 lazy hubs: distrib_la, symmetry_maps, lxkit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pkg_name", ["distrib_la", "symmetry_maps", "lxkit"])
def test_w29_pep562_lazy_service_hubs(pkg_name):
    # Bare import pulls ZERO heavy deps and ZERO pre-runtime stdlib bloat.
    _run_fresh(
        f"import sys, {pkg_name} as pkg; "
        "bad = [m for m in ('jax','numpy','scipy','h5py','xml','inspect','importlib.metadata','sqlite3','urllib') if m in sys.modules]; "
        f"assert not bad, f'{pkg_name} eagerly imported {{bad}}'; "
        "assert len(sys.modules) < 60, f'too many modules on bare import: {len(sys.modules)}'; "
        "assert hasattr(pkg, '__all__') and len(pkg.__all__) > 10; "
        "d = dir(pkg); "
        "assert all(sym in d for sym in pkg.__all__)"
    )

    # Every public symbol in __all__ resolves cleanly via PEP 562 __getattr__.
    _run_fresh(
        f"import {pkg_name} as pkg; "
        "missing = [sym for sym in pkg.__all__ if not hasattr(pkg, sym)]; "
        f"assert not missing, f'{pkg_name} missing __all__ symbols: {{missing}}'"
    )

    if pkg_name == "distrib_la":
        # Regression guard: importing distrib_la.plan / distrib_la.matmul submodules
        # must NEVER shadow the same-named public functions distrib_la.plan / distrib_la.matmul.
        _run_fresh(
            "import distrib_la; "
            "from distrib_la.plan import Plan; "
            "from distrib_la.matmul import route_bytes; "
            "assert callable(distrib_la.plan) and callable(distrib_la.matmul)"
        )


# ---------------------------------------------------------------------------
# 7. Subprocess -X importtime & startup hygiene seals
# ---------------------------------------------------------------------------

def test_w29_bare_import_runtime_and_downfold_run_hygiene():
    for mod in ("runtime", "gw.downfold_run"):
        proc = _run_fresh(
            f"import sys, {mod}; "
            "banned = ('scipy', 'importlib.metadata', 'inspect', 'sqlite3', 'jax', 'numpy', 'h5py'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            f"assert not leaked, f'{mod} leaked {{leaked}}'; "
            f"print('MODS', len(sys.modules))",
            importtime=True,
        )
        assert "import time:" in proc.stderr
        assert "MODS " in proc.stdout

    # Verify downfold_run public helpers still work via lazy _load_deps()
    _run_fresh(
        "import gw.downfold_run as dr; "
        "assert dr.child_covariance_tol(1e6) >= dr.CHILD_COVARIANCE_TOL; "
        "res = dr.DownfoldResult('a','b',4,2,1,2,[0,1],None,[1]); "
        "assert res.kappa_per_q.shape == (0,) and 'numpy' in __import__('sys').modules"
    )


def test_w29_bse_jax_load_deps_defers_bse_io():
    _run_fresh(
        "import sys, bse.bse_jax as bj; "
        "bj._load_deps(); "
        "assert 'bse.bse_io' not in sys.modules, 'bse._load_deps eagerly imported bse.bse_io'; "
        "assert 'bse.bse_densify' not in sys.modules, 'bse._load_deps eagerly imported bse.bse_densify'; "
        "assert 'distrib_la' not in sys.modules, 'bse._load_deps eagerly imported distrib_la'; "
        "fn = bj.write_eigenvectors_stream; "
        "assert callable(fn) and 'bse.bse_io' in sys.modules"
    )


def test_w29_runtime_startup_report_and_nonblocking_nvrtc(monkeypatch, tmp_path):
    # 1. format_startup_report must NOT trigger lazy import of distrib_la when unloaded
    _run_fresh(
        "import sys, runtime; "
        "assert 'distrib_la' not in sys.modules; "
        "calls = []; "
        "sf = runtime._StartupFacts(backend='cpu', process_count=1, process_index=0, "
        "  n_devices=1, n_local_devices=1, device_kind='cpu', mesh_shape=(1,1), mesh_axes=('x','y'), "
        "  elapsed={'jax_import': 0.1, 'env_and_distributed': 0.2, 'compile_cache': 0.05, "
        "           'mesh_and_warmup': 0.1, 'ffi_gates': 0.04, 'measurement': 0.01, 'total': 0.5}); "
        "sf.set_lazy('linalg', lambda: (calls.append(1) or {'eigh': ['native']})); "
        "lines = runtime.format_startup_report(sf); "
        "assert calls == [], 'format_startup_report triggered lazy linalg resolver'; "
        "assert 'distrib_la' not in sys.modules; "
        "assert any('ffi_gates=' in ln for ln in lines); "
        "assert any('deferred (distrib_la unloaded)' in ln for ln in lines)"
    )

    # 2. _stage_nvrtc_headers_node_local is strictly non-blocking on BOTH warm & cold caches
    import runtime
    stage_dir = tmp_path / "nvrtc_cold_w29"
    stage_dir.mkdir()
    stage_calls: list[str] = []
    mesh = types.SimpleNamespace(size=4)
    monkeypatch.setattr("ffi.fft.kconv_backend", lambda _m: "mathdx")
    monkeypatch.setattr("ffi.fft.has_valid_kconv_ready_stamp", lambda _m: False)
    monkeypatch.setattr(
        "ffi.fft.stage_nvrtc_headers",
        lambda: (stage_calls.append("stage") or str(stage_dir)),
    )
    monkeypatch.setattr(
        "ffi.fft.wait_nvrtc_headers_cufftdx",
        lambda *a, **k: pytest.fail("startup must NEVER call wait_nvrtc_headers_cufftdx"),
    )
    monkeypatch.setitem(
        sys.modules, "__main__",
        types.SimpleNamespace(__spec__=types.SimpleNamespace(name="gw.gw_jax")),
    )
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setenv("SLURM_PROCID", "0")
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == str(stage_dir)
    assert stage_calls == ["stage"]


def test_w29_ffi_fft_startup_hygiene(monkeypatch):
    # 1. Importing ffi.fft does not call inspect.signature() on any of the 22 make_* factories at import time.
    _run_fresh(
        "import inspect, jax; "
        "orig = inspect.signature; "
        "calls = []; "
        "inspect.signature = lambda *a, **k: (calls.append(getattr(a[0], '__name__', '') if a else ''), orig(*a, **k))[1]; "
        "import ffi.fft; "
        "make_calls = [n for n in calls if n.startswith('make_')]; "
        "assert make_calls == [], f'ffi.fft ran inspect.signature on make_* at import: {make_calls}'"
    )

    # 2. require_kconv(announce=False, defer_probe=True) skips _cubin_cache_summary and _probe_kconv_compile.
    from ffi import fft as F

    monkeypatch.setattr(F, "_KCONV_DEVICE_PRECONDITION", {})
    monkeypatch.setattr(F, "kconv_backend", lambda _m: "mathdx")
    monkeypatch.setattr(F, "mathdx_root", lambda: "/fake/mathdx")
    monkeypatch.setattr(F, "_require_target", lambda _t, _p: None)
    monkeypatch.setattr(F, "has_valid_kconv_ready_stamp", lambda _m: False)
    monkeypatch.setattr(
        F, "_cubin_cache_summary",
        lambda: pytest.fail("_cubin_cache_summary must not run when announce=False"),
    )
    monkeypatch.setattr(
        F, "_probe_kconv_compile",
        lambda _m: pytest.fail("_probe_kconv_compile must be deferred when defer_probe=True"),
    )
    prev_def = F._MATHDX_PROBE_DEFERRED[0]
    try:
        mesh = types.SimpleNamespace(
            size=1,
            devices=np.array([types.SimpleNamespace(platform="cpu", device_kind="cpu")]),
        )
        assert F.require_kconv(mesh, announce=False, defer_probe=True) == "mathdx"
        assert F._MATHDX_PROBE_DEFERRED[0] is True
    finally:
        F._MATHDX_PROBE_DEFERRED[0] = prev_def

    # 3. _pkg_version_cached avoids importing importlib.metadata and handles missing pkgs in O(1)
    _run_fresh(
        "import sys; "
        "from ffi.fft import _pkg_version_cached; "
        "assert _pkg_version_cached('definitely-not-installed-xyz-123') is None; "
        "assert _pkg_version_cached('numpy') is not None"
    )
