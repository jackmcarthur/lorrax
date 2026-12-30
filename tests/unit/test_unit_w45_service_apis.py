"""Wave 45-A unit tests: platform capability APIs, architecture isolation, ScaLAPACK workspace/resolve, and live fixes."""
from __future__ import annotations

import runtime  # noqa: F401

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Zero-JAX/NumPy stdlib import isolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mod_name,forbid_numpy",
    [
        ("lxkit", True),
        ("ffi.common.families", True),
        ("common.runtime_health", False),
    ],
)
def test_w45_stdlib_only_imports_do_not_load_jax(mod_name: str, forbid_numpy: bool):
    """lxkit & ffi.common.families stay JAX/NumPy-free; common.runtime_health stays JAX-free."""
    env = dict(os.environ)
    pp = os.pathsep.join([
        str(_REPO / "src"),
        str(_REPO / "services" / "lxkit" / "src"),
        str(_REPO / "services" / "distrib_la" / "src"),
    ])
    env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    np_check = "assert 'numpy' not in sys.modules, 'numpy imported!'; " if forbid_numpy else ""
    code = f"import {mod_name}, sys; assert 'jax' not in sys.modules, 'jax imported!'; {np_check}"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


# ---------------------------------------------------------------------------
# 2. lxkit.normalize_platform & PlatformLeg capabilities (APIs 4 & 5)
# ---------------------------------------------------------------------------

def test_w45_lxkit_normalize_platform_and_legs():
    import lxkit

    # Explicit platform normalization & case-insensitivity
    assert lxkit.normalize_platform("CUDA") == "CUDA"
    assert lxkit.normalize_platform("cuda") == "CUDA"
    assert lxkit.normalize_platform("nvidia") == "CUDA"
    assert lxkit.normalize_platform("ROCM") == "ROCM"
    assert lxkit.normalize_platform("rocm") == "ROCM"
    assert lxkit.normalize_platform("hip") == "ROCM"
    assert lxkit.normalize_platform("CPU") == "cpu"
    assert lxkit.normalize_platform("cpu") == "cpu"

    # Bare "gpu" MUST NOT map to "CUDA" (preserves _resolve_route_g_platform contract)
    assert lxkit.normalize_platform("gpu") is None
    assert lxkit.normalize_platform("gpu", default="cpu") == "cpu"
    assert lxkit.normalize_platform("unknown") is None

    # Word-bounded MI2xx/MI3xx & gfx* detection (no false positives on "semi200")
    assert lxkit.normalize_platform(facts={"backend": "gpu", "device_kind": "AMD Instinct MI250X"}) == "ROCM"
    assert lxkit.normalize_platform(facts={"backend": "gpu", "device_kind": "MI300X"}) == "ROCM"
    assert lxkit.normalize_platform(facts={"backend": "gpu", "device_kind": "gfx90a"}) == "ROCM"
    assert lxkit.normalize_platform(facts={"backend": "gpu", "device_kind": "NVIDIA A100-SXM4-80GB"}) == "CUDA"
    assert lxkit.normalize_platform(facts={"backend": "gpu", "device_kind": "semi200 custom"}) is None
    assert lxkit.normalize_platform(facts={"ffi_platform": "ROCM", "backend": "gpu"}) == "ROCM"
    assert lxkit.normalize_platform(facts={"backend": "cpu"}) == "cpu"

    # Device object normalization without initializing JAX
    rocm_dev = SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X")
    cuda_dev = SimpleNamespace(platform="gpu", device_kind="NVIDIA A100")
    cpu_dev = SimpleNamespace(platform="cpu", device_kind="cpu")
    assert lxkit.normalize_platform(device=rocm_dev) == "ROCM"
    assert lxkit.normalize_platform(device=cuda_dev) == "CUDA"
    assert lxkit.normalize_platform(device=cpu_dev) == "cpu"

    # leg_for_platform case-insensitivity & new fields
    assert lxkit.leg_for_platform("CPU") is lxkit.LEGS["cpu"]
    assert lxkit.leg_for_platform("cpu") is lxkit.LEGS["cpu"]
    assert lxkit.leg_for_platform("rocm") is lxkit.LEGS["ROCM"]
    assert lxkit.leg_for_platform("cuda") is lxkit.LEGS["CUDA"]

    assert lxkit.LEGS["CUDA"].supports_async_collectives is True
    assert lxkit.LEGS["ROCM"].supports_async_collectives is False
    assert lxkit.LEGS["cpu"].supports_async_collectives is False

    assert lxkit.LEGS["CUDA"].gpu_monitor_tool == "nvidia-smi"
    assert lxkit.LEGS["ROCM"].gpu_monitor_tool == "rocm-smi"
    assert lxkit.LEGS["cpu"].gpu_monitor_tool == ""

    # Rejected fields MUST NOT be on PlatformLeg
    assert not hasattr(lxkit.LEGS["CUDA"], "l2_chunk_bytes")
    assert "normalize_platform" in lxkit._LAZY_EXPORTS
    assert "normalize_platform" in lxkit.__all__


# ---------------------------------------------------------------------------
# 3. distrib_la APIs, Plan capabilities, CPU ScaLAPACK workspace & fallback
# ---------------------------------------------------------------------------

def test_w45_distrib_la_workspace_and_capability_apis(monkeypatch):
    import distrib_la
    from distrib_la import _cusolvermp, workspace as ws

    # Lazy export hygiene
    for sym in (
        "release_workspace",
        "supports_donated_distributed_la",
        "distributed_tile_multiplier",
        "lu_context_layouts",
        "VENDOR_DISTRIBUTED_BACKENDS",
        "DISTRIBUTED_PROVIDERS",
        "CholeskyFacePlan",
        "plan_cholesky_face",
    ):
        assert sym in distrib_la._LAZY_EXPORTS
        assert sym in distrib_la.__all__

    assert distrib_la.VENDOR_DISTRIBUTED_BACKENDS == frozenset({"cusolvermp", "scalapack", "elpa"})
    assert distrib_la.DISTRIBUTED_PROVIDERS == distrib_la.VENDOR_DISTRIBUTED_BACKENDS

    # release_workspace: non-CUDA returns False cleanly without calling _cusolvermp
    called = []
    monkeypatch.setattr(_cusolvermp, "release_cusolvermp_workspace", lambda: (called.append(1), True)[1])
    cpu_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    rocm_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    cuda_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    monkeypatch.setattr(
        distrib_la,
        "mesh_platform",
        lambda m: "CUDA" if m is cuda_mesh else ("ROCM" if m is rocm_mesh else "cpu"),
    )
    assert distrib_la.release_workspace(cpu_mesh) is False
    assert distrib_la.release_workspace(rocm_mesh) is False
    assert called == []
    assert distrib_la.release_workspace(cuda_mesh) is True
    assert called == [1]

    # local_lu_workspace: 0 on cpu & ROCM, NotImplementedError on unknown, .cache_clear() intact
    class _HashableMesh:
        def __init__(self, plat):
            self._plat = plat

    ws.local_lu_workspace.cache_clear()
    monkeypatch.setattr(ws, "mesh_platform", lambda m: getattr(m, "_plat"))
    assert ws.local_lu_workspace(_HashableMesh("cpu"), 64, np.complex128) == 0
    assert ws.local_lu_workspace(_HashableMesh("ROCM"), 64, np.complex128) == 0
    with pytest.raises(NotImplementedError):
        ws.local_lu_workspace(_HashableMesh("tpu"), 64, np.complex128)
    with pytest.raises(NotImplementedError):
        ws.local_lu_workspace(_HashableMesh("gpu"), 64, np.complex128)
    ws.local_lu_workspace.cache_clear()

    # Polymorphic lu_workspace_model across CUDA / ROCM / cpu
    ws_cuda = distrib_la.lu_workspace_model(2048, 2, 2, 16, platform="CUDA")
    ws_rocm = distrib_la.lu_workspace_model(2048, 2, 2, 16, platform="ROCM")
    ws_cpu_2x2 = distrib_la.lu_workspace_model(2048, 2, 2, 16, platform="cpu")
    ws_cpu_1x1 = distrib_la.lu_workspace_model(2048, 1, 1, 16, platform="cpu")
    assert ws_cuda.at(4) > 0
    assert "ROCM native2d" in ws_rocm.source
    assert ws_rocm.at(4) == pytest.approx(16.0 * 128 * 2048 * 8 / 4.0)
    assert ws_cpu_2x2.at(4) == pytest.approx(2.0 * (16.0 * 2048 * 2048 / 4.0))
    assert ws_cpu_1x1.at(1) == 0.0

    # supports_donated_distributed_la, distributed_tile_multiplier, lu_context_layouts
    assert distrib_la.supports_donated_distributed_la("CUDA", "solve_lu") is True
    assert distrib_la.supports_donated_distributed_la("ROCM", "solve_lu") is False
    assert distrib_la.supports_donated_distributed_la("cpu", "solve_lu") is False

    assert distrib_la.distributed_tile_multiplier("CUDA", "eigh", n_q=4) == 3.0
    assert distrib_la.distributed_tile_multiplier("CUDA", "eigh", n_q=1) == 4.0
    assert distrib_la.distributed_tile_multiplier("ROCM", "eigh", n_q=4) == 5.0
    assert distrib_la.distributed_tile_multiplier("ROCM", "eigh", n_q=1) == 6.0
    assert distrib_la.distributed_tile_multiplier("CUDA", "eigh", include_operand=True) == 4.0
    assert distrib_la.distributed_tile_multiplier("ROCM", "eigh", include_operand=True) == 6.0
    assert distrib_la.distributed_tile_multiplier("CUDA", "solve_lu") == 3.0
    assert distrib_la.distributed_tile_multiplier("ROCM", "solve_lu") == 4.0

    assert distrib_la.lu_context_layouts("CUDA", cholesky=True) == 1
    assert distrib_la.lu_context_layouts("CUDA", cholesky=False) == 2
    assert distrib_la.lu_context_layouts("ROCM", cholesky=False) == 0
    assert distrib_la.lu_context_layouts("cpu", cholesky=False) == 0


def test_w45_plan_capability_properties_and_scalapack_host_workspace(monkeypatch):
    import importlib
    from distrib_la import loader, workspace as ws
    plan_mod = importlib.import_module("distrib_la.plan")

    def _make_plan(op, backend):
        p = object.__new__(plan_mod.Plan)
        object.__setattr__(p, "op", op)
        object.__setattr__(p, "backend", backend)
        object.__setattr__(p, "mesh", SimpleNamespace(shape={"x": 2, "y": 2}))
        object.__setattr__(p, "budget_bytes", None)
        object.__setattr__(p, "_requested_batched_route", "auto")
        return p

    p_csmp_eigh = _make_plan("eigh", "cusolvermp")
    p_elpa_eigh = _make_plan("eigh", "elpa")
    p_scal_eigh = _make_plan("eigh", "scalapack")
    p_csmp_lu = _make_plan("solve_lu", "cusolvermp")
    p_n2d_lu = _make_plan("solve_lu", "native2d")

    # Distinct capability properties: ELPA MUST NOT claim supports_donated_first!
    assert p_csmp_eigh.supports_donated_first is True
    assert p_elpa_eigh.supports_donated_first is False
    assert p_scal_eigh.supports_donated_first is False

    assert p_csmp_lu.supports_chunk_room is True
    assert p_csmp_eigh.supports_chunk_room is False
    assert p_n2d_lu.supports_chunk_room is False

    assert p_csmp_eigh.uses_provider_context is True
    assert p_elpa_eigh.uses_provider_context is True
    assert p_scal_eigh.uses_provider_context is True
    assert p_n2d_lu.uses_provider_context is False

    monkeypatch.setattr(loader, "has_target", lambda target, plat: target == "lorrax_cusolvermp_batched_solve_lu_rm_donated" and plat == "CUDA")
    assert p_csmp_lu.supports_donated_lu is True
    assert p_n2d_lu.supports_donated_lu is False

    # ScaLAPACK distributed eigh host workspace (~3.5 local tiles)
    monkeypatch.setattr(ws, "mesh_platform", lambda _m: "cpu")
    p_scal_eigh_full = _make_plan("eigh", "scalapack")
    object.__setattr__(p_scal_eigh_full, "known_route", lambda *_a, **_k: "auto")
    assert p_scal_eigh_full.is_native is False
    off = ws._off_cuda(p_scal_eigh_full, "eigh", ((1024, 1024),), np.complex128)
    expected_tile = (1024 * 1024 * 16) // 4
    assert off["device_bytes"] == 0
    assert off["host_bytes"] == int(3.5 * expected_tile)


def test_w45_cpu_absent_fallback_and_scalapack_auto_resolve(monkeypatch):
    import importlib
    import jax
    from distrib_la import loader, resolve as res_mod
    plan_mod = importlib.import_module("distrib_la.plan")
    from lxkit import LibraryNotBuilt, LibraryUnusable

    fake_cpu_mesh = SimpleNamespace(
        shape={"x": 2, "y": 2},
        size=4,
        devices=SimpleNamespace(size=4),
    )

    # 1. cpu_absent_fallback: CPU + LibraryNotBuilt falls back; CPU + LibraryUnusable FAILS CLOSED!
    monkeypatch.setattr(res_mod, "mesh_is_cpu", lambda _m: True)
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    assert plan_mod._cpu_absent_fallback_allowed("solve_lu", fake_cpu_mesh, LibraryNotBuilt("missing .so")) is True
    assert plan_mod._cpu_absent_fallback_allowed("solve_lu", fake_cpu_mesh, LibraryUnusable("broken ABI")) is False
    assert plan_mod._cpu_absent_fallback_allowed(
        "solve_lu", fake_cpu_mesh, RuntimeError("LibraryNotBuilt: liblorrax_ffi_host.so not built")
    ) is True
    assert plan_mod._cpu_absent_fallback_allowed(
        "solve_lu", fake_cpu_mesh, RuntimeError("broken .so: undefined symbol pzgetrf_")
    ) is False
    # Explicit backend="scalapack" must NEVER be demoted even when LibraryNotBuilt
    assert plan_mod._cpu_absent_fallback_allowed(
        "solve_lu", fake_cpu_mesh, LibraryNotBuilt("missing .so"), backend="scalapack"
    ) is False

    # Emulated virtual CPU (ndev != nproc) also allowed on CPU
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    assert plan_mod._cpu_absent_fallback_allowed(
        "solve_lu", fake_cpu_mesh, ValueError("requires ONE JAX process per mesh device")
    ) is True
    assert plan_mod._cpu_absent_fallback_allowed(
        "solve_lu", fake_cpu_mesh, ValueError("unrelated value error")
    ) is False

    # CUDA/ROCm NEVER allowed to fall back
    monkeypatch.setattr(res_mod, "mesh_is_cpu", lambda _m: False)
    assert plan_mod._cpu_absent_fallback_allowed("solve_lu", fake_cpu_mesh, LibraryNotBuilt("missing .so")) is False

    # 2. solve_lu(backend="auto") on real multi-process CPU with ScaLAPACK built -> selects "scalapack"
    monkeypatch.setattr(res_mod, "mesh_is_cpu", lambda _m: True)
    monkeypatch.setattr(res_mod, "mesh_platform", lambda _m: "cpu")
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(
        loader, "has_target",
        lambda t, p: t == "lorrax_scalapack_batched_solve_lu_factors" and p == "cpu",
    )
    monkeypatch.setattr(loader, "probe_target", lambda t, p: (True, ""))
    assert res_mod.resolve_backend("solve_lu", "auto", fake_cpu_mesh, n=512) == "scalapack"
    # Virtual CPU (nproc=1, ndev=4) stays native
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    assert res_mod.resolve_backend("solve_lu", "auto", fake_cpu_mesh, n=512) == "native"


def test_w45_cholesky_face_plan_and_panel_matmul_capability(monkeypatch):
    import distrib_la
    from distrib_la import _cholesky_face as cf, _panel_matmul as pm

    mock_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    monkeypatch.setattr(cf, "mesh_platform", lambda _m: "CUDA")
    cp_cuda = distrib_la.plan_cholesky_face(mock_mesh, solver_mode="auto", mesh_solver="distributed", provider_name="distributed")
    assert cp_cuda is not None
    assert cp_cuda.backend == "cusolvermp"
    assert cp_cuda.supports_transposed is True
    assert "mb=" in cp_cuda.describe_block(256, 2, 2)

    cp_n2d = distrib_la.plan_cholesky_face(mock_mesh, solver_mode="cholesky", mesh_solver="native2d_chol")
    assert cp_n2d is not None
    assert cp_n2d.backend == "native2d"
    assert cp_n2d.supports_transposed is False
    assert cp_n2d.describe_block(256, 2, 2) == ""

    assert distrib_la.plan_cholesky_face(mock_mesh, solver_mode="lu") is None

    # _panel_matmul uses supports_async_collectives (preserving mesh_platform seam)
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "ROCM")
    assert pm.cuda_lhs_compiler_options(mock_mesh) is None
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "cpu")
    assert pm.cuda_lhs_compiler_options(mock_mesh) is None
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
    assert pm.cuda_lhs_compiler_options(mock_mesh) == {
        "xla_gpu_enable_latency_hiding_scheduler": True,
        "xla_gpu_experimental_parallel_collective_overlap_limit": 2}


# ---------------------------------------------------------------------------
# 4. ffi.common.families & ffi.fft APIs and live ROCm/outer fixes
# ---------------------------------------------------------------------------

def test_w45_ffi_route_labels_and_analytical_kconv_apis(monkeypatch):
    from ffi.common import families
    from ffi import fft as ffi_fft

    assert families.kconv_route_label("CUDA", verbose=True) == "nvidia-mathdx fused cuFFTDx kernels"
    assert families.kconv_route_label("ROCM", verbose=True) == "hipRTC kdft k-axis kernels"
    assert families.kconv_route_label("cpu", verbose=True) == "FFTW3-ABI host plan route"
    assert families.kconv_route_label("ROCM", verbose=False) == "kdft"
    assert families.kconv_route_label("CUDA", verbose=False) == "mathdx"
    assert families.kconv_route_label("cpu", verbose=False) == "fftw"
    assert families.kconv_route_label("ROCM", demoted=True) == "XLA(demoted)"
    assert families.kconv_route_label(None, verbose=False) is None

    assert families.active_gemm_route_label("CUDA") == "device"
    assert families.active_gemm_route_label("ROCM") == "device"
    assert families.active_gemm_route_label("cpu") == "interval"
    assert families.active_gemm_route_label("CUDA", demoted=True) == "XLA(demoted)"

    assert families.is_kconv_demotion_key("kconv(kdft)") is True
    assert families.is_kconv_demotion_key("active_gemm") is False

    # Analytical mode: zero driver/FFI probing
    monkeypatch.setattr(
        ffi_fft, "_ensure_kdft_probed",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("analytical mode must not probe kdft")),
    )
    assert ffi_fft.has_fused_w_parent(None, (4, 4, 4), 1, platform="CUDA") is True
    assert ffi_fft.has_fused_w_parent(None, (4, 4, 4), 1, platform="ROCM") is True
    assert ffi_fft.has_fused_w_parent(None, (20, 20, 20), 4, platform="ROCM") is False
    assert ffi_fft.has_fused_w_parent(None, (4, 4, 4), 1, platform="cpu") is False

    assert ffi_fft.chi_kconv_scratch_bytes((8, 8, 8), 2, 1 << 24, platform="CUDA", optin=166912) == 0
    assert ffi_fft.chi_kconv_scratch_bytes((8, 8, 8), 2, 1 << 24, platform="ROCM") > 0
    assert ffi_fft.chi_kconv_scratch_bytes((8, 8, 8), 2, 1 << 24, platform="cpu") == 0

    assert ffi_fft.sigma_kconv_scratch_bytes((20, 20, 20), 2, 64, platform="ROCM", fused_w=True) > 0
    assert ffi_fft.sigma_kconv_scratch_bytes((20, 20, 20), 2, 64, platform="cpu", fused_w=False) == 0

    # kconv_demotions
    monkeypatch.setattr(ffi_fft, "_MATHDX_DOWN", ["nvrtc boom"])
    monkeypatch.setattr(ffi_fft, "_KDFT_DOWN", [])
    assert ffi_fft.kconv_demotions() == {"kconv": "nvidia-mathdx -> XLA: nvrtc boom"}
    monkeypatch.setattr(ffi_fft, "_MATHDX_DOWN", [])
    monkeypatch.setattr(ffi_fft, "_KDFT_DOWN", ["hiprtc boom"])
    assert ffi_fft.kconv_demotions() == {"kconv": "kdft -> XLA: hiprtc boom"}
    monkeypatch.setattr(ffi_fft, "_KDFT_DOWN", [])
    assert ffi_fft.kconv_demotions() == {}

    # stage_rtc_headers & stage_nvrtc_headers intact
    staged = []
    monkeypatch.setattr(ffi_fft, "stage_nvrtc_headers", lambda: (staged.append(1), "/tmp/staged")[1])
    from ffi import gate as fgate
    monkeypatch.setattr(fgate, "mesh_ffi_platform", lambda m: m._plat)
    assert ffi_fft.stage_rtc_headers(SimpleNamespace(_plat="ROCM")) == ""
    assert ffi_fft.stage_rtc_headers(SimpleNamespace(_plat="cpu")) == ""
    assert staged == []
    assert ffi_fft.stage_rtc_headers(SimpleNamespace(_plat="CUDA")) == "/tmp/staged"
    assert staged == [1]

    # fourier_plan capability helpers & outer dial key
    assert ffi_fft.fourier_plan_supports_fused_pair("CUDA", {"mathdx_root": "/x"}) is True
    assert ffi_fft.fourier_plan_supports_fused_pair("CUDA", {"mathdx_root": ""}) is False
    assert ffi_fft.fourier_plan_supports_fused_pair("ROCM", {"mathdx_root": "/x"}) is False
    assert ffi_fft.fourier_plan_pre_phase_before_gemm("ROCM") is True
    assert ffi_fft.fourier_plan_pre_phase_before_gemm("CUDA") is False

    monkeypatch.delenv("LORRAX_KDFT_OUTER", raising=False)
    assert ffi_fft.kconv_outer_dial_key() == "measured"
    monkeypatch.setenv("LORRAX_KDFT_OUTER", "ALL")
    assert ffi_fft.kconv_outer_dial_key() == "all"


def test_w45_klead_outer_refusal_and_real_vr_cast_fix(monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from ffi import fft as ffi_fft

    jax.config.update("jax_enable_x64", True)
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))

    # klead_outer_refusal MUST NOT return None on CPU (plan backend materializes T and U)
    why_cpu = ffi_fft.klead_outer_refusal(mesh, (2, 2, 2))
    assert why_cpu is not None and "materializes T and U" in why_cpu

    # make_local_kconv_klead stamps accepts_real_vr=True on _gamma/_xla and False on _native
    fn_gamma = ffi_fft.make_local_kconv_klead(mesh, (1, 1, 1))
    assert getattr(fn_gamma, "accepts_real_vr", None) is True

    with ffi_fft.xla_reference():
        fn_xla = ffi_fft.make_local_kconv_klead(mesh, (2, 2, 1))
        assert getattr(fn_xla, "accepts_real_vr", None) is True

    # Simulate ROCm outer fallback where backend == "xla" and apply is a complex-only native handler
    seen_vr_dtypes = []

    def _fake_native_apply(t, vr):
        seen_vr_dtypes.append(vr.dtype)
        return t

    _fake_native_apply.accepts_real_vr = False

    monkeypatch.setattr(ffi_fft, "kconv_backend", lambda _m, _kg=None, **_k: "xla")
    monkeypatch.setattr(ffi_fft, "rocm_outer_target", lambda *_a, **_k: None)
    monkeypatch.setattr(ffi_fft, "make_local_kconv_klead", lambda *_a, **_k: _fake_native_apply)
    outer_fn = ffi_fft.make_local_kconv_klead_outer(mesh, (2, 2, 1))
    L = jnp.ones((4, 1, 2, 1), dtype=jnp.complex128)
    R = jnp.ones((4, 1, 1, 2), dtype=jnp.complex128)
    V_real = jnp.ones((2, 2, 4), dtype=jnp.float64)
    outer_fn(L, R, V_real)
    assert seen_vr_dtypes == [jnp.dtype(jnp.complex128)]


# ---------------------------------------------------------------------------
# 5. Live caller bug fixes (report_blocks, production_report, stage_inventory, response_pencil)
# ---------------------------------------------------------------------------

def test_w45_live_caller_bug_fixes():
    from common import report_blocks as rb
    from gw import production_report as pr, response_pencil as rp, stage_inventory as inv

    # report_blocks: RCCL on ROCm, NCCL on CUDA
    rocm_facts = {
        "process_count": 8,
        "n_devices": 8,
        "n_local_devices": 1,
        "device_kind": "AMD Instinct MI250X",
        "backend": "gpu",
        "ffi_platform": "ROCM",
        "jax_version": "0.9.1",
        "jaxlib_version": "0.9.1",
        "mesh_shape": (4, 2),
    }
    rocm_text = "\n".join(rb.devices_lines(rocm_facts, mesh_role="square", verbose=True))
    assert "RCCL collectives" in rocm_text
    assert "NCCL collectives" not in rocm_text

    cuda_facts = dict(rocm_facts, ffi_platform="CUDA", device_kind="NVIDIA A100-SXM4-80GB")
    cuda_text = "\n".join(rb.devices_lines(cuda_facts, mesh_role="square", verbose=True))
    assert "NCCL collectives" in cuda_text

    # stage_inventory: ROCM_HOST_BASE = 7.0e9, CUDA bit-identical 2.0e9
    assert inv.HOST_BASE == 2.0e9
    assert inv.ROCM_HOST_BASE == 7.0e9
    assert inv.host_base_for_platform("CUDA") == 2.0e9
    assert inv.host_base_for_platform("ROCM") == 7.0e9
    assert inv.host_base_for_platform("cpu") == 2.0e9

    # response_pencil: dead _ROCM_HOST_PENCIL_MAX_SIZE branch removed
    assert not hasattr(rp, "_ROCM_HOST_PENCIL_MAX_SIZE")
    assert rp._host_pencil_max_size() == 256

    # gw.production_report verbose devices prints "hipRTC kdft k-axis kernels" on ROCm
    from ffi.common.families import kconv_route_label
    assert kconv_route_label("ROCM", verbose=True) == "hipRTC kdft k-axis kernels"
    assert hasattr(pr, "GWProductionReport")
