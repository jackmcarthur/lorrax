"""Wave-48 unit tests: sbcast_stage_frontier.sh pack/stage relocation, native_provider rpath dedup & MI250X kconv zero-spill."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "services" / "lxkit" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_sbcast_stage_frontier_pack_and_stage_relocates_closure_json(tmp_path):
    """Verify Wave-48 live-caught sbcast_stage_frontier.sh fixes end-to-end:
    1. `--pack` exits 0 without `tmp_pack: unbound variable` and leaves no /tmp staging dir.
    2. `stage_manifest.sh` is the FIRST tar member (instant `--occurrence=1` read) and records
       both `ORIG_VENV` and `ORIG_VENV_REAL`.
    3. `--stage` unpacks, relocates shebangs, and rewrites BOTH `ORIG_VENV` and `ORIG_VENV_REAL`
       library paths inside `ffi/*.closure.json` to node-local NVMe (while leaving non-venv
       pinned paths and all `sha256` hashes untouched).
    4. Generated `staged_env.sh` exports `$LORRAX_ROOT/src` AND all 7 `services/*/src` roots.
    """
    sbcast_sh = REPO_ROOT / "config" / "frontier" / "sbcast_stage_frontier.sh"

    # Simulate Frontier /ccs/home -> /autofs/nccs-svm1_home2 symlink layout!
    real_root = tmp_path / "autofs_home"
    real_venv = real_root / "lx-fake-venv"
    link_root = tmp_path / "ccs_home"
    link_root.mkdir()
    fake_venv = link_root / "lx-fake-venv"
    (real_venv / "bin").mkdir(parents=True)
    fake_venv.symlink_to(real_venv)

    # Use real system python inside fake_venv/bin/python so the unpack relocation snippet runs!
    py_bin = real_venv / "bin" / "python"
    py_bin.symlink_to(Path(sys.executable))
    # Console script with shebang pointing at ORIG_VENV
    cli_script = real_venv / "bin" / "lorrax"
    cli_script.write_text(f"#!{fake_venv}/bin/python\nprint('ok')\n", encoding="utf-8")
    cli_script.chmod(0o755)

    core_lib = real_venv / "lib" / "python3.12" / "site-packages" / "_rocm_sdk_core" / "lib"
    llvm_lib = core_lib / "llvm" / "lib"
    llvm_lib.mkdir(parents=True)
    hsa_so = core_lib / "libhsa-runtime64.so.1"
    aql_so = core_lib / "libhsa-amd-aqlprofile64.so.1"
    llvm_so = llvm_lib / "libLLVM.so.23.0git"
    hsa_so.write_bytes(b"ELF_HSA")
    aql_so.write_bytes(b"ELF_AQL")
    llvm_so.write_bytes(b"ELF_LLVM_PAYLOAD")

    tensile_dir = (
        real_venv / "lib" / "python3.12" / "site-packages"
        / "_rocm_sdk_libraries" / "lib" / "rocblas" / "library"
    )
    tensile_dir.mkdir(parents=True)
    (tensile_dir / "TensileLibrary_lazy_gfx90a.dat").write_bytes(b"GFX90A")
    (tensile_dir / "TensileLibrary_lazy_gfx942.dat").write_bytes(b"GFX942")

    ffi_dir = tmp_path / "ffi_build"
    ffi_dir.mkdir()
    rocm_so = ffi_dir / "liblorrax_ffi_rocm.so"
    host_so = ffi_dir / "liblorrax_ffi_host.so"
    rocm_so.write_bytes(b"ROCM_SO")
    host_so.write_bytes(b"HOST_SO")

    llvm_sha = hashlib.sha256(b"ELF_LLVM_PAYLOAD").hexdigest()
    hsa_sha = hashlib.sha256(b"ELF_HSA").hexdigest()
    closure_doc = {
        "schema": 2,
        "platform": "ROCM",
        "leg": "liblorrax_ffi_rocm.so",
        "leg_sha256": hashlib.sha256(b"ROCM_SO").hexdigest(),
        "libraries": [
            {
                "soname": "libmpi_gnu_123.so.12",
                "path": "/opt/cray/pe/mpich/9.0.1/lib/libmpi_gnu_123.so.12",
                "sha256": "0" * 64,
                "bytes": 100,
                "role": "pinned",
                "family": "mpi",
            },
            {
                "soname": "libLLVM.so.23.0git",
                "path": str(llvm_so.resolve()),  # Uses ORIG_VENV_REAL!
                "sha256": llvm_sha,
                "bytes": len(b"ELF_LLVM_PAYLOAD"),
                "role": "rpath",
                "family": "libLLVM",
            },
            {
                "soname": "libhsa-runtime64.so.1",
                "path": f"{fake_venv}/lib/python3.12/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1",
                "sha256": hsa_sha,
                "bytes": len(b"ELF_HSA"),
                "role": "process",
                "family": "libhsa-runtime64",
            },
        ],
    }
    (ffi_dir / "liblorrax_ffi_rocm.so.closure.json").write_text(
        json.dumps(closure_doc, indent=1), encoding="utf-8"
    )
    (ffi_dir / "liblorrax_ffi_host.so.closure.json").write_text(
        json.dumps({"schema": 2, "platform": "HOST", "libraries": []}), encoding="utf-8"
    )

    tarball = tmp_path / "stage.tar.gz"
    pack_tmp = tmp_path / "pack_tmp"
    pack_tmp.mkdir()
    env = dict(os.environ)
    env["TMPDIR"] = str(pack_tmp)
    env["LORRAX_FFI_ROCM_SO"] = str(rocm_so)
    env["LORRAX_FFI_HOST_SO"] = str(host_so)

    # 1. Run real --pack
    res = subprocess.run(
        [
            "bash", str(sbcast_sh), "--pack",
            "--venv", str(fake_venv),
            "--tarball", str(tarball),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"--pack failed (rc={res.returncode}): {res.stderr}"
    assert "unbound variable" not in res.stderr
    assert tarball.is_file()
    assert list(pack_tmp.glob("lorrax-sbcast-pack.*")) == []

    # 2. Verify stage_manifest.sh is FIRST tar member
    with tarfile.open(tarball, "r:gz") as tf:
        names = tf.getnames()
    assert names[0] == "stage_manifest.sh", f"Expected stage_manifest.sh first, got {names[:5]}"
    assert any("gfx90a" in n for n in names if n.startswith("tensile/"))
    assert not any("gfx942" in n for n in names)

    # 3. Run real --stage with local shim stubs for `srun` and `sbcast`
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    # Stub srun: strip srun options until the first non-flag command (`bash`) and exec it!
    srun_stub = stub_bin / "srun"
    srun_stub.write_text(
        "#!/usr/bin/env bash\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  case \"$1\" in\n"
        "    -N) shift 2 ;;\n"
        "    --ntasks-per-node=*|--overlap) shift ;;\n"
        "    *) break ;;\n"
        "  esac\n"
        "done\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    srun_stub.chmod(0o755)
    sbcast_stub = stub_bin / "sbcast"
    sbcast_stub.write_text(
        "#!/usr/bin/env bash\n"
        "args=()\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  case \"$1\" in\n"
        "    -p|-f) shift ;;\n"
        "    -t) shift 2 ;;\n"
        "    *) args+=(\"$1\"); shift ;;\n"
        "  esac\n"
        "done\n"
        "cp -f \"${args[0]}\" \"${args[1]}\"\n",
        encoding="utf-8",
    )
    sbcast_stub.chmod(0o755)

    nvme_root = tmp_path / "fake_nvme"
    nvme_root.mkdir()
    env_out = nvme_root / "lorrax_stage" / "staged_env.sh"
    stage_env = dict(env)
    stage_env["PATH"] = f"{stub_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    stage_env["SLURM_JOB_ID"] = "999999"
    stage_env["SLURM_NNODES"] = "1"

    res_stage = subprocess.run(
        [
            "bash", str(sbcast_sh), "--stage",
            "--tarball", str(tarball),
            "--dest-root", str(nvme_root),
            "--emit-env", str(env_out),
        ],
        env=stage_env,
        capture_output=True,
        text=True,
    )
    assert res_stage.returncode == 0, f"--stage failed:\nSTDOUT:{res_stage.stdout}\nSTDERR:{res_stage.stderr}"

    staged_venv = nvme_root / "lorrax_stage" / "lx-fake-venv"
    staged_closure = nvme_root / "lorrax_stage" / "ffi" / "liblorrax_ffi_rocm.so.closure.json"
    reloc_doc = json.loads(staged_closure.read_text(encoding="utf-8"))
    by_soname = {lib["soname"]: lib for lib in reloc_doc["libraries"]}

    # Pinned Cray MPI path stays untouched
    assert by_soname["libmpi_gnu_123.so.12"]["path"] == "/opt/cray/pe/mpich/9.0.1/lib/libmpi_gnu_123.so.12"
    # Both ORIG_VENV_REAL (libLLVM.so) and ORIG_VENV (libhsa-runtime64.so) relocated to NVMe!
    expected_llvm = str(staged_venv / "lib/python3.12/site-packages/_rocm_sdk_core/lib/llvm/lib/libLLVM.so.23.0git")
    expected_hsa = str(staged_venv / "lib/python3.12/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1")
    assert by_soname["libLLVM.so.23.0git"]["path"] == expected_llvm
    assert by_soname["libLLVM.so.23.0git"]["sha256"] == llvm_sha
    assert by_soname["libhsa-runtime64.so.1"]["path"] == expected_hsa
    assert by_soname["libhsa-runtime64.so.1"]["sha256"] == hsa_sha

    # Console-script shebang relocated to staged_venv
    assert (staged_venv / "bin" / "lorrax").read_text(encoding="utf-8").startswith(f"#!{staged_venv}/bin/python")
    # rocr-hmem symlinks materialized
    assert (nvme_root / "lorrax_stage" / "rocr-hmem" / "libhsa-runtime64.so").is_symlink()
    assert (nvme_root / "lorrax_stage" / "rocr-hmem" / "libhsa-amd-aqlprofile64.so").is_symlink()

    # staged_env.sh exports all 7 services/*/src on PYTHONPATH
    env_txt = env_out.read_text(encoding="utf-8")
    for svc in (
        "distrib_la", "lxkit", "minimax", "symmetry_maps",
        "vcoul", "wfn_loader", "zeta_loader",
    ):
        assert f"services/{svc}/src" in env_txt


def test_native_provider_preload_skips_relocated_rpath_llvm_duplicate(tmp_path, monkeypatch):
    """Defense-in-depth for sbcast/stage-venv: _preload_closure must NOT dlopen a
    second copy of a byte-identical already-mapped role='rpath' library (such as
    libLLVM.so.23.0git / libclang-cpp.so.23.0git under _rocm_sdk_core/lib/llvm/lib),
    which triggers fatal LLVM duplicate analysis registration aborts.
    """
    import ctypes
    from lxkit import native_provider as npv

    orig_llvm = tmp_path / "nfs_venv" / "libLLVM.so.23.0git"
    nvme_llvm = tmp_path / "nvme_venv" / "libLLVM.so.23.0git"
    bad_llvm = tmp_path / "bad_venv" / "libLLVM.so.23.0git"
    orig_llvm.parent.mkdir(parents=True)
    nvme_llvm.parent.mkdir(parents=True)
    bad_llvm.parent.mkdir(parents=True)

    payload = b"LLVM_SHARED_OBJECT_BYTES_V23"
    orig_llvm.write_bytes(payload)
    nvme_llvm.write_bytes(payload)
    bad_llvm.write_bytes(b"DIFFERENT_LLVM_BYTES_V99")
    sha = hashlib.sha256(payload).hexdigest()

    leg = tmp_path / "liblorrax_ffi_rocm.so"
    leg.write_bytes(b"LEG")

    entry = npv.ClosureEntry(
        soname="libLLVM.so.23.0git",
        path=orig_llvm,
        sha256=sha,
        bytes=len(payload),
        mtime_ns=0,
        role="rpath",
        family=npv.library_family("libLLVM.so.23.0git"),
        version="",
    )
    rec = npv.ClosureRecord(
        origin=tmp_path / "liblorrax_ffi_rocm.so.closure.json",
        platform="ROCM",
        leg=leg,
        leg_sha256=hashlib.sha256(b"LEG").hexdigest(),
        entries=(entry,),
        digest="a" * 64,
    )

    dlopen_calls: list[str] = []

    def _fake_cdll(path, mode=0):
        dlopen_calls.append(str(path))
        return object()

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    monkeypatch.setattr(npv, "_enforced_records", lambda: [])
    monkeypatch.setattr(npv, "_is_node_local_path", lambda _p: True)

    saved_handles = dict(npv._PRIVATE_HANDLES)
    try:
        # Case 1: Byte-identical relocated NVMe copy already mapped -> MUST skip dlopen!
        npv._PRIVATE_HANDLES.pop(f"closure:{leg}", None)
        monkeypatch.setattr(npv, "_mapped_sonames", lambda: {nvme_llvm: "libLLVM.so.23.0git"})
        npv._preload_closure(rec, npv.LibraryUnusable)
        assert dlopen_calls == [], f"Should skip duplicate dlopen of relocated rpath libLLVM, got {dlopen_calls}"

        # Case 2: Different-bytes copy mapped -> MUST NOT silently skip (falls through to preload/gate)
        dlopen_calls.clear()
        npv._PRIVATE_HANDLES.pop(f"closure:{leg}", None)
        monkeypatch.setattr(npv, "_mapped_sonames", lambda: {bad_llvm: "libLLVM.so.23.0git"})
        npv._preload_closure(rec, npv.LibraryUnusable)
        assert dlopen_calls == [str(orig_llvm)]
    finally:
        npv._PRIVATE_HANDLES.clear()
        npv._PRIVATE_HANDLES.update(saved_handles)


def test_w48_kconv_outer_v7_zero_spill_invariants_and_outergeo_abi(tmp_path):
    """Verify Wave-48 MI250X kconv-outer-v7 zero-spill + speedup invariants & OuterGeo ABI parity."""
    import re
    import shutil

    kdft = REPO_ROOT / "src" / "ffi" / "cpp" / "kdft"
    rocm_h = (kdft / "kconv_outer_kernel.h").read_text(encoding="utf-8")
    rocm_cc = (kdft / "kconv_outer_rocm_ffi.cc").read_text(encoding="utf-8")

    # Cache key bumped to kconv-outer-v7, WPE=2 MFMA policy (512 thr, HighOcc=2), and LRX_SADDR32 plumbed
    assert 'prog.extra_key = "kconv-outer-v7";' in rocm_cc
    assert "kThreads1024" not in rocm_cc
    assert "static constexpr int kMfmaTileMaxHighOcc = 2;" in rocm_cc
    assert '"-DLRX_SADDR32=" + std::to_string(saddr32)' in rocm_cc
    assert "kSaddrMaxElems" in rocm_cc

    # Zero-spill + speedup invariants in kconv_outer_kernel.h:
    # 1. Known-bits range-preserving LICM barrier (prevents dead-loop / pow2-div regression)
    # 2. Byte-offset saddr32 loads with immediate folding (lrx_ld_c2_b32)
    # 3. Uniform full_tile fast path in load_t (saves ~16 SGPRs & enables load clumping)
    # 4. Zero MidV sched barriers (allows parallel HBM V bursts)
    # 5. Restored zero-VGPR-capture prefetch_pc0 before Y-fwd/Z-fwd
    # 6. Unconditional MFMA (no inner-diamond SSA PHIs blocking AGPR allocation) & hoisted epilogue
    for tok in (
        'asm volatile("" : "+v"(tid) : "s"(salt));',
        "tid &= static_cast<unsigned int>(LRX_NT - 1);",
        "lrx_tid_in_phase(salt)",
        "lrx_tid_in_phase(p)",
        "lrx_ld_c2_b32(",
        "const bool full_tile = (xlim == XB && ylim == YB);",
        "template <class BeforeFwd = lrx_kbox::NoOp>",
        "auto prefetch_pc0 = [&]() {",
        "constexpr bool kFullC = (NC % (MB_CHUNK * 16) == 0);",
        "acc_re[kk][mb] = lrx_d4{0.0, 0.0, 0.0, 0.0};",
        "lrx_c2* const dst_base = (ngrp == 1)",
    ):
        assert tok in rocm_h, f"missing {tok!r} in kconv_outer_kernel.h"
    assert "if ((kx & 1) == 1 && kx + 1 < NX) lrx_sched_barrier();" not in rocm_h
    assert "lrx_ld_c2_u32" not in rocm_h

    # Verify conv_pair has zero lrx_sched_barrier() inside the fused X-inv+MidV+X-fwd loop
    m_cp = re.search(r"void conv_pair\b.*?^\}", rocm_h, flags=re.S | re.M)
    assert m_cp is not None
    cp_body = m_cp.group(0)
    # Only the optional kPrefetchV barrier before Z-inv/Y-inv is allowed in conv_pair
    assert cp_body.count("lrx_sched_barrier();") == 1

    # Extract OuterGeo struct definitions from BOTH host .cc and device .h and compile-check
    # exact sizeof + offsetof parity for every field via g++ (catching any host/device ABI drift).
    m_h = re.search(r"struct OuterGeo \{.*?\n\};", rocm_h, re.S)
    m_cc = re.search(r"struct OuterGeo \{.*?\n\};", rocm_cc, re.S)
    assert m_h is not None and m_cc is not None
    if shutil.which("g++") is not None:
        src = (
            "#include <cassert>\n#include <cstddef>\n"
            "namespace dev {\n" + m_h.group(0) + "\n}\n"
            "namespace host {\n" + m_cc.group(0) + "\n}\n"
            "int main() {\n"
            "  static_assert(sizeof(dev::OuterGeo) == sizeof(host::OuterGeo), \"size mismatch\");\n"
            "  static_assert(sizeof(dev::OuterGeo) == 96, \"slim OuterGeo must be 96 B (24 SGPRs)\");\n"
            "  static_assert(alignof(dev::OuterGeo) == alignof(host::OuterGeo), \"align mismatch\");\n"
            "  static_assert(offsetof(dev::OuterGeo, l_stride) == offsetof(host::OuterGeo, l_stride));\n"
            "  static_assert(offsetof(dev::OuterGeo, r_stride) == offsetof(host::OuterGeo, r_stride));\n"
            "  static_assert(offsetof(dev::OuterGeo, a_stride) == offsetof(host::OuterGeo, a_stride));\n"
            "  static_assert(offsetof(dev::OuterGeo, scale) == offsetof(host::OuterGeo, scale));\n"
            "  return 0;\n"
            "}\n"
        )
        cc_file = tmp_path / "abi_check.cc"
        exe_file = tmp_path / "abi_check"
        cc_file.write_text(src, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", str(cc_file), "-o", str(exe_file)], check=True)
        subprocess.run([str(exe_file)], check=True)


def test_w48_pure_c_rtc_prebuild_source_contracts():
    """Verify CUDA+ROCm pure-C RTC prebuild entry points & removal of JAX prewarm programs."""
    cpp = REPO_ROOT / "src" / "ffi" / "cpp"
    for rel, sym in (
        ("active_gemm/active_gemm_device_ffi.cc", "lrx_active_gemm_prebuild"),
        ("lg_project/lg_project_device_ffi.cc", "lrx_lg_project_prebuild"),
        ("active_subspace/active_devsize.cc", "lrx_active_subspace_prebuild"),
    ):
        txt = (cpp / rel).read_text(encoding="utf-8")
        assert '#include "../common/c_abi.h"' in txt, rel
        assert f"extern \"C\" int LRX_C_ENTRY({sym})(" in txt, rel
        assert "prepare_program(" in txt, rel
        assert "rtc::try_precompile(" in txt, rel
        # Prebuild must never touch GPU primary context / set_device / ModuleLoadData.
        pre_blk = txt[txt.index(f"LRX_C_ENTRY({sym})"):]
        pre_fn = pre_blk[:pre_blk.index("\n}") + 2]
        assert "set_device" not in pre_fn, rel
        assert "rtc::build(" not in pre_fn, rel

    rtc_cc = (cpp / "common" / "rtc_build.cc").read_text(encoding="utf-8")
    assert "static std::mutex rocm_rtc_mu;" in rtc_cc

    fft_py = (REPO_ROOT / "src" / "ffi" / "fft.py").read_text(encoding="utf-8")
    for dead in (
        "_RTC_FFI_PREP_SEQ",
        "def _has_cached_rtc_image(",
        "def _active_gemm_prewarm_program(",
        "def _lg_project_prewarm_program(",
        "def _active_subspace_prewarm_program(",
    ):
        assert dead not in fft_py, f"Legacy JAX prewarm {dead!r} must be removed"
    for live in (
        'c_symbol="lrx_active_gemm_prebuild"',
        'c_symbol="lrx_lg_project_prebuild"',
        'c_symbol="lrx_active_subspace_prebuild"',
    ):
        assert live in fft_py


def test_w48_pure_c_rtc_prebuild_zero_jax_compile_cuda_and_rocm(monkeypatch, tmp_path):
    """Verify prewarm_active_gemm / prewarm_lg_project / prewarm_active_subspace invoke pure-C
    background prebuild with ZERO jax.jit / jax.default_device / _compile_sequence mutations
    across both CUDA and ROCM at P=1 and P=8 (cold, warm, non-owner, and older .so fallback).
    """
    from types import SimpleNamespace
    import numpy as np
    import jax
    import lxkit
    from common import jax_compile_cache as jcc
    from ffi import fft as F
    from ffi.common import ffi_loader
    import ffi.gate as ffi_gate

    dev = SimpleNamespace(process_index=0, local_hardware_id=3)
    mesh = SimpleNamespace(devices=np.array([[dev]]), shape={"x": 1, "y": 1})

    # Hard guard: NONE of these prewarms may ever call jax.jit or jax.default_device!
    monkeypatch.setattr(jax, "jit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("jax.jit forbidden")))
    monkeypatch.setattr(
        jax, "default_device",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("jax.default_device forbidden")),
    )
    monkeypatch.setattr(F, "_XLA_REFERENCE", False)
    monkeypatch.setattr(ffi_loader, "probe_target", lambda *_a, **_k: (True, "ok"))
    monkeypatch.setattr(F, "_probe_distrib_la_target", lambda *_a, **_k: True)
    monkeypatch.setattr(lxkit, "user_cache_dir", lambda sub: tmp_path / sub)

    seq_before = getattr(jcc._STATE, "_compile_sequence", 0)

    for plat, suffix in (("CUDA", ""), ("ROCM", "_rocm")):
        monkeypatch.setattr(ffi_gate, "mesh_ffi_platform", lambda _m, _p=plat: _p)
        calls: list[tuple[str, int, bytes]] = []

        def _mk_fn(sym_name: str):
            def _fn(dev_id: int, cdir_b: bytes, why_buf, why_len: int) -> int:
                calls.append((sym_name, dev_id, cdir_b))
                return 0
            return _fn

        fake_lib = SimpleNamespace(**{
            f"lrx_active_gemm_prebuild{suffix}": _mk_fn("active_gemm"),
            f"lrx_lg_project_prebuild{suffix}": _mk_fn("lg_project"),
            f"lrx_active_subspace_prebuild{suffix}": _mk_fn("active_subspace"),
        })
        monkeypatch.setattr(ffi_loader, "loaded_lib", lambda _p, _l=fake_lib: _l)

        # 1) P=1 -> spawns background pure-C thread (even if a stale image file exists on disk;
        # exact keyed rtc::exists(prep.path) check lives in C++, preventing false-warm skips)
        monkeypatch.setattr(jax, "process_count", lambda: 1)
        assert F.prewarm_active_gemm(mesh) is True
        assert F.prewarm_lg_project(mesh) is True
        assert F.prewarm_active_subspace(mesh) is True
        F._drain_rtc_prewarm(platform=plat, _ffi_loader=SimpleNamespace(loaded_lib=lambda _p: fake_lib, get_lib=lambda _p: fake_lib))
        assert sorted(c[0] for c in calls) == ["active_gemm", "active_subspace", "lg_project"]
        assert all(c[1] == 3 for c in calls)

        # 2) P=8 -> ONLY owner rank executes pure-C prebuild; ALL 8 ranks register coordination
        # and perform ZERO Python-side os.makedirs / os.scandir filesystem RPCs.
        calls.clear()
        monkeypatch.setattr(os, "makedirs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no Python makedirs")))
        monkeypatch.setattr(os, "scandir", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no Python scandir")))
        monkeypatch.setattr(jax, "process_count", lambda: 8)
        coords: list[tuple[str, tuple[int, ...], int, str]] = []

        def _fake_reg(scope, leaders, *, drain_fn=None, my_rank=None, platform=None):
            if drain_fn is not None:
                drain_fn()
            coords.append((scope, leaders, my_rank, platform))
            return scope

        monkeypatch.setattr(F, "_register_prewarm_coordination", _fake_reg)
        for r in range(8):
            monkeypatch.setattr(F, "_cubin_cache_locality", lambda _d, _r=r: (False, _r, 8, "|node0"))
            got_ag = F.prewarm_active_gemm(mesh, leader_rank=2)
            got_lg = F.prewarm_lg_project(mesh, leader_rank=3)
            got_as = F.prewarm_active_subspace(mesh, leader_rank=1)
            assert got_ag is (r == 2)
            assert got_lg is (r == 3)
            assert got_as is (r == 1)

        assert sorted(c[0] for c in calls) == ["active_gemm", "active_subspace", "lg_project"]
        assert len(coords) == 24  # 8 ranks * 3 targets all registered coordination
        assert all(c[3] == plat for c in coords)

        # 3) Older .so lacking prebuild symbols -> clean False, no JAX fallback
        calls.clear()
        empty_lib = SimpleNamespace()
        monkeypatch.setattr(ffi_loader, "loaded_lib", lambda _p, _l=empty_lib: _l)
        monkeypatch.setattr(ffi_loader, "get_lib", lambda _p, _l=empty_lib: _l)
        assert F.prewarm_active_gemm(mesh, leader_rank=2) is False
        assert F.prewarm_lg_project(mesh, leader_rank=3) is False
        assert F.prewarm_active_subspace(mesh, leader_rank=1) is False
        assert calls == []

    assert getattr(jcc._STATE, "_compile_sequence", 0) == seq_before


