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


def test_w48_kconv_outer_v6_zero_spill_invariants_and_outergeo_abi(tmp_path):
    """Verify Wave-48 MI250X kconv-outer-v6 zero-spill invariants & host/device OuterGeo ABI parity."""
    import re
    import shutil

    kdft = REPO_ROOT / "src" / "ffi" / "cpp" / "kdft"
    rocm_h = (kdft / "kconv_outer_kernel.h").read_text(encoding="utf-8")
    rocm_cc = (kdft / "kconv_outer_rocm_ffi.cc").read_text(encoding="utf-8")

    # Cache key bumped to kconv-outer-v6 + LRX_SADDR32 macro plumbed
    assert 'prog.extra_key = "kconv-outer-v6";' in rocm_cc
    assert '"-DLRX_SADDR32=" + std::to_string(saddr32)' in rocm_cc
    assert "kSaddrMaxElems" in rocm_cc

    # Zero-spill compiler barriers and register-pressure reductions in kconv_outer_kernel.h
    for tok in (
        'asm volatile("" : "+v"(tid) : "s"(salt));',
        "lrx_tid_in_phase(salt)",
        "lrx_tid_in_phase(p)",
        "lrx_ld_c2_u32(",
        "if ((kx & 1) == 1 && kx + 1 < NX) lrx_sched_barrier();",
        "if (xlim == XB)",
        "constexpr bool kPrefetchV = false;",
    ):
        assert tok in rocm_h, f"missing {tok!r} in kconv_outer_kernel.h"
    assert "prefetch_pc0" not in rocm_h
    assert "BeforeFwd" not in rocm_h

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

