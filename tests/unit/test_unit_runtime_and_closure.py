"""Consolidated LORRAX test suite: ``tests/unit/test_unit_runtime_and_closure.py``.

Covers: test_native_closure, test_jax_window, test_runtime_cpu_arenas, test_runtime_image, test_module_cubin_store, test_cpu_cache_topology, test_cpu_compile_heap, test_cpu_shared_ram_capacity, test_ordered_collectives, test_ordered_small_gather_cpu.
"""
from __future__ import annotations

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401


# ==========================================================================
# Source: tests/test_native_closure.py
# ==========================================================================
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from lxkit import native_provider as npv

REPO = Path(__file__).resolve().parents[2]


def test_rocm_acceptance_uses_exact_recorded_files_in_a_cold_process(tmp_path, monkeypatch):
    """No shell RPATH can find this MPI; production preloads must find it.

    This tiny ELF fixture tests the loader/verifier protocol, not GPU kernels.
    A conflicting live provider, stale/missing record and wrong ABI must refuse.
    """
    compiler = shutil.which("cc")
    if compiler is None or not sys.platform.startswith("linux"):
        pytest.skip("the cold ELF acceptance fixture needs Linux and a C compiler")
    providers = tmp_path / "providers"
    providers.mkdir()
    mpi = providers / "libmpi_gnu_123.so.12"
    abi = int((REPO / "src/ffi/cpp/common/lorrax_ffi_abi.h").read_text().split(
        "#define LORRAX_FFI_ABI_VERSION ")[1].split()[0])

    def build(path, body, extra=()):
        source = path.with_suffix(".c")
        source.write_text(body)
        subprocess.run([compiler, "-shared", "-fPIC", str(source),
                        "-Wl,-soname," + path.name, "-o", str(path), *extra], check=True)

    build(mpi, "int fixture_mpi(void) { return 17; }")
    build(providers / "librccl.so.1", "int fixture_rccl(void) { return 1; }")
    blas = providers / "libopenblas.so.0"
    build(blas, "int fixture_blas(void) { return 1; }")
    build(providers / "librocblas.so.5", "int fixture_gpu_blas(void) { return 1; }")
    elpa = providers / "libelpa.so.21"
    build(elpa, "extern int fixture_blas(void), fixture_gpu_blas(void); "
                "int fixture_elpa(void) { return fixture_blas()+fixture_gpu_blas(); }",
          [str(blas), str(providers / "librocblas.so.5")])
    leg = tmp_path / "liblorrax_ffi_rocm.so"
    build(leg, f'''extern int fixture_mpi(void), fixture_elpa(void);
        int lorrax_ffi_rocm_abi_version(void) {{ return {abi}; }}
        const char *lorrax_ffi_rocm_build_config(void) {{
            return "leg=rocm abi={abi} phdf5=1";
        }}
        int PhdfFixtureFfi(void) {{ return fixture_mpi()+fixture_elpa(); }}
        void ElpaFixtureFfi(void) {{}}
        void KDftFixtureFfi(void) {{}}
        ''', [str(mpi), str(elpa)])
    writer = _writer()
    monkeypatch.setattr(writer, "plugin_dirs", lambda *a: [])
    assert writer.main([str(leg), "--process-dir", str(providers)]) == 0
    env = dict(os.environ, LORRAX_ROOT=str(REPO),
               LORRAX_GATE_FFTW_PY=sys.executable,
               LORRAX_FFI_VERIFY_STRICT="1", LORRAX_FFI_EXPECT_MPI=mpi.name)
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "LORRAX_FFI_VERIFY_ENV",
                "LORRAX_FFI_EXPECT_PEER_SO", "LORRAX_FFI_VERIFY",
                "LORRAX_PHDF5_STAGE", "LORRAX_GATE_ONE_HDF5"):
        env.pop(key, None)
    unresolved = subprocess.run(["ldd", str(leg)], env=env, capture_output=True, text=True)
    assert f"{mpi.name} => not found" in unresolved.stdout
    receipt = tmp_path / "live.tsv"
    probe = REPO / "scripts/verify_ffi_runtime.py"
    # The fresh child also proves that this acceptance path never imports JAX.
    code = ("import runpy,sys; m=runpy.run_path(sys.argv[1]); "
            "rc=m['main'](sys.argv[2:]); assert 'jax' not in sys.modules; sys.exit(rc)")
    command = [sys.executable, "-c", code, str(probe), str(leg),
               "--abi", str(abi), "--map-file", str(receipt)]
    good = subprocess.run(command, env=env, capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr
    assert f"{mpi.name}\t{mpi.resolve()}\n" in receipt.read_text()
    verify = ["bash", str(REPO / "scripts/verify_ffi_build.sh"), "--leg", "rocm", str(leg)]
    accepted = subprocess.run(verify, env=env, capture_output=True, text=True)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    assert "every gate ran and passed" in accepted.stdout
    assert "backend 'elpa'" in accepted.stdout
    numpy_blas = providers / "libscipy_openblas64_fixture.so"
    build(numpy_blas, "int fixture_numpy_blas64(void) { return 1; }")
    private_blas = subprocess.run(verify, env={**env, "LD_PRELOAD": str(numpy_blas)},
                                  capture_output=True, text=True)
    assert private_blas.returncode == 0, private_blas.stdout + private_blas.stderr
    # ELPA's OpenBLAS build is authenticated by its build/closure owner;
    # the removed SLATE-specific runtime gate 3d is no longer this protocol.
    wrong_mpi = subprocess.run(verify, env={**env, "LORRAX_FFI_EXPECT_MPI": "libmpi_gnu.so.12"},
                               capture_output=True, text=True)
    assert wrong_mpi.returncode != 0 and "GATE FAILED (1)" in wrong_mpi.stderr

    def refused(cmd=command, child_env=env):
        receipt.write_text("stale successful receipt")
        result = subprocess.run(cmd, env=child_env, capture_output=True, text=True)
        assert result.returncode != 0, result.stdout + result.stderr
        assert not receipt.exists()
        return result.stdout + result.stderr

    assert "ABI MISMATCH" in refused([*command[:-3], str(abi + 1), *command[-2:]])
    other = tmp_path / "other" / mpi.name
    other.parent.mkdir()
    build(other, "int fixture_mpi(void) { return 23; }")
    assert "copies of" in refused(child_env={**env, "LD_PRELOAD": str(other)})
    record = npv.closure_record_path(leg)
    saved = record.read_bytes()
    record.unlink()
    assert "closure" in refused()
    record.write_bytes(saved)
    mpi.write_bytes(mpi.read_bytes() + b"changed after build")
    assert "stale closure record" in refused()


def test_mapped_paths_deduplicates_segments_before_resolving_aliases(tmp_path, monkeypatch):
    first, second = tmp_path / "libfirst.so", tmp_path / "libsecond.so"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    alias = tmp_path / "libalias.so"
    alias.symlink_to(first)
    raw_paths = [str(first)] * 5 + [str(alias)] * 4 + [str(second)] * 3
    rows = [f"1000-2000 r--p 0000 00:00 1 {path}\n" for path in raw_paths]
    rows += [f"1000-2000 r--p 0000 00:00 1 {second} (deleted)\n",
             "1000-2000 rw-p 0000 00:00 0 [heap]\n"]
    maps_text = ["".join(rows)]
    realpath = npv.os.path.realpath
    calls = []

    def resolve(path):
        calls.append(path)
        return realpath(path)

    previous = {Path(resolve(line.rsplit(maxsplit=1)[-1]))
                for line in rows if "/" in line and not line.rstrip().endswith(" (deleted)")}
    assert len(calls) == 12
    calls.clear()
    monkeypatch.setattr(npv, "open", lambda *a, **k: io.StringIO(maps_text[0]), raising=False)
    monkeypatch.setattr(npv, "os", SimpleNamespace(path=SimpleNamespace(realpath=resolve)))
    assert npv._mapped_paths() == previous == {first, second}
    assert sorted(calls) == sorted({str(first), str(alias), str(second)})
    # The next scan resolves again, including a symlink changed in between.
    alias.unlink()
    alias.symlink_to(second)
    maps_text[0] = "".join(f"1000-2000 r--p 0000 00:00 1 {alias}\n" for _ in range(4))
    calls.clear()
    assert npv._mapped_paths() == {second}
    assert calls == [str(alias)]


class _Unusable(OSError):
    pass


def _writer():
    spec = importlib.util.spec_from_file_location(
        "write_checkout_closure", REPO / "src/ffi/cpp/stage/write_checkout_closure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tree:
    """A CUDA leg's world: the stage (cuSOLVERMp 0.9.1), the venv's CUDA wheels
    (what the JAX plugin maps), the pinned MPI/HDF5, and the toolkit that ships
    a cuSOLVERMp 0.8 and a second cray-mpich under the same SONAMEs."""

    def __init__(self, root: Path):
        self.root = root
        d = {k: root / k for k in ("stage", "wheels", "mpich", "hdf5", "sdk", "mpich91", "build")}
        for p in d.values():
            p.mkdir(parents=True)
        self.d = d
        self.leg = d["build"] / "liblorrax_ffi.so"
        files = {
            self.leg: b"leg-v1",
            d["stage"] / "libcusolverMp.so.0": b"cusolvermp-0.9.1",
            d["stage"] / "libcublasmp.so.0": b"cublasmp-0.10",
            d["wheels"] / "libcublas.so.13": b"cublas-pip",
            d["wheels"] / "libnccl.so.2": b"nccl-pip",
            d["mpich"] / "libmpi_gnu_123.so.12": b"mpich-9.0.1",
            d["hdf5"] / "libhdf5_parallel_gnu.so.310": b"hdf5-1.14.3.7",
            d["sdk"] / "libcusolverMp.so.0": b"cusolvermp-0.8",
            d["sdk"] / "libcublas.so.13": b"cublas-sdk",
            d["mpich91"] / "libmpi_gnu.so.12": b"mpich-9.1.0",
        }
        for f, body in files.items():
            f.write_bytes(body)
        self.needed = {
            self.leg.name: ["libcusolverMp.so.0", "libcublas.so.13",
                            "libhdf5_parallel_gnu.so.310", "libcuda.so.1", "libc.so.6",
                            "libfabric.so.1"],
            "libcusolverMp.so.0": ["libcublasmp.so.0", "libnccl.so.2", "libcublas.so.13"],
            "libcublasmp.so.0": ["libnccl.so.2"],
            "libhdf5_parallel_gnu.so.310": ["libmpi_gnu_123.so.12", "libz.so.1"],
        }

    def elf(self, path):
        name = Path(path).name
        return {npv._DT_NEEDED: self.needed.get(name, []), npv._DT_SONAME: [name]}

    def write(self, monkeypatch, **kw):
        monkeypatch.setattr(npv, "_elf_dynamic", self.elf)
        args = [str(self.leg), "--private-dir", str(self.d["stage"]),
                "--process-dir", str(self.d["wheels"]),
                "--library-dirs", f"{self.d['hdf5']}:{self.d['mpich']}:{self.d['sdk']}"]
        wr = _writer()
        monkeypatch.setattr(wr, "plugin_dirs", lambda py, prefix: [])
        return wr.main(args + kw.get("extra", []))

    def record(self):
        return npv.read_checkout_closure(self.leg, "CUDA", unusable_cls=_Unusable)

    def good_maps(self):
        """realpath -> SONAME, as /proc/self/maps would give after a clean start."""
        maps = {e.path: e.soname for e in self.record().entries}
        maps[self.leg] = self.leg.name
        maps[Path("/usr/lib64/libc.so.6")] = "libc.so.6"
        # h5py's auditwheel HDF5: a private SONAME, not a second libhdf5
        maps[self.root / "venv/h5py.libs/libhdf5-9e18f0c6.so.320.0.0"] = "libhdf5-9e18f0c6.so.320"
        return maps


@pytest.fixture
def tree(tmp_path, monkeypatch):
    t = Tree(tmp_path)
    assert t.write(monkeypatch) == 0
    monkeypatch.setattr(npv, "_ENFORCED", {})
    monkeypatch.setattr(npv, "_PLATFORM_LEG", {})
    monkeypatch.setattr(npv, "_REVERIFIED", [False])
    monkeypatch.setattr(npv, "_PRIVATE_HANDLES", {})
    monkeypatch.setattr(npv, "_EXPECTED_CACHE", {})
    monkeypatch.setattr(npv, "_DLOPEN_ORDER", [])
    return t


# ---------------------------------------------------------------- build side
# ---------------------------------------------------------------- record checks
def test_record_files_hashes_unknown_or_changed_times_and_keeps_known_fast_path(tmp_path):
    """A missing timestamp cannot authenticate same-size replacement bytes."""
    path = tmp_path / "librocblas.so.5"
    path.write_bytes(b"original")
    expected = npv._sha256(path)
    stamp = path.stat().st_mtime_ns
    calls = []

    def hasher(p):
        calls.append(p)
        return npv._sha256(p)

    def record(mtime):
        entry = npv.ClosureEntry(path.name, path, expected, 8, mtime, "process", "librocblas")
        return npv.ClosureRecord(tmp_path / "manifest.json", "ROCM", path,
                                 "0" * 64, (entry,), "0" * 64)

    for mtime, count in ((stamp, 0), (0, 1)):
        calls.clear()
        npv.check_record_files(record(mtime), hasher=hasher)
        assert len(calls) == count
    # An unchanged file with a new timestamp still passes by its bytes.
    os.utime(path, ns=(stamp, stamp + 1_000_000_000))
    calls.clear()
    npv.check_record_files(record(stamp), hasher=hasher)
    assert calls == [path]
    path.write_bytes(b"replaced")
    os.utime(path, ns=(stamp, stamp + 2_000_000_000))
    for mtime in (0, stamp):
        calls.clear()
        with pytest.raises(_Unusable, match="changed content since the build"):
            npv.check_record_files(record(mtime), hasher=hasher, unusable_cls=_Unusable)
        assert calls == [path]


# ---------------------------------------------------------------- the gate
def test_gate_requires_each_recorded_family_mapped_once_as_the_recorded_file(tree, monkeypatch):
    def check(maps, rec=None):
        return npv.check_closure_mapping([rec or tree.record()], maps, unusable_cls=_Unusable)

    verified = check(tree.good_maps())
    assert verified["libcusolverMp"][0] == tree.d["stage"] / "libcusolverMp.so.0"
    assert "libhdf5-9e18f0c6" not in verified

    # the wrong file (cudatoolkit's 0.8 under the same SONAME)
    maps = tree.good_maps()
    del maps[tree.d["stage"] / "libcusolverMp.so.0"]
    maps[tree.d["sdk"] / "libcusolverMp.so.0"] = "libcusolverMp.so.0"
    with pytest.raises(_Unusable) as exc:
        check(maps)
    msg = str(exc.value)
    assert msg.startswith("GATE native-closure: got ")
    assert str(tree.d["sdk"] / "libcusolverMp.so.0") in msg            # the wrong file
    assert str(tree.d["stage"] / "libcusolverMp.so.0") in msg          # the expected one
    assert "fix:" in msg and "LD_LIBRARY_PATH cannot fix this" in msg

    # a byte-identical copy elsewhere is the recorded file
    maps = tree.good_maps()
    del maps[tree.d["stage"] / "libcublasmp.so.0"]
    copy = tree.root / "elsewhere" / "libcublasmp.so.0"
    copy.parent.mkdir()
    copy.write_bytes(b"cublasmp-0.10")
    maps[copy] = "libcublasmp.so.0"
    check(maps)

    # two copies of a family refuse, even when one of them is the right file
    maps = tree.good_maps()
    maps[tree.d["mpich91"] / "libmpi_gnu.so.12"] = "libmpi_gnu.so.12"   # site-default MPI too
    with pytest.raises(_Unusable, match=r"got 2 copies of mpi mapped: .*mpich/.*mpich91/"):
        check(maps)
    maps = tree.good_maps()
    maps[tree.d["sdk"] / "libcublas.so.13"] = "libcublas.so.13"
    with pytest.raises(_Unusable, match="2 copies of libcublas"):
        check(maps)

    # a recorded family not mapped
    maps = tree.good_maps()
    del maps[tree.d["hdf5"] / "libhdf5_parallel_gnu.so.310"]
    with pytest.raises(_Unusable, match="no libhdf5 mapped"):
        check(maps)

    # every violation is named
    maps = tree.good_maps()
    for name in ("libcusolverMp.so.0", "libcublas.so.13"):          # the HPC SDK's copies too
        maps[tree.d["sdk"] / name] = name
    with pytest.raises(_Unusable) as exc:
        check(maps)
    lines = str(exc.value).splitlines()
    assert len(lines) == 2 and all(x.startswith("GATE native-closure: got 2 copies of ") for x in lines)
    assert any("libcusolverMp" in x for x in lines) and any("libcublas " in x for x in lines)

    # an attest entry is enforced only once mapped
    rec = tree.record()
    rccl = tree.d["wheels"] / "librccl.so.1"
    rccl.write_bytes(b"rccl-pip")
    attest = npv.ClosureEntry("librccl.so.1", rccl, npv._sha256(rccl), 8, 0, "attest", "librccl")
    rec = npv.ClosureRecord(rec.origin, rec.platform, rec.leg, rec.leg_sha256,
                            rec.entries + (attest,), rec.digest)
    maps = tree.good_maps()
    verified = check(maps, rec)                                        # not yet mapped: ok
    assert "librccl" not in verified
    assert len(npv._record_identity(rec, verified)) == 64
    other = tree.d["sdk"] / "librccl.so.1"
    other.write_bytes(b"rccl-opt")
    maps[other] = "librccl.so.1"
    with pytest.raises(_Unusable, match="librccl"):
        check(maps, rec)

    # the family comes from the SONAME, not the file name
    # (libopenblas.so.0 is mapped as libopenblas_zen-r0.3.28.so on Frontier)
    assert npv.library_family("libopenblas.so.0") == "libopenblas"
    # a system pthreads OpenBLAS beside the ELPA one is a second BLAS (Frontier, measured)
    for other_name in ("libopenblas_pthreads.so.0", "libopenblas_openmp.so.0", "libopenblasp.so.0",
                       "libopenblas64_.so.0"):
        assert npv.library_family(other_name) == "libopenblas", other_name
    assert npv.library_family("libscipy_openblas64_-ff84a88b.so") != "libopenblas"
    assert npv.library_family("libmpi_gnu_123.so.12") == npv.library_family("libmpich.so.12") == "mpi"
    assert npv.library_family("libsci_gnu_mp.so.6") == npv.library_family("libsci_gnu_123_mp.so.6")
    assert npv.library_family("libsci_gnu_mpi_mp.so.6") == "libsci_mpi"
    assert npv.library_family("libhdf5_hl_parallel_gnu.so.310") == "libhdf5_hl"
    assert npv.library_family("libhdf5-9e18f0c6.so.320") != "libhdf5"

    # identity: changes with any recorded library, is cached after enforcement, and a library
    # mapped after the leg opened is still refused at the first identity call
    before = npv.expected_closure_identity(tree.leg, "CUDA")
    (tree.d["wheels"] / "libnccl.so.2").write_bytes(b"nccl-pip-2.29")
    assert tree.write(monkeypatch) == 0
    assert npv.expected_closure_identity(tree.leg, "CUDA") != before
    with pytest.raises(npv.ClosureNotEnforced):
        npv.native_closure_identity("CUDA")
    maps = tree.good_maps()
    monkeypatch.setattr(npv, "_mapped_sonames", lambda: maps)
    rec = tree.record()
    enf = npv._enforce(rec, _Unusable, "")
    npv._ENFORCED[rec.leg] = enf
    npv._PLATFORM_LEG["CUDA"] = rec.leg
    ident = npv.native_closure_identity("CUDA")
    assert ident == enf.identity == npv.expected_closure_identity(tree.leg, "CUDA")
    assert len(ident) == 64 and npv.native_closure_identity() != ident
    monkeypatch.setattr(npv, "_REVERIFIED", [False])
    maps[tree.d["mpich91"] / "libmpi_gnu.so.12"] = "libmpi_gnu.so.12"
    with pytest.raises(OSError, match="2 copies of mpi"):
        npv.native_closure_identity("CUDA")


# ---------------------------------------------------------------- two legs, one process
# ---------------------------------------------------------------- sealed bundle
@pytest.mark.parametrize("platform", ["CUDA", "ROCM"])
def test_sealer_device_pairs_keep_source_closure_and_pin_guards(tmp_path, monkeypatch, platform):
    """Real writer/sealer/loader protocol over an ELF metadata fixture.

    Only ELF inspection is replaced; Git source identity, hashes, closure
    rewriting, immutable publication and loader pair refusal run unchanged.
    This does not certify any GPU kernel or vendor library.
    """
    import hashlib
    from lxkit import LEGS
    spec=importlib.util.spec_from_file_location("seal_bundle",REPO/"src/ffi/cpp/stage/seal_bundle.py")
    sealer=importlib.util.module_from_spec(spec);spec.loader.exec_module(sealer)
    source=tmp_path/"source";header=source/"src/ffi/cpp/common/lorrax_ffi_abi.h"
    header.parent.mkdir(parents=True);header.write_text("#define LORRAX_FFI_ABI_VERSION 14\n")
    subprocess.run(["git","init","-q",str(source)],check=True)
    subprocess.run(["git","-C",str(source),"add","."],check=True)
    subprocess.run(["git","-C",str(source),"-c","user.name=fixture","-c","user.email=fixture@example.invalid",
                    "commit","-qm","immutable native source"],check=True)
    revision=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    runtime_dir,private_dir=tmp_path/"runtime",tmp_path/"private"
    runtime_dir.mkdir();private_dir.mkdir()
    device=tmp_path/"artifacts"/platform/LEGS[platform].so_name
    host=tmp_path/"artifacts"/"host"/LEGS["cpu"].so_name
    for path in (device,host):path.parent.mkdir(parents=True);path.write_bytes(path.name.encode())
    mpi=runtime_dir/"libmpi_fixture.so.12";mpi.write_bytes(b"one MPI")
    collective=runtime_dir/("libnccl.so.2" if platform=="CUDA" else "librccl.so.1")
    collective.write_bytes(b"one plugin collective")
    private=private_dir/("libcusolverMp.so.0" if platform=="CUDA" else "libelpa_openmp.so.19")
    private.write_bytes(b"recorded private engine")
    needed={device.name:[private.name],host.name:[mpi.name],private.name:[mpi.name]}
    monkeypatch.setattr(npv,"_elf_dynamic",lambda p:{
        npv._DT_NEEDED:needed.get(Path(p).name,[]),npv._DT_SONAME:[Path(p).name]})
    writer=_writer();monkeypatch.setattr(writer,"plugin_dirs",lambda *a:[])
    for path in (device,host):
        assert writer.main([str(path),"--private-dir",str(private_dir),
                            "--process-dir",str(runtime_dir)])==0
        (path.parent/"PROVENANCE").write_text(
            f"git_rev={revision}\ngit_dirty=no\nsha256={hashlib.sha256(path.read_bytes()).hexdigest()}\n")
    # Pytest fixtures live under /tmp; retain the production guard against
    # one designated purgeable directory rather than disabling path checks.
    purgeable=tmp_path/"purgeable"
    monkeypatch.setattr(sealer,"_SCRATCH_ROOTS",(str(purgeable),))
    for name in ("SCRATCH","PSCRATCH","TMPDIR"):monkeypatch.delenv(name,raising=False)
    search={}
    monkeypatch.setattr(sealer,"_elf_dynamic",lambda p:(Path(p).name,tuple(needed.get(Path(p).name,[])),
        search.get(Path(p),[("RUNPATH","$ORIGIN")])))
    selected={"cuda" if platform=="CUDA" else "rocm":device}
    def seal(output,**kw):
        return sealer.seal(root=source,host=host,output=output,private=kw.pop("private",[private]),**selected,**kw)
    output=tmp_path/"release"
    assert sealer.main(["--root",str(source),"--"+platform.lower(),str(device),"--host",str(host),
                        "--output",str(output),"--private-lib",str(private)])==0
    manifest=output/sealer.MANIFEST
    att=npv._read_bundle(manifest,expected_abi=14,unusable_cls=_Unusable)
    assert set(att.libraries)==set(att.closures)=={platform,"cpu"}
    assert att.source_revision==revision and att.private_libraries==(output/"lib"/private.name,)
    assert all(not p.is_symlink() and not p.stat().st_mode&0o222 for p in [manifest,*att.libraries.values(),*att.private_libraries])
    # Real sealed records omit external mtimes. Both legs must revalidate the
    # shared runtime bytes, even at the same path and size, before loading.
    for record in att.closures.values():
        npv.check_record_files(record, unusable_cls=_Unusable)
    mpi.write_bytes(b"two MPI")
    for record in att.closures.values():
        with pytest.raises(_Unusable, match="changed content since the build"):
            npv.check_record_files(record, unusable_cls=_Unusable)
    mpi.write_bytes(b"one MPI")
    specs={name:{"env":LEGS[name].so_env,"so_name":LEGS[name].so_name,"build_hint":"fixture"}
           for name in (platform,"cpu")}
    env={LEGS[name].so_env:str(path) for name,path in att.libraries.items()}
    assert npv.locate_library(platform,specs=specs,candidates={},expected_abi=14,environ=env)==att.libraries[platform]
    candidates={name:[path] for name,path in att.libraries.items()}
    assert npv.locate_library(platform,specs=specs,candidates=candidates,expected_abi=14,environ={})==att.libraries[platform]
    for missing in (platform,"cpu"):
        with pytest.raises(_Unusable,match="partial sealed-bundle"):
            npv.locate_library(platform,specs=specs,candidates=candidates,expected_abi=14,
                               environ={k:v for k,v in env.items() if k!=LEGS[missing].so_env},unusable_cls=_Unusable)
    with pytest.raises(_Unusable,match="mixed native provider"):
        npv.locate_library(platform,specs=specs,candidates={},expected_abi=14,
                           environ={**env,LEGS['cpu'].so_env:str(host)},unusable_cls=_Unusable)
    with pytest.raises(_Unusable,match="bundle ABI mismatch"):
        npv._read_bundle(manifest,expected_abi=15,unusable_cls=_Unusable)
    with pytest.raises(FileExistsError):seal(output)
    with pytest.raises(RuntimeError,match="select exactly one"):
        sealer.seal(root=source,cuda=device,rocm=device,host=host,output=tmp_path/'bad',private=[private])
    with pytest.raises(SystemExit):
        sealer._parser().parse_args(["--cuda",str(device),"--rocm",str(device),"--host",str(host),"--output",str(tmp_path/'bad_cli')])
    search[device]=[("RUNPATH",str(purgeable))]
    with pytest.raises(RuntimeError,match="scratch or build directory"):seal(tmp_path/"bad_search")
    del search[device]
    stamp=host.parent/"PROVENANCE";original=stamp.read_text()
    stamp.write_text(original.replace(revision,"0"*40))
    with pytest.raises(RuntimeError,match="bundle source"):seal(tmp_path/"bad_source")
    stamp.write_text(original)
    with pytest.raises(RuntimeError,match="incomplete private dependency"):seal(tmp_path/"missing_private",private=[])
    wrong=tmp_path/"wrong"/private.name;wrong.parent.mkdir();wrong.write_bytes(b"different private engine")
    with pytest.raises(RuntimeError,match="not the file.*built and.*verified"):
        seal(tmp_path/"wrong_private",private=[wrong])
    assert not (tmp_path/"wrong_private").exists() and not list(tmp_path.glob('.wrong_private.tmp-*'))
    # The output is immutable, but owner tampering must still fail its hash.
    sealed=att.libraries[platform];sealed.chmod(0o644);sealed.write_bytes(b"changed");sealed.chmod(0o444)
    with pytest.raises(_Unusable,match="byte-size mismatch|SHA-256 mismatch"):
        npv._read_bundle(manifest,expected_abi=14,unusable_cls=_Unusable)

# ---------------------------------------------------------------- launch libraries


# ==========================================================================
# Source: tests/test_jax_window.py
# ==========================================================================
from importlib import metadata, util
from pathlib import Path
from types import SimpleNamespace

from lxkit import LEGS, startup_gpu_leg
from runtime import jax_support as js


def test_window_table_per_leg():
    assert set(js.SUPPORTED_WINDOWS) == set(LEGS)
    for leg in LEGS:
        assert js.in_window((0, 12, 0), leg) and js.in_window((0, 12, 7), leg)
        for refused in ((0, 9, 0), (0, 9, 2), (0, 10, 0), (0, 11, 9), (0, 13, 0)):
            assert not js.in_window(refused, leg), (leg, refused)
    assert js.in_window((0, 9, 1), "ROCM")
    assert not js.in_window((0, 9, 1), "CUDA") and not js.in_window((0, 9, 1), "cpu")
    # 0.9.1's compile-cache hook has no host_callbacks; 0.12's does.
    key = ("jax._src.compilation_cache", "get_executable_and_time")
    assert js.required_private_params((0, 9, 1))[key][0][-1] == "executable_devices"
    assert js.required_private_params((0, 12, 0))[key][0][-1] == "host_callbacks"


def test_final_releases_in_preflight_and_runtime(monkeypatch, capsys):
    """Both guards reject prereleases even when their numeric tuple is supported."""
    path = Path(__file__).resolve().parents[2] / "tools" / "require_jax.py"
    spec = util.spec_from_file_location("require_jax_release_fixture", path)
    preflight = util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    cpu = SimpleNamespace(installed_plugin_names=lambda: (),
                          startup_gpu_leg=lambda **kwargs: None)
    monkeypatch.setattr(preflight, "_load",
                        lambda name, path: js if path == preflight._JAX_SUPPORT else cpu)
    versions = {"jax": "0.12.0.1", "jaxlib": "0.12.0.1"}
    monkeypatch.setattr(metadata, "version", lambda name: versions[name])
    monkeypatch.setattr(js, "describe", lambda: dict(
        version=versions["jax"], version_info=(0, 12, 0, 1), file="jax",
        jaxlib_version=versions["jaxlib"], jaxlib_version_info=(0, 12, 0, 1),
        jaxlib_file="jaxlib", is_dev_build=False))
    for version in ("0.12.0.1", "0.12.0.1.post1", "0.12.0.1+vendor.1",
                    "0.12.0.1.post1+vendor.1"):
        versions.update(jax=version, jaxlib=version)
        assert js.release_version_info(version) == (0, 12, 0, 1)
        assert not js.check_version("cpu", plugin_names=())
        assert preflight.main() == 0
    assert js.release_version_info("0.9.1+rocm7.14.1") == (0, 9, 1)
    for version in ("0.12.1.dev20261023", "0.12.1a1", "0.12.1b1", "0.12.1rc1"):
        assert not js.release_version_info(version)
        for package in versions:
            versions.update(jax="0.12.0.1", jaxlib="0.12.0.1")
            versions[package] = version
            assert any("not a final public release" in p
                       for p in js.check_version("cpu", plugin_names=()))
            assert preflight.main() == 86
            assert "JAX_ENV_REFUSED" in capsys.readouterr().err
    versions.update(jax="0.12.0.1", jaxlib="0.12.0.1")
    info = js.describe()
    info["is_dev_build"] = True
    monkeypatch.setattr(js, "describe", lambda: info)
    assert any("declares a development build" in p
               for p in js.check_version("cpu", plugin_names=()))


def test_window_leg_is_the_startup_leg(tmp_path, monkeypatch):
    (tmp_path / "jax_plugins" / "xla_rocm7").mkdir(parents=True)
    no_dev = dict(exists=lambda pattern: False)
    # JAX_PLATFORMS naming a device leg wins; a forced-CPU process keys the
    # installed plugin's leg; with neither there is no device leg ("cpu").
    assert startup_gpu_leg(path=[], environ={"JAX_PLATFORMS": "cuda,cpu"}, **no_dev).key == "CUDA"
    assert startup_gpu_leg(path=[str(tmp_path)], environ={"JAX_PLATFORMS": "cpu"},
                           **no_dev).key == "ROCM"
    assert startup_gpu_leg(path=[], environ={"JAX_PLATFORMS": "cpu"}, **no_dev) is None
    monkeypatch.setenv("JAX_PLATFORMS", "rocm")
    assert js.window_leg() == "ROCM"


def test_gpu_wheel_public_versions(monkeypatch):
    def installed(packages):
        def version(name):
            if name not in packages:
                raise metadata.PackageNotFoundError(name)
            return packages[name]
        monkeypatch.setattr(metadata, "version", version)

    for prefix, version, names, packages in (
        ("", "0.12.0.1", (), {}),
        ("xla_cuda", "0.12.0.1", ("xla_cuda13",), {"jax-cuda13-plugin": "0.12.0.1", "jax-cuda13-pjrt": "0.12.0.1"}),
        ("xla_rocm", "0.9.1", ("xla_rocm7",), {"jax-rocm7-plugin": "0.9.1+rocm7.14.1", "jax-rocm7-pjrt": "0.9.1+rocm7.14.1"}),
        ("xla_rocm", "0.12.0", ("xla_rocm7",), {"jax-rocm7-plugin": "0.12.0", "jax-rocm7-pjrt": "0.12.0"}),
    ):
        installed(packages)
        assert not js.check_gpu_packages(version, prefix, names)

    for packages in (
        {"jax-rocm7-plugin": "0.12.0", "jax-rocm7-pjrt": "0.12.0"},
        {"jax-rocm7-plugin": "0.12.0.1"},
        {"jax-rocm7-pjrt": "0.12.0.1"},
        {"jax-rocm7-plugin": "unknown", "jax-rocm7-pjrt": "0.12.0.1"},
        {"jax-rocm7-plugin": "0.12.0.1.post1", "jax-rocm7-pjrt": "0.12.0.1"},
        {},
    ):
        installed(packages)
        assert js.check_gpu_packages("0.12.0.1", "xla_rocm", ("xla_rocm7",)), packages
    assert js.check_gpu_packages("0.12.0.1", "xla_rocm", ())
    installed({"jax-cuda13-plugin": "0.12.0.1", "jax-cuda13-pjrt": "0.12.0.1",
               "jax-cuda12-plugin": "0.12.0", "jax-cuda12-pjrt": "0.12.0"})
    assert js.check_gpu_packages("0.12.0.1", "xla_cuda", ("xla_cuda12", "xla_cuda13"))
    assert js.check_gpu_packages("unknown", "xla_cuda", ("xla_cuda13",))


def test_gpu_wheel_gate_preflight_and_forced_cpu(tmp_path, monkeypatch, capsys):
    """The metadata preflight and in-process gate reject the same stale ROCm pair."""
    (tmp_path / "jax_plugins" / "xla_rocm7").mkdir(parents=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    versions = {"jax": "0.12.0.1", "jaxlib": "0.12.0.1",
                "jax-rocm7-plugin": "0.12.0", "jax-rocm7-pjrt": "0.12.0"}
    monkeypatch.setattr(metadata, "version", lambda name: versions[name])
    monkeypatch.setattr(js, "describe", lambda: dict(
        version=versions["jax"], version_info=(0, 12, 0, 1), file="jax",
        jaxlib_version=versions["jaxlib"], jaxlib_version_info=(0, 12, 0), jaxlib_file="jaxlib"))
    assert js.window_leg() == "ROCM"
    assert len(js.check_version()) == 2
    path = Path(__file__).resolve().parents[2] / "tools" / "require_jax.py"
    spec = util.spec_from_file_location("require_jax_fixture", path)
    preflight = util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    assert preflight.main() == 86
    assert "jax-rocm7-plugin" in capsys.readouterr().err
    versions.update({"jax-rocm7-plugin": "0.12.0.1", "jax-rocm7-pjrt": "0.12.0.1"})
    assert not js.check_version()
    assert preflight.main() == 0


# ==========================================================================
# Source: tests/test_runtime_cpu_arenas.py
# ==========================================================================
import ctypes
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

from runtime.blas_env import tune_cpu_malloc_arenas


class ArenaPolicy(unittest.TestCase):
    def setUp(self):
        # This policy reads backend state without initializing it. Keep the
        # decision tests independent of a test runner's already-live backend.
        scope=patch('runtime.blas_env.sys',SimpleNamespace(modules={}))
        scope.start()
        self.addCleanup(scope.stop)
        self.env={}
        scope=patch('runtime.blas_env.os',SimpleNamespace(environ=self.env))
        scope.start()
        self.addCleanup(scope.stop)

    def test_accelerator_does_not_open_libc(self):
        with patch('ctypes.CDLL', side_effect=AssertionError('unexpected libc open')):
            self.assertFalse(tune_cpu_malloc_arenas('cuda,cpu')['applied'])
            self.assertFalse(tune_cpu_malloc_arenas('rocm')['applied'])

    def test_existing_accelerator_client_wins_over_environment(self):
        fake=SimpleNamespace(modules={'jax._src.xla_bridge':SimpleNamespace(_default_backend='cuda')})
        with patch('runtime.blas_env.sys',fake), \
                patch('ctypes.CDLL',side_effect=AssertionError('unexpected libc open')):
            self.assertFalse(tune_cpu_malloc_arenas('cpu')['applied'])

    def test_caller_arena_choices_win(self):
        for values in ({'MALLOC_ARENA_MAX':'7'}, {'MALLOC_ARENA_MAX':''},
                       {'GLIBC_TUNABLES':'glibc.malloc.arena_max=5'}):
            self.env.clear()
            self.env.update(values)
            with self.subTest(values=values), \
                    patch('ctypes.CDLL',side_effect=AssertionError('unexpected libc open')):
                self.assertFalse(tune_cpu_malloc_arenas('cpu')['applied'])

    def test_missing_or_rejecting_glibc(self):
        with patch('ctypes.CDLL',return_value=object()):
            self.assertEqual(tune_cpu_malloc_arenas('cpu')['reason'],'not glibc')
        libc=Mock(gnu_get_libc_version=Mock(),mallopt=Mock(return_value=0))
        with patch('ctypes.CDLL',return_value=libc):
            self.assertFalse(tune_cpu_malloc_arenas('cpu')['applied'])
            libc.mallopt.assert_called_once_with(-8,2)


def actual_cpu_startup():
    import runtime
    stack=runtime.initialize_communicator_stack()
    import jax
    if jax.local_devices()[0].platform!='cpu':
        raise RuntimeError('this integration check requires CPU ranks')
    policy=stack.facts['malloc_tune']['cpu_arenas']
    if 'MALLOC_ARENA_MAX' in os.environ or any(
            v.startswith('glibc.malloc.arena_max=')
            for v in os.environ.get('GLIBC_TUNABLES','').split(':')):
        assert not policy['applied'],policy
    else:
        assert policy['applied'] and policy['maximum']==2,policy
        libc=ctypes.CDLL(None)
        libc.fopen.argtypes=[ctypes.c_char_p,ctypes.c_char_p]
        libc.fopen.restype=ctypes.c_void_p
        libc.fclose.argtypes=[ctypes.c_void_p]
        libc.malloc_info.argtypes=[ctypes.c_int,ctypes.c_void_p]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'malloc.xml'
            stream=libc.fopen(str(p).encode(),b'w')
            assert stream and libc.malloc_info(0,stream)==0
            libc.fclose(stream)
            arenas=len(ET.parse(p).getroot().findall('heap'))
        assert arenas<=2,arenas
        print(f'CPU_ARENAS PASS rank={jax.process_index()} actual_arenas={arenas}',flush=True)
    runtime.finalize_process(0)


# ==========================================================================
# Source: tests/test_runtime_image.py
# ==========================================================================
import fcntl
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "runtime_image.sh"

pytestmark = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("flock") and shutil.which("tar")),
    reason="needs bash, flock and GNU tar")


def _run(*args, env=None, check=True):
    return subprocess.run(["bash", str(SCRIPT), *map(str, args)], env=env,
                          capture_output=True, text=True, check=check)


def _make_tree(root: Path) -> dict[str, int]:
    (root / "lorrax" / "lib").mkdir(parents=True)
    mt = {}
    for i in range(20):
        p = root / "lorrax" / "lib" / f"f{i}.so"
        p.write_bytes(os.urandom(1000 + i))
        os.utime(p, ns=(1_792_812_330_754_568_034 + i, 1_792_812_330_754_568_034 + i))
        mt[str(p)] = p.stat().st_mtime_ns
    return mt


def test_pack_restore_concurrent_and_clean(tmp_path):
    tree = tmp_path / "node" / "rt-a"
    mtimes = _make_tree(tree)
    archive = tmp_path / "store" / "rt-a.tar"
    archive.parent.mkdir()
    _run("pack", tree, archive)
    assert archive.is_file() and Path(f"{archive}.meta").is_file()
    shutil.rmtree(tree)

    env = dict(os.environ)
    procs = [subprocess.Popen(["bash", str(SCRIPT), "restore", str(archive)],
                              env={**env, "SLURM_LOCALID": str(r)},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for r in range(4)]
    outs = [p.communicate() for p in procs]
    assert all(p.returncode == 0 for p in procs), outs
    assert all(o[0].strip() == str(tree) for o in outs)
    assert sum("restored" in o[1] for o in outs) <= 1          # one extraction (rank 0 reports)
    assert not list(tree.parent.glob(".rt-a.tmp.*"))
    for path, ns in mtimes.items():
        assert Path(path).stat().st_mtime_ns == ns, path

    # A second image of the same user on the node: held -> kept, unheld -> cleaned.
    other = tmp_path / "node" / "rt-b"
    _make_tree(other)
    (other / ".lorrax-image").write_text("b\n")
    foreign = tmp_path / "node" / "venv-x"                      # another tool's lock + dir
    foreign.mkdir(); (tmp_path / "node" / ".venv-x.lock").touch()
    lock = tmp_path / "node" / ".rt-b.use.lock"
    with open(lock, "a") as held:                               # a running process's shared lock
        fcntl.flock(held, fcntl.LOCK_SH)
        _run("clean", archive)
        assert other.is_dir()
    _run("clean", archive)
    assert not other.exists() and tree.is_dir() and foreign.is_dir()


def test_concurrent_runs_while_ranks_hold_the_image(tmp_path):
    """Four ranks `run` at once and keep running: a rank that restores must not
    wait for the others to exit (each holds its use lock for its lifetime)."""
    tree = tmp_path / "node" / "rt-d"
    _make_tree(tree)
    sel = tree / "lorrax" / "src" / "ffi" / "cpp" / "select_gpu.sh"
    sel.parent.mkdir(parents=True)
    sel.write_text('#!/usr/bin/env bash\nexec "$@"\n'); sel.chmod(0o755)
    archive = tmp_path / "rt-d.tar"
    _run("pack", tree, archive)
    shutil.rmtree(tree)
    procs = [subprocess.Popen(["bash", str(SCRIPT), "run", str(archive), "--", "sleep", "3"],
                              env={**os.environ, "SLURM_LOCALID": str(r), "SLURM_PROCID": str(r)},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for r in range(4)]
    try:
        outs = [p.communicate(timeout=30) for p in procs]
    except subprocess.TimeoutExpired:
        for p in procs:
            p.kill()
        pytest.fail("a rank waited on the image lock held by running ranks")
    assert all(p.returncode == 0 for p in procs), outs
    assert sum("restored" in o[1] for o in outs) == 1


def test_no_node_local_room_runs_from_one_shared_copy(tmp_path):
    """No node-local directory has room (df reports 1 byte free): the node links the
    canonical path to ONE extracted copy beside the archive and says why; cleaning that
    image later removes the link, never the shared copy other nodes use."""
    tree = tmp_path / "node" / "rt-e"
    mtimes = _make_tree(tree)
    store = tmp_path / "prefix" / "images"
    store.mkdir(parents=True)
    archive = store / "rt-e.tar"
    _run("pack", tree, archive)
    shutil.rmtree(tree)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "df").write_text("#!/bin/sh\necho 'Filesystem 1B-blocks Used Available Use% Mounted'\n"
                             "echo 'x 100 99 1 99% /'\n")
    (fake / "df").chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "LORRAX_IMAGE_ROOTS": ""}
    r = _run("restore", archive, env=env)
    shared = tmp_path / "prefix" / "unpacked" / "rt-e"
    assert "no node-local directory holds" in r.stderr and str(shared) in r.stderr, r.stderr
    assert tree.is_symlink() and Path(os.readlink(tree)) == shared
    for path, ns in mtimes.items():
        assert Path(path).stat().st_mtime_ns == ns, path
    other = tmp_path / "node" / "rt-f"                       # a later image restored normally
    _make_tree(other)
    archive_f = tmp_path / "rt-f.tar"
    _run("pack", other, archive_f)
    _run("clean", archive_f)
    assert not tree.exists() and not tree.is_symlink() and shared.is_dir()


def test_reused_release_id_refuses(tmp_path):
    tree = tmp_path / "node" / "rt-c"
    _make_tree(tree)
    archive = tmp_path / "rt-c.tar"
    _run("pack", tree, archive)
    assert _run("pack", tree, archive, check=False).returncode != 0   # never repacked
    (tree / ".lorrax-image").write_text("some-other-id\n")
    r = _run("restore", archive, check=False)
    assert r.returncode != 0 and "release id" in r.stderr


# ==========================================================================
# Source: tests/test_module_cubin_store.py
# ==========================================================================
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


_spec = importlib.util.spec_from_file_location(
    'module_cubin_store', Path(__file__).resolve().parents[2]
    / 'config/perlmutter/module/cubin_store.py')
store = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(store)


class StoreAssets(unittest.TestCase):
    def test_accepted_copy_and_refusals(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, source = root/'cache', root/'source'
            cache.mkdir(); source.mkdir()
            (source/'SOURCE_COMMIT').write_text('revision\n')
            payload = root/'pruneable-image'
            payload.write_bytes(b'asset-copy fixture; native-key validation belongs to rtc_build')
            (cache/'image.cubin').symlink_to(payload)
            receipt = root/'receipt.json'
            receipt.write_text(json.dumps(dict(source_revision='revision',
                bundle_id='bundle', cache=str(cache), device_kind='test')))
            self.assertEqual(store.capture(receipt, source), 1)
            captured = source/'cubin_store'
            self.assertFalse((captured/'image.cubin').is_symlink())
            payload.unlink()
            self.assertEqual(store.verify(captured, 'revision', 'bundle')['images'][0]['bytes'],
                             (captured/'image.cubin').stat().st_size)
            destination = root/'published'
            self.assertEqual(store.copy(captured, destination, 'revision', 'bundle'), 1)
            self.assertEqual((captured/'image.cubin').read_bytes(),
                             (destination/'image.cubin').read_bytes())
            for revision, bundle in [('other', 'bundle'), ('revision', 'other')]:
                with self.assertRaisesRegex(ValueError, 'accepted source/bundle'):
                    store.verify(captured, revision, bundle)
            (captured/'image.cubin').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'image differs'):
                store.copy(captured, root/'refused', 'revision', 'bundle')
            self.assertFalse((root/'refused').exists())
            # No images is not a successful CUDA acceptance store.
            (cache/'image.cubin').unlink()
            with self.assertRaisesRegex(ValueError, 'inventory'):
                store.capture(receipt, source)


# ==========================================================================
# Source: tests/test_cpu_cache_topology.py
# ==========================================================================
from common.jax_compile_cache import _cpu_target_machine


def message(key, payload):
    size, encoded = len(payload), []
    while size >= 128:
        encoded.append(128 + size % 128)
        size //= 128
    return bytes([key, *encoded, size]) + payload


TYPE = b'type.googleapis.com/xla.CpuTopologyProto'
TARGET = message(0x2a, message(0x0a, b'x86_64') + message(0x1a, b'+avx2,' * 40))
UNKNOWN_CPU = b'\x38\x05'
UNKNOWN_ANY = b'\x1d\x00\x11\x22\x33'
PLATFORM = b'\x08\x02\x12\x03cpu\x1a\x02v1\x58\x3a'


def envelope(cpu, *, type_url=TYPE, platform=PLATFORM):
    packed = message(0x0a, type_url) + UNKNOWN_ANY + message(0x12, cpu)
    return platform + message(0x4a, packed)


def test_cpu_rank_records_share_one_key_without_losing_other_fields():
    wanted = TARGET + UNKNOWN_CPU
    for device in (b'\x0a\x00', b'\x0a\x02\x10\x01',
                   b'\x0a\x04\x10\x03\x18\x02'):
        raw = device + TARGET + UNKNOWN_CPU
        assert _cpu_target_machine(raw) == wanted
        assert _cpu_target_machine(envelope(raw)) == envelope(wanted)
    # A target feature, platform version or unknown field still changes identity.
    original = _cpu_target_machine(envelope(b'\x0a\x00' + wanted))
    for changed in (envelope(b'\x0a\x00' + wanted.replace(b'avx2', b'avx3')),
                    envelope(b'\x0a\x00' + wanted, platform=PLATFORM.replace(b'v1', b'v2')),
                    envelope(b'\x0a\x00' + wanted + b'\x40\x07')):
        assert _cpu_target_machine(changed) != original


def test_unknown_or_malformed_topology_retains_jax_identity():
    raw = b'\x0a\x02\x10\x01' + TARGET
    wrapped = envelope(raw)
    for unknown in (b'', b'not a topology', b'\x0a\x00',
                    envelope(raw, type_url=b'type.googleapis.com/other.Topology'),
                    envelope(raw, platform=PLATFORM.replace(b'cpu', b'gpu')),
                    raw[:-1], wrapped[:-1], wrapped + b'\x80',
                    envelope(b'\x0a\x01\x80' + TARGET),
                    envelope(b'\x0a\x00\x2a\x01\x80'),
                    wrapped + message(0x4a, b'')):
        assert _cpu_target_machine(unknown) == unknown


# ==========================================================================
# Source: tests/test_cpu_compile_heap.py
# ==========================================================================
import sys
import types
import unittest
from unittest.mock import Mock, patch

from common import jax_compile_cache as cache

MiB = 1 << 20
CPU = types.SimpleNamespace(platform="cpu")


class CpuCompileHeapTests(unittest.TestCase):
    def test_cumulative_growth_natural_fall_and_tiny_followup(self):
        state = cache._CacheState()
        runtime = types.SimpleNamespace(_MALLOC_TUNE=dict(applied=True, trim_mb=128))
        resident = [100, 140, 140, 200, 200, 240, 110, 110, 111, 20, 160, 30]
        info = Mock(return_value=types.SimpleNamespace(fordblks=256 * MiB))
        trim = Mock(return_value=1)
        with patch.object(cache, "_STATE", state), patch.dict(sys.modules, runtime=runtime), \
             patch.object(cache, "_cpu_compile_rss", side_effect=[x * MiB for x in resident]), \
             patch.object(cache, "_cpu_malloc_functions", return_value=(info, trim)):
            # Several individually subthreshold compiles accumulate past128MiB.
            for _ in range(3):
                cache._cpu_compile_heap(CPU)
                cache._cpu_compile_heap(CPU, after=True)
            self.assertEqual(state.cpu_heap_trims, 1)
            self.assertEqual(state.cpu_heap_rss, 110 * MiB)
            # A subsequent tiny compile does not scan or trim the free heap.
            cache._cpu_compile_heap(CPU)
            cache._cpu_compile_heap(CPU, after=True)
            self.assertEqual(info.call_count, 1)
            # A natural RSS fall lowers the watermark before a later compile.
            cache._cpu_compile_heap(CPU)
            self.assertEqual(state.cpu_heap_rss, 20 * MiB)
            cache._cpu_compile_heap(CPU, after=True)
        self.assertEqual(trim.call_count, 2)
        self.assertEqual(state.cpu_heap_trim_bytes, 260 * MiB)

    def test_live_heap_and_other_libc_are_not_reclaimed(self):
        state = cache._CacheState()
        runtime = types.SimpleNamespace(_MALLOC_TUNE=dict(applied=True, trim_mb=128))
        trim = Mock()
        info = Mock(return_value=types.SimpleNamespace(fordblks=64 * MiB))
        with patch.object(cache, "_STATE", state), patch.dict(sys.modules, runtime=runtime), \
             patch.object(cache, "_cpu_compile_rss", side_effect=[10 * MiB, 200 * MiB]), \
             patch.object(cache, "_cpu_malloc_functions", return_value=(info, trim)):
            cache._cpu_compile_heap(CPU)
            cache._cpu_compile_heap(CPU, after=True)
        trim.assert_not_called()
        with patch.object(cache, "_STATE", state), patch.dict(sys.modules, runtime=runtime), \
             patch.object(cache, "_cpu_compile_rss", return_value=200 * MiB), \
             patch.object(cache, "_cpu_malloc_functions", return_value=None):
            cache._cpu_compile_heap(CPU, after=True)
        self.assertEqual(state.cpu_heap_trims, 0)

    def test_gpu_and_allocator_opt_out_do_not_read_host_heap(self):
        runtime = types.SimpleNamespace(_MALLOC_TUNE=dict(applied=False))
        with patch.dict(sys.modules, runtime=runtime), \
             patch.object(cache, "_cpu_compile_rss", side_effect=AssertionError("unexpected RSS read")), \
             patch.object(cache, "_cpu_malloc_functions", side_effect=AssertionError("unexpected libc call")):
            for after in (False, True):
                cache._cpu_compile_heap(types.SimpleNamespace(platform="cuda"), after=after)
                cache._cpu_compile_heap(CPU, after=after)
            runtime._MALLOC_TUNE = dict(applied=True, trim_mb=-1)
            cache._cpu_compile_heap(CPU)
            cache._cpu_compile_heap(CPU, after=True)

    def test_persistent_hit_skips_cleanup_and_real_compile_keeps_result(self):
        compiler = types.ModuleType("jax._src.compiler")
        compiler.backend_compile_and_load = lambda *args, **kwargs: "live-executable"
        def request(backend, module):
            if module == "cache-hit":
                return "cached-executable"
            return compiler.backend_compile_and_load(backend, module, (), None, ())
        compiler.compile_or_get_cached = request
        jax = types.ModuleType("jax")
        src = types.ModuleType("jax._src")
        src.compiler = compiler
        jax._src = src
        state = cache._CacheState()
        with patch.object(cache, "_STATE", state), \
             patch.dict(sys.modules, {"jax": jax, "jax._src": src, "jax._src.compiler": compiler}), \
             patch.object(cache, "_cpu_compile_heap") as cleanup:
            cache._install_compile_counter()
            self.assertEqual(compiler.compile_or_get_cached(CPU, "cache-hit"), "cached-executable")
            cleanup.assert_not_called()
            self.assertEqual(compiler.compile_or_get_cached(CPU, "cold-module"), "live-executable")
            self.assertEqual(cleanup.call_args_list[0].args, (CPU,))
            self.assertEqual(cleanup.call_args_list[1].kwargs, {"after": True})
            self.assertEqual(state.compiles, 1)


# ==========================================================================
# Source: tests/test_cpu_shared_ram_capacity.py
# ==========================================================================
import numpy as np
import pytest


@pytest.mark.parametrize('small_deck', [False, True])
def test_cpu_room_accounts_for_host_pressure_without_charging_deck_as_reserve(monkeypatch, small_deck):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import gpu_utils
    from lxkit import memory, ordered_transient_bytes
    from lxkit.legs import HOST
    from runtime.aot_memory import compiled_new_bytes

    jax.config.update('jax_enable_x64', True)
    monkeypatch.setattr(memory, '_HOOK', dict(memory._HOOK))
    devices, processes, limit = jax.local_device_count(), 64, 256 << 20
    physical_reserve = limit * HOST.memory_reserve + ordered_transient_bytes()
    state = {'available': physical_reserve + (4 << 20)}
    reads, agreements = [], []
    def meminfo(field):
        reads.append(field)
        return ((limit if field == 'MemTotal' else state['available'])
                * processes * devices / 1e9)
    def agree(value):
        agreements.append(value)
        return value
    monkeypatch.setattr(gpu_utils, '_meminfo_gb', meminfo)
    monkeypatch.setattr(gpu_utils, '_processes_on_this_node', lambda: processes)
    monkeypatch.setattr(gpu_utils, 'minimum_process_budget_gb', agree)
    deck = (2 << 20) / 1e9 if small_deck else 0.
    gpu_utils.resolve_device_budget_gb(deck)
    mesh = Mesh(np.array(jax.devices('cpu')), ('rank',))
    prior = jax.device_put(np.ones((64, 64), complex), NamedSharding(mesh, P()))
    prior.block_until_ready()
    program = jax.jit(lambda: jnp.zeros((256, 256), jnp.complex128)).lower().compile()
    quote = compiled_new_bytes(program)
    first = memory.room(bucketed=False)
    assert abs(first - int(min(memory.run()['budget'] - memory._in_use(), 4 << 20))) <= 1
    assert first > quote
    # Only host pressure changes: the same JAX operands and executable survive.
    pressure = np.empty((devices, (15 << 18)), np.uint8)
    pressure.fill(1)
    state['available'] -= pressure.nbytes / devices
    count = len(agreements)
    second = memory.room(bucketed=False)
    assert len(agreements) == count + 1  # the existing room agreement only
    assert 0 < second < quote < first
    assert abs(second - int(state['available'] - physical_reserve)) <= 1
    with pytest.warns(RuntimeWarning, match='memory over budget'):
        memory.admit('CPU host cache beside compiled output', memory.priced(quote, 'actual compiled allocation'), second)
    np.testing.assert_array_equal(np.asarray(prior), 1)
    assert pressure.sum() == pressure.size
    assert reads.count('MemTotal') == 1 and reads.count('MemAvailable') >= 2
    # An explicit replay budget does not retain a previous run's host reader.
    memory.set_budget(1 << 30)
    assert memory._HOOK['available'] is None


def test_available_reader_is_ignored_for_accelerator_legs(monkeypatch):
    from types import SimpleNamespace
    from lxkit import memory, ordered_transient_bytes
    monkeypatch.setattr(memory, '_HOOK', dict(memory._HOOK))
    leg = SimpleNamespace(accelerator=True, memory_reserve=.18567,
                          outside_allowance=0., distributed_context=(0., ''), node_devices=4)
    monkeypatch.setattr(memory, '_leg', lambda: leg)
    def host_reader():
        raise AssertionError('a GPU room must not consume the CPU host-capacity reader')
    limit = 16_000_000_000
    budget = memory.resolve(total=limit, outside=0., available=host_reader)
    assert budget == limit * (1-leg.memory_reserve) - ordered_transient_bytes()
    assert memory._HOOK['available'] is None
    assert memory.room(bucketed=False) > 0


# ==========================================================================
# Source: tests/test_ordered_collectives.py
# ==========================================================================
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")


def _mesh(shape, names):
    import jax
    import numpy as np
    from jax.sharding import Mesh
    devs = jax.devices()
    if len(devs) < 4:
        import pytest
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(shape), names)


def _rank_fold(blocks):
    acc = blocks[0]
    for b in blocks[1:]:
        acc = acc + b
    return acc


def test_ordered_psum_is_the_rank_order_fold():
    """One-shot, slabbed and pytree ordered_psum / ordered_psum_scatter equal the library collective
    to round-off and the numpy rank-order fold bit for bit."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum, ordered_psum_scatter
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(3)
    for shape, names, ax in (((4,), ("r",), "r"), ((2, 2), ("x", "y"), ("x", "y"))):
        mesh = _mesh(shape, names)
        spec = P(names if len(names) > 1 else names[0])
        for dt in (np.float64, np.complex128):
            g = rng.standard_normal((4, 3, 8, 5))
            if dt == np.complex128:
                g = g + 1j * rng.standard_normal(g.shape)
            x = jnp.asarray(g.reshape(12, 8, 5))                       # rank r holds rows 3r..3r+2
            run = lambda f, out: jax.jit(shard_map(f, mesh=mesh, in_specs=spec, out_specs=out, check_vma=False))(x)
            a = np.asarray(run(lambda v: ordered_psum_scatter(v, ax, scatter_dimension=1, tiled=True), spec))
            b = np.asarray(run(lambda v: lax.psum_scatter(v, ax, scatter_dimension=1, tiled=True), spec))
            assert np.abs(a - b).max() <= 1e-14 * np.abs(b).max()
            want = np.concatenate([_rank_fold([g[j][:, 2 * p:2 * p + 2] for j in range(4)]) for p in range(4)], 0)
            assert a.tobytes() == want.tobytes()                      # bitwise: the rank-order fold
            h = jnp.asarray(g[:, :, :4, 0].reshape(12, 4))           # untiled: dimension of the axis size
            ua = np.asarray(jax.jit(shard_map(lambda v: ordered_psum_scatter(v, ax, scatter_dimension=1), mesh=mesh,
                                              in_specs=spec, out_specs=spec, check_vma=False))(h))
            ub = np.asarray(jax.jit(shard_map(lambda v: lax.psum_scatter(v, ax, scatter_dimension=1), mesh=mesh,
                                              in_specs=spec, out_specs=spec, check_vma=False))(h))
            assert np.abs(ua - ub).max() <= 1e-14 * np.abs(ub).max()
            y = jnp.asarray(g[:, :, :7, :3].reshape(12, 7, 3))       # 63 elements per rank: padded all-reduce
            ra = np.asarray(jax.jit(shard_map(lambda v: ordered_psum(v, ax), mesh=mesh, in_specs=spec,
                                              out_specs=P(), check_vma=False))(y))
            rb = np.asarray(jax.jit(shard_map(lambda v: lax.psum(v, ax), mesh=mesh, in_specs=spec,
                                              out_specs=P(), check_vma=False))(y))
            assert np.abs(ra - rb).max() <= 1e-14 * np.abs(rb).max()
            assert ra.tobytes() == _rank_fold([g[j][:, :7, :3] for j in range(4)]).tobytes()

    # Above the slab the reduction runs in a loop of slabs; the bits do not change
    # (the clamped last slab recomputes its overlap to the same bits).
    mesh = _mesh((2, 2), ("x", "y"))
    spec = P(("x", "y"))
    rng = np.random.default_rng(5)
    for shape, d in (((5, 12, 7), 1), ((3, 4, 1000), 2), ((1, 8, 33), 1)):
        g = rng.standard_normal((4,) + shape) + 1j * rng.standard_normal((4,) + shape)
        x = jnp.asarray(g.reshape((4 * shape[0],) + shape[1:]))
        m = shape[d] // 4
        want = np.concatenate([_rank_fold([np.take(g[j], np.arange(p * m, (p + 1) * m), axis=d) for j in range(4)])
                               for p in range(4)], 0)
        for slab in (1 << 40, 4096, 300, 1):       # one-shot, row slabs, column slabs, one element
            for vma in (False, True):
                f = jax.jit(shard_map(lambda v: ordered_psum_scatter(v, ("x", "y"), scatter_dimension=d, tiled=True,
                                                                       slab_bytes=slab),
                                      mesh=mesh, in_specs=spec, out_specs=spec, check_vma=vma))
                assert np.asarray(f(x)).tobytes() == want.tobytes(), (shape, slab, vma)
                fa = jax.jit(shard_map(lambda v: ordered_psum(v, ("x", "y"), slab_bytes=slab), mesh=mesh,
                                       in_specs=spec, out_specs=spec, check_vma=vma))
                full = np.asarray(fa(x)).reshape((4,) + shape)
                assert all(full[p].tobytes() == _rank_fold(list(g)).tobytes() for p in range(4)), (shape, slab, vma)

    # ``lax.psum`` is typed replicated under ``check_vma=True``, so ``out_specs=P()`` is legal;
    # ``ordered_psum`` must be too (one-shot and slabbed, pytree), with the rank-order bits.
    # Regression: head_correction._local_fold (hsuite gnppm, na_sc head) refused at trace time.
    rng = np.random.default_rng(13)
    g = rng.standard_normal((4, 3, 7, 5)) + 1j * rng.standard_normal((4, 3, 7, 5))
    x = jnp.asarray(g.reshape(12, 7, 5))
    want = _rank_fold(list(g)).tobytes()
    for slab in (1 << 40, 64):                       # one-shot, slabbed
        f = jax.jit(shard_map(lambda v: ordered_psum({"a": v, "b": 2 * v}, ("x", "y"), slab_bytes=slab),
                              mesh=mesh, in_specs=P(("x", "y")), out_specs={"a": P(), "b": P()},
                              check_vma=True))
        out = f(x)
        assert np.asarray(out["a"]).tobytes() == want, slab
        # partial axis: replicated over y only, varying over x
        h = jax.jit(shard_map(lambda v: ordered_psum(v, "y", slab_bytes=slab), mesh=mesh,
                              in_specs=P(("x", "y")), out_specs=P("x"), check_vma=True))
        assert np.asarray(h(x)).shape == (6, 7, 5)


# ==========================================================================
# Source: tests/test_ordered_small_gather_cpu.py
# ==========================================================================
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=144')


def _mesh__ordered_small_gather(world):
    import jax
    import numpy as np
    import pytest
    from jax.sharding import Mesh
    if len(jax.devices()) < world:
        pytest.skip(f'needs {world} virtual host devices')
    side = int(world ** .5)
    return Mesh(np.array(jax.devices()[:world]).reshape(side, side), ('x', 'y'))


def _fold(rows):
    import numpy as np
    out = np.array(rows[0], copy=True)
    for row in rows[1:]:
        out = out + row
    return out


def test_bounded_gather_is_literal_rank_order_and_has_no_all_to_all():
    import jax
    import os
    from unittest.mock import patch
    import numpy as np
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum, ordered_transient_bytes
    jax.config.update('jax_enable_x64', True)
    # Default path uses normal native collectives (all-reduce, 0 transient bytes) to 1e-12.
    assert ordered_transient_bytes() == 0
    mesh4 = _mesh__ordered_small_gather(4)
    rng = np.random.default_rng(71)
    sample = rng.standard_normal((4, 32))
    call_nat = jax.jit(shard_map(lambda x: ordered_psum(x[0], ('x', 'y')),
        mesh=mesh4, in_specs=P(('x', 'y'), None), out_specs=P(), check_vma=True))
    exe_nat = call_nat.lower(sample).compile()
    assert np.allclose(np.asarray(exe_nat(sample)), sample.sum(axis=0), rtol=1e-12, atol=1e-12)
    assert 'all-reduce(' in exe_nat.as_text() or 'all-reduce-start' in exe_nat.as_text()
    # Explicit opt-in LORRAX_ORDERED_REDUCTIONS=1 retains the bounded gather rank-order fold.
    with patch.dict(os.environ, {'LORRAX_ORDERED_REDUCTIONS': '1'}):
        for world in (4, 9, 16, 144):
            mesh = _mesh__ordered_small_gather(world)
            for dtype in (np.float32, np.float64, np.complex64, np.complex128):
                for length in (2, 500):  # includes L>P: q batches also use the bounded gather
                    rows = rng.standard_normal((world, length)).astype(dtype)
                    if np.dtype(dtype).kind == 'c':
                        rows += 1j * rng.standard_normal(rows.shape).astype(dtype)
                    large = 2. ** (24 if np.dtype(dtype).itemsize in (4, 8) and dtype != np.float64 else 53)
                    rows[0, 0], rows[1, 0], rows[2, 0] = large, 1, -large
                    call = jax.jit(shard_map(lambda x: ordered_psum(x[0], ('x', 'y')),
                        mesh=mesh, in_specs=P(('x', 'y'), None), out_specs=P(), check_vma=True))
                    exe = call.lower(rows).compile()
                    got = np.asarray(exe(rows))
                    assert got.tobytes() == _fold(rows).tobytes(), (world, dtype, length)
                    text = exe.as_text()
                    assert 'all-to-all(' not in text and 'all-to-all-start' not in text
                    assert 'all-gather(' in text or 'all-gather-start' in text


def test_gather_cap_boundary_partial_axes_and_pytree():
    import os
    from unittest.mock import patch
    import jax
    import numpy as np
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum
    import lxkit.collectives as C
    jax.config.update('jax_enable_x64', True)
    mesh = _mesh__ordered_small_gather(4)
    rows = np.arange(12, dtype=np.float64).reshape(4, 3) / 7
    needed = rows.nbytes
    with patch.dict(os.environ, {'LORRAX_ORDERED_REDUCTIONS': '1'}):
        for slab in (needed - 1, needed):
            call = jax.jit(shard_map(lambda x: ordered_psum(x[0], ('x', 'y'), slab_bytes=slab),
                mesh=mesh, in_specs=P(('x', 'y'), None), out_specs=P(), check_vma=True))
            exe = call.lower(rows).compile()
            assert np.asarray(exe(rows)).tobytes() == _fold(rows).tobytes()
            text = exe.as_text()
            assert ('all-to-all(' in text or 'all-to-all-start' in text) == (slab < needed)
        call = jax.jit(shard_map(lambda x: ordered_psum({'a': x, 'b': 2*x}, 'y'),
            mesh=mesh, in_specs=P(('x', 'y'), None), out_specs={'a': P('x', None), 'b': P('x', None)}, check_vma=True))
        result = call(rows)
        want = np.stack([_fold(rows[0:2]), _fold(rows[2:4])])
        assert np.asarray(result['a']).tobytes() == want.tobytes()
        assert np.asarray(result['b']).tobytes() == (2*want).tobytes()
        # The declared gather+two-partial footprint stays in the existing two slabs.
        old_mode = C._GUARD['mode']
        try:
            C._GUARD['mode'] = 'log'
            C._TRACE.clear()
            call = jax.jit(shard_map(lambda x: ordered_psum(x[0], ('x', 'y'), slab_bytes=needed),
                mesh=mesh, in_specs=P(('x', 'y'), None), out_specs=P(), check_vma=True))
            call.lower(rows).compile()
            assert C._TRACE and C._TRACE[-1]['extra_bytes'] <= 2*needed
        finally:
            C._GUARD['mode'] = old_mode
            C._TRACE.clear()


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_runtime_cpu_arenas.py
if __name__=='__main__':
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(ArenaPolicy))
    if not result.wasSuccessful(): raise SystemExit(1)
    actual_cpu_startup()
