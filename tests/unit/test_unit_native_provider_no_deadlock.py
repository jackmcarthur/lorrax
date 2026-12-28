"""Unit & concurrency stress tests for lock-free ELF64 PT_DYNAMIC SONAME inspection.

Guards against the Frontier P0 AB-BA deadlock between glibc's ``_dl_load_write_lock``
and the Python GIL caused by invoking a ``ctypes.CFUNCTYPE`` callback inside
``dl_iterate_phdr()`` while another thread runs ``dlopen`` / CPython ``import``.

Verifies:
1. Live ``/proc/self/maps`` parity: ``_elf_phdr_soname(p)`` matches
   ``(_elf_dynamic(p).get(_DT_SONAME) or [p.name])[0]`` on 100% of mapped ELF64 DSOs
   (covering both versioned DSOs with ``DT_SONAME`` and Python C extensions without).
2. Zero EOF reads & zero ``_elf_dynamic`` fallback: synthetic 10 MiB sparse ELF64
   DSOs (with ``DT_SONAME``, without ``DT_SONAME``, and with a >512-byte ``DT_SONAME``)
   resolve solely from front-page ``PT_LOAD``/``PT_DYNAMIC`` ``os.pread()`` calls with
   zero calls to ``_elf_dynamic`` and zero reads near EOF; malformed/truncated files
   return ``None`` cleanly.
3. Multi-threaded concurrency stress in a child process: 4 worker threads loading and
   unloading a library with the GIL held (what ``import`` of an extension module does)
   while the main thread repeatedly clears ``_SONAME_CACHE`` and runs
   ``_mapped_sonames()`` (and concurrent callers share ``_mapped_sonames()``) complete
   with zero deadlock; a child that hangs is a failure.
"""
from __future__ import annotations

import importlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from lxkit import native_provider as npv


def _build_synthetic_elf64(
    *,
    soname: bytes | None,
    load_vaddr: int = 0x1000,
    sparse_size: int = 10 << 20,
    include_phdr: bool = True,
    path: Path,
) -> Path:
    """Write a minimal valid ELF64 LE shared object with NO section headers (``e_shoff=0``)
    and an optional huge sparse tail to prove zero EOF disk reads.
    """
    # Layout inside the first 8 KiB (all covered by a single PT_LOAD segment):
    #   0x000..0x040: Elf64_Ehdr (64 B)
    #   0x040..0x0B0: 2 x Elf64_Phdr (112 B)
    #   0x100..0x140: PT_DYNAMIC (64 B: DT_STRTAB, optional DT_SONAME, DT_NULL)
    #   0x200..     : .dynstr (leading NUL byte + soname + NUL)
    dyn_off = 0x100
    strtab_off = 0x200
    strtab_vaddr = load_vaddr + strtab_off
    dyn_vaddr = load_vaddr + dyn_off

    dynstr = b"\x00" + (soname + b"\x00" if soname is not None else b"unused.so\x00")
    dyn_entries: list[tuple[int, int]] = [(npv._DT_STRTAB, strtab_vaddr)]
    if soname is not None:
        dyn_entries.append((npv._DT_SONAME, 1))
    dyn_entries.append((0, 0))
    dyn_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    load_filesz = max(0x1000, strtab_off + len(dynstr) + 16)
    e_phoff = 64 if include_phdr else 0
    e_phnum = 2 if include_phdr else 0

    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16,
                     3,            # ET_DYN
                     62,           # EM_X86_64
                     1,            # EV_CURRENT
                     0,            # e_entry
                     e_phoff,      # e_phoff
                     0,            # e_shoff = 0 (NO section headers at EOF)
                     0,            # e_flags
                     64,           # e_ehsize
                     56,           # e_phentsize
                     e_phnum,      # e_phnum
                     0,            # e_shentsize
                     0,            # e_shnum
                     0)            # e_shstrndx

    ph_load = struct.pack(
        "<IIQQQQQQ",
        npv._PT_LOAD, 4, 0, load_vaddr, load_vaddr, load_filesz, load_filesz, 0x1000,
    )
    ph_dyn = struct.pack(
        "<IIQQQQQQ",
        npv._PT_DYNAMIC, 6, dyn_off, dyn_vaddr, dyn_vaddr, len(dyn_bytes), len(dyn_bytes), 8,
    )

    buf = bytearray(load_filesz)
    buf[0:64] = ehdr
    if include_phdr:
        buf[64:120] = ph_load
        buf[120:176] = ph_dyn
    buf[dyn_off:dyn_off + len(dyn_bytes)] = dyn_bytes
    buf[strtab_off:strtab_off + len(dynstr)] = dynstr

    with open(path, "wb") as fh:
        fh.write(buf)
        if sparse_size > len(buf):
            os.ftruncate(fh.fileno(), sparse_size)
    return path.resolve()


def test_dl_iterate_phdr_removed_and_live_maps_phdr_parity():
    """_dl_sonames / CFUNCTYPE are gone and _elf_phdr_soname matches _elf_dynamic on all mapped DSOs."""
    assert not hasattr(npv, "_dl_sonames"), "_dl_sonames (dl_iterate_phdr) must be removed"
    assert not hasattr(npv, "_DL_ITERATE_CB"), "_DL_ITERATE_CB (CFUNCTYPE) must be removed"
    assert not hasattr(npv, "_Elf64Phdr"), "unused ctypes _Elf64Phdr struct must be removed"
    assert not hasattr(npv, "_DlPhdrInfo"), "unused ctypes _DlPhdrInfo struct must be removed"
    assert not hasattr(npv, "_Elf64Dyn"), "unused ctypes _Elf64Dyn struct must be removed"

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux /proc/self/maps required")

    # Ensure at least one Python C extension (.cpython-*.so without DT_SONAME) is mapped.
    importlib.import_module("math")
    mapped = npv._mapped_paths()
    assert len(mapped) >= 5, f"expected >= 5 mapped ELF64 DSOs, got {len(mapped)}"

    n_with_soname = 0
    n_without_soname = 0
    for path in sorted(mapped):
        dyn = npv._elf_dynamic(path)
        expected = (dyn.get(npv._DT_SONAME) or [path.name])[0]
        got = npv._elf_phdr_soname(path)
        assert got is not None, f"_elf_phdr_soname returned None on live mapped DSO {path}"
        assert got == expected, f"SONAME mismatch on {path}: phdr={got!r} vs section={expected!r}"
        if dyn.get(npv._DT_SONAME):
            n_with_soname += 1
        else:
            n_without_soname += 1

    assert n_with_soname >= 1, "expected at least one mapped DSO with DT_SONAME (e.g. libc)"
    assert n_without_soname >= 1, "expected at least one mapped DSO without DT_SONAME (e.g. Python C ext)"


def test_elf_phdr_soname_zero_eof_reads_and_zero_elf_dynamic_fallback(tmp_path, monkeypatch):
    """Valid ELF64 DSOs (with or without DT_SONAME, or >512B SONAME) never touch EOF or _elf_dynamic."""
    so_named = _build_synthetic_elf64(
        soname=b"libsynthetic_test.so.42",
        load_vaddr=0x4000,
        sparse_size=10 << 20,
        path=tmp_path / "libsynthetic_real.so.42.1",
    )
    so_pyext = _build_synthetic_elf64(
        soname=None,
        load_vaddr=0x0,
        sparse_size=10 << 20,
        path=tmp_path / "mod.cpython-312-x86_64-linux-gnu.so",
    )
    long_soname = "lib" + ("x" * 700) + ".so.9"
    so_long = _build_synthetic_elf64(
        soname=long_soname.encode("ascii"),
        load_vaddr=0x2000,
        sparse_size=10 << 20,
        path=tmp_path / "liblong_soname.so",
    )
    bad_short = (tmp_path / "libbroken.so").resolve()
    bad_short.write_bytes(b"not-an-elf")
    no_phdr = _build_synthetic_elf64(
        soname=b"libnophdr.so.1",
        sparse_size=0,
        include_phdr=False,
        path=tmp_path / "libnophdr.so",
    )

    # Spy on npv._read_at to prove ZERO reads ever touch near the 10 MiB EOF.
    real_read_at = npv._read_at
    read_spans: list[tuple[int, int]] = []

    def _spy_read_at(fh, n: int, offset: int) -> bytes:
        read_spans.append((offset, offset + n))
        return real_read_at(fh, n, offset)

    monkeypatch.setattr(npv, "_read_at", _spy_read_at)
    monkeypatch.setattr(
        npv, "_elf_dynamic",
        lambda p: (_ for _ in ()).throw(AssertionError(f"_elf_dynamic EOF fallback called on {p}")),
    )

    saved_cache = dict(npv._SONAME_CACHE)
    try:
        npv._SONAME_CACHE.clear()
        res = npv._mapped_sonames({so_named, so_pyext, so_long})
        assert res[so_named] == "libsynthetic_test.so.42"
        assert res[so_pyext] == so_pyext.name
        assert res[so_long] == long_soname
        assert read_spans, "expected os.pread calls"
        assert max(end for _off, end in read_spans) < 16384, (
            f"unexpected read near 10 MiB EOF: max_end={max(end for _off, end in read_spans)}"
        )
    finally:
        npv._SONAME_CACHE.clear()
        npv._SONAME_CACHE.update(saved_cache)

    # Non-ELF, phdr-less, and huge-offset (>= 2**63) malformed files cleanly return None.
    assert npv._elf_phdr_soname(bad_short) is None
    assert npv._elf_phdr_soname(no_phdr) is None
    assert npv._elf_phdr_soname(tmp_path / "does_not_exist.so") is None
    overflow_elf = (tmp_path / "liboverflow.so").resolve()
    bad_ehdr = bytearray(64)
    bad_ehdr[0:4] = b"\x7fELF"
    bad_ehdr[4] = 2
    bad_ehdr[5] = 1
    struct.pack_into("<Q", bad_ehdr, 0x20, (1 << 64) - 64)
    struct.pack_into("<HH", bad_ehdr, 0x36, 56, 2)
    overflow_elf.write_bytes(bytes(bad_ehdr))
    assert npv._elf_phdr_soname(overflow_elf) is None


#: Child-process body of the stress test: four threads that load and unload a library while they hold the
#: GIL, as CPython's import of an extension module does, against repeated cold scans.  Every load maps
#: the file anew and so takes the loader's write lock.  (``ctypes.CDLL`` releases the GIL, and a repeated
#: ``import`` finds its module cached: neither can meet the deadlock.)
_DLOPEN_STRESS = """
import ctypes, json, os, shutil, sys, threading
import numpy                                  # a realistic set of mapped extension modules
from lxkit import native_provider as npv

held = ctypes.PyDLL(None)                     # PyDLL: the GIL stays held during the call
held.dlopen.argtypes, held.dlopen.restype = [ctypes.c_char_p, ctypes.c_int], ctypes.c_void_p
held.dlclose.argtypes = [ctypes.c_void_p]
libc = next(p for p in npv._mapped_paths() if p.name.startswith("libc.so"))
source = next(p for p in map(libc.with_name, ("libBrokenLocale.so.1", "libanl.so.1", "libutil.so.1")) if p.exists())
copies = [shutil.copy(source, os.path.join(sys.argv[1], f"lib{w}.so")).encode() for w in range(4)]
stop, barrier, lock = threading.Event(), threading.Barrier(5), threading.Lock()
errors, ops = [], [0]


def worker(wid):
    try:
        barrier.wait()
        i = 0
        while not stop.is_set():
            handle = held.dlopen(copies[wid], os.RTLD_NOW)
            assert handle
            held.dlclose(handle)
            if (i & 7) == 0:
                assert npv._mapped_sonames()  # concurrent readers while the cache clears
            i += 1
        with lock:
            ops[0] += i
    except BaseException as exc:
        with lock:
            errors.append(repr(exc))


threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(4)]
for th in threads:
    th.start()
barrier.wait()
scans = 0
for _ in range(50):
    with npv._STATE_LOCK:
        npv._SONAME_CACHE.clear()
    got = npv._mapped_sonames()
    assert len(got) >= 5 and any(name.startswith("libc.so") for name in got.values())
    scans += 1
stop.set()
for th in threads:
    th.join()
print(json.dumps({"scans": scans, "ops": ops[0], "errors": errors}))
"""


def test_mapped_sonames_multithreaded_dlopen_import_no_deadlock(tmp_path):
    """Concurrent library loads under the GIL + repeated _mapped_sonames() cache clears never deadlock.

    The deadlock guarded against holds the GIL, so every thread of the process stops and no clock inside
    it can report: the loop runs in a child, whose timeout is far above the few seconds it takes on a
    busy machine."""
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux /proc/self/maps required")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    try:
        run = subprocess.run([sys.executable, "-c", _DLOPEN_STRESS, str(tmp_path)], env=env,
                             capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail("deadlock: 50 _mapped_sonames() scans beside threads loading a library did not end in 120 s")
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.splitlines()[-1])
    assert out["errors"] == [], f"worker threads raised errors: {out['errors']!r}"
    assert out["scans"] == 50
    assert out["ops"] > 0, "expected worker threads to load the library beside the scans"
