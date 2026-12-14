#!/usr/bin/env bash
# ============================================================================
# build_ffi_host.sh — build liblorrax_ffi_host.so (the CUDA-free host-platform
# FFI library) on Frontera, WITH the phdf5 read AND write handlers.  RUN
# INSIDE the
# python:3.12 apptainer container (glibc 2.28+), same host Intel-MPI parallel
# HDF5 the CUDA build_ffi.sh uses for its phdf5 path — minus every
# CUDA/NCCL/cuSOLVERMp dependency.
#
#   config/frontera/build_ffi_host.sh [--fresh]
#
# Output: $LORRAX_FFI_HOST_STAGE/liblorrax_ffi_host.so
#   (default $LORRAX_FFI_STAGE_WTA/build_host; point LORRAX_FFI_HOST_SO there
#    at runtime).  A UNIQUE stage dir so it never clobbers the shared
#    $WORK/lorrax_ffi CUDA .so.
#
# ----------------------------------------------------------------------------
# ScaLAPACK (the distributed-linalg half of the lib) — OPT-IN
# ----------------------------------------------------------------------------
# By default this script builds the phdf5-only lib, which needs no external
# numerical library.  Set LORRAX_HOST_SCALAPACK=1 for the ScaLAPACK group
# (distributed eigh + LU, plus the GEMM/FFT handlers on its link line):
#
#   LORRAX_HOST_SCALAPACK=1 config/frontera/build_ffi_host.sh --fresh
#
# Runtime for the ScaLAPACK targets needs LD_LIBRARY_PATH ⊇ MKL libdir + the
# Intel compiler runtime (libimf/libsvml/libirng/libintlc).
#
# ----------------------------------------------------------------------------
# WHICH LIBRARY SUPPLIES WHAT, AND HOW ITS ABSENCE ANNOUNCES ITSELF
# ----------------------------------------------------------------------------
# Three numerical libraries can end up inside liblorrax_ffi_host.so.  TWO OF
# THE THREE ARE INTERCHANGEABLE WITH ANOTHER VENDOR'S, because LORRAX calls a
# published API, not a product:
#
#   what is linked here           API LORRAX calls        swap it for
#   ---------------------------   ---------------------   --------------------
#   libmkl_scalapack_lp64 +       ScaLAPACK + C-BLACS     Cray LibSci
#   libmkl_blacs_intelmpi_lp64    (11 Fortran-ABI names,  (libsci_*_mpi_*),
#   (+ the mkl_intel/thread/core  hand-declared in        netlib, AOCL, or
#   layers they need)             cpp/scalapack/
#                                 blacs_grid.h)
#   libmkl_intel_lp64 (CBLAS)     cblas_dgemm/zgemm       OpenBLAS, BLIS,
#                                 (+ an OPTIONAL batched  LibSci, ATLAS
#                                 extension asked for at
#                                 runtime, never here)
#   libmkl_intel_lp64 (DFTI)      DftiCreateDescriptor/   NOTHING — DFTI is
#                                 SetValue/Compute*       Intel-only.  This is
#                                                         the one host family
#                                                         with a single-vendor
#                                                         API.
#
# To use a different ScaLAPACK, pass the whole link line and skip the MKL
# probe entirely — no source change, nothing else to configure:
#
#   LORRAX_SCALAPACK_LIBRARIES="-L/opt/cray/pe/libsci/.../lib -lsci_gnu_mpi_mp -lsci_gnu_mp" \
#     config/frontera/build_ffi_host.sh --fresh
#
# Each group prints one configure line saying what it resolved or why it was
# skipped — READ THE CONFIGURE LOG FIRST.  If you no longer have it, the
# runtime symptoms map back like this:
#
#   cannot resolve pzheevd_/pdsyevd_/pzgetrf_/pdgetrf_/pzgetrs_/pdgetrs_/
#   numroc_/descinit_/Csys2blacs_handle/Cblacs_gridinit/Cblacs_gridinfo
#       -> no ScaLAPACK+BLACS was linked.  Set LORRAX_MKL_ROOT, or pass
#       LORRAX_SCALAPACK_LIBRARIES.  Those ELEVEN names are the ENTIRE
#       ScaLAPACK surface LORRAX uses — measured as the complete
#       undefined-symbol set of the two handler objects outside libc.
#   cannot resolve cblas_dgemm/cblas_zgemm  -> a CBLAS header was found but
#       its library was not on the link line.  (cblas_?gemm_batch will never
#       appear here; it is looked up at runtime and its absence just selects
#       the plain-GEMM loop.)
#   cannot resolve Dfti*  -> the MKL runtime is missing from LD_LIBRARY_PATH.
#   a collective hangs or aborts inside blacs_gridinit, no message  -> the
#       BLACS flavour does not match the MPI.  MKL ships one BLACS per MPI
#       (mkl_blacs_intelmpi_lp64 vs mkl_blacs_openmpi_lp64); the wrong one
#       links perfectly and only fails at the first grid call.
#
# The authoritative version of this map, with the CMake variable names, is the
# "HOST NUMERICAL LIBRARIES" block at the top of the resolution section in
# src/ffi/cpp/CMakeLists.txt.
# ============================================================================
set -euo pipefail

: "${LORRAX_ROOT:?set LORRAX_ROOT to the worktree/repo root (contains src/ffi)}"
: "${LORRAX_VENV:=$WORK/lorrax_env/.venv}"
: "${LORRAX_FFI_STAGE_WTA:=$WORK/lorrax_ffi_wtA}"
: "${LORRAX_HDF5_ROOT:=/home1/apps/intel19/impi19_0/phdf5/1.14.6}"
: "${LORRAX_IMPI_ROOT:=/opt/intel/compilers_and_libraries_2020.4.304/linux/mpi/intel64}"
# MKL supplies ScaLAPACK + BLACS.  2020.1 is the
# newest on Frontera that ships libmkl_scalapack_lp64.so; 2019.5 also works.
: "${LORRAX_MKL_ROOT:=/opt/intel/compilers_and_libraries_2020.1.217/linux/mkl}"
# 0 => phdf5-only lib (the historical default).
: "${LORRAX_HOST_SCALAPACK:=0}"

PY="$LORRAX_VENV/bin/python"
CMAKE="$LORRAX_VENV/bin/cmake"
NINJA="$LORRAX_VENV/bin/ninja"
SRC="$LORRAX_ROOT/src/ffi/cpp"
BUILD="${LORRAX_FFI_HOST_STAGE:-$LORRAX_FFI_STAGE_WTA/build_host}"

# cmake + ninja live in the venv (pip-installed by stage_ffi_deps.sh); put
# them on PATH so cmake's -G Ninja resolves the build program.
export PATH="$LORRAX_VENV/bin:$PATH"

for p in "$PY" "$CMAKE" "$LORRAX_HDF5_ROOT/include/H5pubconf.h" \
         "$LORRAX_IMPI_ROOT/include/mpi.h" "$SRC/CMakeLists.txt"; do
    [ -e "$p" ] || { echo "[build_host] missing prerequisite: $p" >&2; exit 2; }
done

# Intel MPI wrapper env (same as build_ffi.sh's phdf5 branch): HDF5's
# hdf5-config.cmake runs find_package(MPI); the config/frontera/cmake FindMPI
# stub (on CMAKE_MODULE_PATH) satisfies it with Intel MPI + libfabric.  The
# container has gcc/g++ but no icc, so force the wrappers to gcc/g++.
export I_MPI_ROOT="${LORRAX_IMPI_ROOT%/intel64}"
export I_MPI_CC=gcc
export I_MPI_CXX=g++
export LIBRARY_PATH="$LORRAX_IMPI_ROOT/libfabric/lib:$LORRAX_IMPI_ROOT/lib/release:$LORRAX_IMPI_ROOT/lib:${LIBRARY_PATH:-}"

ARGS=(
    -S "$SRC" -B "$BUILD" -G Ninja
    -DLORRAX_FFI_PLATFORM=host
    -DLORRAX_FFI_POST_BUILD=OFF
    -DCMAKE_MAKE_PROGRAM="$NINJA"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CXX_COMPILER=g++
    -DPython3_EXECUTABLE="$PY"            # jax.ffi.include_dir() probe uses this
    -DLORRAX_FFI_HAVE_PHDF5=ON
    -DHDF5_ROOT="$LORRAX_HDF5_ROOT"
    -DHDF5_PREFER_PARALLEL=ON
    -DLORRAX_MPI_INCLUDE_DIR="$LORRAX_IMPI_ROOT/include"
    -DLORRAX_MPICH_LIB_DIR="$LORRAX_IMPI_ROOT/lib/release"
    -DCMAKE_MODULE_PATH="$LORRAX_ROOT/config/frontera/cmake"
    -DLORRAX_IMPI_ROOT="$LORRAX_IMPI_ROOT"
)

# ScaLAPACK group (see the header).  The ScaLAPACK/BLACS link line is resolved
# by the CMakeLists from LORRAX_MKL_ROOT — no hand-injected
# -DCMAKE_SHARED_LINKER_FLAGS.
if [ "$LORRAX_HOST_SCALAPACK" = 1 ]; then
    # ScaLAPACK provider.  An explicit LORRAX_SCALAPACK_LIBRARIES link line
    # is the vendor-neutral route (Cray LibSci, netlib, AOCL) and takes
    # precedence — do NOT insist on MKL then.
    if [ -n "${LORRAX_SCALAPACK_LIBRARIES:-}" ]; then
        ARGS+=(-DLORRAX_SCALAPACK_LIBRARIES="$LORRAX_SCALAPACK_LIBRARIES")
        echo "[build_host] ScaLAPACK from the explicit link line:"
        echo "[build_host]   $LORRAX_SCALAPACK_LIBRARIES"
        # MKL headers are still worth passing when present: they are what
        # supplies the DFTI (FFT) and CBLAS (GEMM) handlers, which are
        # independent of who provides ScaLAPACK.
        if [ -f "$LORRAX_MKL_ROOT/include/mkl_dfti.h" ]; then
            ARGS+=(-DLORRAX_MKL_ROOT="$LORRAX_MKL_ROOT")
            echo "[build_host]   (MKL at $LORRAX_MKL_ROOT still used for the FFT/GEMM headers)"
        else
            echo "[build_host]   (no MKL headers — the DFTI FFT handlers will be skipped;"
            echo "[build_host]    set LORRAX_CBLAS_DIR for the GEMM handler's cblas.h)"
        fi
    else
        [ -f "$LORRAX_MKL_ROOT/lib/intel64_lin/libmkl_scalapack_lp64.so" ] || {
            echo "[build_host] no libmkl_scalapack_lp64.so under $LORRAX_MKL_ROOT" >&2
            echo "             ScaLAPACK is an API with several implementations —" >&2
            echo "             either set LORRAX_MKL_ROOT to an MKL prefix, or set" >&2
            echo "             LORRAX_SCALAPACK_LIBRARIES to a whole link line for" >&2
            echo "             any other one (Cray LibSci, netlib, AOCL)." >&2
            exit 2; }
        ARGS+=(-DLORRAX_MKL_ROOT="$LORRAX_MKL_ROOT")
        echo "[build_host] ScaLAPACK/BLACS from MKL at $LORRAX_MKL_ROOT"
    fi
    echo "[build_host] ScaLAPACK group ON"
else
    ARGS+=(-DLORRAX_HOST_HAVE_SCALAPACK=OFF)
    echo "[build_host] ScaLAPACK group OFF (phdf5-only lib); set LORRAX_HOST_SCALAPACK=1 to enable it."
fi

if [ "${1:-}" == "--fresh" ]; then rm -rf "$BUILD"; fi
mkdir -p "$BUILD"

echo "[build_host] configuring -> $BUILD ..."
"$CMAKE" "${ARGS[@]}"
echo "[build_host] compiling..."
"$CMAKE" --build "$BUILD" --parallel

SO="$BUILD/liblorrax_ffi_host.so"
[ -f "$SO" ] || { echo "[build_host] FAILED: no $SO" >&2; exit 1; }
echo "[build_host] --- artifact: $SO ---"; ls -lh "$SO"
echo "[build_host] --- libraries this .so will load at run time ---"
readelf -d "$SO" | grep NEEDED || true
if readelf -d "$SO" | grep NEEDED | grep -qiE 'cuda|nccl|nvshmem|cusolver|cublas'; then
    echo "[build_host] FAILED: host lib links a CUDA-stack library." >&2
    exit 1
fi
echo "[build_host] CUDA-free OK."

# Exported handler symbols must match ffi_loader._HOST_TARGET_SYMBOLS, or
# has_target() lies and the facade's capability guard passes wrongly.
#
# Grouped exactly as the CMakeLists groups them, so a partial build is
# checked for what it actually claimed to build and nothing else.  The
# ScaLAPACK group carries the two GEMM/FFT handlers because they ride its
# link line, not because they call ScaLAPACK.
WANT="PhdfReadHostFfi PhdfReadKchunkUnionHostFfi \
PhdfWriteHostFfi PhdfWriteIndependentHostFfi"
if [ "$LORRAX_HOST_SCALAPACK" = 1 ]; then
    # ScaLAPACK group (+ the handlers that share its link line), and the MPI
    # mesh context its handlers run on.  The ``_host`` suffix on the lrx_*
    # entry points is not optional (cpp/common/c_abi.h, KNOWN_FAILURES L1).
    WANT="$WANT lrx_mesh_init_mpi_host lrx_mesh_context_create_host"
    WANT="$WANT ScalapackBatchedSolveLuHostFfi \
ScalapackBatchedGetrfHostFfi ScalapackBatchedGetrsHostFfi \
ScalapackEighHostFfi \
MklFftFlatKHostFfi MklFftGwConvHostFfi"
fi
echo "[build_host] --- exported handlers ---"
# Read the dynamic symbol table ONCE.  `nm -D "$SO" | grep -q ...` inside a
# `set -o pipefail` script reports MISSING for every symbol grep matches
# EARLY: grep -q exits at the first hit, nm dies of SIGPIPE, and pipefail
# propagates nm's 141.  (It only "worked" for the symbols that happen to sit
# at the end of the table.)
DYNSYMS="$(nm -D "$SO")"
MISS=0
for s in $WANT; do
    if grep -qE " (T|B|D) $s\$" <<< "$DYNSYMS"; then echo "  OK      $s"
    else echo "  MISSING $s"; MISS=1; fi
done
[ "$MISS" -eq 0 ] || { echo "[build_host] FAILED: missing handlers." >&2; exit 1; }
if [ "$LORRAX_HOST_SCALAPACK" = 1 ]; then
    # The ScaLAPACK provider must be recorded as a run-time dependency of the
    # .so itself.  If it is not, the link succeeded but `-Wl,--no-as-needed`
    # did not take, and the .so will load cleanly and then fail to find
    # pzheevd_ at the first distributed solve.  Matches MKL's
    # libmkl_scalapack/libmkl_blacs_* and Cray LibSci's libsci_*_mpi_*.
    echo "[build_host] --- ScaLAPACK provider recorded as a dependency ---"
    readelf -d "$SO" | grep -E 'scalapack|blacs|libsci' \
        || { echo "[build_host] FAILED: no ScaLAPACK/BLACS library is recorded" >&2
             echo "             as a dependency of the .so — the" >&2
             echo "             -Wl,--no-as-needed link line did not take." >&2
             exit 1; }
fi

# Dependency closure (lxkit.native_provider), matching Perlmutter/Frontier/local:
# write <so>.closure.json beside the artifact so the runtime loader enforces
# the exact MPI/HDF5/MKL library set rather than refusing at startup.
CLOSURE_LIB_DIRS="$LORRAX_HDF5_ROOT/lib:$LORRAX_IMPI_ROOT/lib/release:$LORRAX_IMPI_ROOT/lib:$LORRAX_IMPI_ROOT/libfabric/lib"
if [ "$LORRAX_HOST_SCALAPACK" = 1 ]; then
    _mkl_lib="$LORRAX_MKL_ROOT/lib/intel64_lin"
    _icc_lib="${LORRAX_ICC_RUNTIME:-$LORRAX_MKL_ROOT/../compiler/lib/intel64_lin}"
    CLOSURE_LIB_DIRS="$_mkl_lib:$_icc_lib:$CLOSURE_LIB_DIRS"
fi
echo "[build_host] --- dependency closure (write_checkout_closure.py) ---"
"$PY" "$SRC/stage/write_checkout_closure.py" "$SO" \
    --library-dirs "$CLOSURE_LIB_DIRS" --skip-missing-dirs || {
        echo "[build_host] FAILED: dependency closure could not be written." >&2
        exit 1
    }
_closure_sha="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["record_sha256"])' "$SO.closure.json")"

# ===========================================================================
# THE BUILD CONTRACT.  Unconditional, and a failure here fails the build.
#
# scripts/verify_ffi_build.sh is the machine-agnostic form of the seven gates
# that used to exist only in config/perlmutter/build_ffi_host.sh.  Frontera had
# NONE of them: no one-MPI check, no one-BLAS-flavour check, no fftw-in-
# DT_NEEDED check, no HDF5 pairing check, no ABI stamp.  It had the CUDA-free
# check and the exported-handler list above, and those are two of ten.
#
# THE HANDLER LIST ABOVE IS NOW REDUNDANT and is left in place only because
# this branch could not run a Frontera build to prove its replacement green
# (TACC login needs interactive MFA).  GATE 0 checks the same property by
# pattern, and services/distrib_la/tests/test_so_acceptance.py checks the exact
# names out of the loader's own table — which is better, because that list is a
# THIRD copy of a table that already exists twice.  Delete `WANT` and its loop
# the first time somebody can run this script end to end.
#
# The declaration follows this script's own documented default: phdf5 only,
# unless LORRAX_HOST_SCALAPACK=1, in which case the full set.
# ===========================================================================
if [ "$LORRAX_HOST_SCALAPACK" = 1 ]; then
    _expect_backends="scalapack,gemm,phdf5,fft"
else
    _expect_backends="phdf5"
fi
echo "[build_host] --- build contract (scripts/verify_ffi_build.sh) ---"
LORRAX_FFI_EXPECT_BACKENDS="${LORRAX_FFI_EXPECT_BACKENDS:-$_expect_backends}" \
    bash "$LORRAX_ROOT/scripts/verify_ffi_build.sh" --leg host "$SO" || {
        echo "[build_host] FAILED: the library does not meet the build" >&2
        echo "[build_host] contract.  It must not be deployed or pinned." >&2
        exit 1
    }

# ---------------------------------------------------------------------------
# Stamp the build's identity NEXT TO the .so.
#
# Stage dirs are hand-named (build_host_ONE, build_host_PADFIX, ...) and a
# harness exports the path from a shell variable that a later line may
# override, so a log line naming a path has never established which BYTES ran.
# That cost real debugging time on 2026-08-02, when the certified
# build_host_ONE turned out to predate the tree it was being compared against
# (453 exported symbols vs 475) and nothing on disk said so.
#
# ffi.common.ffi_loader.library_provenance reads this file and the runtime
# startup report prints it, so every job log now records the build it loaded.
# Keep the format flat key=value: it is parsed by that function.
# ---------------------------------------------------------------------------
SO="$BUILD/liblorrax_ffi_host.so"
if [ -f "$SO" ]; then
    _rev=$(git -C "$LORRAX_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
    _dirty=no
    git -C "$LORRAX_ROOT" diff --quiet 2>/dev/null || _dirty=yes
    {
        echo "so=$SO"
        echo "sha256=$(sha256sum "$SO" | cut -d' ' -f1)"
        echo "bytes=$(stat -c %s "$SO")"
        echo "git_rev=$_rev"
        echo "git_dirty=$_dirty"
        echo "source_tree=$LORRAX_ROOT"
        echo "built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "built_on=$(hostname)"
        echo "scalapack=$([ "$LORRAX_HOST_SCALAPACK" = 1 ] && echo on || echo off)"
        echo "exported_symbols=$(nm -D --defined-only "$SO" 2>/dev/null | wc -l)"
        echo "hdf5_root=$LORRAX_HDF5_ROOT"
        echo "impi_root=$LORRAX_IMPI_ROOT"
        echo "closure_sha256=$_closure_sha"
    } > "$BUILD/PROVENANCE"
    echo "[build_host] stamped $BUILD/PROVENANCE"
    sed 's/^/[build_host]   /' "$BUILD/PROVENANCE"
    if [ "$_dirty" = yes ]; then
        echo "[build_host] WARNING: source tree had uncommitted changes; this" >&2
        echo "             .so does not correspond to any commit." >&2
    fi
fi
echo "[build_host] done."
