#!/usr/bin/env bash
# Build liblorrax_ffi_host.so (the CUDA-free host-platform FFI library) on a
# local Ubuntu machine into canonical src/ffi/cpp/build_host/.
#
#   bash config/local/build_ffi_host.sh [--mpi on|off]
#
# Multi-rank (--mpi on, default): phdf5 (own-built HDF5 1.14 over distro
# OpenMPI), scalapack (distro netlib libscalapack-openmpi), CBLAS GEMM
# (distro OpenBLAS), FFTW3-ABI flat-k FFT, and OpenMP lg_project.
# Single-node P=1 (--mpi off): skips MPI, phdf5, and ScaLAPACK; builds
# CBLAS GEMM, FFTW3-ABI flat-k FFT, and OpenMP lg_project cleanly.
#
# Apt prerequisites:
#   apt-get install -y libscalapack-openmpi-dev libopenblas-dev libfftw3-dev
#   (single-node --mpi off only needs: libopenblas-dev libfftw3-dev)
set -euo pipefail

MPI_MODE="on"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mpi)   MPI_MODE="${2:?--mpi requires on|off}"; shift 2 ;;
        --mpi=*) MPI_MODE="${1#--mpi=}"; shift ;;
        -h|--help)
            echo "usage: bash config/local/build_ffi_host.sh [--mpi on|off]"
            exit 0 ;;
        *) echo "[local host build] ERROR: unknown option '$1'" >&2; exit 2 ;;
    esac
done
case "$MPI_MODE" in
    on|ON|1)   MPI_MODE="on";  MPI_CMAKE="ON" ;;
    off|OFF|0) MPI_MODE="off"; MPI_CMAKE="OFF" ;;
    *) echo "[local host build] ERROR: --mpi must be on or off, got '$MPI_MODE'" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/stack.sh"

LORRAX_LOCAL_HOST_BUILD="${LORRAX_LOCAL_HOST_BUILD:-$LORRAX_LOCAL_ROOT/src/ffi/cpp/build_host}"

if [[ ! -x "$LORRAX_LOCAL_ENV/bin/python" ]]; then
    echo "[local host build] environment missing; run: bash $HERE/setup_env.sh --mpi $MPI_MODE" >&2
    exit 2
fi
if [[ "$MPI_MODE" == "on" && ! -e "$LORRAX_LOCAL_PHDF5/lib/libhdf5.so" ]]; then
    echo "[local host build] parallel HDF5 missing; run: bash $HERE/setup_env.sh" >&2
    echo "[local host build] (or pass --mpi off for a single-node P=1 build)" >&2
    exit 2
fi

ARCH_TRIPLET="$(uname -m)-linux-gnu"
CBLAS_H="${LORRAX_LOCAL_CBLAS_H:-/usr/include/${ARCH_TRIPLET}/cblas.h}"
CBLAS_SO="${LORRAX_LOCAL_CBLAS_SO:-/usr/lib/${ARCH_TRIPLET}/libopenblas.so}"
for path in "$CBLAS_H" "$CBLAS_SO"; do
    [[ -e "$path" ]] || { echo "[local host build] REFUSED: no $path (see apt line in header)" >&2; exit 2; }
done

SRC="$LORRAX_LOCAL_ROOT/src/ffi/cpp"
SO="$LORRAX_LOCAL_HOST_BUILD/liblorrax_ffi_host.so"
CMAKE="$LORRAX_LOCAL_ENV/bin/cmake"

CMAKE_ARGS=(
    --fresh -S "$SRC" -B "$LORRAX_LOCAL_HOST_BUILD" -G Ninja
    -DLORRAX_FFI_PLATFORM=host
    -DLORRAX_FFI_MPI="$MPI_CMAKE"
    -DLORRAX_FFI_POST_BUILD=OFF
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_MAKE_PROGRAM="$LORRAX_LOCAL_ENV/bin/ninja"
    -DPython3_EXECUTABLE="$LORRAX_LOCAL_ENV/bin/python"
    -DLORRAX_CBLAS_INCLUDE_DIR="$(dirname "$CBLAS_H")"
    -DLORRAX_CBLAS_LIBRARY="$CBLAS_SO"
)

if [[ "$MPI_MODE" == "on" ]]; then
    SCALAPACK_SO="${LORRAX_LOCAL_SCALAPACK:-/usr/lib/${ARCH_TRIPLET}/libscalapack-openmpi.so}"
    [[ -e "$SCALAPACK_SO" ]] || { echo "[local host build] REFUSED: no $SCALAPACK_SO (need libscalapack-openmpi-dev)" >&2; exit 2; }
    MPI_INCLUDE="$(mpicc --showme:incdirs 2>/dev/null | awk '{print $1}')"
    MPI_LIBDIR="$(mpicc --showme:libdirs 2>/dev/null | awk '{print $1}')"
    MPI_LIB="$MPI_LIBDIR/libmpi.so"
    CMAKE_ARGS+=(
        -DLORRAX_SCALAPACK_LIBRARIES="$SCALAPACK_SO"
        -DLORRAX_FFI_HAVE_PHDF5=ON
        -DHDF5_ROOT="$LORRAX_LOCAL_PHDF5"
        -DHDF5_PREFER_PARALLEL=ON
        -DLORRAX_MPI_INCLUDE_DIR="$MPI_INCLUDE"
        -DLORRAX_MPICH_LIB_DIR="$MPI_LIBDIR"
        -DLORRAX_MPI_LIBRARY="$MPI_LIB"
    )
fi

"$CMAKE" "${CMAKE_ARGS[@]}"

"$CMAKE" --build "$LORRAX_LOCAL_HOST_BUILD" --parallel "${LORRAX_BUILD_JOBS:-$(nproc)}"

[[ -f "$SO" ]] || { echo "[local host build] FAILED: no $SO" >&2; exit 1; }

# Dependency closure (lxkit.native_provider), as build_ffi.sh writes for the
# CUDA leg: this machine is the runtime, so the runtime search path is what the
# record pins. Without the record every host-platform run refuses at start-up.
CLOSURE_DIRS="$(lorrax_local_runtime_ld_library_path)"
SYS_LIBDIR="/usr/lib/${ARCH_TRIPLET}"
[[ -d "$SYS_LIBDIR" ]] && CLOSURE_DIRS="${CLOSURE_DIRS:+${CLOSURE_DIRS}:}${SYS_LIBDIR}"
"$LORRAX_LOCAL_ENV/bin/python" "$SRC/stage/write_checkout_closure.py" "$SO" \
    --library-dirs "$CLOSURE_DIRS" --skip-missing-dirs || {
        echo "[local host build] FAILED: dependency closure" >&2; exit 1; }

echo "[local host build] --- artifact: $SO ---"; ls -lh "$SO"
readelf -d "$SO" | grep NEEDED
echo "[local host build] done (auto-discovered by ffi_loader.py at canonical src/ffi/cpp/build_host/)."
