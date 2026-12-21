#!/usr/bin/env bash
# ============================================================================
# scripts/build_ffi.sh — portable LORRAX FFI build entry point.
#
#   scripts/build_ffi.sh --leg host|cuda|rocm [--mpi on|off] [--elpa on|off] \
#       [--jobs N] [--clean] [--python PATH] [-- <extra CMake args...>]
#
# Writes into the canonical build directories searched by ffi_loader.py:
#   cuda -> src/ffi/cpp/build/liblorrax_ffi.so
#   host -> src/ffi/cpp/build_host/liblorrax_ffi_host.so
#   rocm -> src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so
#
# Single-node P=1 mode (--mpi off) skips MPI, parallel HDF5, cuSOLVERMp/NCCL,
# ScaLAPACK, and ELPA, building only single-node targets cleanly.
# Generic ROCm bring-up without ELPA: --leg rocm --elpa off (or --mpi off).
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LORRAX_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CPP_SRC="$LORRAX_ROOT/src/ffi/cpp"

usage() {
    cat <<'EOF'
Usage: scripts/build_ffi.sh --leg host|cuda|rocm [options] [-- <extra CMake args...>]

Options:
  --leg host|cuda|rocm   FFI platform leg to build (required).
  --mpi on|off           Build multi-rank MPI / PHDF5 / distributed LA targets
                         (default: on; pass 'off' for single-node P=1 build).
  --elpa on|off          ROCm leg only: build ELPA distributed eigensolver
                         (default: on when --mpi on; forced off when --mpi off).
  --jobs N, -j N         Parallel build jobs (default: nproc or 4).
  --clean                Remove existing build directory before configuring.
  --python PATH          Python interpreter (default: $VIRTUAL_ENV, .venv, or python3).
  -h, --help             Show this help and exit.

Canonical output paths (auto-discovered by ffi_loader.py):
  cuda -> src/ffi/cpp/build/liblorrax_ffi.so
  host -> src/ffi/cpp/build_host/liblorrax_ffi_host.so
  rocm -> src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so

Examples:
  scripts/build_ffi.sh --leg host --mpi off
  scripts/build_ffi.sh --leg cuda --mpi off --clean
  scripts/build_ffi.sh --leg rocm --elpa off
  scripts/build_ffi.sh --leg host --mpi on --jobs 8
EOF
}

die() { echo "[build_ffi] ERROR: $*" >&2; exit 2; }
say() { echo "[build_ffi] $*"; }

LEG=""
MPI_MODE="on"
ELPA_MODE="on"
JOBS="${LORRAX_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
CLEAN=0
PY_OVERRIDE=""
EXTRA_CMAKE_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --leg)       LEG="${2:?--leg requires host|cuda|rocm}"; shift 2 ;;
        --leg=*)     LEG="${1#--leg=}"; shift ;;
        --mpi)       MPI_MODE="${2:?--mpi requires on|off}"; shift 2 ;;
        --mpi=*)     MPI_MODE="${1#--mpi=}"; shift ;;
        --elpa)      ELPA_MODE="${2:?--elpa requires on|off}"; shift 2 ;;
        --elpa=*)    ELPA_MODE="${1#--elpa=}"; shift ;;
        --jobs|-j)   JOBS="${2:?--jobs requires an integer}"; shift 2 ;;
        --jobs=*)    JOBS="${1#--jobs=}"; shift ;;
        --clean)     CLEAN=1; shift ;;
        --python)    PY_OVERRIDE="${2:?--python requires a path}"; shift 2 ;;
        --python=*)  PY_OVERRIDE="${1#--python=}"; shift ;;
        -h|--help)   usage; exit 0 ;;
        --)          shift; EXTRA_CMAKE_ARGS+=("$@"); break ;;
        *)           die "unknown option: $1 (see --help)" ;;
    esac
done

case "$LEG" in
    host|cuda|rocm) ;;
    "") die "--leg host|cuda|rocm is required (see --help)" ;;
    *)  die "invalid --leg '$LEG' (expected host, cuda, or rocm)" ;;
esac

case "$MPI_MODE" in
    on|ON|1)   MPI_CMAKE="ON";  MPI_MODE="on" ;;
    off|OFF|0) MPI_CMAKE="OFF"; MPI_MODE="off" ;;
    *) die "invalid --mpi '$MPI_MODE' (expected on or off)" ;;
esac

case "$ELPA_MODE" in
    on|ON|1)   ELPA_CMAKE="ON";  ELPA_MODE="on" ;;
    off|OFF|0) ELPA_CMAKE="OFF"; ELPA_MODE="off" ;;
    *) die "invalid --elpa '$ELPA_MODE' (expected on or off)" ;;
esac
if [[ "$MPI_MODE" == "off" ]]; then
    ELPA_CMAKE="OFF"
    ELPA_MODE="off"
fi

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    die "invalid --jobs '$JOBS' (expected positive integer)"
fi

# --- Python auto-detection --------------------------------------------------
PY=""
if [[ -n "$PY_OVERRIDE" ]]; then
    PY="$PY_OVERRIDE"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PY="$VIRTUAL_ENV/bin/python"
elif [[ -x "$LORRAX_ROOT/.venv/bin/python" ]]; then
    PY="$LORRAX_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
else
    die "no python3 found (activate a virtualenv or pass --python)"
fi
[[ -x "$PY" ]] || die "python interpreter not executable: $PY"
PY_BIN_DIR="$(dirname "$PY")"

# --- CMake / Ninja detection ------------------------------------------------
CMAKE_BIN=""
if [[ -x "$PY_BIN_DIR/cmake" ]]; then
    CMAKE_BIN="$PY_BIN_DIR/cmake"
elif command -v cmake >/dev/null 2>&1; then
    CMAKE_BIN="$(command -v cmake)"
else
    die "cmake not found on PATH or in $PY_BIN_DIR"
fi

GEN_ARGS=()
if [[ -x "$PY_BIN_DIR/ninja" ]]; then
    GEN_ARGS=(-G Ninja "-DCMAKE_MAKE_PROGRAM=$PY_BIN_DIR/ninja")
elif command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-G Ninja)
fi

# --- Canonical build dir & artifact name (matches ffi_loader.py) ------------
case "$LEG" in
    cuda) BUILD_DIR="$CPP_SRC/build";      SO_NAME="liblorrax_ffi.so" ;;
    host) BUILD_DIR="$CPP_SRC/build_host"; SO_NAME="liblorrax_ffi_host.so" ;;
    rocm) BUILD_DIR="$CPP_SRC/build_rocm"; SO_NAME="liblorrax_ffi_rocm.so" ;;
esac
SO="$BUILD_DIR/$SO_NAME"

if [[ "$CLEAN" -eq 1 && -d "$BUILD_DIR" ]]; then
    say "cleaning $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

# --- CMake arguments --------------------------------------------------------
CMAKE_ARGS=(
    -S "$CPP_SRC"
    -B "$BUILD_DIR"
    "${GEN_ARGS[@]}"
    "-DLORRAX_FFI_PLATFORM=$LEG"
    "-DLORRAX_FFI_MPI=$MPI_CMAKE"
    "-DLORRAX_FFI_POST_BUILD=OFF"
    -DCMAKE_BUILD_TYPE=Release
    "-DPython3_EXECUTABLE=$PY"
)

if [[ "$LEG" == "rocm" ]]; then
    CMAKE_ARGS+=("-DLORRAX_ROCM_HAVE_ELPA=$ELPA_CMAKE")
    if [[ -n "${LORRAX_ELPA_ROCM_DIR:-}" ]]; then
        CMAKE_ARGS+=("-DLORRAX_ELPA_ROCM_DIR=$LORRAX_ELPA_ROCM_DIR")
    fi
fi

# Auto-detect MPI and parallel HDF5 hints when --mpi on and not already pinned
MPI_INC_HINT="${LORRAX_MPI_INCLUDE_DIR:-}"
MPI_LIB_HINT="${LORRAX_MPICH_LIB_DIR:-}"
HDF5_HINT="${HDF5_ROOT:-${HDF5_DIR:-}}"

if [[ "$MPI_MODE" == "on" ]]; then
    if [[ -z "$MPI_INC_HINT" && -n "${CRAY_MPICH_DIR:-}" && -d "$CRAY_MPICH_DIR/include" ]]; then
        MPI_INC_HINT="$CRAY_MPICH_DIR/include"
    fi
    if [[ -z "$MPI_LIB_HINT" && -n "${CRAY_MPICH_DIR:-}" && -d "$CRAY_MPICH_DIR/lib" ]]; then
        MPI_LIB_HINT="$CRAY_MPICH_DIR/lib"
    fi
    if [[ -z "$MPI_INC_HINT" ]] && command -v mpicc >/dev/null 2>&1; then
        MPI_INC_HINT="$(mpicc --showme:incdirs 2>/dev/null | awk '{print $1}' || true)"
    fi
    if [[ -z "$MPI_LIB_HINT" ]] && command -v mpicc >/dev/null 2>&1; then
        MPI_LIB_HINT="$(mpicc --showme:libdirs 2>/dev/null | awk '{print $1}' || true)"
    fi
    [[ -n "$MPI_INC_HINT" ]] && CMAKE_ARGS+=("-DLORRAX_MPI_INCLUDE_DIR=$MPI_INC_HINT")
    [[ -n "$MPI_LIB_HINT" ]] && CMAKE_ARGS+=("-DLORRAX_MPICH_LIB_DIR=$MPI_LIB_HINT")

    if [[ -z "$HDF5_HINT" ]]; then
        for _h5_cand in "$LORRAX_ROOT"/.native/phdf5-*; do
            if [[ -f "$_h5_cand/lib/libhdf5.so" ]]; then
                HDF5_HINT="$_h5_cand"
                break
            fi
        done
    fi
    [[ -n "$HDF5_HINT" ]] && CMAKE_ARGS+=("-DHDF5_ROOT=$HDF5_HINT")
fi

if [[ ${#EXTRA_CMAKE_ARGS[@]} -gt 0 ]]; then
    CMAKE_ARGS+=("${EXTRA_CMAKE_ARGS[@]}")
fi

say "leg=$LEG mpi=$MPI_MODE${LEG:+ $([[ $LEG == rocm ]] && echo "elpa=$ELPA_MODE")} jobs=$JOBS"
say "python=$PY"
say "build=$BUILD_DIR"

"$CMAKE_BIN" "${CMAKE_ARGS[@]}"
"$CMAKE_BIN" --build "$BUILD_DIR" --parallel "$JOBS"

[[ -f "$SO" ]] || { echo "[build_ffi] FAILED: expected artifact not produced: $SO" >&2; exit 1; }
say "built $SO"

# --- Closure record (lxkit.native_provider) ---------------------------------
CLOSURE_DIRS=()
_add_dir() {
    local d="${1:-}"
    [[ -n "$d" && -d "$d" ]] || return 0
    local real
    real="$(readlink -f "$d" 2>/dev/null || echo "$d")"
    local existing
    for existing in "${CLOSURE_DIRS[@]:-}"; do
        [[ "$existing" == "$real" ]] && return 0
    done
    CLOSURE_DIRS+=("$real")
}

[[ -n "$MPI_LIB_HINT" ]] && _add_dir "$MPI_LIB_HINT"
if [[ -n "$MPI_LIB_HINT" && -e "$MPI_LIB_HINT/libmpi.so" ]]; then
    _add_dir "$(dirname "$(readlink -f "$MPI_LIB_HINT/libmpi.so")")"
fi
[[ -n "$HDF5_HINT" ]] && _add_dir "$HDF5_HINT/lib"
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    while IFS= read -r _val; do
        [[ -f "$_val" ]] && _add_dir "$(dirname "$_val")"
        [[ -d "$_val" ]] && _add_dir "$_val"
    done < <(sed -n 's/^LORRAX_[A-Z0-9_]*_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUSOLVERMP_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUBLASMP_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUSOLVERMP_LIB_DIR:[A-Z]*=\(.*\)$/\1/p; s/^CUSOLVERMP_LIBDIR:[A-Z]*=\(.*\)$/\1/p; s/^CUBLASMP_LIBDIR:[A-Z]*=\(.*\)$/\1/p; s/^CUDART_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUBLAS_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUSOLVER_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUFFT_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^NVRTC_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^NCCL_LIBRARY:[A-Z]*=\(.*\)$/\1/p' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null || true)
fi
if [[ "$LEG" == "host" && -d "/usr/lib/$(uname -m)-linux-gnu" ]]; then
    _add_dir "/usr/lib/$(uname -m)-linux-gnu"
fi

CLOSURE_DIR_STR=""
if [[ ${#CLOSURE_DIRS[@]} -gt 0 ]]; then
    CLOSURE_DIR_STR="$(IFS=:; echo "${CLOSURE_DIRS[*]}")"
fi

CLOSURE_CMD=(
    "$PY" "$CPP_SRC/stage/write_checkout_closure.py" "$SO"
    --python "$PY"
    --library-dirs "$CLOSURE_DIR_STR"
    --skip-missing-dirs
)
if [[ "$LEG" == "cuda" && "$MPI_MODE" == "on" && -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    _priv_seen=()
    while IFS= read -r _pval; do
        _pdir=""
        [[ -d "$_pval" ]] && _pdir="$_pval"
        [[ -f "$_pval" ]] && _pdir="$(dirname "$_pval")"
        [[ -n "$_pdir" && -d "$_pdir" ]] || continue
        _dup=0
        for _ex in "${_priv_seen[@]:-}"; do
            [[ "$_ex" == "$_pdir" ]] && { _dup=1; break; }
        done
        if [[ "$_dup" -eq 0 ]]; then
            _priv_seen+=("$_pdir")
            CLOSURE_CMD+=(--private-dir "$_pdir")
        fi
    done < <(sed -n 's/^CUSOLVERMP_LIB_DIR:[A-Z]*=\(.*\)$/\1/p; s/^CUSOLVERMP_LIBRARY:[A-Z]*=\(.*\)$/\1/p; s/^CUBLASMP_LIBRARY:[A-Z]*=\(.*\)$/\1/p' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null || true)
fi
if [[ -f "$CPP_SRC/stage/write_checkout_closure.py" ]]; then
    "${CLOSURE_CMD[@]}"
fi

# Attest closure record via lxkit.closure when available
LXKIT_PP="$LORRAX_ROOT/src:$LORRAX_ROOT/services/lxkit/src${PYTHONPATH:+:$PYTHONPATH}"
if PYTHONPATH="$LXKIT_PP" "$PY" -c "import lxkit.closure" >/dev/null 2>&1; then
    PYTHONPATH="$LXKIT_PP" "$PY" -m lxkit.closure verify "$SO"
fi

# --- Acceptance verification (scripts/verify_ffi_build.sh) ------------------
if [[ -x "$SCRIPT_DIR/verify_ffi_build.sh" && "${LORRAX_FFI_VERIFY:-on}" != "off" ]]; then
    VERIFY_ENV=(
        "LORRAX_ROOT=$LORRAX_ROOT"
        "LORRAX_GATE_FFTW_PY=$PY"
        "GATE_TAG=build_ffi"
    )
    if [[ -n "$CLOSURE_DIR_STR" ]]; then
        VERIFY_ENV+=("LD_LIBRARY_PATH=${CLOSURE_DIR_STR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
    fi

    # Determine expected backends honestly from the configured build
    EXPECT_BACKENDS="${LORRAX_FFI_EXPECT_BACKENDS:-}"
    if [[ -z "$EXPECT_BACKENDS" ]]; then
        STAMP="$(strings -a "$SO" 2>/dev/null | grep -m1 -E '(^|[[:space:]])leg=(host|cuda|rocm)[[:space:]]+abi=[0-9]+' || true)"
        case "$LEG" in
            host)
                _b=("fft")
                [[ "$STAMP" == *"gemm=1"* ]] && _b=("gemm" "${_b[@]}")
                if [[ "$MPI_MODE" == "on" ]]; then
                    [[ "$STAMP" == *"scalapack=1"* ]] && _b=("scalapack" "${_b[@]}")
                    [[ "$STAMP" == *"phdf5=1"* ]] && _b+=("phdf5")
                fi
                EXPECT_BACKENDS="$(IFS=,; echo "${_b[*]}")"
                ;;
            cuda)
                if [[ "$MPI_MODE" == "on" ]]; then
                    EXPECT_BACKENDS="cusolvermp,cufft,phdf5"
                else
                    EXPECT_BACKENDS="cufft"
                fi
                ;;
            rocm)
                if [[ "$MPI_MODE" == "off" ]]; then
                    EXPECT_BACKENDS="kdft"
                elif [[ "$ELPA_MODE" == "off" ]]; then
                    EXPECT_BACKENDS="phdf5,kdft"
                else
                    EXPECT_BACKENDS="phdf5,elpa,kdft"
                fi
                ;;
        esac
    fi
    VERIFY_ENV+=("LORRAX_FFI_EXPECT_BACKENDS=$EXPECT_BACKENDS")
    if [[ "$MPI_MODE" == "off" ]]; then
        VERIFY_ENV+=("LORRAX_GATE_ONE_MPI=off")
        if [[ "$LEG" == "rocm" ]]; then
            VERIFY_ENV+=("LORRAX_FFI_VERIFY_ENV=build")
        fi
    fi

    env "${VERIFY_ENV[@]}" bash "$SCRIPT_DIR/verify_ffi_build.sh" --leg "$LEG" "$SO"
fi

say "done: $SO"
