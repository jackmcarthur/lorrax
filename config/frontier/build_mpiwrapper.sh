#!/usr/bin/env bash
# Build and atomically activate the unmodified MPIwrapper adapter used by
# JAX CPU MPI collectives on OLCF Frontier (Cray MPICH + Cray LibSci).
# Cray MPICH remains the MPI/network implementation; this product is only
# MPItrampoline's ABI adapter.
#
# Usage (on a Frontier login or compute node):
#   bash config/frontier/build_mpiwrapper.sh [--fresh]
#
# Every invocation is a fresh candidate build; `--fresh` is accepted as an
# explicit spelling and never deletes an active release. A candidate becomes
# `$ROOT/current` only after all ABI, dependency, and one-MPI-runtime gates pass.
set -euo pipefail

MPIW_REPO="${LORRAX_MPIWRAPPER_REPO:-https://github.com/eschnett/MPIwrapper.git}"
_SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
for _source_pin in "${LORRAX_ROOT:-}" "${LORRAX_CHECKOUT:-}"; do
    if [[ -n "$_source_pin" && "$(realpath -m "$_source_pin")" != "$_SCRIPT_ROOT" ]]; then
        echo "[build_mpiw.fr] ERROR: inherited source pin disagrees with the invoked script" >&2
        echo "[build_mpiw.fr]   script=$_SCRIPT_ROOT pin=$(realpath -m "$_source_pin")" >&2
        exit 2
    fi
done
LORRAX_ROOT="$_SCRIPT_ROOT"
CPU_MPI_CONFIG="$LORRAX_ROOT/config/frontier/cpu_mpi_config.sh"
ONE_MPI_GATE="$LORRAX_ROOT/src/ffi/cpp/gate_one_mpi.sh"
if [[ ! -r "$CPU_MPI_CONFIG" ]]; then
    echo "[build_mpiw.fr] ERROR: cannot read $CPU_MPI_CONFIG" >&2
    exit 2
fi
# shellcheck disable=SC1090
. "$CPU_MPI_CONFIG"
if [[ ! -x "$ONE_MPI_GATE" ]]; then
    echo "[build_mpiw.fr] ERROR: one-MPI closure gate is not executable: $ONE_MPI_GATE" >&2
    exit 2
fi

MPIW_COMMIT="$LORRAX_MPIWRAPPER_COMMIT_DEFAULT"
if [[ -n "${LORRAX_MPIWRAPPER_COMMIT:-}" && \
      "$LORRAX_MPIWRAPPER_COMMIT" != "$MPIW_COMMIT" ]]; then
    echo "[build_mpiw.fr] ERROR: Frontier production builds pin MPIwrapper $MPIW_COMMIT" >&2
    exit 2
fi
MPIW_ROOT="${LORRAX_MPIWRAPPER_ROOT:-$LORRAX_MPIWRAPPER_ROOT_DEFAULT}"
if [[ -n "${LORRAX_GATE_ONE_MPI:-}" && "$LORRAX_GATE_ONE_MPI" != on ]]; then
    echo "[build_mpiw.fr] ERROR: production adapter builds cannot disable the one-MPI closure gate" >&2
    exit 2
fi

if [[ "${1:-}" != "" && "${1:-}" != "--fresh" ]]; then
    echo "[build_mpiw.fr] ERROR: unknown argument: $1" >&2
    exit 2
fi

MPIW_ROOT="$(realpath -m "$MPIW_ROOT")"
case "$MPIW_ROOT" in
    ""|/|"$HOME"|"$HOME/software"|"$LORRAX_ROOT"|"$LORRAX_ROOT"/*)
        echo "[build_mpiw.fr] ERROR: unsafe adapter root: $MPIW_ROOT" >&2
        exit 2
        ;;
esac
if [[ "$MPIW_ROOT" != /* || -L "$MPIW_ROOT" ]]; then
    echo "[build_mpiw.fr] ERROR: adapter root must be an absolute, non-symlink directory" >&2
    exit 2
fi

SENTINEL="$MPIW_ROOT/.lorrax-mpiwrapper-root"
if [[ ! -e "$MPIW_ROOT" ]]; then
    mkdir -p "$MPIW_ROOT"
fi
if [[ ! -f "$SENTINEL" ]]; then
    _existing_entries=()
    shopt -s nullglob dotglob
    for _entry in "$MPIW_ROOT"/*; do
        _base="${_entry##*/}"
        [[ "$_base" == "." || "$_base" == ".." ]] && continue
        _existing_entries+=("$_entry")
    done
    shopt -u nullglob dotglob
    if (( ${#_existing_entries[@]} > 0 )); then
        echo "[build_mpiw.fr] ERROR: refusing an existing non-empty root without $SENTINEL" >&2
        exit 2
    fi
    unset _existing_entries _entry _base
    : >"$SENTINEL"
fi

if ! command -v flock >/dev/null 2>&1; then
    echo "[build_mpiw.fr] ERROR: flock is required for atomic publication" >&2
    exit 2
fi
exec 9>"$MPIW_ROOT/.build.lock"
if ! flock -n 9; then
    echo "[build_mpiw.fr] ERROR: another adapter build owns $MPIW_ROOT" >&2
    exit 2
fi

STAGE="$MPIW_ROOT/stage"
RELEASES="$MPIW_ROOT/releases"
ACTIVE="$MPIW_ROOT/current"
mkdir -p "$STAGE" "$RELEASES"
WORK_DIR="$(mktemp -d "$STAGE/candidate.XXXXXXXX")"
cleanup() { rm -rf -- "$WORK_DIR"; }
trap cleanup EXIT
SRC="$WORK_DIR/src"
BUILD="$WORK_DIR/build"
CANDIDATE="$WORK_DIR/install"

if ! type module >/dev/null 2>&1; then
    if [[ -r /opt/cray/pe/lmod/lmod/init/bash ]]; then
        # shellcheck disable=SC1091
        source /opt/cray/pe/lmod/lmod/init/bash
    elif [[ -r /usr/share/lmod/lmod/init/bash ]]; then
        # shellcheck disable=SC1091
        source /usr/share/lmod/lmod/init/bash
    fi
fi
export LMOD_PAGER=none

if [[ -n "${LORRAX_FR_PRGENV:-}" && "$LORRAX_FR_PRGENV" != "$LORRAX_FR_PRGENV_DEFAULT" ]] || \
   [[ -n "${LORRAX_FR_MPICH:-}" && "$LORRAX_FR_MPICH" != "$LORRAX_FR_MPICH_DEFAULT" ]] || \
   [[ -n "${LORRAX_FR_LIBSCI:-}" && "$LORRAX_FR_LIBSCI" != "$LORRAX_FR_LIBSCI_DEFAULT" ]] || \
   [[ -n "${LORRAX_FR_CMAKE:-}" && "$LORRAX_FR_CMAKE" != "$LORRAX_FR_CMAKE_DEFAULT" ]] || \
   [[ -n "${LORRAX_CMAKE:-}" ]]; then
    echo "[build_mpiw.fr] ERROR: production adapter toolchain overrides are not certified" >&2
    echo "[build_mpiw.fr] Use the versioned defaults in config/frontier/cpu_mpi_config.sh." >&2
    exit 2
fi

# Unload GPU/ROCm/Darshan modules so this CPU adapter never binds GTL or Darshan.
for unwanted_module in craype-accel-amd-gfx90a rocm amd-mixed darshan-runtime; do
    module unload "$unwanted_module" 2>/dev/null || true
done
module load \
    "$LORRAX_FR_PRGENV_DEFAULT" \
    "$LORRAX_FR_MPICH_DEFAULT" \
    "$LORRAX_FR_LIBSCI_DEFAULT" \
    "$LORRAX_FR_CMAKE_DEFAULT"
module unload craype-accel-amd-gfx90a rocm amd-mixed darshan-runtime 2>/dev/null || true

CMAKE="$(command -v cmake || true)"
if [[ -z "$CMAKE" ]]; then
    echo "[build_mpiw.fr] ERROR: cmake is not on PATH after module setup" >&2
    exit 2
fi
for compiler in cc CC ftn; do
    if ! command -v "$compiler" >/dev/null 2>&1; then
        echo "[build_mpiw.fr] ERROR: Cray compiler wrapper '$compiler' is absent" >&2
        exit 2
    fi
done
if [[ -z "${CRAY_MPICH_DIR:-}" || -z "${CRAY_MPICH_VERSION:-}" ]]; then
    echo "[build_mpiw.fr] ERROR: the versioned Cray MPICH module did not resolve" >&2
    exit 2
fi
for required_module in "$LORRAX_FR_PRGENV_DEFAULT" \
        "$LORRAX_FR_MPICH_DEFAULT" "$LORRAX_FR_LIBSCI_DEFAULT" "$LORRAX_FR_CMAKE_DEFAULT"; do
    if ! module is-loaded "$required_module"; then
        echo "[build_mpiw.fr] ERROR: required module is not active: $required_module" >&2
        module -t list >&2
        exit 2
    fi
done
if [[ "$CRAY_MPICH_VERSION" != "${LORRAX_FR_MPICH_DEFAULT##*/}" ]]; then
    echo "[build_mpiw.fr] ERROR: active Cray MPICH $CRAY_MPICH_VERSION does not match $LORRAX_FR_MPICH_DEFAULT" >&2
    exit 2
fi

git clone "$MPIW_REPO" "$SRC"
if ! git -C "$SRC" cat-file -e "$MPIW_COMMIT^{commit}" 2>/dev/null; then
    git -C "$SRC" fetch origin "$MPIW_COMMIT"
fi
git -C "$SRC" checkout --quiet --detach "$MPIW_COMMIT"
HAVE="$(git -C "$SRC" rev-parse HEAD)"
if [[ "$HAVE" != "$MPIW_COMMIT" ]]; then
    echo "[build_mpiw.fr] ERROR: source is $HAVE, expected $MPIW_COMMIT" >&2
    exit 1
fi
if [[ -n "$(git -C "$SRC" status --porcelain)" ]]; then
    echo "[build_mpiw.fr] ERROR: upstream checkout is modified; refusing a patched adapter" >&2
    git -C "$SRC" status --short >&2
    exit 1
fi

"$CMAKE" -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$CANDIDATE" \
    -DCMAKE_INSTALL_LIBDIR=lib64 \
    -DCMAKE_C_COMPILER=cc \
    -DCMAKE_CXX_COMPILER=CC \
    -DCMAKE_Fortran_COMPILER=ftn \
    -DCMAKE_MODULE_LINKER_FLAGS=-Wl,--as-needed
"$CMAKE" --build "$BUILD" --parallel
"$CMAKE" --install "$BUILD"

SO="$CANDIDATE/lib64/libmpiwrapper.so"
if [[ ! -f "$SO" ]]; then
    echo "[build_mpiw.fr] ERROR: install did not produce $SO" >&2
    exit 1
fi
DYNSYMS="$(nm -D "$SO")"
for symbol in mpiwrapper_version_major mpiabi_version_major \
        MPIABI_Init_thread MPIABI_Query_thread MPIABI_Is_thread_main \
        MPIABI_Comm_split MPIABI_Finalize; do
    if ! grep -qE " [TBDR] ${symbol}$" <<<"$DYNSYMS"; then
        echo "[build_mpiw.fr] ERROR: required MPItrampoline ABI symbol missing: $symbol" >&2
        exit 1
    fi
done

read -r ABI_MAJOR ABI_MINOR ABI_PATCH < <(python3 - "$SO" <<'PY'
import ctypes
import sys
lib = ctypes.CDLL(sys.argv[1])
print(*(ctypes.c_int.in_dll(lib, f"mpiabi_version_{part}").value
        for part in ("major", "minor", "patch")))
PY
)
if (( ABI_MAJOR != 2 || ABI_MINOR < 9 )); then
    echo "[build_mpiw.fr] ERROR: MPI ABI $ABI_MAJOR.$ABI_MINOR.$ABI_PATCH is incompatible (needs 2.x, x >= 9)" >&2
    exit 1
fi
if [[ "$ABI_MAJOR.$ABI_MINOR.$ABI_PATCH" != "$LORRAX_MPIWRAPPER_ABI_DEFAULT" ]]; then
    echo "[build_mpiw.fr] ERROR: pinned source exported unexpected MPI ABI $ABI_MAJOR.$ABI_MINOR.$ABI_PATCH (expected $LORRAX_MPIWRAPPER_ABI_DEFAULT)" >&2
    exit 1
fi

NEEDED="$(readelf -d "$SO")"
if grep -qE 'libmpi_gtl_hsa|libamdhip64|libhsa-runtime|libdarshan' <<<"$NEEDED"; then
    echo "[build_mpiw.fr] ERROR: CPU adapter acquired a ROCm/GPU or Darshan dependency:" >&2
    grep -E 'NEEDED.*(libmpi_gtl_hsa|libamdhip64|libhsa-runtime|libdarshan)' <<<"$NEEDED" >&2
    exit 1
fi
LORRAX_GATE_ONE_MPI=on GATE_TAG=build_mpiw.fr "$ONE_MPI_GATE" \
    "$SO" 'libmpi_gnu_'

ARTIFACT_SHA="$(sha256sum "$SO" | awk '{print $1}')"
BUILDER_SHA="$(sha256sum "$LORRAX_ROOT/config/frontier/build_mpiwrapper.sh" | awk '{print $1}')"
PRELUDE_SHA="$(sha256sum "$LORRAX_ROOT/config/frontier/cpu_mpi_env.sh" | awk '{print $1}')"
CPU_MPI_CONFIG_SHA="$(sha256sum "$CPU_MPI_CONFIG" | awk '{print $1}')"
ONE_MPI_GATE_SHA="$(sha256sum "$ONE_MPI_GATE" | awk '{print $1}')"
REPO_HEAD="$(git -C "$LORRAX_ROOT" rev-parse HEAD 2>/dev/null || printf unknown)"
if [[ -n "$(git -C "$LORRAX_ROOT" status --porcelain -- \
        config/frontier/build_mpiwrapper.sh \
        config/frontier/cpu_mpi_env.sh \
        config/frontier/cpu_mpi_config.sh \
        src/ffi/cpp/gate_one_mpi.sh 2>/dev/null || true)" ]]; then
    RECIPE_DIRTY=true
else
    RECIPE_DIRTY=false
fi
if [[ "$RECIPE_DIRTY" != false ]]; then
    echo "[build_mpiw.fr] ERROR: adapter recipe files are modified; commit or restore them before publication" >&2
    git -C "$LORRAX_ROOT" status --short -- \
        config/frontier/build_mpiwrapper.sh \
        config/frontier/cpu_mpi_env.sh \
        config/frontier/cpu_mpi_config.sh \
        src/ffi/cpp/gate_one_mpi.sh >&2
    exit 2
fi
{
    echo "source_repo=$MPIW_REPO"
    echo "source_commit=$MPIW_COMMIT"
    echo "source_modified=false"
    echo "mpiabi_version=$ABI_MAJOR.$ABI_MINOR.$ABI_PATCH"
    echo "cray_mpich_version=$CRAY_MPICH_VERSION"
    echo "cray_libsci_module=$LORRAX_FR_LIBSCI_DEFAULT"
    echo "cmake=$CMAKE"
    echo "c_compiler=$(command -v cc)"
    echo "cxx_compiler=$(command -v CC)"
    echo "fortran_compiler=$(command -v ftn)"
    echo "artifact=lib64/libmpiwrapper.so"
    echo "artifact_sha256=$ARTIFACT_SHA"
    echo "lorrax_git_head=$REPO_HEAD"
    echo "lorrax_recipe_dirty=$RECIPE_DIRTY"
    echo "builder_sha256=$BUILDER_SHA"
    echo "prelude_sha256=$PRELUDE_SHA"
    echo "cpu_mpi_config_sha256=$CPU_MPI_CONFIG_SHA"
    echo "one_mpi_gate_sha256=$ONE_MPI_GATE_SHA"
    module -t list 2>&1 | sed 's/^/module=/'
} >"$CANDIDATE/build-manifest.txt"

_release_is_readonly() {
    local rel=$1 p
    for p in "$rel" "$rel/lib64" "$rel/lib64/libmpiwrapper.so" "$rel/build-manifest.txt"; do
        if [[ -e "$p" && -w "$p" ]]; then
            return 1
        fi
    done
    return 0
}

RECIPE_ID="${BUILDER_SHA:0:8}-${PRELUDE_SHA:0:8}-${CPU_MPI_CONFIG_SHA:0:8}-${ONE_MPI_GATE_SHA:0:8}"
MANIFEST_SHA="$(sha256sum "$CANDIDATE/build-manifest.txt" | awk '{print $1}')"
RELEASE="$RELEASES/${MPIW_COMMIT:0:12}-mpich-${CRAY_MPICH_VERSION}-${ARTIFACT_SHA:0:12}-${RECIPE_ID}-${MANIFEST_SHA:0:8}"
if [[ -e "$RELEASE" ]]; then
    EXISTING_SHA="$(sha256sum "$RELEASE/lib64/libmpiwrapper.so" | awk '{print $1}')"
    if [[ "$EXISTING_SHA" != "$ARTIFACT_SHA" ]]; then
        echo "[build_mpiw.fr] ERROR: immutable release collision at $RELEASE" >&2
        exit 1
    fi
    if ! cmp -s "$CANDIDATE/build-manifest.txt" "$RELEASE/build-manifest.txt"; then
        echo "[build_mpiw.fr] ERROR: existing release manifest differs at $RELEASE" >&2
        exit 1
    fi
    if ! _release_is_readonly "$RELEASE"; then
        echo "[build_mpiw.fr] ERROR: existing release is writable: $RELEASE" >&2
        exit 1
    fi
else
    mv "$CANDIDATE" "$RELEASE"
    chmod -R a-w "$RELEASE"
fi
if ! _release_is_readonly "$RELEASE"; then
    echo "[build_mpiw.fr] ERROR: release publication did not become read-only" >&2
    exit 1
fi
if [[ -e "$ACTIVE" && ! -L "$ACTIVE" ]]; then
    echo "[build_mpiw.fr] ERROR: active path exists but is not a symlink: $ACTIVE" >&2
    exit 2
fi
NEXT_LINK="$MPIW_ROOT/.current.$$"
ln -s "$RELEASE" "$NEXT_LINK"
mv -Tf "$NEXT_LINK" "$ACTIVE"

echo "[build_mpiw.fr] unmodified Frontier Cray-MPICH adapter is active:"
echo "[build_mpiw.fr]   $ACTIVE/lib64/libmpiwrapper.so"
echo "[build_mpiw.fr]   MPI ABI $ABI_MAJOR.$ABI_MINOR.$ABI_PATCH"
echo "$ARTIFACT_SHA  $ACTIVE/lib64/libmpiwrapper.so"
echo "[build_mpiw.fr] Source config/frontier/cpu_mpi_env.sh before Python."
unset _SCRIPT_ROOT _source_pin ONE_MPI_GATE ONE_MPI_GATE_SHA
