#!/usr/bin/env bash
# shellcheck shell=bash
# Source inside every OLCF Frontier CPU rank shell before importing Python/JAX:
#
#   source "$LORRAX_ROOT/config/frontier/cpu_mpi_env.sh"
#
# Selects JAX CPU MPI collectives (MPItrampoline -> pinned Frontier Cray MPICH
# + Cray LibSci ScaLAPACK), enforces MPI_THREAD_MULTIPLE + async progress, and
# fails closed on stale overlays, conflicting preloads, or unverified adapters.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "[cpu_mpi_env.fr] ERROR: source this file; do not execute it" >&2
    exit 2
fi

_lorrax_fr_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
for _lorrax_fr_source_pin in "${LORRAX_ROOT:-}" "${LORRAX_CHECKOUT:-}"; do
    if [[ -n "$_lorrax_fr_source_pin" && \
          "$(realpath -m "$_lorrax_fr_source_pin")" != "$_lorrax_fr_root" ]]; then
        echo "[cpu_mpi_env.fr] ERROR: inherited source pin disagrees with the sourced prelude" >&2
        echo "[cpu_mpi_env.fr]   prelude=$_lorrax_fr_root pin=$(realpath -m "$_lorrax_fr_source_pin")" >&2
        return 2
    fi
done

_lorrax_fr_cpu_config="$_lorrax_fr_root/config/frontier/cpu_mpi_config.sh"
_lorrax_fr_ffi_mpi="$_lorrax_fr_root/config/frontier/ffi_mpi.sh"
_lorrax_fr_one_mpi_gate="$_lorrax_fr_root/src/ffi/cpp/gate_one_mpi.sh"
if [[ ! -r "$_lorrax_fr_cpu_config" ]]; then
    echo "[cpu_mpi_env.fr] ERROR: cannot read $_lorrax_fr_cpu_config" >&2
    return 2
fi
# shellcheck disable=SC1090
. "$_lorrax_fr_cpu_config"
if [[ -r "$_lorrax_fr_ffi_mpi" ]]; then
    # shellcheck disable=SC1090
    . "$_lorrax_fr_ffi_mpi"
fi

: "${LORRAX_MPIWRAPPER_PREFIX:=$LORRAX_MPIWRAPPER_PREFIX_DEFAULT}"
: "${LORRAX_MPIWRAPPER_SO:=$LORRAX_MPIWRAPPER_PREFIX/lib64/libmpiwrapper.so}"

if [[ "$LORRAX_MPIWRAPPER_SO" != /* || ! -f "$LORRAX_MPIWRAPPER_SO" ]]; then
    echo "[cpu_mpi_env.fr] ERROR: LORRAX_MPIWRAPPER_SO must name an absolute file:" >&2
    echo "[cpu_mpi_env.fr]   $LORRAX_MPIWRAPPER_SO" >&2
    echo "[cpu_mpi_env.fr] Build it with config/frontier/build_mpiwrapper.sh." >&2
    return 2
fi

_lorrax_fr_so="$(readlink -f "$LORRAX_MPIWRAPPER_SO")"
_lorrax_fr_prefix="$(dirname "$(dirname "$_lorrax_fr_so")")"
_lorrax_fr_manifest="$_lorrax_fr_prefix/build-manifest.txt"
if [[ ! -r "$_lorrax_fr_manifest" ]]; then
    echo "[cpu_mpi_env.fr] ERROR: adapter has no tracked build manifest: $_lorrax_fr_manifest" >&2
    return 2
fi

_lorrax_fr_commit="$(sed -n 's/^source_commit=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_abi="$(sed -n 's/^mpiabi_version=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_expected_sha="$(sed -n 's/^artifact_sha256=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_source_modified="$(sed -n 's/^source_modified=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_recipe_dirty="$(sed -n 's/^lorrax_recipe_dirty=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_mpich="$(sed -n 's/^cray_mpich_version=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_builder_sha="$(sed -n 's/^builder_sha256=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_prelude_sha="$(sed -n 's/^prelude_sha256=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_cpu_config_sha="$(sed -n 's/^cpu_mpi_config_sha256=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_one_mpi_gate_sha="$(sed -n 's/^one_mpi_gate_sha256=//p' "$_lorrax_fr_manifest")"
_lorrax_fr_actual_sha="$(sha256sum "$_lorrax_fr_so" | awk '{print $1}')"
_lorrax_fr_want_builder_sha="$(sha256sum "$_lorrax_fr_root/config/frontier/build_mpiwrapper.sh" | awk '{print $1}')"
_lorrax_fr_want_prelude_sha="$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')"
_lorrax_fr_want_cpu_config_sha="$(sha256sum "$_lorrax_fr_cpu_config" | awk '{print $1}')"
_lorrax_fr_want_one_mpi_gate_sha="$(sha256sum "$_lorrax_fr_one_mpi_gate" | awk '{print $1}')"

if [[ "$_lorrax_fr_commit" != "$LORRAX_MPIWRAPPER_COMMIT_DEFAULT" || \
      "$_lorrax_fr_abi" != "$LORRAX_MPIWRAPPER_ABI_DEFAULT" || \
      -z "$_lorrax_fr_expected_sha" || \
      "$_lorrax_fr_actual_sha" != "$_lorrax_fr_expected_sha" || \
      "$_lorrax_fr_source_modified" != false || \
      "$_lorrax_fr_recipe_dirty" != false || \
      "$_lorrax_fr_mpich" != "${LORRAX_FR_MPICH_DEFAULT##*/}" || \
      "$_lorrax_fr_builder_sha" != "$_lorrax_fr_want_builder_sha" || \
      "$_lorrax_fr_prelude_sha" != "$_lorrax_fr_want_prelude_sha" || \
      "$_lorrax_fr_cpu_config_sha" != "$_lorrax_fr_want_cpu_config_sha" || \
      "$_lorrax_fr_one_mpi_gate_sha" != "$_lorrax_fr_want_one_mpi_gate_sha" ]]; then
    echo "[cpu_mpi_env.fr] ERROR: adapter provenance/toolchain/recipe check failed" >&2
    echo "[cpu_mpi_env.fr]   commit=$_lorrax_fr_commit ABI=$_lorrax_fr_abi MPICH=$_lorrax_fr_mpich" >&2
    echo "[cpu_mpi_env.fr]   upstream_modified=$_lorrax_fr_source_modified recipe_dirty=$_lorrax_fr_recipe_dirty" >&2
    echo "[cpu_mpi_env.fr] Rebuild with config/frontier/build_mpiwrapper.sh." >&2
    return 2
fi

for _lorrax_fr_ro_path in "$_lorrax_fr_prefix" "$_lorrax_fr_prefix/lib64" \
                          "$_lorrax_fr_so" "$_lorrax_fr_manifest"; do
    if [[ -e "$_lorrax_fr_ro_path" && -w "$_lorrax_fr_ro_path" ]]; then
        echo "[cpu_mpi_env.fr] ERROR: adapter release is writable: $_lorrax_fr_ro_path" >&2
        return 2
    fi
done

if [[ "${PYTHONPATH:-}" == *lorrax_env_mpi_overlay* || \
      -n "${LORRAX_MPI_INIT_FIRST:-}" || \
      -n "${LORRAX_MPI_FINALIZE_FIX:-}" ]]; then
    echo "[cpu_mpi_env.fr] ERROR: stale MPI overlay/lifecycle controls are present" >&2
    return 2
fi

_lorrax_fr_pmi=/opt/cray/pe/lib64/libpmi.so.0
if [[ ! -f "$_lorrax_fr_pmi" || "$(readlink -f "$_lorrax_fr_pmi")" != /opt/cray/pe/* ]]; then
    echo "[cpu_mpi_env.fr] ERROR: the Cray PMI library is absent: $_lorrax_fr_pmi" >&2
    return 2
fi
_lorrax_fr_preloads="${LD_PRELOAD:-}"
for _lorrax_fr_preload in ${_lorrax_fr_preloads//:/ }; do
    case "$(basename "$_lorrax_fr_preload")" in
        libmpi.so*|libmpi_*|libmpitrampoline*|libmpiwrapper*|libpmi2.so*)
            echo "[cpu_mpi_env.fr] ERROR: conflicting MPI/PMI preload: $_lorrax_fr_preload" >&2
            return 2
            ;;
        libpmi.so.0)
            if [[ "$(readlink -f "$_lorrax_fr_preload" 2>/dev/null || true)" != \
                  "$(readlink -f "$_lorrax_fr_pmi")" ]]; then
                echo "[cpu_mpi_env.fr] ERROR: non-Cray PMI preload: $_lorrax_fr_preload" >&2
                return 2
            fi
            ;;
    esac
done

if [[ -n "${JAX_PLATFORMS:-}" && "$JAX_PLATFORMS" != cpu ]]; then
    echo "[cpu_mpi_env.fr] ERROR: JAX_PLATFORMS must be cpu, got '$JAX_PLATFORMS'" >&2
    return 2
fi
if [[ -n "${JAX_NUM_CPU_DEVICES:-}" && "$JAX_NUM_CPU_DEVICES" != 1 ]]; then
    echo "[cpu_mpi_env.fr] ERROR: JAX_NUM_CPU_DEVICES must be 1 for MPI collectives" >&2
    return 2
fi
if [[ -n "${JAX_CPU_COLLECTIVES_IMPLEMENTATION:-}" && \
      "$JAX_CPU_COLLECTIVES_IMPLEMENTATION" != mpi ]]; then
    echo "[cpu_mpi_env.fr] ERROR: CPU collectives implementation must be mpi" >&2
    return 2
fi

# Prepend pinned Cray MPICH + Cray LibSci ScaLAPACK + HDF5 runtime dirs.
if [[ -n "${LORRAX_OLCF_RUNTIME_LIB_DIRS:-}" ]]; then
    case ":${LD_LIBRARY_PATH:-}:" in
        *":${LORRAX_OLCF_RUNTIME_LIB_DIRS}:"*) ;;
        *) export LD_LIBRARY_PATH="${LORRAX_OLCF_RUNTIME_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
fi

# Cray's PMI library must be resident before jax.distributed starts its threads.
case ":${LD_PRELOAD:-}:" in
    *"$_lorrax_fr_pmi"*) ;;
    *) export LD_PRELOAD="$_lorrax_fr_pmi${LD_PRELOAD:+:$LD_PRELOAD}" ;;
esac

export JAX_PLATFORMS=cpu
export JAX_PLATFORM_NAME=cpu
export JAX_NUM_CPU_DEVICES=1
export JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi
export MPITRAMPOLINE_LIB="$_lorrax_fr_so"
# Cray MPICH thread-multiple + async progress for XLA CPU collectives + ScaLAPACK.
export MPICH_MAX_THREAD_SAFETY=multiple
export MPICH_ASYNC_PROGRESS=1
unset MPIR_CVAR_ASYNC_PROGRESS
export MPICH_GPU_SUPPORT_ENABLED=0
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
unset LORRAX_MPI_FORCE_THREAD_MAIN

if [[ "${SLURM_PROCID:-0}" == 0 ]]; then
    echo "[cpu_mpi_env.fr] JAX CPU collectives: MPItrampoline -> $MPITRAMPOLINE_LIB"
    echo "[cpu_mpi_env.fr] adapter: MPI ABI $_lorrax_fr_abi, sha256 ${_lorrax_fr_actual_sha:0:12}"
    echo "[cpu_mpi_env.fr] Cray MPI+LibSci: libpmi.so.0 preloaded; MPICH_MAX_THREAD_SAFETY=multiple; MPICH_ASYNC_PROGRESS=1"
fi

unset _lorrax_fr_root _lorrax_fr_cpu_config _lorrax_fr_ffi_mpi _lorrax_fr_so _lorrax_fr_prefix
unset _lorrax_fr_manifest _lorrax_fr_commit _lorrax_fr_abi
unset _lorrax_fr_expected_sha _lorrax_fr_actual_sha _lorrax_fr_preload
unset _lorrax_fr_pmi _lorrax_fr_preloads _lorrax_fr_ro_path
unset _lorrax_fr_source_modified _lorrax_fr_recipe_dirty _lorrax_fr_mpich
unset _lorrax_fr_builder_sha _lorrax_fr_prelude_sha _lorrax_fr_cpu_config_sha
unset _lorrax_fr_want_builder_sha _lorrax_fr_want_prelude_sha
unset _lorrax_fr_want_cpu_config_sha _lorrax_fr_source_pin
unset _lorrax_fr_one_mpi_gate _lorrax_fr_one_mpi_gate_sha
unset _lorrax_fr_want_one_mpi_gate_sha
