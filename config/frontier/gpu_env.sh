# shellcheck shell=bash
# Source once before srun. Use the build's explicit environment, an already
# active environment, or the same default as the Frontier build scripts.
# This discovers the ROCm plugin without importing JAX or opening a device.
_lorrax_frontier_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_lorrax_frontier_acct="${SLURM_JOB_ACCOUNT:-mat280}"
_lorrax_frontier_user="${USER:-$(id -un)}"
if [[ -n "${LORRAX_OLCF_VENV:-}" ]]; then
    _lorrax_frontier_venv="$LORRAX_OLCF_VENV"
elif [[ -n "${VENV:-}" ]]; then
    _lorrax_frontier_venv="$VENV"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    _lorrax_frontier_venv="$VIRTUAL_ENV"
else
    _lorrax_frontier_venv=""
    for _lorrax_cand_venv in \
        "${MEMBERWORK:+${MEMBERWORK}/${_lorrax_frontier_acct}/lorrax_envs/lx-jax091-rocm7141}" \
        "${MEMBERWORK:+${MEMBERWORK}/${_lorrax_frontier_acct}/lorrax/envs/lx-jax091-rocm7141}" \
        "${SCRATCH:+${SCRATCH}/lorrax_envs/lx-jax091-rocm7141}" \
        "/lustre/orion/${_lorrax_frontier_acct}/scratch/${_lorrax_frontier_user}/lorrax_envs/lx-jax091-rocm7141" \
        "$HOME/envs/lx-jax091-rocm7141"; do
        if [[ -n "$_lorrax_cand_venv" && -x "$_lorrax_cand_venv/bin/python" && -f "$_lorrax_cand_venv/bin/activate" ]]; then
            _lorrax_frontier_venv="$_lorrax_cand_venv"
            break
        fi
    done
    if [[ -z "$_lorrax_frontier_venv" ]]; then
        if [[ -n "${MEMBERWORK:-}" ]]; then
            _lorrax_frontier_venv="${MEMBERWORK}/${_lorrax_frontier_acct}/lorrax_envs/lx-jax091-rocm7141"
        elif [[ -n "${SCRATCH:-}" ]]; then
            _lorrax_frontier_venv="${SCRATCH}/lorrax_envs/lx-jax091-rocm7141"
        else
            _lorrax_frontier_venv="$HOME/envs/lx-jax091-rocm7141"
        fi
    fi
    unset _lorrax_cand_venv
fi
if [[ ! -x "$_lorrax_frontier_venv/bin/python" || ! -f "$_lorrax_frontier_venv/bin/activate" ]]; then
    printf '[frontier gpu_env] No Python environment at %s. Set LORRAX_OLCF_VENV (or VENV) to the environment used to build the native libraries.\n' "$_lorrax_frontier_venv" >&2
    unset _lorrax_frontier_root _lorrax_frontier_venv _lorrax_frontier_acct _lorrax_frontier_user
    return 1
fi
export LORRAX_OLCF_VENV="$_lorrax_frontier_venv"
source "$_lorrax_frontier_venv/bin/activate"
export LORRAX_CHECKOUT="$_lorrax_frontier_root" LORRAX_ROOT="$_lorrax_frontier_root"
# Parity with Perlmutter gpu_env.sh: neither FFI leg links Cray GTL (so
# MPICH_GPU_SUPPORT_ENABLED=1 aborts MPI_Init), disable POSIX HDF5 file locking
# on Lustre, and avoid NFS .pyc write storms across shared Frontier venvs.
export MPICH_GPU_SUPPORT_ENABLED=0
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
# runtime.source_closure owns the service source roots; a clone needs src only.
export PYTHONPATH="$_lorrax_frontier_root/src"
if ! "$VIRTUAL_ENV/bin/python" - <<'PY'
import importlib.util
import pkgutil
import sys

spec = importlib.util.find_spec("jax_plugins")
if spec is None or not any(m.name.startswith("xla_rocm") for m in
                           pkgutil.iter_modules(spec.submodule_search_locations or ())):
    sys.exit("[frontier gpu_env] The selected Python environment has no JAX ROCm plugin. "
             "Use the ROCm environment used for the Frontier build.")
PY
then
    unset _lorrax_frontier_root _lorrax_frontier_venv _lorrax_frontier_acct _lorrax_frontier_user
    return 1
fi
source "$_lorrax_frontier_root/config/frontier/ffi_env.sh"
source "$_lorrax_frontier_root/config/frontier/rocm_env.sh"
unset _lorrax_frontier_root _lorrax_frontier_venv _lorrax_frontier_acct _lorrax_frontier_user
