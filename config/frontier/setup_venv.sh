#!/usr/bin/env bash
# ============================================================================
# config/frontier/setup_venv.sh — repeatable Frontier ROCm Python environment
# setup (JAX 0.9.1 + rocm-sdk 7.14.1 wheels pinned by constraints.txt).
#
#   bash config/frontier/setup_venv.sh [--venv DIR] [--gfx gfx90a]
#
# Defaults off Frontier's 50 GB NFS $HOME quota whenever $MEMBERWORK, $SCRATCH,
# or /lustre/orion/<account>/scratch/$USER is available.  Override with
# LORRAX_VENV_DIR or --venv DIR.
#
# This venv is pip-built under config/frontier/constraints.txt, NOT a uv
# environment (do not point `uv sync` at it).
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LORRAX_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONSTRAINTS="$SCRIPT_DIR/constraints.txt"

usage() {
    cat <<'EOF'
Usage: bash config/frontier/setup_venv.sh [options]

Options:
  --venv DIR          Target virtual environment directory.
                      Default: $LORRAX_VENV_DIR, else $LORRAX_OLCF_VENV, else $VENV, else
                      $MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lx-jax091-rocm7141,
                      else $SCRATCH/lorrax_envs/lx-jax091-rocm7141,
                      else /lustre/orion/... (avoids 50 GB NFS $HOME quota).
  --gfx ARCH          ROCm GPU device wheel extra (default: gfx90a).
  --python BIN        Base Python >= 3.12 interpreter (default: python3).
  --freeze PATH       Output path for pip freeze manifest
                      (default: <venv>/frontier-python-freeze.txt).
  --no-module         Do not attempt `module load cray-python/3.12.12`.
  -h, --help          Show this help and exit.
EOF
}

die() { echo "[frontier setup_venv] ERROR: $*" >&2; exit 2; }
say() { echo "[frontier setup_venv] $*"; }

VENV_ARG=""
GFX="${LORRAX_ELPA_GFX:-gfx90a}"
PY_BIN=""
FREEZE_PATH=""
LOAD_MODULE=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)      VENV_ARG="${2:?--venv requires a directory}"; shift 2 ;;
        --venv=*)    VENV_ARG="${1#--venv=}"; shift ;;
        --gfx)       GFX="${2:?--gfx requires an arch (e.g. gfx90a)}"; shift 2 ;;
        --gfx=*)     GFX="${1#--gfx=}"; shift ;;
        --python)    PY_BIN="${2:?--python requires a binary path}"; shift 2 ;;
        --python=*)  PY_BIN="${1#--python=}"; shift ;;
        --freeze)    FREEZE_PATH="${2:?--freeze requires a path}"; shift 2 ;;
        --freeze=*)  FREEZE_PATH="${1#--freeze=}"; shift ;;
        --no-module) LOAD_MODULE=0; shift ;;
        -h|--help)   usage; exit 0 ;;
        *)           die "unknown option: $1 (see --help)" ;;
    esac
done

[[ -f "$CONSTRAINTS" ]] || die "constraints file missing: $CONSTRAINTS"
[[ -f "$LORRAX_ROOT/pyproject.toml" ]] || die "pyproject.toml missing under $LORRAX_ROOT"

# Resolve target venv directory, preferring non-NFS storage off $HOME.
if [[ -n "$VENV_ARG" ]]; then
    VENV_DIR="$VENV_ARG"
elif [[ -n "${LORRAX_VENV_DIR:-}" ]]; then
    VENV_DIR="$LORRAX_VENV_DIR"
elif [[ -n "${LORRAX_OLCF_VENV:-}" ]]; then
    VENV_DIR="$LORRAX_OLCF_VENV"
elif [[ -n "${VENV:-}" ]]; then
    VENV_DIR="$VENV"
elif [[ -n "${MEMBERWORK:-}" ]]; then
    VENV_DIR="${MEMBERWORK}/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lx-jax091-rocm7141"
elif [[ -n "${SCRATCH:-}" ]]; then
    VENV_DIR="${SCRATCH}/lorrax_envs/lx-jax091-rocm7141"
elif [[ -d "/lustre/orion/${SLURM_JOB_ACCOUNT:-mat280}/scratch/${USER:-$(id -un)}" ]]; then
    VENV_DIR="/lustre/orion/${SLURM_JOB_ACCOUNT:-mat280}/scratch/${USER:-$(id -un)}/lorrax_envs/lx-jax091-rocm7141"
else
    echo "[frontier setup_venv] WARNING: LORRAX_VENV_DIR, MEMBERWORK, and SCRATCH are unset; falling back to \$HOME (watch Frontier's 50 GB NFS quota)." >&2
    VENV_DIR="$HOME/envs/lx-jax091-rocm7141"
fi

FREEZE_PATH="${FREEZE_PATH:-$VENV_DIR/frontier-python-freeze.txt}"

# Load Frontier's cray-python module when available.
if [[ "$LOAD_MODULE" -eq 1 && -z "$PY_BIN" ]]; then
    if ! type module >/dev/null 2>&1; then
        if [[ -r /opt/cray/pe/lmod/lmod/init/bash ]]; then
            # shellcheck disable=SC1091
            source /opt/cray/pe/lmod/lmod/init/bash
        elif [[ -r /usr/share/lmod/lmod/init/bash ]]; then
            # shellcheck disable=SC1091
            source /usr/share/lmod/lmod/init/bash
        fi
    fi
    if type module >/dev/null 2>&1; then
        export LMOD_PAGER=none
        module load "${LORRAX_OLCF_PYTHON_MODULE:-cray-python/3.12.12}" 2>/dev/null || true
    fi
fi

PY_BIN="${PY_BIN:-$(command -v python3 || true)}"
[[ -n "$PY_BIN" && -x "$PY_BIN" ]] || die "python3 not found on PATH"

"$PY_BIN" -c 'import sys; assert sys.version_info >= (3, 12), f"need Python >= 3.12, got {sys.version}"' \
    || die "$PY_BIN is older than Python 3.12 (load cray-python/3.12.12 or pass --python)"

say "creating venv: $VENV_DIR (python=$PY_BIN, gfx=$GFX)"
mkdir -p "$(dirname "$VENV_DIR")"
"$PY_BIN" -m venv "$VENV_DIR"

VENV_PY="$VENV_DIR/bin/python"
"$VENV_PY" -m pip install --no-cache-dir --upgrade pip

# Pin JAX 0.9.1 + ROCm 7.14.1 wheels across every pip invocation.
export PIP_CONSTRAINT="$CONSTRAINTS"

AMD_INDEX="${LORRAX_ROCM_WHEEL_INDEX:-https://repo.amd.com/rocm/whl-multi-arch/}"

say "installing rocm[libraries,device-${GFX}] from $AMD_INDEX"
"$VENV_PY" -m pip install --no-cache-dir \
    --index-url "$AMD_INDEX" \
    "rocm[libraries,device-${GFX}]"

say "installing jax_rocm7_plugin and jax_rocm7_pjrt"
"$VENV_PY" -m pip install --no-cache-dir \
    --index-url "$AMD_INDEX" \
    --extra-index-url https://pypi.org/simple \
    jax_rocm7_plugin jax_rocm7_pjrt

say "installing jax, jaxlib, pytest, and editable LORRAX workspace packages"
mapfile -t EDITABLE_ARGS < <("$VENV_PY" - "$LORRAX_ROOT" <<'PY'
from pathlib import Path
import sys
import tomllib

root = Path(sys.argv[1]).resolve()
metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
members = metadata.get("tool", {}).get("uv", {}).get("workspace", {}).get("members", [])
packages = sorted({
    path for pattern in members
    for path in root.glob(pattern)
    if (path / "pyproject.toml").is_file()
})
for path in [*packages, root]:
    print("-e")
    print(str(path))
PY
)
[[ ${#EDITABLE_ARGS[@]} -gt 0 ]] || die "no workspace packages discovered from $LORRAX_ROOT/pyproject.toml"

"$VENV_PY" -m pip install --no-cache-dir \
    jax jaxlib pytest "${EDITABLE_ARGS[@]}"

unset PIP_CONSTRAINT

"$VENV_PY" -m pip freeze > "$FREEZE_PATH"
say "wrote freeze manifest: $FREEZE_PATH"

# Verify installed metadata without initializing a GPU device.
"$VENV_PY" - <<'PY'
import importlib.metadata as md
import importlib.util
import pkgutil
import sys

jax_v = md.version("jax")
jaxlib_v = md.version("jaxlib")
spec = importlib.util.find_spec("jax_plugins")
rocm_plugins = [
    m.name for m in pkgutil.iter_modules(spec.submodule_search_locations or ())
    if m.name.startswith("xla_rocm")
] if spec is not None else []
if not rocm_plugins:
    sys.exit("[frontier setup_venv] ERROR: no xla_rocm plugin installed in venv")
print(f"[frontier setup_venv] verified jax={jax_v} jaxlib={jaxlib_v} plugins={rocm_plugins}")
PY

say "done. Activate for builds and runs with:"
say "  export LORRAX_OLCF_VENV=$VENV_DIR"
say "  source $LORRAX_ROOT/config/frontier/gpu_env.sh"
