#!/usr/bin/env bash
# ============================================================================
# config/frontier/sbcast_stage_frontier.sh — Production 512-node (4,096-GCD)
# Frontier NVMe staging helper via Slurm `sbcast` into `/mnt/bb/$USER`.
#
# Cuts 4,096-rank Python/ROCm/Tensile/FFI startup from 15+ min (NFS/Lustre
# metadata storm) to < 60 s by broadcasting one pre-packed tarball once per
# allocation (`#SBATCH -C nvme`) and unpacking once per node onto local NVMe.
#
# Modes:
#   # 1. Pack once on a login node (or after updating venv / FFI legs):
#   bash config/frontier/sbcast_stage_frontier.sh --pack \
#       --tarball "$MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lorrax_frontier_stage.tar.gz"
#
#   # 2. Stage once at the top of a multi-node `-C nvme` Slurm batch job:
#   bash config/frontier/sbcast_stage_frontier.sh --stage \
#       --tarball "$MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lorrax_frontier_stage.tar.gz" \
#       --emit-env "/mnt/bb/$USER/lorrax_stage/staged_env.sh"
#   source "/mnt/bb/$USER/lorrax_stage/staged_env.sh"
#   srun -N "$SLURM_NNODES" -n $((SLURM_NNODES * 8)) -c 7 --threads-per-core=1 \
#       --gpus-per-task=1 --network=disable_rdzv_get --mpi=cray_shasta lorrax gw
#
# Zero recursive `find` calls (OLCF Lustre/NFS safety rule).
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LORRAX_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage: bash config/frontier/sbcast_stage_frontier.sh [--pack | --stage] [options]

Options:
  --pack              Pack venv + LORRAX native legs (.so + .closure.json) +
                      active-arch (*gfx90a*) Tensile tables into --tarball.
  --stage             Broadcast --tarball to every allocated node via `sbcast`
                      and unpack once per node onto `/mnt/bb/$USER/lorrax_stage`
                      (or `$BBPATH/lorrax_stage`). Default mode inside Slurm.
  --tarball PATH      Shared Lustre tarball path (default:
                      $LORRAX_SBCAST_TARBALL or
                      $MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lorrax_frontier_stage.tar.gz).
  --venv DIR          ROCm Python venv directory to pack (default: $LORRAX_OLCF_VENV
                      or $VENV or Lustre default).
  --gfx ARCH          Active ROCm GPU arch for Tensile filter (default: gfx90a).
  --dest-root DIR     Node-local NVMe destination root (default: $BBPATH or /mnt/bb/$USER).
  --emit-env PATH     Write shell `export` snippet for compute ranks to source.
  --dry-run           Print planned commands without modifying files or invoking sbcast.
  -h, --help          Show this help and exit.
EOF
}

die() { echo "[sbcast_stage_frontier] ERROR: $*" >&2; exit 2; }
say() { echo "[sbcast_stage_frontier] $*"; }

MODE=""
TARBALL="${LORRAX_SBCAST_TARBALL:-}"
VENV_SRC="${LORRAX_OLCF_VENV:-${VENV:-${VIRTUAL_ENV:-}}}"
GFX="${LORRAX_ELPA_GFX:-gfx90a}"
DEST_ROOT=""
EMIT_ENV=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pack)       MODE="pack"; shift ;;
        --stage)      MODE="stage"; shift ;;
        --tarball)    TARBALL="${2:?--tarball requires a path}"; shift 2 ;;
        --tarball=*)  TARBALL="${1#--tarball=}"; shift ;;
        --venv)       VENV_SRC="${2:?--venv requires a directory}"; shift 2 ;;
        --venv=*)     VENV_SRC="${1#--venv=}"; shift ;;
        --gfx)        GFX="${2:?--gfx requires an arch}"; shift 2 ;;
        --gfx=*)      GFX="${1#--gfx=}"; shift ;;
        --dest-root)  DEST_ROOT="${2:?--dest-root requires a path}"; shift 2 ;;
        --dest-root=*) DEST_ROOT="${1#--dest-root=}"; shift ;;
        --emit-env)   EMIT_ENV="${2:?--emit-env requires a path}"; shift 2 ;;
        --emit-env=*) EMIT_ENV="${1#--emit-env=}"; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)            die "unknown option: $1 (see --help)" ;;
    esac
done

ACCT="${SLURM_JOB_ACCOUNT:-mat280}"
USER_NAME="${USER:-$(id -un)}"

if [[ -z "$MODE" ]]; then
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        MODE="stage"
    else
        MODE="pack"
    fi
fi

if [[ -z "$TARBALL" ]]; then
    if [[ -n "${MEMBERWORK:-}" ]]; then
        TARBALL="${MEMBERWORK}/${ACCT}/lorrax_envs/lorrax_frontier_stage.tar.gz"
    elif [[ -n "${SCRATCH:-}" ]]; then
        TARBALL="${SCRATCH}/lorrax_envs/lorrax_frontier_stage.tar.gz"
    elif [[ -d "/lustre/orion/${ACCT}/scratch/${USER_NAME}" ]]; then
        TARBALL="/lustre/orion/${ACCT}/scratch/${USER_NAME}/lorrax_envs/lorrax_frontier_stage.tar.gz"
    else
        TARBALL="/tmp/lorrax-${USER_NAME}/lorrax_frontier_stage.tar.gz"
    fi
fi

if [[ -z "$DEST_ROOT" ]]; then
    if [[ -n "${BBPATH:-}" ]]; then
        DEST_ROOT="$BBPATH"
    else
        DEST_ROOT="/mnt/bb/${USER_NAME}"
    fi
fi
STAGE_DIR="${DEST_ROOT%/}/lorrax_stage"

_discover_venv() {
    if [[ -n "$VENV_SRC" ]]; then
        printf '%s' "$VENV_SRC"
        return 0
    fi
    local cand
    for cand in \
        "${MEMBERWORK:+${MEMBERWORK}/${ACCT}/lorrax_envs/lx-jax091-rocm7141}" \
        "${MEMBERWORK:+${MEMBERWORK}/${ACCT}/lorrax/envs/lx-jax091-rocm7141}" \
        "${SCRATCH:+${SCRATCH}/lorrax_envs/lx-jax091-rocm7141}" \
        "/lustre/orion/${ACCT}/scratch/${USER_NAME}/lorrax_envs/lx-jax091-rocm7141" \
        "$HOME/envs/lx-jax091-rocm7141"; do
        if [[ -n "$cand" && -x "$cand/bin/python" ]]; then
            printf '%s' "$cand"
            return 0
        fi
    done
    printf '%s' "${MEMBERWORK:+${MEMBERWORK}/${ACCT}/lorrax_envs/lx-jax091-rocm7141}"
}

_discover_tensile_in_venv() {
    local vroot=$1 cand
    shopt -s nullglob
    for cand in \
        "$vroot"/lib/python*/site-packages/_rocm_sdk_libraries/lib/rocblas/library \
        "$vroot"/lib/python*/site-packages/_rocm_sdk_libraries_*/lib/rocblas/library; do
        if [[ -d "$cand" ]]; then
            shopt -u nullglob
            printf '%s' "$cand"
            return 0
        fi
    done
    shopt -u nullglob
    return 1
}

_copy_tensile_arch_filtered() {
    local src=$1 dst=$2 arch=$3
    local f b matched=0
    local -a keep=()
    mkdir -p "$dst"
    shopt -s nullglob dotglob
    for f in "$src"/*; do
        b="${f##*/}"
        [[ "$b" == "." || "$b" == ".." ]] && continue
        case "$b" in
            *"${arch}"*)
                keep+=("$f")
                matched=1
                ;;
            *gfx[0-9][0-9a-fA-F][0-9a-fA-F]*)
                ;;
            *)
                keep+=("$f")
                ;;
        esac
    done
    shopt -u nullglob dotglob
    if (( matched == 1 && ${#keep[@]} > 0 )); then
        cp -a "${keep[@]}" "$dst/"
    else
        cp -a "$src/." "$dst/"
    fi
}

_SBCAST_TMP_PACK=""
_SBCAST_TAR_TMP=""
_sbcast_cleanup() {
    rm -rf -- "${_SBCAST_TMP_PACK:-}" "${_SBCAST_TAR_TMP:-}" 2>/dev/null || true
}

do_pack() {
    local venv_dir rocm_so host_so tensile_src tmp_pack tar_tmp
    venv_dir="$(_discover_venv)"
    rocm_so="${LORRAX_FFI_ROCM_SO:-$LORRAX_ROOT/src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so}"
    host_so="${LORRAX_FFI_HOST_SO:-$LORRAX_ROOT/src/ffi/cpp/build_host/liblorrax_ffi_host.so}"
    tensile_src="$(_discover_tensile_in_venv "$venv_dir" || true)"

    if (( DRY_RUN == 1 )); then
        say "[dry-run] pack -> $TARBALL"
        say "[dry-run]   venv:    $venv_dir"
        say "[dry-run]   rocm_so: $rocm_so"
        say "[dry-run]   host_so: $host_so"
        say "[dry-run]   tensile: ${tensile_src:-<not found>} (filter=*${GFX}* + metadata)"
        return 0
    fi

    [[ -n "$venv_dir" && -x "$venv_dir/bin/python" ]] || die "ROCm venv missing or invalid: $venv_dir"
    [[ -f "$rocm_so" ]] || die "ROCm FFI library missing: $rocm_so"
    [[ -f "$host_so" ]] || die "Host FFI library missing: $host_so"

    mkdir -p "$(dirname "$TARBALL")"
    tmp_pack="$(mktemp -d "${TMPDIR:-/tmp}/lorrax-sbcast-pack.XXXXXXXX")"
    _SBCAST_TMP_PACK="$tmp_pack"
    trap _sbcast_cleanup EXIT

    mkdir -p "$tmp_pack/ffi" "$tmp_pack/tensile"
    say "staging FFI legs, closure records, and verification markers..."
    cp -a "$rocm_so" "$tmp_pack/ffi/"
    [[ -f "${rocm_so}.closure.json" ]] && cp -a "${rocm_so}.closure.json" "$tmp_pack/ffi/"
    [[ -f "${rocm_so}.verified" ]] && cp -a "${rocm_so}.verified" "$tmp_pack/ffi/"
    cp -a "$host_so" "$tmp_pack/ffi/"
    [[ -f "${host_so}.closure.json" ]] && cp -a "${host_so}.closure.json" "$tmp_pack/ffi/"
    [[ -f "${host_so}.verified" ]] && cp -a "${host_so}.verified" "$tmp_pack/ffi/"

    # Record original venv prefix and relative libhsa-runtime64.so.1 path for compute-node relocation.
    local hsa_rel=""
    shopt -s nullglob
    for _cand in "$venv_dir"/lib/python*/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1; do
        if [[ -f "$_cand" ]]; then
            hsa_rel="${_cand#"$venv_dir"/}"
            break
        fi
    done
    shopt -u nullglob
    local orig_venv_real
    orig_venv_real="$(readlink -f "$venv_dir" 2>/dev/null || printf '%s' "$venv_dir")"
    printf 'ORIG_VENV=%q\nORIG_VENV_REAL=%q\nVENV_NAME=%q\nHSA_REL=%q\nGFX=%q\n' \
        "$venv_dir" "$orig_venv_real" "$(basename "$venv_dir")" "$hsa_rel" "$GFX" > "$tmp_pack/stage_manifest.sh"

    if [[ -n "$tensile_src" && -d "$tensile_src" ]]; then
        say "filtering Tensile tables (*${GFX}* + non-gfx metadata) from $tensile_src..."
        _copy_tensile_arch_filtered "$tensile_src" "$tmp_pack/tensile" "$GFX"
        : > "$tmp_pack/tensile/.ready"
    else
        say "WARNING: no rocblas/library found inside $venv_dir; Tensile directory will be empty."
    fi

    # Exclude multi-arch gfx* Tensile binaries inside the venv copy (~3-5x smaller tarball
    # across 512 nodes; active-arch Tensile lives in top-level tensile/ via ROCBLAS_TENSILE_LIBPATH).
    # Place stage_manifest.sh FIRST so --stage reads it via `tar --occurrence=1` in milliseconds
    # instead of streaming the entire multi-GB archive on the launcher node.
    say "packing venv + FFI + ${GFX} Tensile into $TARBALL..."
    tar_tmp="${TARBALL}.tmp.$$"
    _SBCAST_TAR_TMP="$tar_tmp"
    tar -cf - \
        --exclude='__pycache__' \
        --exclude='*.pyc' \
        --exclude='*/rocblas/library/*gfx*' \
        -C "$tmp_pack" stage_manifest.sh ffi tensile \
        -C "$(dirname "$venv_dir")" "$(basename "$venv_dir")" \
        | gzip -1 > "$tar_tmp"
    mv -f "$tar_tmp" "$TARBALL"
    _SBCAST_TAR_TMP=""
    local _sz_bytes
    _sz_bytes="$(stat -c%s "$TARBALL" 2>/dev/null || printf 0)"
    say "packed ${_sz_bytes} bytes -> $TARBALL"
    say "venv_basename=$(basename "$venv_dir")"
    rm -rf -- "$tmp_pack"
    _SBCAST_TMP_PACK=""
}

do_stage() {
    local nnodes="${SLURM_NNODES:-1}"
    local remote_tar="${STAGE_DIR}/lorrax_frontier_stage.tar.gz"
    local env_out="${EMIT_ENV:-${STAGE_DIR}/staged_env.sh}"
    local venv_name
    venv_name="$(basename "$(_discover_venv)")"
    [[ -n "$venv_name" && "$venv_name" != "/" ]] || venv_name="lx-jax091-rocm7141"

    if (( DRY_RUN == 1 )); then
        say "[dry-run] stage -> $STAGE_DIR across N=$nnodes node(s)"
        say "[dry-run]   sbcast -p -f -t 300 $TARBALL $remote_tar"
        say "[dry-run]   srun -N $nnodes --ntasks-per-node=1 --overlap unpack + relocate shebangs -> $STAGE_DIR"
        say "[dry-run]   emit env -> $env_out (venv=$STAGE_DIR/$venv_name, tensile=$STAGE_DIR/tensile, ffi_env.sh)"
        return 0
    fi

    [[ -f "$TARBALL" ]] || die "tarball not found: $TARBALL (run --pack first)"
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "--stage must run inside an active Frontier Slurm allocation (-C nvme)"

    local tar_sig
    tar_sig="$(stat -c'%s:%Y' "$TARBALL" 2>/dev/null || printf 'unknown')"

    # Read stage_manifest.sh from tarball on the launcher node so salloc login nodes
    # never rely on a local /mnt/bb/$USER glob when emitting staged_env.sh.
    # Use GNU tar --occurrence=1 to stop immediately after the first archive member
    # instead of decompressing the entire multi-GB tarball (~5 ms vs ~15-20 s).
    local manifest_tmp
    manifest_tmp="$(mktemp "${TMPDIR:-/tmp}/lorrax-manifest.XXXXXXXX")"
    local ORIG_VENV="" ORIG_VENV_REAL="" VENV_NAME="$venv_name" HSA_REL=""
    if tar -xzOf "$TARBALL" --occurrence=1 stage_manifest.sh > "$manifest_tmp" 2>/dev/null \
        || tar -xzOf "$TARBALL" stage_manifest.sh > "$manifest_tmp" 2>/dev/null; then
        # shellcheck disable=SC1090
        source "$manifest_tmp"
        venv_name="${VENV_NAME:-$venv_name}"
    fi
    rm -f "$manifest_tmp"

    say "broadcasting $TARBALL to $remote_tar across N=$nnodes node(s)..."
    # Ensure destination directory exists on every node before sbcast.
    srun -N "$nnodes" --ntasks-per-node=1 --overlap bash -c \
        'mkdir -p "$1"' _ "$STAGE_DIR"

    if command -v sbcast >/dev/null 2>&1; then
        sbcast -p -f -t 300 "$TARBALL" "$remote_tar"
    else
        cp -f "$TARBALL" "$remote_tar"
    fi

    say "unpacking and relocating venv once per node on local NVMe ($STAGE_DIR)..."
    srun -N "$nnodes" --ntasks-per-node=1 --overlap bash -euo pipefail -c '
        stage_dir="$1"
        remote_tar="$2"
        venv_name="$3"
        tar_sig="$4"
        orig_venv="$5"
        orig_venv_real="$6"
        hsa_rel="$7"
        ready_file="$stage_dir/.stage_ready"
        cur_sig=""
        [[ -f "$ready_file" ]] && cur_sig="$(cat "$ready_file" 2>/dev/null || true)"
        if [[ "$cur_sig" != "$tar_sig" ]]; then
            rm -rf -- "$stage_dir/ffi" "$stage_dir/tensile" "$stage_dir/$venv_name" "$stage_dir/rocr-hmem"
            tar -xzf "$remote_tar" -C "$stage_dir"
            # Relocate console-script shebangs inside staged_venv/bin/* to the NVMe python.
            new_venv="$stage_dir/$venv_name"
            if [[ -n "$orig_venv" && "$orig_venv" != "$new_venv" && -d "$new_venv/bin" ]]; then
                shopt -s nullglob
                for _bin in "$new_venv"/bin/*; do
                    if [[ -f "$_bin" && ! -L "$_bin" ]]; then
                        read -r _first < "$_bin" || _first=""
                        if [[ "$_first" == "#!${orig_venv}/bin/"* ]]; then
                            "$new_venv/bin/python" -c "
import pathlib, sys
p, old, new = pathlib.Path(sys.argv[1]), sys.argv[2].encode(), sys.argv[3].encode()
raw = p.read_bytes()
if raw.startswith(b\"#!\" + old):
    p.write_bytes(b\"#!\" + new + raw[2 + len(old):])
" "$_bin" "$orig_venv" "$new_venv"
                        fi
                    fi
                done
                shopt -u nullglob
            fi
            # Relocate venv library paths inside staged ffi/*.closure.json to local NVMe so
            # native_provider preloads ROCm/LLVM DSOs from NVMe (zero NFS storm and zero
            # duplicate libLLVM.so/libclang-cpp.so dlopen while preserving SHA-256 attestation).
            if [[ -d "$stage_dir/ffi" && -x "$new_venv/bin/python" ]]; then
                "$new_venv/bin/python" -c "
import json, os, pathlib, sys
ffi_dir = pathlib.Path(sys.argv[1])
new_venv = sys.argv[2].rstrip(\"/\")
prefixes = [p.rstrip(\"/\") for p in sys.argv[3:] if p and p.rstrip(\"/\") != new_venv]
if prefixes:
    for cpath in sorted(ffi_dir.glob(\"*.closure.json\")):
        try:
            doc = json.loads(cpath.read_text(encoding=\"utf-8\"))
        except Exception:
            continue
        libs = doc.get(\"libraries\")
        if not isinstance(libs, list):
            continue
        changed = False
        for lib in libs:
            p = lib.get(\"path\")
            if not isinstance(p, str):
                continue
            for pref in prefixes:
                if p.startswith(pref + \"/\"):
                    cand = new_venv + p[len(pref):]
                    if os.path.isfile(cand):
                        lib[\"path\"] = cand
                        changed = True
                    break
        if changed:
            cpath.write_text(json.dumps(doc, indent=1) + \"\n\", encoding=\"utf-8\")
" "$stage_dir/ffi" "$new_venv" "$orig_venv" "$orig_venv_real"
            fi
            # Materialize node-local libhsa-runtime64.so symlink for libfabric ROCr HMEM.
            hsa_lib=""
            if [[ -n "$hsa_rel" && -f "$new_venv/$hsa_rel" ]]; then
                hsa_lib="$new_venv/$hsa_rel"
            else
                shopt -s nullglob
                for cand in "$new_venv"/lib/python*/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1; do
                    if [[ -f "$cand" ]]; then
                        hsa_lib="$cand"
                        break
                    fi
                done
                shopt -u nullglob
            fi
            if [[ -n "$hsa_lib" ]]; then
                mkdir -p "$stage_dir/rocr-hmem"
                ln -sfn "$hsa_lib" "$stage_dir/rocr-hmem/libhsa-runtime64.so"
                aql_lib="${hsa_lib%/*}/libhsa-amd-aqlprofile64.so.1"
                if [[ -f "$aql_lib" ]]; then
                    ln -sfn "$aql_lib" "$stage_dir/rocr-hmem/libhsa-amd-aqlprofile64.so"
                fi
            fi
            printf "%s\n" "$tar_sig" > "$ready_file"
        fi
        rm -f "$remote_tar"
    ' _ "$STAGE_DIR" "$remote_tar" "$venv_name" "$tar_sig" "$ORIG_VENV" "$ORIG_VENV_REAL" "$HSA_REL"

    local staged_venv="${STAGE_DIR}/${venv_name}"
    local staged_tensile="${STAGE_DIR}/tensile"
    local staged_rocm_so="${STAGE_DIR}/ffi/liblorrax_ffi_rocm.so"
    local staged_host_so="${STAGE_DIR}/ffi/liblorrax_ffi_host.so"
    local staged_hmem="${STAGE_DIR}/rocr-hmem"
    local staged_hsa=""
    if [[ -n "$HSA_REL" ]]; then
        staged_hsa="${staged_venv}/${HSA_REL}"
    else
        shopt -s nullglob
        for _h in "$staged_venv"/lib/python*/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1; do
            if [[ -f "$_h" ]]; then
                staged_hsa="$_h"
                break
            fi
        done
        shopt -u nullglob
    fi

    local staged_pypath="$LORRAX_ROOT/src"
    local _svc_dir
    for _svc_dir in \
        "$LORRAX_ROOT"/services/distrib_la/src \
        "$LORRAX_ROOT"/services/lxkit/src \
        "$LORRAX_ROOT"/services/minimax/src \
        "$LORRAX_ROOT"/services/symmetry_maps/src \
        "$LORRAX_ROOT"/services/vcoul/src \
        "$LORRAX_ROOT"/services/wfn_loader/src \
        "$LORRAX_ROOT"/services/zeta_loader/src; do
        [[ -d "$_svc_dir" ]] && staged_pypath="${staged_pypath}:${_svc_dir}"
    done

    mkdir -p "$(dirname "$env_out")"
    cat > "$env_out" <<EOF
# Auto-generated by config/frontier/sbcast_stage_frontier.sh --stage
# Load Frontier pinned Cray MPICH / HDF5 / LibSci runtime paths first (FFI uses RUNPATH=\$ORIGIN).
if [[ -f "$LORRAX_ROOT/config/frontier/ffi_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$LORRAX_ROOT/config/frontier/ffi_env.sh"
fi
export LORRAX_OLCF_VENV="$staged_venv"
export VIRTUAL_ENV="$staged_venv"
export PATH="$staged_venv/bin:\$PATH"
export LORRAX_CHECKOUT="$LORRAX_ROOT"
export LORRAX_ROOT="$LORRAX_ROOT"
export PYTHONPATH="$staged_pypath"
export LORRAX_FFI_ROCM_SO="$staged_rocm_so"
export LORRAX_FFI_HOST_SO="$staged_host_so"
export LORRAX_ELPA_GFX="$GFX"
export ROCBLAS_TENSILE_LIBPATH="$staged_tensile"
export LORRAX_TENSILE_STAGE="${staged_tensile}=${staged_tensile}"
export LORRAX_TENSILE_SRC="$staged_tensile"
export MPICH_GPU_SUPPORT_ENABLED=0
if [[ ! \${SLURM_STEP_ID-} =~ ^[0-9]+$ && ! \${SLURM_STEPID-} =~ ^[0-9]+$ ]]; then
    export SLURM_NETWORK="\${SLURM_NETWORK-disable_rdzv_get}"
fi
export HDF5_USE_FILE_LOCKING="\${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONDONTWRITEBYTECODE="\${PYTHONDONTWRITEBYTECODE:-1}"
EOF
    if [[ -n "$staged_hsa" ]]; then
        cat >> "$env_out" <<EOF
export LORRAX_ROCR_SHIM="${staged_hmem}/libhsa-runtime64.so=${staged_hsa}"
case ":\${LD_LIBRARY_PATH:-}:" in
    *":${staged_hmem}:"*) ;;
    *) export LD_LIBRARY_PATH="${staged_hmem}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" ;;
esac
EOF
    fi
    say "staging complete across N=$nnodes node(s). Source before srun:"
    say "  source $env_out"
}

case "$MODE" in
    pack)  do_pack ;;
    stage) do_stage ;;
    *)     die "invalid mode: $MODE" ;;
esac
