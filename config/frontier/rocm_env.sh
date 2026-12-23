# shellcheck shell=bash
# ============================================================================
# rocm_env.sh — launch environment of a ROCm (MI250X) LORRAX step on Frontier.
#
#   source config/frontier/rocm_env.sh      (after the venv is active)
#
# Sets:
#   LD_LIBRARY_PATH  prepended with a NODE-LOCAL rocr-hmem/<id> directory
#                    (${LORRAX_ROCR_SHIM_DIR:-...}, defaulting to
#                    $BBPATH/lorrax/rocr-hmem or /mnt/bb/$USER/lorrax/rocr-hmem
#                    when writable NVMe is mounted, else
#                    /tmp/lorrax-$USER/rocr-hmem), never NFS/Lustre (every
#                    directory on LD_LIBRARY_PATH is probed for every dlopen
#                    and comgr/lld/hiprtc exec; a shared-FS entry costs tens of
#                    seconds of failed opens). Holds libhsa-runtime64.so -> the
#                    ROCm wheel's libhsa-runtime64.so.1 (<id>: md5 of target).
#   LORRAX_ROCR_SHIM "<link>=<target>" exported so runtime.launch_env (and
#                    runtime.network_env) materialize the exact same node-local
#                    symlink on every compute node of a multi-node -N >= 2 step,
#                    mirroring Perlmutter's LORRAX_CUDART_SHIM contract.
#   LORRAX_TENSILE_SRC
#                    wheel rocBLAS Tensile library source directory exported
#                    even on login nodes (where /mnt/bb/$USER is absent) so
#                    compute-node wrappers (select_gpu.sh, runtime.launch_env)
#                    auto-stage active-arch (*gfx90a*) + metadata files onto
#                    node-local NVMe under flock instead of reading NFS.
#   ROCBLAS_TENSILE_LIBPATH
#                    optional: when unset and node-local NVMe (/mnt/bb/$USER or
#                    $BBPATH) is mounted and writable, stages only the active
#                    architecture (*${LORRAX_ELPA_GFX:-gfx90a}*) + non-arch
#                    metadata files onto NVMe once per node under flock so
#                    rocBLAS skips NFS reads and dl_iterate_phdr lookup.
#                    Zero overhead when NVMe is absent.
#
# It sets no NCCL_*/FI_* variable: runtime.network_env applies the site's
# [rccl.env] (OLCF rccl-net-plugin/1.0) to multi-node steps, a caller's
# export winning.  It does default SLURM_NETWORK=disable_rdzv_get outside a
# numeric Slurm step (required for CXI alt_read; preserves any caller value,
# including empty).  Idempotent and safe under `set -euo pipefail`.
# ============================================================================
if [[ ! ${SLURM_STEP_ID-} =~ ^[0-9]+$ && ! ${SLURM_STEPID-} =~ ^[0-9]+$ ]]; then
    export SLURM_NETWORK="${SLURM_NETWORK-disable_rdzv_get}"
fi
_lorrax_hsa="$(python3 - <<'PY' 2>/dev/null || true
import glob, os
import _rocm_sdk_core
hits = sorted(glob.glob(os.path.join(os.path.dirname(_rocm_sdk_core.__file__), "lib", "libhsa-runtime64.so.1")))
print(hits[0] if hits else "")
PY
)"
if [ -z "$_lorrax_hsa" ]; then
    echo "[rocm_env] WARNING: the active python has no ROCm wheel (_rocm_sdk_core); LD_LIBRARY_PATH unchanged." >&2
else
    _lorrax_user="${USER:-$(id -un)}"
    _lorrax_id="$(printf %s "$_lorrax_hsa" | md5sum | cut -c1-12)"
    _lorrax_nvme_disabled=0
    case "${LORRAX_DISABLE_NVME:-0}" in
        1|[oO][nN]|[tT][rR][uU][eE]|[yY][eE][sS]) _lorrax_nvme_disabled=1 ;;
    esac
    _lorrax_nvme=""
    if [ "$_lorrax_nvme_disabled" -eq 0 ]; then
        if [ -n "${BBPATH:-}" ] && [ -d "${BBPATH}" ] && [ -w "${BBPATH}" ]; then
            _lorrax_nvme="${BBPATH}"
        elif [ -d "/mnt/bb/$_lorrax_user" ] && [ -w "/mnt/bb/$_lorrax_user" ]; then
            _lorrax_nvme="/mnt/bb/$_lorrax_user"
        fi
    fi
    if [ -n "${LORRAX_ROCR_SHIM_DIR:-}" ]; then
        _lorrax_root="$LORRAX_ROCR_SHIM_DIR"
    elif [ -n "$_lorrax_nvme" ]; then
        _lorrax_root="$_lorrax_nvme/lorrax/rocr-hmem"
    else
        _lorrax_base="/tmp/lorrax-$_lorrax_user"
        mkdir -p -m 700 "$_lorrax_base" 2>/dev/null || true
        _lorrax_root="$_lorrax_base/rocr-hmem"
    fi
    _lorrax_shim="$_lorrax_root/$_lorrax_id"
    _lorrax_link="$_lorrax_shim/libhsa-runtime64.so"
    mkdir -p "$_lorrax_shim" 2>/dev/null || true
    if ! ([ -L "$_lorrax_link" ] && [ "$(readlink "$_lorrax_link" 2>/dev/null || true)" = "$_lorrax_hsa" ]); then
        _lorrax_tmp="$_lorrax_shim/.libhsa-runtime64.so.tmp.$$"
        if ln -sfn "$_lorrax_hsa" "$_lorrax_tmp" 2>/dev/null \
            && mv -f "$_lorrax_tmp" "$_lorrax_link" 2>/dev/null; then
            :
        else
            rm -f "$_lorrax_tmp" 2>/dev/null || true
            ln -sfn "$_lorrax_hsa" "$_lorrax_link" 2>/dev/null || true
        fi
    fi
    # Also materialize unversioned libhsa-amd-aqlprofile64.so -> .so.1 in the
    # same node-local shim dir (ROCm pip wheels strip unversioned .so symlinks,
    # causing rocprofv3 --pmc to abort with "aqlprofile API table load failed").
    _lorrax_aql="$(dirname "$_lorrax_hsa")/libhsa-amd-aqlprofile64.so.1"
    if [ -f "$_lorrax_aql" ]; then
        _lorrax_aql_link="$_lorrax_shim/libhsa-amd-aqlprofile64.so"
        if ! ([ -L "$_lorrax_aql_link" ] && [ "$(readlink "$_lorrax_aql_link" 2>/dev/null || true)" = "$_lorrax_aql" ]); then
            _lorrax_aql_tmp="$_lorrax_shim/.libhsa-amd-aqlprofile64.so.tmp.$$"
            if ln -sfn "$_lorrax_aql" "$_lorrax_aql_tmp" 2>/dev/null \
                && mv -f "$_lorrax_aql_tmp" "$_lorrax_aql_link" 2>/dev/null; then
                :
            else
                rm -f "$_lorrax_aql_tmp" 2>/dev/null || true
                ln -sfn "$_lorrax_aql" "$_lorrax_aql_link" 2>/dev/null || true
            fi
        fi
    fi
    export LORRAX_ROCR_SHIM="$_lorrax_link=$_lorrax_hsa"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$_lorrax_shim:"*) ;;
        *) export LD_LIBRARY_PATH="$_lorrax_shim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac

    # Always discover and export the wheel's Tensile source directory (even on
    # login nodes where /mnt/bb/$USER is absent) so compute-node ranks can stage
    # onto NVMe automatically via select_gpu.sh / runtime.launch_env.
    _lorrax_sp="$(dirname "$(dirname "$(dirname "$_lorrax_hsa")")")"
    _lorrax_tensile_src=""
    for _lorrax_cand in \
        "$_lorrax_sp/_rocm_sdk_libraries/lib/rocblas/library" \
        "$_lorrax_sp"/_rocm_sdk_libraries_*/lib/rocblas/library; do
        if [ -d "$_lorrax_cand" ]; then
            _lorrax_tensile_src="$_lorrax_cand"
            break
        fi
    done
    if [ -n "$_lorrax_tensile_src" ]; then
        export LORRAX_TENSILE_SRC="$_lorrax_tensile_src"
    fi

    # Optional node-local Tensile staging on Frontier NVMe (/mnt/bb/$USER or $BBPATH).
    # Stages only active arch (*${LORRAX_ELPA_GFX:-gfx90a}*) + non-gfx metadata files
    # (fallback to full copy if 0 arch matches). Zero overhead when NVMe is absent.
    if [ -z "${ROCBLAS_TENSILE_LIBPATH:-}" ] && [ -n "$_lorrax_nvme" ] && [ -n "$_lorrax_tensile_src" ]; then
        _lorrax_tid="$(printf %s "$_lorrax_tensile_src" | md5sum | cut -c1-12)"
        _lorrax_tensile_base="$_lorrax_nvme/lorrax/tensile"
        _lorrax_tensile_dst="$_lorrax_tensile_base/$_lorrax_tid"
        if [ -f "$_lorrax_tensile_dst/.ready" ]; then
            export ROCBLAS_TENSILE_LIBPATH="$_lorrax_tensile_dst"
            export LORRAX_TENSILE_STAGE="${_lorrax_tensile_dst}=${_lorrax_tensile_src}"
        elif mkdir -p "$_lorrax_tensile_base" 2>/dev/null; then
            _lorrax_stage_ok=0
            (
                set -e
                exec 9>"$_lorrax_tensile_base/.${_lorrax_tid}.lock"
                if command -v flock >/dev/null 2>&1; then
                    flock -x -w 120 9
                fi
                if [ ! -f "$_lorrax_tensile_dst/.ready" ]; then
                    _lorrax_stage_tmp="$_lorrax_tensile_dst.tmp.$$"
                    trap 'rm -rf "$_lorrax_stage_tmp" 2>/dev/null || true' EXIT
                    rm -rf "$_lorrax_stage_tmp" 2>/dev/null || true
                    mkdir -p "$_lorrax_stage_tmp"
                    _lorrax_tarch="${LORRAX_ELPA_GFX:-gfx90a}"
                    _lorrax_matched=0
                    _lorrax_keep=()
                    shopt -s nullglob dotglob
                    for _lorrax_f in "$_lorrax_tensile_src"/*; do
                        _lorrax_b="${_lorrax_f##*/}"
                        if [ "$_lorrax_b" = "." ] || [ "$_lorrax_b" = ".." ]; then
                            continue
                        fi
                        case "$_lorrax_b" in
                            *"${_lorrax_tarch}"*)
                                _lorrax_keep+=("$_lorrax_f")
                                _lorrax_matched=1
                                ;;
                            *gfx[0-9][0-9a-fA-F][0-9a-fA-F]*)
                                ;;
                            *)
                                _lorrax_keep+=("$_lorrax_f")
                                ;;
                        esac
                    done
                    if [ "$_lorrax_matched" -eq 1 ] && [ "${#_lorrax_keep[@]}" -gt 0 ]; then
                        cp -a "${_lorrax_keep[@]}" "$_lorrax_stage_tmp/"
                    else
                        cp -a "$_lorrax_tensile_src/." "$_lorrax_stage_tmp/"
                    fi
                    : > "$_lorrax_stage_tmp/.ready"
                    rm -rf "$_lorrax_tensile_dst" 2>/dev/null || true
                    mv -f "$_lorrax_stage_tmp" "$_lorrax_tensile_dst"
                fi
            ) 2>/dev/null && _lorrax_stage_ok=1 || _lorrax_stage_ok=0
            if [ "$_lorrax_stage_ok" -eq 1 ] && [ -f "$_lorrax_tensile_dst/.ready" ]; then
                export ROCBLAS_TENSILE_LIBPATH="$_lorrax_tensile_dst"
                export LORRAX_TENSILE_STAGE="${_lorrax_tensile_dst}=${_lorrax_tensile_src}"
            fi
        fi
    fi
fi
unset _lorrax_hsa _lorrax_user _lorrax_id _lorrax_nvme_disabled _lorrax_nvme _lorrax_root _lorrax_base \
      _lorrax_shim _lorrax_link _lorrax_tmp _lorrax_sp _lorrax_tensile_src \
      _lorrax_cand _lorrax_tid _lorrax_tensile_base _lorrax_tensile_dst \
      _lorrax_stage_ok _lorrax_stage_tmp
