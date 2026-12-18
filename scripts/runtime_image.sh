#!/usr/bin/env bash
# ============================================================================
# Node-local runtime image: run LORRAX without reading the install filesystem.
#
#   <prefix>/bin/lorrax <subcommand> [args...]               (unified CLI; srun or login)
#   <prefix>/bin/lorrax-run [--all-gpus] <command...>        (internal command runner)
#   runtime_image.sh install <tree> <prefix>                 (install_deps.sh: pack into
#                    <prefix>/images, point <prefix>/current at it, write bin/lorrax & lorrax-run)
#   runtime_image.sh pack    <tree> <archive.tar.zst|.tar>
#   runtime_image.sh restore <archive>                       (each node, idempotent)
#   runtime_image.sh run        <archive> [--all-gpus] [--] <command...>
#   runtime_image.sh clean      [<archive>]                  (drop unused images)
#   runtime_image.sh venv-digest <venv_or_archive>           (deterministic 16-hex digest)
#   runtime_image.sh stage-venv <venv_or_archive> [<base>]   (stage to /tmp/lorrax-$USER/venv/<digest>)
#   runtime_image.sh run-venv   <venv_or_archive> [--all-gpus] [--] <command...>
#
# WHY.  A run reads thousands of small files (the interpreter, the venv with its
# nvidia/* wheels, ptxas/libdevice, the MathDx headers, the source tree, both FFI
# legs and their recorded closure).  On a metadata-slow shared filesystem
# (Perlmutter /global/common, CFS and $HOME over DVS) every open is a server
# round trip, 3.5-30 ms; that cost a 3.5x slowdown against the same tree on
# $SCRATCH.  The image turns the whole runtime into ONE sequential read per node.
#
# HOW.  install_deps.sh builds the whole runtime AT a node-local canonical path,
# <tree> = /tmp/lorrax-$USER/<release-id> (the uv-managed interpreter inside it),
# and `pack` stores it as one archive on the persistent filesystem plus
# <archive>.meta.  `restore` puts it back at the SAME path on every node, once
# per node (flock + completion marker), so every absolute path the venv, the
# editable install and the closure records name is identical: nothing is
# relocated, and the closure gate's (size, mtime_ns) fast path holds because the
# archive is POSIX/pax (nanosecond mtimes).
#
# Where the canonical parent cannot hold the tree, the tree goes to the first of
# LORRAX_IMAGE_ROOTS (default: /tmp, /dev/shm, $TMPDIR, /local/scratch, /lscratch)
# with room, and <tree> becomes a symlink to it; the closure gate compares
# realpaths, so it still does not rehash.  With no node-local directory large
# enough, the node runs from ONE extracted copy on the install filesystem
# (LORRAX_IMAGE_FALLBACK, default <prefix>/unpacked/<release-id>, made once by
# the first node that needs it) and says so in one line: correct, but it reads
# the shared filesystem per file like a clone does, and lorrax-postinstall's
# self-check judges whether that is fast enough.
#
# Concurrency.  Every rank of a step runs `restore`.  Each first takes a SHARED
# "use" lock on the image and holds it for its lifetime (the open fd is
# inherited across exec), so `clean` -- run after every restore for the other
# images of this user on this node -- removes only images no process is using.
# Extraction is serialised by a separate EXCLUSIVE "install" lock: the first
# rank extracts into a temporary name, renamed into place after the marker is
# written; the others wait on the install lock and find the marker.  Two jobs of
# one user on one node share the image the same way.  Multi-node: every node
# restores from the install filesystem itself (about 7 s each on Perlmutter).
#
# Requirements on the node: bash, coreutils (GNU dd), GNU tar, flock(1); zstd
# for a .tar.zst archive (a plain .tar needs nothing more).
# ============================================================================
set -euo pipefail

_say() { [ "${SLURM_LOCALID:-0}" = 0 ] && echo "[lorrax image] $*" >&2 || true; }
_die() { echo "[lorrax image] ERROR: $*" >&2; exit 97; }
_diag_log() {
    local msg="[lorrax image] $*"
    local dbg="${LORRAX_DEBUG_PRINT:-}"
    local dbg_lc="${dbg,,}"
    if [ -n "${LORRAX_RUNTIME_LOG:-}" ]; then
        local dir
        dir=$(dirname "$LORRAX_RUNTIME_LOG")
        if mkdir -p "$dir" 2>/dev/null && printf '%s\n' "$msg" >> "$LORRAX_RUNTIME_LOG" 2>/dev/null; then
            case "$dbg_lc" in
                1|true|yes|on) printf '%s\n' "$msg" >&2 ;;
            esac
            return 0
        fi
    fi
    printf '%s\n' "$msg" >&2
}
_meta() { sed -n "s/^$2=//p" "$1.meta" | head -n 1; }
_free_bytes() { df -PB1 "$1" 2>/dev/null | awk 'NR==2 {print $4}'; }
_gb() { awk -v b="$1" 'BEGIN {printf "%.1f GB", b / 1e9}'; }
_now() { date +%s.%N; }
_since() { awk -v a="$1" -v b="$(_now)" 'BEGIN {printf "%.1f", b - a}'; }
_user() { echo "${USER:-$(id -un)}"; }
_roots() { echo "${LORRAX_IMAGE_ROOTS-/tmp /dev/shm ${TMPDIR:-} /local/scratch /lscratch}"; }

cmd_pack() {
    local tree=${1:?tree} archive=${2:?archive}
    [ "$tree" = "$(cd "$tree" && pwd -P)" ] || _die "pack: $tree must be an absolute path without symlinks"
    [ -e "$archive" ] && _die "pack: $archive exists; a release id is never repacked"
    local parent base t0 bytes
    parent=$(dirname "$tree"); base=$(basename "$tree"); t0=$(_now)
    bytes=$(du -sb "$tree" | cut -f1)
    case "$archive" in
        *.tar.zst) tar --format=posix -C "$parent" -cf - "$base" | zstd -T0 -3 -q -o "$archive.tmp" ;;
        *.tar)     tar --format=posix -C "$parent" -cf "$archive.tmp" "$base" ;;
        *) _die "pack: archive must end in .tar.zst or .tar" ;;
    esac
    local id
    id="$(stat -c %s "$archive.tmp")-$(sha256sum "$archive.tmp" | cut -c1-16)"
    {
        echo "tree=$tree"
        echo "bytes=$bytes"
        echo "id=$id"
        echo "packed=$(date -u +%FT%TZ) on $(hostname)"
    } > "$archive.meta.tmp"
    mv "$archive.tmp" "$archive"; mv "$archive.meta.tmp" "$archive.meta"
    _say "packed $tree ($(_gb "$bytes")) -> $archive ($(_gb "$(stat -c %s "$archive")")) in $(_since "$t0") s"
}

# Remove an image tree: the link target too when it is one of OUR node-local
# copies (<root>/lorrax-rt/<base> or <root>/lorrax-$USER/<base>) owned by this
# user, never a shared extracted copy or another user's tree.
_drop_tree() {
    local tree=$1 base t
    base=$(basename "$tree")
    if [ -L "$tree" ]; then
        t=$(readlink "$tree")
        case "$t" in
            */lorrax-rt/"$base"|*/lorrax-"$(_user)"/"$base")
                [ -O "$t" ] && rm -rf "$t" 2>/dev/null || true ;;
        esac
    fi
    rm -rf "$tree" 2>/dev/null || true
}

# The node has no room (or an older per-user canonical parent is not writable by
# this user): one extracted copy on the install filesystem, shared by every such
# node (first node extracts under a unique name, rename publishes).
_restore_shared() {
    local archive=$1 tree=$2 id=$3 need=$4 tried=$5 reason=${6:-no_room}
    local base shared tmp t0 parent
    base=$(basename "$tree")
    parent=$(dirname "$tree")
    shared=${LORRAX_IMAGE_FALLBACK:-$(dirname "$(dirname "$archive")")/unpacked}
    t0=$(_now)
    if [ "$(cat "$shared/$base/.lorrax-image" 2>/dev/null)" != "$id" ]; then
        if ! (mkdir -p "$shared" 2>/dev/null && [ -w "$shared" ]); then
            if [ "$reason" = "parent_unwritable" ]; then
                _die "canonical parent $parent is not writable by $(_user) and shared fallback $shared is not writable; set LORRAX_IMAGE_FALLBACK to a writable directory or reinstall with current install_deps.sh (shared /tmp/lorrax-rt)"
            fi
            _die "no node-local directory holds $(_gb "$need") (free:$tried) and $shared is not writable; set LORRAX_IMAGE_ROOTS to a node-local directory with room"
        fi
        tmp="$shared/.$base.tmp.$(hostname).$$"
        rm -rf "$tmp"; mkdir -p "$tmp"
        case "$archive" in
            *.zst) dd if="$archive" bs=16M status=none | zstd -dc -q | tar -C "$tmp" -xf - ;;
            *)     dd if="$archive" bs=16M status=none | tar -C "$tmp" -xf - ;;
        esac
        echo "$id" > "$tmp/$base/.lorrax-image"
        chmod -R a+rX "$tmp/$base" 2>/dev/null || true
        mv -T "$tmp/$base" "$shared/$base" 2>/dev/null || true    # another node published first
        rm -rf "$tmp"
        [ "$(cat "$shared/$base/.lorrax-image" 2>/dev/null)" = "$id" ] \
            || _die "$shared/$base does not hold image $id; remove it and retry"
    fi
    if [ "$reason" = "parent_unwritable" ] || [ ! -w "$parent" ]; then
        IMAGE_TREE="$shared/$base"
        echo "[lorrax image] $(hostname): canonical parent $parent is not writable by $(_user) (older per-user archive); running from the shared copy $shared/$base ($(_since "$t0") s); reinstall with current install_deps.sh for shared /tmp/lorrax-rt node-local restores" >&2
    else
        ln -sfn "$shared/$base" "$tree"
        echo "[lorrax image] $(hostname): no node-local directory holds $(_gb "$need") (free:$tried); running from the shared copy $shared/$base ($(_since "$t0") s), which reads the install filesystem per file: the self-check (lorrax-postinstall) judges whether that is fast enough" >&2
    fi
}

# Sets IMAGE_TREE; leaves fd 9 holding a SHARED lock on
# <parent>/.<base>.use.lock.<uid> for the caller's lifetime (inherited across
# exec).  Per-user lock filenames avoid fs.protected_regular EACCES inside a
# shared sticky (1777) /tmp/lorrax-rt parent while letting every group member on
# the node share one read-only (a+rX) unpack at the exact baked path.
# Extraction is serialised per-user by an EXCLUSIVE lock on
# .<base>.install.lock.<uid> and published atomically via mv -T.
cmd_restore() {
    local archive=${1:?archive}
    [ -f "$archive" ] && [ -f "$archive.meta" ] || _die "no image $archive (+ .meta)"
    local tree bytes id parent base uid need
    tree=$(_meta "$archive" tree); bytes=$(_meta "$archive" bytes); id=$(_meta "$archive" id)
    parent=$(dirname "$tree"); base=$(basename "$tree"); uid=$(id -u)
    IMAGE_TREE=$tree
    local shared_parent=0
    case "$parent" in
        */lorrax-"$(_user)") shared_parent=0 ;;
        *) shared_parent=1 ;;
    esac
    if ((shared_parent)); then
        if [ ! -e "$parent" ]; then
            mkdir -p "$parent" 2>/dev/null || true
            [ -d "$parent" ] && chmod 1777 "$parent" 2>/dev/null || true
        elif [ -d "$parent" ] && [ -O "$parent" ]; then
            case "$parent" in
                */lorrax-rt) chmod 1777 "$parent" 2>/dev/null || true ;;
            esac
        fi
    else
        mkdir -p -m 700 "$parent" 2>/dev/null || true
    fi
    if [ ! -d "$parent" ]; then
        _die "cannot create $parent on $(hostname), the node-local path this image was built at; reinstall with install_deps.sh --node-dir <a directory every compute node has>"
    fi
    if [ ! -w "$parent" ]; then
        # Backward compatibility for older archives whose baked parent was
        # /tmp/lorrax-<installer> (0700) owned by another user on this node.
        if [ -r "$tree/.lorrax-image" ] && [ "$(cat "$tree/.lorrax-image" 2>/dev/null)" = "$id" ]; then
            return 0
        fi
        need=$(( bytes + $(stat -c %s "$archive") + bytes / 10 + (1 << 30) ))
        _restore_shared "$archive" "$tree" "$id" "$need" " (parent $parent not writable)" "parent_unwritable"
        return 0
    fi
    local use_lock="$parent/.$base.use.lock.$uid"
    exec 9>>"$use_lock"
    chmod 644 "$use_lock" 2>/dev/null || true
    flock -s 9                                                # in use from here: clean skips it
    [ "$(cat "$tree/.lorrax-image" 2>/dev/null)" = "$id" ] && return 0   # restored before
    local install_lock="$parent/.$base.install.lock.$uid"
    exec 8>>"$install_lock"
    flock -x 8
    local have
    have=$(cat "$tree/.lorrax-image" 2>/dev/null || true)
    if [ "$have" = "$id" ]; then
        exec 8>&-; return 0                                   # another rank just did it
    fi
    [ -z "$have" ] || _die "$tree holds image $have, not $id: a release id names one archive; pack under a new id"
    local t0 place="" root free tried=""
    t0=$(_now)
    need=$(( bytes + $(stat -c %s "$archive") + bytes / 10 + (1 << 30) ))   # tree + fetched archive
    for root in "$parent" $(_roots); do
        [ -n "$root" ] && [ -d "$root" ] && [ -w "$root" ] || continue
        if [ "$root" != "$parent" ]; then
            [ "$root/lorrax-rt" = "$parent" ] && continue
            [ "$root/lorrax-$(_user)" = "$parent" ] && continue
        fi
        free=$(_free_bytes "$root"); [ -n "$free" ] || continue
        if [ "$free" -ge "$need" ]; then place=$root; break; fi
        tried+=" $root $(_gb "$free")"
    done
    # A torn restore of a killed job: its tree, link target and this user's temporaries.
    _drop_tree "$tree"
    for root in "$parent" $(_roots); do
        [ -n "$root" ] && rm -rf "$root/.$base.tmp.$uid."* "$root/lorrax-rt/.$base.tmp.$uid."* "$root/lorrax-$(_user)/.$base.tmp.$uid."* 2>/dev/null || true
    done
    if [ -z "$place" ]; then
        _restore_shared "$archive" "$tree" "$id" "$need" "$tried"
        exec 8>&-; return 0
    fi
    local dest="$place"
    if [ "$place" != "$parent" ]; then
        dest="$place/lorrax-rt"
        mkdir -p "$dest" 2>/dev/null || true
        chmod 1777 "$dest" 2>/dev/null || true
        if [ ! -w "$dest" ]; then
            dest="$place/lorrax-$(_user)"
            mkdir -p -m 700 "$dest"
        fi
    fi
    local tmp="$dest/.$base.tmp.$uid.$$" t1
    mkdir -p "$tmp"
    # Fetch the archive into node-local memory with parallel 16 MiB reads, then
    # unpack locally.  On a DVS mount (Perlmutter CFS, $HOME, /global/common) every
    # read request is a server round trip: zstd's/tar's own 128 KiB reads ran at
    # 9-12 MB/s, one 16 MiB stream at ~95 MB/s, 16 streams at ~415 MB/s (ri_image.md).
    local local_copy="$tmp/archive" size n chunk k
    size=$(stat -c %s "$archive"); n=${LORRAX_IMAGE_STREAMS:-16}
    chunk=$(( ((size + n - 1) / n + (16 << 20) - 1) / (16 << 20) * (16 << 20) ))
    for (( k = 0; k * chunk < size; k++ )); do
        dd if="$archive" of="$local_copy" bs=16M conv=notrunc status=none \
           iflag=skip_bytes,count_bytes oflag=seek_bytes \
           skip=$(( k * chunk )) seek=$(( k * chunk )) count="$chunk" &
    done
    wait
    [ "$(stat -c %s "$local_copy")" = "$size" ] || _die "fetching $archive: got $(stat -c %s "$local_copy") of $size bytes"
    t1=$(_since "$t0")
    case "$archive" in
        *.zst) zstd -dc -q "$local_copy" | tar -C "$tmp" -xf - ;;
        *)     tar -C "$tmp" -xf "$local_copy" ;;
    esac
    rm -f "$local_copy"
    [ -d "$tmp/$base" ] || _die "$archive does not hold $base/"
    echo "$id" > "$tmp/$base/.lorrax-image"
    # Pre-create launch/libcudart.so inside the extracted tree before chmod a+rX
    # and publishing so read-only group users never need write permission to $IMAGE_TREE/launch.
    local _cudart
    for _cudart in "$tmp/$base"/lorrax/.venv/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.[0-9]*; do
        [ -e "$_cudart" ] || continue
        mkdir -p "$tmp/$base/launch"
        ln -sfn "../${_cudart#"$tmp/$base/"}" "$tmp/$base/launch/libcudart.so" 2>/dev/null || true
        break
    done
    chmod -R a+rX "$tmp/$base" 2>/dev/null || true
    [ "$dest" = "$parent" ] || rm -rf "$dest/$base" 2>/dev/null || true
    if mv -T "$tmp/$base" "$dest/$base" 2>/dev/null; then
        rmdir "$tmp" 2>/dev/null || rm -rf "$tmp"
    else
        # Another user/rank published the same release id concurrently.
        rm -rf "$tmp"
        [ "$(cat "$dest/$base/.lorrax-image" 2>/dev/null)" = "$id" ] \
            || _die "failed to publish $dest/$base for image $id"
    fi
    if [ "$dest" != "$parent" ]; then
        ln -sfn "$dest/$base" "$tree" 2>/dev/null || true
    fi
    _diag_log "$(hostname) rank ${SLURM_PROCID:-0}: restored $base ($(_gb "$bytes")) to $dest in $(_since "$t0") s (fetch $t1 s, $n streams) from $archive"
    exec 8>&-                                                 # waiting ranks proceed
    cmd_clean "$archive" || true
}

# Remove this user's other images and staged venvs on this node that no process holds.
cmd_clean() {
    local keep="" parent="" venv_parent="/tmp/lorrax-$(_user)/venv"
    if [ -n "${1:-}" ]; then
        if [ -f "$1.meta" ]; then
            keep=$(_meta "$1" tree); parent=$(dirname "$keep")
        elif [ -d "$1" ]; then
            keep="$1"
            if [ "$(basename "$(dirname "$keep")")" = "venv" ]; then
                venv_parent=$(dirname "$keep")
            fi
        fi
    fi
    if [ -z "$parent" ]; then
        if [ -d /tmp/lorrax-rt ]; then parent=/tmp/lorrax-rt
        else parent=/tmp/lorrax-$(_user); fi
    fi
    local lock base tree uid
    uid=$(id -u)
    local -A seen_bases=()
    for lock in "$parent"/.*.use.lock "$parent"/.*.use.lock.*; do
        [ -e "$lock" ] || continue
        base=${lock##*/.}
        base=${base%%.use.lock*}
        [ -n "$base" ] || continue
        seen_bases["$base"]=1
    done
    for base in "${!seen_bases[@]}"; do
        tree="$parent/$base"
        [ "$tree" = "$keep" ] && continue
        [ -e "$tree/.lorrax-image" ] || [ -L "$tree" ] || continue  # not an image
        if [ -L "$tree" ]; then
            [ "$(stat -c %u "$tree" 2>/dev/null || echo -1)" = "$uid" ] || continue
        else
            [ -O "$tree" ] || continue
        fi
        (
            local busy=0 lfd=3 lk
            for lk in "$parent/.$base.use.lock" "$parent/.$base.use.lock".*; do
                [ -e "$lk" ] || continue
                if (( lfd <= 7 )); then
                    eval "exec ${lfd}<\"\$lk\"" 2>/dev/null || { busy=1; break; }
                    flock -xn "$lfd" 2>/dev/null || { busy=1; break; }
                    lfd=$((lfd + 1))
                else
                    ( exec 7<"$lk" 2>/dev/null && flock -xn 7 ) || { busy=1; break; }
                fi
            done
            ((busy)) && exit 0
            _drop_tree "$tree"
            rm -rf "$parent/.$base.tmp.$uid."* "$parent/.$base.tmp."* 2>/dev/null || true
            _say "removed unused image $tree"
        )
    done
    if [ -d "$venv_parent" ]; then
        for lock in "$venv_parent"/.*.use.lock; do
            [ -e "$lock" ] || continue
            base=${lock##*/.}; base=${base%.use.lock}; tree="$venv_parent/$base"
            [ "$tree" = "$keep" ] && continue
            [ -e "$tree/.lorrax-venv" ] || continue                 # not a staged venv
            (
                exec 7<"$lock" 2>/dev/null || exit 0
                flock -xn 7 || exit 0                               # in use
                rm -rf "$tree" "$venv_parent/.$base.tmp."*          # lock files stay
                _say "removed unused staged venv $tree"
            )
        done
    fi
}

_enter_image() {
    local archive=${1:?archive}
    cmd_restore "$archive"
    IMAGE_SRC="$IMAGE_TREE/lorrax"
    IMAGE_VENV="$IMAGE_SRC/.venv"
    export LORRAX_IMAGE_ROOT="$IMAGE_TREE" LORRAX_ROOT="$IMAGE_SRC" VIRTUAL_ENV="$IMAGE_VENV"
    # The install's bin directory (on the install filesystem) leaves PATH: every
    # bare command name a rank's shell or tools look up would probe it first.
    if [ -n "${_LORRAX_RUN_BIN:-}" ]; then
        if [ -z "${LORRAX_PREFIX:-}" ]; then
            if [ -e "$_LORRAX_RUN_BIN/../current" ]; then
                export LORRAX_PREFIX="$(cd "$_LORRAX_RUN_BIN/.." && pwd)"
            else
                export LORRAX_PREFIX="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
            fi
        fi
        export LORRAX_RUNTIME="${LORRAX_RUNTIME:-image}"
        local p=":$PATH:"
        p=${p//":$_LORRAX_RUN_BIN:"/:}; p=${p#:}; PATH=${p%:}
    fi
    export PATH="$IMAGE_VENV/bin:$PATH"
    # Safe runtime defaults even if the caller did not source lorrax-env.sh on a 1-node job.
    export MPICH_GPU_SUPPORT_ENABLED=0
    if [ -z "${CUDA_CACHE_PATH:-}" ]; then
        local _cache_root
        if [ -n "${LORRAX_CACHE_ROOT:-}" ]; then
            _cache_root="$LORRAX_CACHE_ROOT"
        elif [ -n "${SCRATCH:-}" ] && [ -d "$SCRATCH" ] && [ -w "$SCRATCH" ]; then
            _cache_root="$SCRATCH/.cache/lorrax"
        else
            _cache_root="${XDG_CACHE_HOME:-$HOME/.cache}/lorrax"
        fi
        export CUDA_CACHE_PATH="$_cache_root/cuda_jit"
    fi
    # libfabric dlopens the unversioned libcudart.so (gpu_env.sh); point it at the
    # venv's runtime from inside the image instead of a link under $HOME.
    local cudart launch_dir
    for cudart in "$IMAGE_VENV"/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.[0-9]*; do
        [ -e "$cudart" ] || continue
        launch_dir="$IMAGE_TREE/launch"
        if [ ! -e "$launch_dir/libcudart.so" ]; then
            if mkdir -p "$launch_dir" 2>/dev/null && ln -sfn "$cudart" "$launch_dir/libcudart.so" 2>/dev/null; then
                :
            else
                launch_dir="/tmp/lorrax-$(_user)/launch/$(basename "$IMAGE_TREE")"
                mkdir -p -m 700 "$launch_dir" 2>/dev/null || true
                ln -sfn "$cudart" "$launch_dir/libcudart.so" 2>/dev/null || true
            fi
        fi
        export LD_LIBRARY_PATH="$launch_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        break
    done
}

cmd_lorrax() {
    local archive=${1:?archive}; shift
    if [ -z "${LORRAX_RUNTIME_LOG:-}" ]; then
        case "${1:-}" in
            ""|-h|--help|-V|--version|help|qe2wfn|migrate|doctor) ;;
            *)
                if [ -w "${PWD}" ]; then
                    export LORRAX_RUNTIME_LOG="${PWD}/tmp/lorrax_runtime.log"
                fi
                ;;
        esac
    fi
    _enter_image "$archive"
    local use_select=0
    if [ -n "${SLURM_STEP_ID:-}${SLURM_LOCALID:-}${OMPI_COMM_WORLD_RANK:-}" ] \
       && [ "${JAX_PLATFORMS:-}" != cpu ] && [ "${JAX_PLATFORMS:-}" != CPU ]; then
        case "${1:-}" in
            ""|-h|--help|-V|--version|help|qe2wfn|migrate|doctor) use_select=0 ;;
            *) use_select=1 ;;
        esac
    fi
    if ((use_select)); then
        exec "$IMAGE_SRC/src/ffi/cpp/select_gpu.sh" "$IMAGE_VENV/bin/python" -u -m cli "$@"
    fi
    exec "$IMAGE_VENV/bin/python" -u -m cli "$@"
}

cmd_run() {
    local archive=${1:?archive}; shift
    local select=1
    while [ $# -gt 0 ]; do
        case "$1" in
            --all-gpus) select=0; shift ;;   # one process that drives every GPU of the step
            --) shift; break ;;
            *) break ;;
        esac
    done
    [ $# -gt 0 ] || _die "run: no command"
    _enter_image "$archive"
    [ "${LORRAX_IMAGE_CHDIR:-}" = source ] && cd "$IMAGE_SRC"
    if ((!select)); then
        export LORRAX_ALL_GPUS=1
        exec "$@"
    fi
    exec "$IMAGE_SRC/src/ffi/cpp/select_gpu.sh" "$@"
}

# <prefix>/images/<id>.tar.zst(.meta), <prefix>/current -> images/<id>.tar.zst,
# <prefix>/bin/lorrax-run (this script) and <prefix>/bin/lorrax -> lorrax-run;
# other images of the prefix (and their shared extracted copies) are removed: a
# job reads the archive only while it restores, and the image of a running job
# lives on its nodes.
cmd_install() {
    local tree=${1:?tree} install=${2:?install dir} base old ext=tar.zst
    base=$(basename "$tree")
    command -v zstd >/dev/null 2>&1 || { ext=tar; _say "no zstd here: packing an uncompressed .tar (about 2x larger)"; }
    mkdir -p "$install/images" "$install/bin"
    cmd_pack "$tree" "$install/images/$base.$ext"
    cp "${BASH_SOURCE[0]}" "$install/bin/lorrax-run.tmp" && chmod 755 "$install/bin/lorrax-run.tmp"
    mv "$install/bin/lorrax-run.tmp" "$install/bin/lorrax-run"
    ln -sfn lorrax-run "$install/bin/lorrax.tmp" && mv -T "$install/bin/lorrax.tmp" "$install/bin/lorrax"
    ln -sfn "images/$base.$ext" "$install/current.tmp" && mv -T "$install/current.tmp" "$install/current"
    for old in "$install"/images/*.tar.zst "$install"/images/*.tar "$install"/unpacked/*; do
        [ -e "$old" ] || continue
        case "$(basename "$old")" in "$base"|"$base".tar.zst|"$base".tar) continue ;; esac
        rm -rf "$old" "$old.meta"
        _say "removed the previous image $old"
    done
    _say "installed: srun -N 1 -n 4 --gpus-per-node=4 $install/bin/lorrax gw"
}

# Deterministic content-digest staging for a live .venv or archive into
# /tmp/lorrax-$USER/venv/<digest> (NOT per-job-ID!) so mathdx_root() and site-packages
# paths remain 100% persistent-XLA-cache-invariant across Slurm jobs.
cmd_venv_digest() {
    local src=${1:?venv_or_archive}
    [ -e "$src" ] || _die "venv-digest: $src does not exist"
    if [ -f "$src" ]; then
        if [ -f "$src.meta" ]; then
            local mid
            mid=$(_meta "$src" id)
            if [ -n "$mid" ]; then
                printf '%s' "$mid" | sha256sum | cut -c1-16
                return 0
            fi
        fi
        { stat -c '%s' "$src"; sha256sum "$src" | awk '{print $1}'; } | sha256sum | cut -c1-16
        return 0
    fi
    [ -d "$src" ] || _die "venv-digest: $src must be a directory or archive"
    local real
    real=$(cd "$src" && pwd -P)
    # Single-level metadata digest (pyvenv.cfg + site-packages/*.dist-info names):
    # zero recursive CFS/Lustre traversal, deterministic across jobs & nodes.
    {
        printf 'real=%s\n' "$real"
        [ -f "$real/pyvenv.cfg" ] && cat "$real/pyvenv.cfg"
        local sp
        for sp in "$real"/lib/python3*/site-packages; do
            [ -d "$sp" ] || continue
            LC_ALL=C ls -1 "$sp" 2>/dev/null | grep -E '\.dist-info$' || true
        done
    } | sha256sum | cut -c1-16
}

# Stage a .venv directory or archive to deterministic <base>/<digest>
# (default: /tmp/lorrax-$USER/venv/<digest>), once per node under flock.
# Sets STAGED_VENV and holds a SHARED use lock on fd 9.
cmd_stage_venv() {
    local src=${1:?venv_or_archive}
    local base=${2:-${LORRAX_VENV_STAGE_BASE:-/tmp/lorrax-$(_user)/venv}}
    local digest dest parent
    digest=$(cmd_venv_digest "$src")
    parent="$base"
    dest="$parent/$digest"
    STAGED_VENV=$dest
    if [ "$parent" = "/tmp/lorrax-$(_user)/venv" ]; then
        mkdir -p -m 700 "/tmp/lorrax-$(_user)" 2>/dev/null || true
    fi
    mkdir -p -m 700 "$parent" 2>/dev/null \
        || _die "stage-venv: cannot create $parent on $(hostname)"
    exec 9>>"$parent/.$digest.use.lock"
    flock -s 9
    [ "$(cat "$dest/.lorrax-venv" 2>/dev/null)" = "$digest" ] && return 0
    exec 8>>"$parent/.$digest.install.lock"
    flock -x 8
    local have
    have=$(cat "$dest/.lorrax-venv" 2>/dev/null || true)
    if [ "$have" = "$digest" ]; then
        exec 8>&-; return 0
    fi
    local t0 tmp
    t0=$(_now)
    tmp="$parent/.$digest.tmp.$$"
    rm -rf "$tmp" "$dest"
    mkdir -p "$tmp"
    if [ -f "$src" ]; then
        case "$src" in
            *.zst) zstd -dc -q "$src" | tar -C "$tmp" -xf - ;;
            *)     tar -C "$tmp" -xf "$src" ;;
        esac
        # If archive contained a single top-level directory, unwrap it into $dest.
        local entries
        entries=("$tmp"/*)
        if [ "${#entries[@]}" -eq 1 ] && [ -d "${entries[0]}" ]; then
            mv "${entries[0]}" "$dest"
            rmdir "$tmp" 2>/dev/null || rm -rf "$tmp"
        else
            mv "$tmp" "$dest"
        fi
    else
        tar --format=posix -C "$src" -cf - . | tar -C "$tmp" -xf -
        mv "$tmp" "$dest"
    fi
    printf '%s\n' "$digest" > "$dest/.lorrax-venv"
    _diag_log "$(hostname) rank ${SLURM_PROCID:-0}: staged venv $src -> $dest in $(_since "$t0") s"
    exec 8>&-
    if [ "$parent" = "/tmp/lorrax-$(_user)/venv" ]; then
        cmd_clean "$dest" || true
    fi
}

cmd_run_venv() {
    local src=${1:?venv_or_archive}; shift
    local select=1
    while [ $# -gt 0 ]; do
        case "$1" in
            --all-gpus) select=0; shift ;;
            --) shift; break ;;
            *) break ;;
        esac
    done
    [ $# -gt 0 ] || _die "run-venv: no command"
    cmd_stage_venv "$src"
    local venv=$STAGED_VENV cudart
    export VIRTUAL_ENV="$venv"
    export PATH="$venv/bin:$PATH"
    # Unset any login-node LORRAX_CUDART_SHIM pointing at the shared-FS venv so
    # select_gpu.sh does not recreate a stale shim pointing at a second libcudart.
    unset LORRAX_CUDART_SHIM
    for cudart in "$venv"/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.[0-9]*; do
        [ -e "$cudart" ] || continue
        local ldir="$venv/.lorrax-launch"
        [ -e "$ldir/libcudart.so" ] || { mkdir -p "$ldir"; ln -sfn "$cudart" "$ldir/libcudart.so" 2>/dev/null || true; }
        export LD_LIBRARY_PATH="$ldir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        break
    done
    if ((select)) && [ -n "${LORRAX_ROOT:-}" ] && [ -x "$LORRAX_ROOT/src/ffi/cpp/select_gpu.sh" ]; then
        exec "$LORRAX_ROOT/src/ffi/cpp/select_gpu.sh" "$@"
    fi
    if ((!select)); then
        export LORRAX_ALL_GPUS=1
    fi
    exec "$@"
}

_default_image() {
    if [ -n "${LORRAX_IMAGE:-}" ]; then
        printf '%s\n' "$LORRAX_IMAGE"
        return 0
    fi
    local p
    p=$(readlink -f "$_LORRAX_RUN_BIN/../current" 2>/dev/null || true)
    if [ -f "$p" ]; then
        printf '%s\n' "$p"
        return 0
    fi
    readlink -f "$(dirname "$(readlink -f "$0")")/../current"
}

case "$(basename "$0")" in
    lorrax)
        _LORRAX_RUN_BIN=$(cd "$(dirname "$0")" && pwd)
        cmd_lorrax "$(_default_image)" "$@"
        ;;
    lorrax-run)
        _LORRAX_RUN_BIN=$(cd "$(dirname "$0")" && pwd)
        cmd_run "$(_default_image)" "$@"
        ;;
esac
case "${1:-}" in
    pack)        shift; cmd_pack "$@" ;;
    install)     shift; cmd_install "$@" ;;
    restore)     shift; cmd_restore "$@"; echo "$IMAGE_TREE" ;;
    run)         shift; cmd_run "$@" ;;
    lorrax)      shift; cmd_lorrax "$@" ;;
    clean)       shift; cmd_clean "$@" ;;
    venv-digest) shift; cmd_venv_digest "$@" ;;
    stage-venv)  shift; cmd_stage_venv "$@"; echo "$STAGED_VENV" ;;
    run-venv)    shift; cmd_run_venv "$@" ;;
    *) sed -n '3,16p' "$0" >&2; exit 2 ;;
esac
