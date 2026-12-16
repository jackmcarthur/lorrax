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
#   runtime_image.sh run     <archive> [--all-gpus] [--] <command...>
#   runtime_image.sh clean   [<archive>]                     (drop unused images)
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
# copies (<root>/lorrax-$USER/<base>), never a shared extracted copy.
_drop_tree() {
    local tree=$1 base t
    base=$(basename "$tree")
    if [ -L "$tree" ]; then
        t=$(readlink "$tree")
        case "$t" in */lorrax-"$(_user)"/"$base") rm -rf "$t" ;; esac
    fi
    rm -rf "$tree"
}

# The node has no room: one extracted copy on the install filesystem, shared by
# every such node (first node extracts under a unique name, rename publishes).
_restore_shared() {
    local archive=$1 tree=$2 id=$3 need=$4 tried=$5 base shared tmp t0
    base=$(basename "$tree")
    shared=${LORRAX_IMAGE_FALLBACK:-$(dirname "$(dirname "$archive")")/unpacked}
    t0=$(_now)
    if [ "$(cat "$shared/$base/.lorrax-image" 2>/dev/null)" != "$id" ]; then
        mkdir -p "$shared" 2>/dev/null && [ -w "$shared" ] \
            || _die "no node-local directory holds $(_gb "$need") (free:$tried) and $shared is not writable; set LORRAX_IMAGE_ROOTS to a node-local directory with room"
        tmp="$shared/.$base.tmp.$(hostname).$$"
        rm -rf "$tmp"; mkdir -p "$tmp"
        case "$archive" in
            *.zst) dd if="$archive" bs=16M status=none | zstd -dc -q | tar -C "$tmp" -xf - ;;
            *)     dd if="$archive" bs=16M status=none | tar -C "$tmp" -xf - ;;
        esac
        echo "$id" > "$tmp/$base/.lorrax-image"
        mv -T "$tmp/$base" "$shared/$base" 2>/dev/null || true    # another node published first
        rm -rf "$tmp"
        [ "$(cat "$shared/$base/.lorrax-image" 2>/dev/null)" = "$id" ] \
            || _die "$shared/$base does not hold image $id; remove it and retry"
    fi
    ln -sfn "$shared/$base" "$tree"
    echo "[lorrax image] $(hostname): no node-local directory holds $(_gb "$need") (free:$tried); running from the shared copy $shared/$base ($(_since "$t0") s), which reads the install filesystem per file: the self-check (lorrax-postinstall) judges whether that is fast enough" >&2
}

# Sets IMAGE_TREE; leaves fd 9 holding a SHARED lock on <parent>/.<base>.use.lock
# for the caller's lifetime (it is inherited across exec).  Extraction is
# serialised by an EXCLUSIVE lock on .<base>.install.lock, held only while one
# process extracts: a waiting rank must never ask for the lock that running
# ranks hold shared, or it waits for their exit (a deadlock seen at P4).
cmd_restore() {
    local archive=${1:?archive}
    [ -f "$archive" ] && [ -f "$archive.meta" ] || _die "no image $archive (+ .meta)"
    local tree bytes id parent base
    tree=$(_meta "$archive" tree); bytes=$(_meta "$archive" bytes); id=$(_meta "$archive" id)
    parent=$(dirname "$tree"); base=$(basename "$tree")
    IMAGE_TREE=$tree
    # Multi-user shared image support: when built with a shared --node-dir (not
    # /tmp/lorrax-$USER), keep $parent sticky-writable (1777) and extracted trees
    # world-readable (a+rX) so multiple group users on the same login/compute node
    # share one restored tree cleanly without permission errors.
    local shared_parent=0
    case "$parent" in
        */lorrax-"$(_user)") shared_parent=0 ;;
        *) shared_parent=1 ;;
    esac
    if ((shared_parent)); then
        mkdir -p "$parent" 2>/dev/null || true
        chmod 1777 "$parent" 2>/dev/null || true
        [ -d "$parent" ] \
            || _die "cannot create $parent on $(hostname), the node-local path this image was built at; reinstall with install_deps.sh --node-dir <a directory every compute node has>"
    else
        mkdir -p -m 700 "$parent" 2>/dev/null \
            || _die "cannot create $parent on $(hostname), the node-local path this image was built at; reinstall with install_deps.sh --node-dir <a directory every compute node has>"
    fi
    local use_lock="$parent/.$base.use.lock"
    local install_lock="$parent/.$base.install.lock"
    if ((shared_parent)); then
        if [ -w "$parent" ]; then
            use_lock="$parent/.$base.use.$(_user).lock"
            install_lock="$parent/.$base.install.$(_user).lock"
        else
            use_lock="${TMPDIR:-/tmp}/.lorrax-$base.use.$(_user).lock"
            install_lock="${TMPDIR:-/tmp}/.lorrax-$base.install.$(_user).lock"
        fi
    fi
    exec 9>>"$use_lock"
    flock -s 9                                                # in use from here: clean skips it
    [ "$(cat "$tree/.lorrax-image" 2>/dev/null)" = "$id" ] && return 0   # restored before
    exec 8>>"$install_lock"
    flock -x 8
    local have
    have=$(cat "$tree/.lorrax-image" 2>/dev/null || true)
    if [ "$have" = "$id" ]; then
        exec 8>&-; return 0                                   # another rank just did it
    fi
    [ -z "$have" ] || _die "$tree holds image $have, not $id: a release id names one archive; pack under a new id"
    local t0 need place="" root free tried=""
    t0=$(_now)
    need=$(( bytes + $(stat -c %s "$archive") + bytes / 10 + (1 << 30) ))   # tree + fetched archive
    for root in "$parent" $(_roots); do
        [ -n "$root" ] && [ -d "$root" ] && [ -w "$root" ] || continue
        [ "$root" = "$parent" ] || [ "$root/lorrax-$(_user)" != "$parent" ] || continue   # the parent itself
        free=$(_free_bytes "$root"); [ -n "$free" ] || continue
        if [ "$free" -ge "$need" ]; then place=$root; break; fi
        tried+=" $root $(_gb "$free")"
    done
    # A torn restore of a killed job: its tree, link target and temporaries.
    _drop_tree "$tree"
    for root in "$parent" $(_roots); do
        [ -n "$root" ] && rm -rf "$root/.$base.tmp."* "$root/lorrax-$(_user)/.$base.tmp."* 2>/dev/null || true
    done
    if [ -z "$place" ]; then
        _restore_shared "$archive" "$tree" "$id" "$need" "$tried"
        exec 8>&-; return 0
    fi
    local dest="$place"
    [ "$place" = "$parent" ] || { dest="$place/lorrax-$(_user)"; mkdir -p -m 700 "$dest"; }
    local tmp="$dest/.$base.tmp.$$" t1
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
    # Pre-create launch/libcudart.so inside the extracted tree before publishing
    # so read-only group users never need write permission to $IMAGE_TREE/launch.
    local _cudart
    for _cudart in "$tmp/$base"/lorrax/.venv/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.[0-9]*; do
        [ -e "$_cudart" ] || continue
        mkdir -p "$tmp/$base/launch"
        ln -sfn "../${_cudart#"$tmp/$base/"}" "$tmp/$base/launch/libcudart.so" 2>/dev/null || true
        break
    done
    if ((shared_parent)); then
        chmod -R a+rX "$tmp/$base" 2>/dev/null || true
    fi
    [ "$dest" = "$parent" ] || rm -rf "$dest/$base"
    if mv -T "$tmp/$base" "$dest/$base" 2>/dev/null; then
        rmdir "$tmp" 2>/dev/null || rm -rf "$tmp"
    else
        # Another user/rank published the same release id concurrently.
        rm -rf "$tmp"
        [ "$(cat "$dest/$base/.lorrax-image" 2>/dev/null)" = "$id" ] \
            || _die "failed to publish restored image $base into $dest"
    fi
    [ "$dest" = "$parent" ] || ln -sfn "$dest/$base" "$tree"
    echo "[lorrax image] $(hostname) rank ${SLURM_PROCID:-0}: restored $base ($(_gb "$bytes")) to $dest in $(_since "$t0") s (fetch $t1 s, $n streams) from $archive" >&2
    exec 8>&-                                                 # waiting ranks proceed
    ((shared_parent)) || cmd_clean "$archive" || true
}

# Remove this user's other images on this node that no process holds.
cmd_clean() {
    local keep="" parent=/tmp/lorrax-$(_user)
    if [ -n "${1:-}" ] && [ -f "$1.meta" ]; then
        keep=$(_meta "$1" tree); parent=$(dirname "$keep")
    fi
    local lock base tree
    for lock in "$parent"/.*.use.lock; do
        [ -e "$lock" ] || continue
        base=${lock##*/.}; base=${base%.use.lock}; tree="$parent/$base"
        [ "$tree" = "$keep" ] && continue
        [ -e "$tree/.lorrax-image" ] || [ -L "$tree" ] || continue  # not an image
        (
            exec 7>>"$lock"
            flock -xn 7 || exit 0                                   # in use
            _drop_tree "$tree"
            rm -rf "$parent/.$base.tmp."*                           # lock files stay (no inode races)
            _say "removed unused image $tree"
        )
    done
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
    local cudart
    for cudart in "$IMAGE_VENV"/lib/python3*/site-packages/nvidia/cu*/lib/libcudart.so.[0-9]*; do
        [ -e "$cudart" ] || continue
        [ -e "$IMAGE_TREE/launch/libcudart.so" ] || { mkdir -p "$IMAGE_TREE/launch"; ln -sfn "$cudart" "$IMAGE_TREE/launch/libcudart.so" 2>/dev/null || true; }
        export LD_LIBRARY_PATH="$IMAGE_TREE/launch${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        break
    done
}

cmd_lorrax() {
    local archive=${1:?archive}; shift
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
    ((select)) || exec "$@"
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
    pack)    shift; cmd_pack "$@" ;;
    install) shift; cmd_install "$@" ;;
    restore) shift; cmd_restore "$@"; echo "$IMAGE_TREE" ;;
    run)     shift; cmd_run "$@" ;;
    lorrax)  shift; cmd_lorrax "$@" ;;
    clean)   shift; cmd_clean "$@" ;;
    *) sed -n '3,13p' "$0" >&2; exit 2 ;;
esac
