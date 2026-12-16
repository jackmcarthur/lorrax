# Perlmutter (NERSC)

This page installs and runs LORRAX on NERSC Perlmutter, the reference platform
(4×A100 GPU nodes, CUDA 13, JAX 0.12.0.1). If your group already provides a
shared module, jump to [§2.1 Using a module](#using-the-module) (`module load
lorrax` — zero build, zero postinstall). To install for yourself, use
`install_deps.sh` ([§1](#image)). For source development, use a clone or
`--in-place` install ([§3](#clone)). Read [Installation](index.md) first;
launch geometry and machine behaviour are owned by
[the Perlmutter machine page](../environment/machines/perlmutter.md).

## 1. Recommended install: one runtime image, restored node-local {#image}

`config/perlmutter/install_deps.sh` is the recommended Perlmutter install.
Every persistent filesystem a compute node sees here is slow per file: one
`open()` costs 3.5 ms on `/global/common` and 10 ms on CFS and `$HOME`,
against 0.005 ms in node-local `/tmp`, and a cold run opens ~$10^4$ files (the
interpreter, venv, CUDA and mathdx headers, FFI closure). So `install_deps.sh`
builds the entire runtime (Python 3.12, CUDA 13 wheels, LORRAX source, both FFI
legs with closure records, and precompiled `.pyc`) at `/tmp/lorrax-$USER/rt-<id>`
on a login node, packs it into a single ~2.6 GB `tar.zst` archive under
`PREFIX/images/`, and removes the build tree. Every compute job restores that
archive once per node (~7 s), so `PREFIX` can live on any filesystem.

```bash
# 1. Login node (~3 min, no allocation; PREFIX needs ~2.5 GB)
curl -fsSLO https://raw.githubusercontent.com/jackmcarthur/lorrax/main/config/perlmutter/install_deps.sh
bash install_deps.sh $SCRATCH/lorrax

# 2. Once per install, on one GPU node (~6 min)
salloc -N 1 -C gpu -G 4 -q interactive -t 0:30:00 -A <project>_g $SCRATCH/lorrax/bin/lorrax-postinstall

# 3. Login-node tools (no allocation needed)
source $SCRATCH/lorrax/lorrax-env.sh
lorrax qe2wfn                         # auto-detects *.save/ -> WFN.h5, auto workers
lorrax doctor -i lorrax.in            # validates deck (TOML; .toml also accepted)

# 4. Compute-node runs (always --gpus-per-node=4 on Perlmutter)
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

Step 1 ends by calling `lorrax-postinstall`; outside a GPU allocation that
prints `INSTALL NOT VERIFIED` with your exact `salloc` line (your `_g` account
filled in). Inside one GPU allocation, `lorrax-postinstall` restores the image
on the compute node, builds the NVRTC kernel store (~3.1 GB, ~4 min), and runs
[the performance self-check](perf_check.md); a pass prints `INSTALL VERIFIED`
and writes the verification stamp that silences the startup warning.

| prefix file | what it is |
|---|---|
| `images/rt-<id>.tar.zst`, `.meta` | the runtime image; `current` points at the active archive, and a reinstall removes the previous one |
| `bin/lorrax` | the unified CLI: runs lightweight commands (`qe2wfn`, `doctor`, `migrate`, `--help`) directly on login nodes, and restores the node-local runtime image automatically on compute nodes |
| `bin/lorrax-postinstall` | the one-time compute-node step (cubin store + performance self-check) |
| `lorrax-env.sh` | puts `bin/` on `PATH`, sets `LORRAX_PREFIX` / `LORRAX_RUNTIME=image`, and exports `SLURM_NETWORK=no_vni` before multi-node `srun` |
| `share/lorrax/` | `gpu_env.sh`, `postinstall.sh`, shared NVRTC cubin store (`cubin_store/`), and shared install verification stamp (`perfcheck/verified_*.json`) |

`uv`'s download cache (4.5 GB when empty) and `ccache` stay in
`$SCRATCH/.cache`, never in `PREFIX` or `$HOME`. The installer checks free
space and quotas up front (`--no-space-check` skips that). Pass `--in-place`
for a mutable developer checkout under `PREFIX` (fast only on `$SCRATCH`), or
`--ref <branch|tag|sha>` to install a specific revision.

How `lorrax` behaves on compute nodes:

- **Automatic restore.** The first rank on each node fetches the archive with
  16 parallel 16 MiB reads and unpacks it into `/tmp/lorrax-$USER/rt-<id>`
  (~7 s from `$SCRATCH` or CFS); sibling ranks wait on a file lock and reuse
  it. Later steps and jobs on the same node find it in ~0.3 s. Every recorded
  path in the venv and FFI closure matches build time, so the closure gate
  never rehashes.
- **Node-local space and cleanup.** Restore needs ~9.2 GB free during unpack
  and ~5.1 GB resident. If `/tmp` lacks space, `lorrax` falls back to
  `/dev/shm`, `$TMPDIR` (or `LORRAX_IMAGE_ROOTS`), symlinked at the canonical
  path; with no node-local space at all it falls back to `<prefix>/unpacked/`
  and announces it. Ranks and jobs of one user share one restored tree, and
  unused older images on the node are cleaned automatically.
- **Zero-plumbing rank setup.** Inside each rank, `lorrax` (`runtime.launch_env`)
  automatically enables line-buffered output, binds one GPU per rank from
  `--gpus-per-node=4`, restricts CPU affinity to one hardware thread per
  physical core (`OMP_NUM_THREADS` = cores − 2 unless exported beforehand,
  `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), sets
  `MPICH_GPU_SUPPORT_ENABLED=0` and `CUDA_CACHE_PATH`, and stages the
  node-local `libcudart.so` shim for multi-node libfabric. Users need no
  wrapper scripts; only `SLURM_NETWORK=no_vni` (set automatically before
  `srun` by `module load lorrax` or `lorrax-env.sh`) is required for
  multi-node steps.
- **Read-only image.** Edits under `/tmp/lorrax-$USER` vanish on the next
  restore; develop in a clone ([§3](#clone)) or `--in-place` install.

## 2. Shared module {#module}

A shared module wraps an `install_deps.sh` runtime-image prefix in a single
Lmod `.lua` file (`config/perlmutter/module/install_image_module.sh`). Every
group member gets the same node-local speed and identical library closure,
with zero personal build and zero postinstall.

### 2.1 Using a module {#using-the-module}

```bash
module use <prefix>/modulefiles
module load lorrax

# Login node
lorrax qe2wfn                         # auto-detects *.save/ -> WFN.h5, auto workers
lorrax doctor -i lorrax.in            # validates deck (TOML; .toml also accepted)

# Compute node (4 A100 GPUs; zero build, zero postinstall)
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

The module prepends `<prefix>/bin` to `PATH`, exports `LORRAX_PREFIX` and
`LORRAX_RUNTIME=image`, and defaults `SLURM_NETWORK=no_vni` before `srun`
(preserving any explicit `--network` or caller value). Because `LORRAX_PREFIX`
points at the verified shared prefix, `src/ffi/fft.py` and `src/runtime` read
the shared prebuilt NVRTC cubin store and shared install verification stamp
automatically—group members do not need to run `lorrax-postinstall`.

The module sets no allocator, compile-cache, HDF5, or profiling policy: the
runtime owns those ([GPU pool](../environment/overview.md#gpu-pool)). Do not
mix a separate checkout into `PYTHONPATH` when using a shared module.

### 2.2 Publishing a shared runtime-image module (maintainers) {#publish}

Publish from a clean checkout (or tag/branch) into a durable, group-readable
prefix (such as `/global/common/software/<project>/lorrax` or a shared CFS
directory—not `$SCRATCH`, which is purged):

1. **Build the runtime image** on a login node (~3 min):

   ```bash
   PREFIX=/global/common/software/<project>/lorrax
   bash config/perlmutter/install_deps.sh "$PREFIX" --ref main
   ```

2. **Precompile the shared cubin store and verify** on one GPU node (~6 min):

   ```bash
   salloc -N 1 -C gpu -G 4 -q interactive -t 0:30:00 -A <project>_g \
     "$PREFIX/bin/lorrax-postinstall"
   ```

   Wait for `INSTALL VERIFIED`. This populates the shared NVRTC cubin store
   and verification stamp under `$PREFIX` so group members run immediately
   with zero postinstall.

3. **Render the modulefile** on a login node:

   ```bash
   bash config/perlmutter/module/install_image_module.sh \
     "$PREFIX" "$PREFIX/modulefiles/lorrax/1.0.lua"
   ```

   The script checks that `$PREFIX` holds a valid `LORRAX_RUNTIME=image`
   install, saves any previous modulefile as `<file>.before-<rev8>` for
   one-command rollback, and atomically moves the new `.lua` into place.
   Make sure `$PREFIX` is group-readable (`chmod -R a+rX "$PREFIX"`).

4. **Check** in a fresh shell: `module use $PREFIX/modulefiles && module load
   lorrax`, `lorrax --help` on the login node, and a 4-GPU `srun -N 1 -n 4
   --gpus-per-node=4 lorrax gw` smoke run on a compute node.

## 3. Developer clone and `--in-place` builds {#clone}

Use a git clone when editing LORRAX source directly. Everything a clone writes
goes to:

| what | default | move it with |
|---|---|---|
| Python venv | `<clone>/.venv` | (the clone location) |
| cuSOLVERMp/cuBLASMp link stage | `<clone>/.build/cusolvermp` | (the clone location) |
| the two FFI libraries | `<clone>/src/ffi/cpp/build{,_host}/` | nothing; the loader looks there |
| JAX compile cache, mathdx kernel cache, CUDA JIT cache | `$SCRATCH/.cache/lorrax/` (`~/.cache/lorrax/` without writable `SCRATCH`) | [`LORRAX_CACHE_ROOT`](../reference/env_vars.md), [`ISDF_JAX_CACHE_DIR`](../reference/env_vars.md), `CUDA_CACHE_PATH` |
| `uv`'s download cache and Python | `~/.cache/uv`, `~/.local/share/uv` | `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` |

Keep `UV_CACHE_DIR` and caches on `$SCRATCH` (home quota is small). For fast
compute-node imports in a clone, place the clone on `$SCRATCH` (or use
`install_deps.sh --in-place $SCRATCH/lorrax`); `$SCRATCH` is purged, so keep
long-lived work committed and pushed.

### 3.1 Environment

Use a login shell with access to Perlmutter's pinned MPI, HDF5, and LibSci
installs (`config/perlmutter/ffi_mpi.sh`). The build uses plain GCC and CUDA
wheels from `uv.lock`:

```bash
export UV_CACHE_DIR=$SCRATCH/.cache/uv UV_PYTHON_INSTALL_DIR=$SCRATCH/.local/uv-python
command -v uv || {
  curl -LsSf https://astral.sh/uv/install.sh \
    | env UV_INSTALL_DIR=$SCRATCH/.local/bin UV_NO_MODIFY_PATH=1 sh
  export PATH=$SCRATCH/.local/bin:$PATH
}
git clone --filter=blob:none https://github.com/jackmcarthur/lorrax.git $SCRATCH/lorrax
cd $SCRATCH/lorrax
uv sync --extra cuda13
```

`--extra cuda13` installs the CUDA-13 JAX 0.12 wheels and `nvidia-mathdx`
(required for every k-axis convolution on NVIDIA GPUs). Plain `uv sync`
installs CPU JAX only.

### 3.2 Build the native pair (once per clone) {#build}

Build both legs on a compute node (no GPU needed during compilation; take one
allocation `JOBID` for building and testing):

```bash
srun --jobid=$JOBID -N 1 -n 1 -c 64 --gres=none bash -c '
  bash config/perlmutter/build_ffi_host.sh &&
  bash config/perlmutter/build_ffi_cuda.sh'
```

| step | builds | time (one Perlmutter node) |
|---|---|---|
| `build_ffi_host.sh` | host leg, `src/ffi/cpp/build_host/liblorrax_ffi_host.so` | ~30 s |
| `build_ffi_cuda.sh` | stages cuSOLVERMp/cuBLASMp wheels, then CUDA leg `src/ffi/cpp/build/liblorrax_ffi.so` | ~1 min |

Each script ends in `scripts/verify_ffi_build.sh` and prints `VERIFY PASSED`
([the verify contract](ffi-build.md#verify)). Both legs link the single MPI
pinned in `config/perlmutter/ffi_mpi.sh`
([Perlmutter build facts](ffi-build.md#perlmutter)). Rebuild both legs after
any pull touching `src/ffi/cpp/` (a stale leg refuses with
`HANDLER ABI MISMATCH`). Private checkout builds announce `LEGACY-UNSEALED`
with their hash; that is expected.

**Dependency closure.** Every build writes `<leg>.closure.json` beside the
`.so`, recording exact paths and hashes for cuSOLVERMp 0.9.1, cuBLASMp 0.10,
the venv's `nvidia-*-cu13` wheels (including `nvidia-nccl-cu13` 2.32.3), and
the pinned Cray MPICH, parallel HDF5, and LibSci from `ffi_mpi.sh`
([the dependency closure](ffi-build.md#closure)). At startup, the loader opens
those exact files and refuses with `GATE native-closure` if another copy of
any recorded family is mapped. Moving `.build` or changing CUDA wheels via
`uv sync` makes the record stale until you rebuild.

### 3.3 Run the test suite and drivers from a clone {#suite}

Activate the clone's venv (putting `lorrax` on `PATH`). On multi-node steps,
source `config/perlmutter/gpu_env.sh` beforehand so `SLURM_NETWORK=no_vni` is
exported before `srun`:

```bash
source .venv/bin/activate
source config/perlmutter/gpu_env.sh          # sets SLURM_NETWORK=no_vni for multi-node srun

# Run a calculation
srun --jobid=$JOBID -N 1 -n 4 --gpus-per-node=4 lorrax gw

# Run the 4-GPU end-to-end test suite (~5 min cold, 1 passed)
srun --jobid=$JOBID -N 1 -n 4 --gpus-per-node=4 .venv/bin/python -m pytest tests/hsuite -q -p no:cacheprovider
```

[Contributing](../contributing.md#the-test-suite) owns what the suite checks.

- Always use `--gpus-per-node=4` (never `--gpus-per-task=1`;
  [why](../environment/machines/perlmutter.md#required-gpu-task-geometry)).
- `lorrax` (`runtime.launch_env`) handles line-buffered output, 1-GPU-per-rank
  binding, physical-core thread affinity, `MPICH_GPU_SUPPORT_ENABLED=0`,
  `CUDA_CACHE_PATH`, and the multi-node `libcudart.so` shim automatically.
- Multi-node runs use the same command shape (e.g., `-N 4 -n 16
  --gpus-per-node=4 lorrax gw`) with `SLURM_NETWORK=no_vni` set before `srun`
  ([why](../environment/machines/perlmutter.md#network-transport-at-startup)).
- Run `lorrax qe2wfn`, `lorrax doctor`, and `lorrax migrate` on login nodes;
  never run GW/BSE/preprocessing compute drivers on a login node.
