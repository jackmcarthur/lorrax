# Installation

Python environment, native FFI libraries, and verified setup routes for Perlmutter, Frontier, Frontera, and local machines.
{: .page-summary }

Every LORRAX installation needs three pieces — even on a single GPU or CPU rank: a Python 3.12 environment on the JAX 0.12 series (or validated JAX 0.9.1 on AMD ROCm), a pair of native FFI libraries built from `src/ffi/cpp/`, and a launcher that binds one MPI rank per device.

## Requirements {: #requirements }

### Base requirements {: #req-base }

| Component | Requirement | Role |
|---|---|---|
| Python | ≥ 3.12 | Runtime (`uv` installs managed 3.12) |
| JAX, jaxlib | `>= 0.12.0, < 0.13.0` (AMD ROCm also accepts `0.9.1`) | Array execution; any other version stops with an error at startup |
| Python packages | `h5py >= 3.14`, `numpy >= 2.3.1`, `scipy >= 1.16`, `matplotlib`, `xmlschema`, `xsdata` | File I/O, QE XML parsing, and plotting (pinned in `pyproject.toml` / `uv.lock`) |
| MPI | Site MPI | Inter-rank communication; both FFI legs link the same `libmpi` |
| HDF5 | Parallel HDF5 ≥ 1.12 (`HDF5_IS_PARALLEL`) | Collective I/O in both FFI legs (PyPI `h5py` uses its own serial HDF5) |
| Host FFI leg | `liblorrax_ffi_host.so` ([below](#ffi)) | Required for every CPU and GPU run |
| `jax_xc` | Patched `0.0.11` from `config/xc/` | Optional; needed only for [`nscf`](../drivers/nscf/index.md) and `psp.run_dense_h` |

Workspace packages under `services/` (`distrib_la`, `lxkit`, `minimax`, `symmetry_maps`, `vcoul`, `wfn_loader`, `zeta_loader`) install automatically with `uv sync`.

### GPU requirements {: #req-gpu }

- **NVIDIA (CUDA):** GPU architecture `sm_80` (A100) or newer, `cuda13` extra (driver ≥ 580; or `cuda12`), and `liblorrax_ffi.so` built with `nvcc`, cuBLAS, cuFFT, NVRTC, NCCL, `nvidia-mathdx==25.6.0` (k-axis convolutions), **cuSOLVERMp ≥ 0.9.1** (`nvidia-cusolvermp-cu13==0.9.1.9318.post1`), and **cuBLASMp ≥ 0.10.0** (`nvidia-cublasmp-cu13==0.10.0.3695`). Older cuSOLVERMp releases (0.6.x / 0.8.x) fail with `syevd status=7` or silent large-$N$ eigenvector/LU errors on 2D grids. Single-device solves use jaxlib's cuSOLVER.
- **AMD (Frontier ROCm):** Validated JAX 0.9.1 + `rocm-sdk 7.14.1` wheels and `liblorrax_ffi_rocm.so` (HIP, rocBLAS, rocSOLVER, RCCL, rocFFT). ELPA supplies distributed eigensolves ([Frontier](#frontier)).

### CPU requirements {: #req-cpu }

CPU runs load the host leg only. Lattice FFTs bind any FFTW3-ABI library at runtime (`FFTW`, `cray-fftw`, MKL FFTW3, or AOCL). Distributed eigensolves and LU use ScaLAPACK + BLACS + CBLAS from Cray LibSci, Intel MKL (`mkl_scalapack_lp64` + the matching `mkl_blacs_<mpi>_lp64`), netlib ScaLAPACK + OpenBLAS/BLIS, or AMD AOCL. Cholesky factorization is built into LORRAX on both CPU and GPU.

## The native FFI pair {: #ffi }

| Leg | Library | Contents |
|---|---|---|
| Host | `liblorrax_ffi_host.so` | ScaLAPACK, CBLAS GEMM, FFTW3-ABI FFT, parallel HDF5 (CUDA-free) |
| CUDA | `liblorrax_ffi.so` | cuSOLVERMp, cuBLASMp, cuBLAS, cuSOLVER, cuFFT, NCCL, NVRTC mathdx k-convolutions, parallel HDF5 |
| ROCm | `liblorrax_ffi_rocm.so` | HIP, rocBLAS, rocSOLVER, ELPA, ROCm FFT kernels, parallel HDF5 |

CPU runs load the host leg; GPU runs load both the host leg and the matching device leg. Each build writes a dependency closure manifest (`<leg>.closure.json`), checked at every startup so mismatched libraries fail immediately instead of corrupting collectives. `scripts/verify_ffi_build.sh` is the acceptance test (skipped runtime gates on a login node do not certify a GPU build). Private builds print `LEGACY-UNSEALED` with their hash while still enforcing the closure; published modules bundle a sealed pair.

## Routes by machine {: #routes }

| Machine | Route | Directory |
|---|---|---|
| NERSC Perlmutter (A100) | `install_deps.sh` builds a node-local runtime image restored per job | `config/perlmutter/` |
| OLCF Frontier (MI250X, ROCm) | Validated JAX 0.9.1 + `rocm-sdk 7.14.1` venv and bare-metal host/ROCm FFI pair | `config/frontier/` |
| TACC Frontera (Cascade Lake CPU) | Host leg only, launched inside apptainer `py312.sif` | `config/frontera/` |
| Single Ubuntu / WSL2 NVIDIA box | Pip wheels + distro OpenMPI/ScaLAPACK + source parallel HDF5 (driver ≥ 580) | `config/local/` |
| Other clusters | Adapt the Perlmutter or local scripts to site MPI/HDF5/ScaLAPACK ([Porting](#porting)) | `src/ffi/cpp/` |

### Perlmutter (NERSC) {: #perlmutter }

Three steps — build once on a login node, precompile/verify once on a GPU node, then launch every run through `lorrax-run`:
{: #perlmutter-script }

```bash
# 1. Login node (1.5–3 min, no allocation); see config/perlmutter/install_deps.sh
curl -fsSLO https://raw.githubusercontent.com/jackmcarthur/lorrax/main/config/perlmutter/install_deps.sh
bash install_deps.sh $SCRATCH/lorrax

# 2. Once per install, on one GPU node (~6 min)
salloc -N 1 -C gpu -G 4 -q interactive -t 0:30:00 -A <project>_g $SCRATCH/lorrax/bin/lorrax-postinstall

# 3. Every run (always --gpus-per-node=4 + lorrax-run on Perlmutter)
source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m gw.gw_jax -i lorrax.toml
```

Step 1 prints the exact `salloc` line for step 2 with your `_g` project account. Step 2 prints `INSTALL VERIFIED` (until then, GPU runs warn `INSTALL NOT VERIFIED`). Inspect the full installer at [`config/perlmutter/install_deps.sh`](https://github.com/jackmcarthur/lorrax/blob/main/config/perlmutter/install_deps.sh).

#### Why a runtime image {: #perlmutter-image }

A cold LORRAX process opens ~10⁴ Python, CUDA, and mathdx header files. On Perlmutter compute nodes, file opens on `$HOME`, CFS, and `/global/common` round-trip over DVS (hidden on login nodes, where every filesystem opens in ~0.07 ms):

| Filesystem (from compute node) | Median `open()` |
|---|---:|
| `$HOME` | 10.6 ms |
| CFS (`/global/cfs`) | 9.6 ms |
| `/global/common` (DVS) | 3.5 ms |
| Lustre `$SCRATCH` | 0.24 ms |
| Node-local `/tmp` | 0.005 ms |

`install_deps.sh` builds Python 3.12, the CUDA 13 venv, both FFI legs, and precompiled `.pyc` bytecode at `/tmp/lorrax-$USER`, then packs them into a single ~2.6 GB `tar.zst` archive under `PREFIX/images/`. Every job restores that archive once per node in ~7 s and runs from `/tmp`. Across all four Perlmutter filesystems, a cold 4-GPU `tests/hsuite` run takes the same **302–330 s** with the runtime image (about 302 s with Triton GEMM disabled on A100), versus >600 s in-place on CFS (where Python imports alone take ~238 s).

#### Options and `lorrax-run` {: #perlmutter-options }

```text
bash install_deps.sh [PREFIX] [--ref REF] [--with-xc] [--node-dir DIR]
                     [--rebuild] [--in-place] [--no-ffi] [--no-space-check]
```

| Option | Effect |
|---|---|
| `PREFIX` | Install directory (default `$SCRATCH/lorrax`; holds ~2.6 GB archive on any filesystem) |
| `--ref REF` | Git branch, tag, or commit (default `main`; inside a checkout, builds its `HEAD`) |
| `--with-xc` | Also install patched `jax_xc 0.0.11` (needed only for `psp.run_nscf`) |
| `--node-dir DIR` | Node-local build/restore path (default `/tmp/lorrax-$USER`; needs ~7 GB to build) |
| `--rebuild` | Force rebuilding the image even if `PREFIX` already has this revision |
| `--in-place` | Developer layout (~5 GB clone + venv run via `select_gpu.sh`; fast only on `$SCRATCH`) |
| `--no-ffi`, `--no-space-check` | Skip FFI compilation; skip upfront free-space/quota check |

<span id="lorrax-run"></span>What `lorrax-run <command>` handles on each node:

- **One restore per node:** The first rank unpacks the archive under a lock (~9.2 GB peak in `/tmp`, 5.1 GB resident in tmpfs RAM) and removes stale images; other ranks and later jobs reuse it. Falls back to `/dev/shm`, `$TMPDIR`, or a shared copy in `PREFIX` if `/tmp` is tight.
- **GPU and CPU binding:** Wraps `select_gpu.sh` to assign one GPU per rank, pin one hardware thread per physical core, and set `OMP_NUM_THREADS = cores - 2` with `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` (an exported `OMP_NUM_THREADS` is kept). Pass `lorrax-run --all-gpus` for a single process using all 4 GPUs.
- **Immutability:** Edits under `/tmp/lorrax-$USER` vanish on the next restore; develop in an `--in-place` install or git clone. Keep `$HOME` directories out of the front of `PATH` (failed lookups on compute nodes cost milliseconds), and if `$SCRATCH` quota is full set `UV_CACHE_DIR` (needs 4.5 GB when empty) to another fast filesystem.

#### `lorrax-postinstall` and the self-check {: #self-check }

Running `lorrax-postinstall` inside a GPU allocation builds the NVRTC kernel store (389 cubins, ~3.1 GB, ~4 min; reused across reinstalls) and runs `scripts/perf_check.py` on four ranks against A100 references:

| Component | Fails when | Fix |
|---|---|---|
| Filesystem | Median `open()` ≥ 1.0 ms, slow tree walk, slow `LD_LIBRARY_PATH`, or missing `.pyc` | Use `lorrax-run`, free `/tmp`, or reinstall |
| Caches | Slow/unwritable compile or kernel cache, or <10 NVRTC images | Export `LORRAX_CACHE_ROOT=<fast fs>` and rerun `lorrax-postinstall` |
| Kernels | CUDA leg missing arch code, or `CUDA_FORCE_PTX_JIT`/`JAX_DISABLE_JIT` set | Rebuild or unset the debug variable |
| Binding | Ranks share CPUs or thread team exceeds physical cores | Launch via `lorrax-run` / `select_gpu.sh`; leave `OMP_NUM_THREADS` unset |
| Libraries | Native leg fails to load, closure mismatch, or duplicate CUDA library | Rebuild or clear `LD_LIBRARY_PATH` |
| Benchmark | Cold compile, GEMM, FFT >15% slow, or NVRTC build >2.5× slow | Apply the fixes above |

Rerun the check manually after any module or launch change (exits 0 = pass, 1 = fail, 2 = check error, 3 = login node static-only):

```bash
source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax-run bash -c 'exec python $LORRAX_ROOT/scripts/perf_check.py'
```

Compiled XLA programs, NVRTC images, and CUDA JIT caches go under `LORRAX_CACHE_ROOT` (default `$SCRATCH/.cache/lorrax`, else `${XDG_CACHE_HOME:-~/.cache}/lorrax`); keep them off `$HOME` and `/global/common`.

#### Site pins and non-obvious settings {: #perlmutter-settings }

Perlmutter pins are centralized in `config/perlmutter/ffi_mpi.sh` and `uv.lock`:

| Layer | Pinned versions |
|---|---|
| Site modules (`ffi_mpi.sh`) | `gcc-native/14` (plain `gcc`/`g++`, no Cray wrappers), `cray-mpich/9.0.1` (`libmpi_gnu_123.so.12`), `cray-libsci/25.09.0` (`_mp`), `cray-hdf5-parallel/1.14.3.7`, `cray-fftw`, NCCL plugin `/global/common/software/nersc9/nccl/2.29.2-cu13/plugin/lib/libnccl-net.so`, `cmake` ≥ 3.23, `/usr/bin/{ninja,ccache}` |
| Python wheels (`uv.lock`) | JAX/jaxlib/CUDA 13 plugin `0.12.0.1`, `nvidia-cuda-runtime` 13.4, `nvidia-cublas` 13.8, `nvidia-cufft` 12.4, `nvidia-cusolver` 12.3, `nvidia-nccl-cu13` 2.32.3, `nvidia-cusolvermp-cu13==0.9.1.9318.post1`, `nvidia-cublasmp-cu13==0.10.0.3695`, `nvidia-mathdx==25.6.0`, serial `h5py` 3.16 |

Not used on Perlmutter: the `cudatoolkit` module (loads an older HPC SDK cuSOLVERMp 0.8), Cray compiler wrappers (silently link `libmpi_gtl_cuda` or site-default LibSci against MPICH 9.1.0), site Python/conda, CUDA-aware MPI/GTL, `mpi4py`/`mpi4jax`, and ELPA.

Key launch and build settings applied automatically by `lorrax-env.sh`, `lorrax-run`, and `config/perlmutter/site.toml`:

- **`--gpus-per-node=4` + `select_gpu.sh` (do not use per-task GPU isolation):** On Perlmutter CUDA, isolating one GPU per task via Slurm breaks intra-node NCCL collectives with `invalid device ordinal`; let `lorrax-run` / `select_gpu.sh` bind each rank instead.
- **`MPICH_GPU_SUPPORT_ENABLED=0` and `SLURM_NETWORK=no_vni`:** Prevents Cray GTL aborts in `MPI_Init` and `ENOSPC` errors when MPI-IO and NCCL initialize over Slingshot.
- **`libcudart.so` symlink + Slingshot OFI tuning:** `lorrax-run` links the wheel's `libcudart.so` first on `LD_LIBRARY_PATH` so libfabric does not pull a second CUDA runtime. `site.toml` sets `NCCL_NET="AWS Libfabric"`, `NCCL_NET_GDR_LEVEL=PHB`, `NCCL_SOCKET_IFNAME=hsn`, `FI_CXI_DISABLE_HOST_REGISTER=1`, `FI_CXI_RDZV_THRESHOLD=0` (avoids cross-node send/recv deadlocks), and `FI_MR_CACHE_MONITOR=kdreg2` (avoids registration deadlocks inside cuSOLVERMp).
- **Build & XLA flags:** `LORRAX_FFI_HAVE_CAL=OFF`, `CMAKE_CUDA_ARCHITECTURES=80`, `-march=znver3`. At runtime, LORRAX adds `--xla_gpu_autotune_level=0`, `--xla_gpu_enable_triton_gemm=false` (without it, XLA lowers float64 dots to an untuned Triton GEMM ~5× slower on A100), and disables XLA rematerialization. Do not override XLA allocator or memory-fraction variables manually.
- **Multi-process CPU runs:** Also source `config/perlmutter/cpu_mpi_env.sh` (uses MPIwrapper built once on a CPU node via `config/perlmutter/build_mpiwrapper.sh`, plus `LD_PRELOAD=/opt/cray/pe/lib64/libpmi.so.0` and `MPICH_ASYNC_PROGRESS=1`).

#### Published module {: #perlmutter-module }

```bash
module use <prefix>/modulefiles && module load lorrax
srun -N 1 -n 4 --gpus-per-node=4 $LORRAX_ROOT/src/ffi/cpp/select_gpu.sh python -u -m gw.gw_jax -i lorrax.toml
```

Because the module runs directly from `/global/common`, cold runs are 2.2–2.6× slower than an `install_deps.sh` runtime image. Prefer `install_deps.sh`. Do not mix a separate checkout into `PYTHONPATH` when using a sealed module.

### Frontier (OLCF) {: #frontier }

Frontier (AMD MI250X, 8 GCDs/node) uses a validated **JAX 0.9.1 + `rocm-sdk 7.14.1`** environment and a bare-metal host/ROCm FFI pair (no CUDA extra, no `uv sync`, no container, no runtime ROCm toolkit module). For a fresh Python 3.12 venv (`rocm[libraries,device-gfx90a]==7.14.1`, `jax_rocm7_{plugin,pjrt}==0.9.1+rocm7.14.1`, `jax==0.9.1`, `jaxlib==0.9.1`, standard PyPI `h5py`), follow the [pinned Frontier recipe](https://github.com/jackmcarthur/lorrax/blob/main/docs/installation/frontier.md#fresh-python-installation) and export `PIP_CONSTRAINT=config/frontier/constraints.txt` before any later `pip install`.

Build and verify inside a checkout (run `build_openblas_seq.sh` once per user; OpenBLAS under `$HOME/software/openblas_seq/install` and content-keyed ELPA builds under `$HOME/software/elpa_builds` are shared across checkouts):

```bash
source config/frontier/gpu_env.sh                # selects LORRAX_OLCF_VENV, VIRTUAL_ENV, or ~/envs/lx-jax091-rocm7141
bash config/frontier/build_openblas_seq.sh       # first install only
bash config/frontier/build_ffi_host.sh
bash config/frontier/build_ffi_rocm.sh           # builds or reuses content-keyed ELPA
bash config/frontier/verify.sh                   # inside an allocation with >= 4 free GCDs
```

Launch inside an allocation (unlike Perlmutter CUDA, Frontier ROCm uses Slurm's `per_task:1` GPU binding with **no** `--gpu-bind=closest`, **no** `lorrax-run`, and **no** NVIDIA `select_gpu.sh` — 4 GCDs form a 2×2 mesh on 1 node, or 16 GCDs form a 4×4 mesh on 2 full nodes with `-N 2 -n 16 --gpus-per-node=8 --gpu-bind=per_task:1`):

```bash
source config/frontier/gpu_env.sh
srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-node=4 --gpu-bind=per_task:1 \
  python -u -m gw.gw_jax -i /path/to/run/lorrax.toml
```

`gpu_env.sh` and `config/frontier/site.toml` configure RCCL/OFI and `$SCRATCH` automatically. Inspect closures with `python -m lxkit.closure verify <leg.so>`; see [`docs/installation/frontier.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/installation/frontier.md) for full pins and reuse rules.

### Frontera (TACC) {: #frontera }

Frontera runs the CPU host leg only (its RTX 5000 GPUs are `sm_75`, below `sm_80`), inside apptainer `py312.sif` (host glibc is 2.17) using MPItrampoline + patched MPIwrapper:

| Artifact | Command | Runs on |
|---|---|---|
| Host leg | `LORRAX_HOST_SCALAPACK=1 config/frontera/build_ffi_host.sh` | Login node |
| MPIwrapper | `config/frontera/build_mpiwrapper.sh --fresh` | Login node |
| `mpi4py` + parallel `h5py` overlay | `config/frontera/build_mpi_overlay.sh fetch`, then `build` | Login node, then compute node in image |
| Staged PMI2 library | `config/frontera/stage_host_pmi.sh` | Login node |
| Node-local runtime bundle | `config/frontera/build_cpu_runtime_bundle.sh` | Inside image |
| Batch launch | `config/frontera/templates/gw_dev.sbatch` | Batch job (`LORRAX_ROOT`, `LORRAX_RUN_DIR`, `LORRAX_INPUT`) |

Edit the template's `#SBATCH` header before submitting.

### Local Ubuntu / WSL2 and other clusters {: #other }

**Single Ubuntu 22.04/24.04 or WSL2 machine (NVIDIA driver ≥ 580, ~15 GB free):** `config/local/` installs JAX 0.12.0.1 + CUDA 13 wheels (including `nvcc`), builds parallel HDF5 1.14.6 once (set `LORRAX_LOCAL_PHDF5` to reuse an existing one), and compiles both FFI legs:

```bash
sudo apt-get install -y build-essential gfortran git curl pkg-config python3.12-venv \
  libopenmpi-dev libscalapack-openmpi-dev libopenblas-dev
git clone --filter=blob:none https://github.com/jackmcarthur/lorrax && cd lorrax
bash config/local/setup_env.sh
bash config/local/build_ffi.sh && bash config/local/build_ffi_host.sh
bash config/local/launch.sh -n 1 python -u -m gw.gw_jax -i lorrax.toml
```

(Pass `-n 4` on a 4-GPU workstation. `mpirun` may print an exit-status warning because drivers finish with `os._exit` after writing outputs — verify the closing `COMPLETED` line in the `.out` report.)

#### Porting to another cluster {: #porting }

Run `uv sync --extra cuda13` (or `--extra cuda12`, or plain `uv sync` for CPU-only), then copy `config/perlmutter/` (or `config/local/` on non-Cray Linux) and replace:

| Perlmutter piece | Replace with |
|---|---|
| `ffi_mpi.sh` | Site MPI, ScaLAPACK (`LORRAX_SCALAPACK_LIBRARIES`), and parallel HDF5 ≥ 1.12 built against the **same** MPI |
| `ffi_site.cmake` | Site `gcc`/`g++` paths, `CMAKE_CUDA_ARCHITECTURES`, and CPU `-march` |
| `site.toml` / `gpu_env.sh` | Site NCCL OFI plugin and Slurm/network flags (not needed on 1 node) |
| Node-local image root | Fast local disk/tmpfs with ~10 GB free (`--node-dir`), or `--in-place` on the fastest shared filesystem |

Always build through CMake so `<leg>.closure.json` is generated and `scripts/verify_ffi_build.sh` runs. Point custom library paths with [`LORRAX_FFI_SO` / `LORRAX_FFI_HOST_SO`](environment.md#ffi), place `LORRAX_CACHE_ROOT` on the fastest shared filesystem, and run `scripts/perf_check.py` on a compute node.

## Checking an installation {: #check }

Run the bundled magnetic H₂⁻ end-to-end suite (`tests/hsuite`, ~8 min cold / ~2.5 min warm on 4 A100s; ends `1 passed`):

```bash
source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax-run bash -c \
  'cd $LORRAX_ROOT && exec python -m pytest tests/hsuite -q -p no:cacheprovider'
```

Use `python -m tests.hsuite.chain --out <dir>` to run outside pytest and inspect all generated inputs and reports in `<dir>/run/`.

## Sizing a job {: #sizing }

Device-count rules, per-GPU memory budgets, and reference Perlmutter runs are on [Running on clusters](clusters.md).

## Startup errors {: #refusals }

!!! warning "Common startup errors"
    - **`Could not locate liblorrax_ffi_host.so` / `liblorrax_ffi.so`:** Required native leg is missing. Build the leg or source the site environment.
    - **`HANDLER ABI MISMATCH`:** Python source and native library disagree on the FFI ABI. Rebuild both legs from the same checkout.
    - **Partial or mixed sealed bundle:** Only one leg of a sealed pair is overridden, or legs come from different bundles. Unset both `LORRAX_FFI*_SO` variables or pin both legs from the same bundle.
    - **Native dependency closure mismatch:** The process mapped a different MPI, HDF5, or CUDA library than recorded in `.closure.json`. Remove conflicting `LD_PRELOAD` / `LD_LIBRARY_PATH` entries or rebuild the leg.
    - **Unsupported JAX version:** JAX/jaxlib is outside `0.12.x` (or outside `0.12.x` and `0.9.1` on AMD ROCm). Install the locked version.
    - **Missing `nvidia-mathdx` headers:** CUDA run without `nvidia-mathdx`. Run `uv sync --extra cuda13` (or `cuda12`).
