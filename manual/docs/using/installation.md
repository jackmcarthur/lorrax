# Installation

Python environment, native FFI libraries, and verified setup routes for Perlmutter, Frontier, Frontera, and local machines.
{: .page-summary }

A LORRAX installation has three parts: a Python 3.12 environment on the JAX 0.12 series (or validated JAX 0.9.1 on AMD ROCm), a pair of native FFI libraries built from `src/ffi/cpp/`, and a job launch that places one MPI rank on each device (`lorrax` handles per-rank GPU and core binding automatically). All three are required at every process count, one process included.

## Requirements {: #requirements }

### Base requirements {: #req-base }

| Component | Requirement | Role |
|---|---|---|
| Python | ≥ 3.12 | Runtime (`uv` installs managed 3.12) |
| JAX, jaxlib | `>= 0.12.0, < 0.13.0` (AMD ROCm also accepts `0.9.1`) | Array execution; any other version stops with an error at startup |
| Python packages | `h5py >= 3.14`, `numpy >= 2.3.1`, `scipy >= 1.16`, `matplotlib`, `xmlschema`, `xsdata` | File I/O, QE XML parsing, and plotting (pinned in `pyproject.toml` and `uv.lock`) |
| MPI | Site MPI | Inter-rank communication; both FFI legs link the same `libmpi` |
| HDF5 | Parallel HDF5 ≥ 1.12 (`HDF5_IS_PARALLEL`) | Collective I/O in both FFI legs (PyPI `h5py` uses its own serial HDF5) |
| Host FFI leg | `liblorrax_ffi_host.so` ([below](#ffi)) | Required for every CPU and GPU run |
| `jax_xc` | Patched `0.0.11` from `config/xc/` | Optional; needed only for [`nscf`](../drivers/nscf/index.md) and `psp.run_dense_h` |

LORRAX's workspace packages under `services/` install automatically with `uv sync`.

### GPU requirements {: #req-gpu }

NVIDIA GPU runs require an A100 (`sm_80`) or newer GPU, the `cuda13` extra with driver ≥ 580 or the `cuda12` extra, and the complete CUDA leg `liblorrax_ffi.so` compiled with `nvcc`, cuBLAS, cuFFT, NVRTC, NCCL, and `nvidia-mathdx==25.6.0` for $\bk$-axis convolutions. Distributed eigensolves and LU factorizations require **cuSOLVERMp ≥ 0.9.1** and **cuBLASMp ≥ 0.10.0**, pinned in `uv.lock`, whereas single-device solves use jaxlib's cuSOLVER. Older cuSOLVERMp releases such as 0.6.x and 0.8.x fail on 2D grids with `syevd status=7` or silent large-$N$ eigenvector and LU errors.

AMD GPU runs on Frontier use the validated JAX 0.9.1 and `rocm-sdk 7.14.1` wheels together with `liblorrax_ffi_rocm.so`, built against HIP, rocBLAS, rocSOLVER, RCCL, and rocFFT, with ELPA supplying the distributed eigensolves ([Frontier](#frontier)).

### CPU requirements {: #req-cpu }

CPU runs load the host leg alone. Lattice FFTs bind any FFTW3-ABI library at runtime—including FFTW, `cray-fftw`, MKL's FFTW3 interface, or AMD AOCL—without linking it statically into the host leg. Distributed eigensolves and LU use ScaLAPACK, BLACS, and CBLAS from Cray LibSci, Intel MKL (`mkl_scalapack_lp64` paired with the matching `mkl_blacs_<mpi>_lp64`), netlib ScaLAPACK with OpenBLAS or BLIS, or AMD AOCL. Cholesky factorization is built into LORRAX on both CPU and GPU.

## The native FFI pair {: #ffi }

| Leg | Library | Contents |
|---|---|---|
| Host | `liblorrax_ffi_host.so` | ScaLAPACK, CBLAS GEMM, FFTW3-ABI FFT, parallel HDF5 (CUDA-free) |
| CUDA | `liblorrax_ffi.so` | cuSOLVERMp, cuBLASMp, cuBLAS, cuSOLVER, cuFFT, NCCL, NVRTC mathdx k-convolutions, parallel HDF5 |
| ROCm | `liblorrax_ffi_rocm.so` | HIP, rocBLAS, rocSOLVER, ELPA, ROCm FFT kernels, parallel HDF5 |

A CPU run loads the host leg alone, whereas a GPU run loads both the host leg and its matching device leg into the same process. Each build writes a dependency closure manifest (`<leg>.closure.json`) that startup verifies so mismatched libraries stop the run immediately instead of corrupting collectives. The acceptance test is `scripts/verify_ffi_build.sh`, and skipped runtime checks on a login node do not certify a GPU build. Private checkout builds print `LEGACY-UNSEALED` with their hash while still enforcing the closure; published modules bundle a sealed pair.

## Routes by machine {: #routes }

| Machine | Route | Directory |
|---|---|---|
| NERSC Perlmutter (A100) | Shared `module load lorrax` or `install_deps.sh` runtime image, launched via `srun ... lorrax` | `config/perlmutter/` |
| OLCF Frontier (MI250X, ROCm) | Validated JAX 0.9.1 + `rocm-sdk 7.14.1` venv and bare-metal host/ROCm FFI pair | `config/frontier/` |
| TACC Frontera (Cascade Lake CPU) | Host leg only, launched inside apptainer `py312.sif` | `config/frontera/` |
| Single Ubuntu / WSL2 NVIDIA box | Pip wheels + distro OpenMPI/ScaLAPACK + source parallel HDF5 (driver ≥ 580) | `config/local/` |
| Other clusters | Adapt the Perlmutter or local scripts to site MPI, HDF5, and ScaLAPACK ([Porting](#porting)) | `src/ffi/cpp/` |

### Perlmutter (NERSC) {: #perlmutter }

<span id="perlmutter-module"></span>**Group members (shared module).** If your project provides a shared LORRAX module, no build and no `lorrax-postinstall` are needed once the module has been verified once—every user shares its node-local runtime image, prebuilt NVRTC cubin store, and verification stamp under `$LORRAX_PREFIX`:

```bash
module load lorrax
lorrax qe2wfn                                    # login node (auto-detects *.save/ -> WFN.h5; also: lorrax doctor, lorrax migrate)
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw       # compute node (always --gpus-per-node=4 on Perlmutter)
```

<span id="perlmutter-script"></span>**Installing yourself.** Build once on a login node, precompile and verify once on a GPU node, then source `lorrax-env.sh` before `srun`:

```bash
# 1. Login node (1.5–3 min, no allocation)
curl -fsSLO https://raw.githubusercontent.com/jackmcarthur/lorrax/main/config/perlmutter/install_deps.sh
bash install_deps.sh $SCRATCH/lorrax

# 2. Once per install, on one GPU node (~6 min)
salloc -N 1 -C gpu -G 4 -q interactive -t 0:30:00 -A <project>_g $SCRATCH/lorrax/bin/lorrax-postinstall

# 3. Every run (always --gpus-per-node=4 on Perlmutter)
source $SCRATCH/lorrax/lorrax-env.sh
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

Step 1 prints the exact `salloc` command for step 2 with your `_g` project account filled in. Step 2 prints `INSTALL VERIFIED`; until you run it, GPU jobs warn `INSTALL NOT VERIFIED`. You can inspect the full installer script at [`config/perlmutter/install_deps.sh`](https://github.com/jackmcarthur/lorrax/blob/main/config/perlmutter/install_deps.sh).

<span id="perlmutter-image"></span>**Why Perlmutter uses a runtime image.** On Perlmutter's compute nodes, opening a file on `/global/common`, `$HOME`, or CFS is a synchronous round trip to a DVS server. A cold LORRAX process opens roughly $10^4$ installed Python, CUDA, and mathdx header files. Login nodes read every filesystem at about 0.07 ms per file, so this overhead is invisible until you run on a compute node:

| Filesystem (from a compute node) | Median `open()` |
|---|---:|
| `$HOME` | 10.6 ms |
| CFS (`/global/cfs`) | 9.6 ms |
| `/global/common` (DVS) | 3.5 ms |
| Lustre `$SCRATCH` | 0.24 ms |
| Node-local `/tmp` | 0.005 ms |

To avoid DVS latency, `install_deps.sh` builds Python 3.12, the CUDA 13 environment, both FFI legs, and precompiled `.pyc` bytecode at `/tmp/lorrax-$USER`, then packs them into a single ~2.6 GB `tar.zst` archive under `PREFIX/images/`. Every job unpacks that archive once per node in about 7 s and runs locally from `/tmp`. Across all four Perlmutter filesystems, a cold 4-GPU `tests/hsuite` run takes the same **302–330 s** with the runtime image (about 302 s with Triton GEMM disabled on A100), compared with more than 600 s in place on CFS, where Python imports alone take roughly 238 s.

<span id="perlmutter-options"></span>**Installer options and `lorrax`.** The installer accepts the following flags:

```text
bash install_deps.sh [PREFIX] [--ref REF] [--with-xc] [--node-dir DIR]
                     [--rebuild] [--in-place] [--no-ffi] [--no-space-check]
```

| Option | Effect |
|---|---|
| `PREFIX` | Install directory (default `$SCRATCH/lorrax`); holds one ~2.6 GB archive on any filesystem |
| `--ref REF` | Git branch, tag, or commit (default `main`; inside a checkout, builds its `HEAD`) |
| `--with-xc` | Also install patched `jax_xc 0.0.11`, needed only for `psp.run_nscf` |
| `--node-dir DIR` | Node-local build and restore path (default `/tmp/lorrax-$USER`; needs ~7 GB to build) |
| `--rebuild` | Force rebuilding the image even if `PREFIX` already holds this revision |
| `--in-place` | Developer layout (~5 GB clone and venv; fast only on `$SCRATCH`) |
| `--no-ffi`, `--no-space-check` | Skip FFI compilation, or skip the upfront free-space and quota check |

<span id="lorrax-run"></span>When a compute step runs `lorrax <subcommand>`, the first rank on each node unpacks the archive under a file lock (~9.2 GB peak in `/tmp`, 5.1 GB resident in tmpfs RAM) and removes stale images; other ranks and later jobs reuse the unpacked tree. If `/tmp` is short on space, `lorrax` falls back to `/dev/shm`, `$TMPDIR`, or a shared copy under `PREFIX`.

Inside each rank, `lorrax` automatically enables line-buffered output, binds one GPU per rank from `--gpus-per-node=4`, restricts CPU affinity to one hardware thread per physical core, sets `OMP_NUM_THREADS` to cores minus 2 (keeping any value you exported beforehand) with `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, sets `MPICH_GPU_SUPPORT_ENABLED=0` and `CUDA_CACHE_PATH`, and links the node-local `libcudart.so` shim for multi-node runs. You never need a rank wrapper script; only `SLURM_NETWORK=no_vni` (exported automatically by `module load lorrax` or `lorrax-env.sh`) is required before multi-node `srun`.

Treat the unpacked runtime image as read-only: edits under `/tmp/lorrax-$USER` vanish on the next restore, so develop in an `--in-place` install or a git clone instead. Keep `$HOME` directories out of the front of `PATH` because missed lookups on compute nodes cost milliseconds, and set `UV_CACHE_DIR` (which needs 4.5 GB when empty) to another fast filesystem if your `$SCRATCH` quota is tight.

<span id="self-check"></span>**Post-install verification and caches.** Running `lorrax-postinstall` inside a GPU allocation builds the NVRTC kernel store (389 cubins, ~3.1 GB, about 4 min, reused across reinstalls) and runs `scripts/perf_check.py` on four ranks against measured A100 references:

| Component | Fails when | Fix |
|---|---|---|
| Filesystem | Median `open()` ≥ 1.0 ms, slow tree walk, slow `LD_LIBRARY_PATH`, or missing `.pyc` | Run through the runtime-image `lorrax`, free `/tmp`, or reinstall |
| Caches | Slow or unwritable compile or kernel cache, or fewer than 10 NVRTC images | Export `LORRAX_CACHE_ROOT=<fast fs>` and rerun `lorrax-postinstall` |
| Kernels | CUDA leg missing arch code, or `CUDA_FORCE_PTX_JIT` / `JAX_DISABLE_JIT` set | Rebuild or unset the debug variable |
| Binding | Ranks share CPUs or thread team exceeds physical cores | Launch via `lorrax` and leave `OMP_NUM_THREADS` unset |
| Libraries | Native leg fails to load, closure mismatch, or duplicate CUDA library | Rebuild or clear `LD_LIBRARY_PATH` |
| Benchmark | Cold compile, GEMM, or FFT >15% slow, or NVRTC build >2.5× slow | Apply the fixes above |

Rerun `lorrax-postinstall` after any module or launch change—it skips the cubin store once complete and reruns the 4-rank self-check. It exits 0 on pass, 1 on failure, 2 on check error, and 3 outside a GPU allocation.

Compiled XLA programs, NVRTC images, and CUDA JIT caches are stored under `LORRAX_CACHE_ROOT`, which defaults to `$SCRATCH/.cache/lorrax` or `${XDG_CACHE_HOME:-~/.cache}/lorrax` (shared modules read their prebuilt NVRTC cubin store and verification stamp from `$LORRAX_PREFIX`). Keep caches off `$HOME` and `/global/common`.

<span id="perlmutter-settings"></span>**Pinned modules and launch settings.** Perlmutter software versions are centralized in `config/perlmutter/ffi_mpi.sh` and `uv.lock`:

| Layer | Pinned versions |
|---|---|
| Site modules (`ffi_mpi.sh`) | `gcc-native/14` (plain `gcc`/`g++`, no Cray wrappers), `cray-mpich/9.0.1` (`libmpi_gnu_123.so.12`), `cray-libsci/25.09.0` (`_mp`), `cray-hdf5-parallel/1.14.3.7`, `cray-fftw`, NCCL plugin `/global/common/software/nersc9/nccl/2.29.2-cu13/plugin/lib/libnccl-net.so`, `cmake` ≥ 3.23, `/usr/bin/{ninja,ccache}` |
| Python wheels (`uv.lock`) | JAX, jaxlib, and CUDA 13 plugin `0.12.0.1`, `nvidia-cuda-runtime` 13.4, `nvidia-cublas` 13.8, `nvidia-cufft` 12.4, `nvidia-cusolver` 12.3, `nvidia-nccl-cu13` 2.32.3, `nvidia-cusolvermp-cu13==0.9.1.9318.post1`, `nvidia-cublasmp-cu13==0.10.0.3695`, `nvidia-mathdx==25.6.0`, serial `h5py` 3.16 |

The Perlmutter build deliberately avoids the `cudatoolkit` module, which pulls in an older HPC SDK cuSOLVERMp 0.8, and skips Cray compiler wrappers so they cannot link `libmpi_gtl_cuda` or a mismatched LibSci. It likewise does not use site Python or conda, CUDA-aware MPI/GTL, `mpi4py`/`mpi4jax`, or ELPA.

The key build and launch settings below are applied automatically by `lorrax`, `lorrax-env.sh` / `module load lorrax`, and `config/perlmutter/site.toml`:

| Setting | Why it is required |
|---|---|
| `--gpus-per-node=4` with `lorrax` | Per-task GPU isolation in Slurm (`--gpus-per-task=1`) breaks intra-node NCCL collectives on Perlmutter with `invalid device ordinal`; `lorrax` assigns one GPU per rank automatically |
| `MPICH_GPU_SUPPORT_ENABLED=0`, `SLURM_NETWORK=no_vni` | Prevents Cray GTL aborts in `MPI_Init` and `ENOSPC` errors when MPI-IO and NCCL start over Slingshot (`SLURM_NETWORK=no_vni` is exported before `srun` by `module load lorrax` or `lorrax-env.sh`) |
| Wheel `libcudart.so` symlink on `LD_LIBRARY_PATH` | Keeps libfabric from loading a second CUDA runtime under the unversioned `libcudart.so` name on multi-node runs |
| `NCCL_NET="AWS Libfabric"`, `NCCL_NET_GDR_LEVEL=PHB`, `NCCL_SOCKET_IFNAME=hsn`, `FI_CXI_DISABLE_HOST_REGISTER=1`, `FI_CXI_RDZV_THRESHOLD=0`, `FI_MR_CACHE_MONITOR=kdreg2` | Set by `site.toml` to avoid cross-node send/recv deadlocks and memory-registration deadlocks inside cuSOLVERMp |
| `LORRAX_FFI_HAVE_CAL=OFF`, `CMAKE_CUDA_ARCHITECTURES=80`, `-march=znver3` | Targets Perlmutter A100 GPUs and Milan CPUs directly; cuSOLVERMp uses NCCL without CAL |
| `--xla_gpu_autotune_level=0`, `--xla_gpu_enable_triton_gemm=false`, rematerialization off | Prevents XLA from lowering float64 dots to an untuned Triton GEMM (~5× slower on A100); do not override XLA allocator or memory-fraction variables manually |

Multi-process CPU runs on Perlmutter also source `config/perlmutter/cpu_mpi_env.sh`, which uses an MPIwrapper built once on a CPU node with `config/perlmutter/build_mpiwrapper.sh`, together with `LD_PRELOAD=/opt/cray/pe/lib64/libpmi.so.0` and `MPICH_ASYNC_PROGRESS=1`.

Maintainers publishing a shared group module wrap an `install_deps.sh` prefix with `config/perlmutter/module/install_image_module.sh <prefix> <modulefile.lua>` after verifying it with `lorrax-postinstall`. Do not mix a separate checkout into `PYTHONPATH` when using a shared module.

### Frontier (OLCF) {: #frontier }

Frontier nodes have eight AMD MI250X GCDs and run a validated **JAX 0.9.1 + `rocm-sdk 7.14.1`** environment with a bare-metal host and ROCm FFI pair—no CUDA extra, `uv sync`, container, or runtime ROCm toolkit module is needed. For a fresh Python 3.12 virtual environment with `rocm[libraries,device-gfx90a]==7.14.1`, `jax_rocm7_plugin` and `jax_rocm7_pjrt==0.9.1+rocm7.14.1`, `jax==0.9.1`, `jaxlib==0.9.1`, and standard PyPI `h5py`, follow the [pinned Frontier recipe](https://github.com/jackmcarthur/lorrax/blob/main/docs/installation/frontier.md#fresh-python-installation) and export `PIP_CONSTRAINT=config/frontier/constraints.txt` before any later `pip install`.

Build and certify both legs inside your checkout. Run `build_openblas_seq.sh` on your first installation only; its installation under `$HOME/software/openblas_seq/install` and the content-keyed ELPA builds under `$HOME/software/elpa_builds` are shared across checkouts:

```bash
source config/frontier/gpu_env.sh                # selects LORRAX_OLCF_VENV, VIRTUAL_ENV, or ~/envs/lx-jax091-rocm7141
bash config/frontier/build_openblas_seq.sh       # first install only
bash config/frontier/build_ffi_host.sh
bash config/frontier/build_ffi_rocm.sh           # builds or reuses content-keyed ELPA
bash config/frontier/verify.sh                   # inside an allocation with >= 4 free GCDs
```

Unlike Perlmutter CUDA, Frontier ROCm binds one GCD per MPI rank through Slurm's `--gpus-per-task=1` (do not pass `--gpu-bind=closest`). Four GCDs form a 2 × 2 mesh on one node; sixteen GCDs form a 4 × 4 mesh on two full nodes using `-N 2 -n 16 -c 7 --threads-per-core=1 --gpus-per-task=1`. Inside an allocation, launch a four-GCD run from your run directory as:

```bash
source config/frontier/gpu_env.sh
srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax gw
```

`gpu_env.sh` and `config/frontier/site.toml` configure RCCL, OFI, and `$SCRATCH` automatically. You can inspect closures with `python -m lxkit.closure verify <leg.so>`, and find full build pins and reuse rules in [`docs/installation/frontier.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/installation/frontier.md).

### Frontera (TACC) {: #frontera }

Frontera runs the CPU host leg only, because its RTX 5000 GPUs are `sm_75`, below the CUDA leg's `sm_80` floor. Because the host system runs glibc 2.17, JAX runs inside the apptainer image `py312.sif` using MPItrampoline and a patched MPIwrapper:

| Artifact | Command | Runs on |
|---|---|---|
| Host leg | `LORRAX_HOST_SCALAPACK=1 config/frontera/build_ffi_host.sh` | Login node |
| MPIwrapper | `config/frontera/build_mpiwrapper.sh --fresh` | Login node |
| `mpi4py` + parallel `h5py` overlay | `config/frontera/build_mpi_overlay.sh fetch`, then `build` | Login node, then compute node in image |
| Staged PMI2 library | `config/frontera/stage_host_pmi.sh` | Login node |
| Node-local runtime bundle | `config/frontera/build_cpu_runtime_bundle.sh` | Inside image |
| Batch launch | `config/frontera/templates/gw_dev.sbatch` | Batch job (`LORRAX_ROOT`, `LORRAX_RUN_DIR`, `LORRAX_INPUT`) |

Edit the `#SBATCH` header in `gw_dev.sbatch` for your account, node count, and wall time before submitting.

### Local workstations and porting {: #other }

On a single Ubuntu 22.04/24.04 or WSL2 workstation with an NVIDIA driver ≥ 580 and about 15 GB of free disk space, the scripts under `config/local/` install JAX 0.12.0.1 and CUDA 13 wheels including `nvcc`, build parallel HDF5 1.14.6 once, and compile both FFI legs. Set `LORRAX_LOCAL_PHDF5` beforehand if you want to reuse an existing parallel HDF5 installation.

```bash
sudo apt-get install -y build-essential gfortran git curl pkg-config python3.12-venv \
  libopenmpi-dev libscalapack-openmpi-dev libopenblas-dev
git clone --filter=blob:none https://github.com/jackmcarthur/lorrax && cd lorrax
bash config/local/setup_env.sh
bash config/local/build_ffi.sh && bash config/local/build_ffi_host.sh
lorrax gw                                      # single GPU or CPU
# bash config/local/launch.sh -n 4 lorrax gw   # four-GPU workstation
```

On a multi-GPU workstation, `config/local/launch.sh -n 4 lorrax gw` starts four MPI ranks with one GPU each. Because LORRAX drivers exit directly after writing their outputs, `mpirun` may print a status warning at shutdown, so always check the closing `COMPLETED` line in the `.out` report.

<span id="porting"></span>**Porting to another cluster.** Install the Python stack with `uv sync --extra cuda13` (or `--extra cuda12`, or plain `uv sync` for CPU-only), then copy `config/perlmutter/`—or `config/local/` on a non-Cray Linux cluster—and replace the site-specific pieces:

| Perlmutter piece | Replace with |
|---|---|
| `ffi_mpi.sh` | Site MPI, ScaLAPACK (`LORRAX_SCALAPACK_LIBRARIES`), and parallel HDF5 ≥ 1.12 built against the **same** MPI |
| `ffi_site.cmake` | Site `gcc`/`g++` paths, `CMAKE_CUDA_ARCHITECTURES`, and CPU `-march` |
| `site.toml` and `gpu_env.sh` | Site NCCL OFI plugin and Slurm or network flags (not needed on 1 node) |
| Node-local image root | Fast local disk or tmpfs with ~10 GB free (`--node-dir`), or `--in-place` on the fastest shared filesystem |

Before choosing where to store the runtime and caches, measure the file-open latency of each filesystem from a compute node: login nodes hide DVS latency. Always build through CMake so `<leg>.closure.json` is generated and `scripts/verify_ffi_build.sh` runs. Point custom library paths with [`LORRAX_FFI_SO` and `LORRAX_FFI_HOST_SO`](environment.md#ffi), keep `LORRAX_CACHE_ROOT` on the fastest shared filesystem, and run `scripts/perf_check.py` on a compute node to verify the installation.

## Checking an installation {: #check }

On a login node, `lorrax doctor` checks your environment (and `lorrax doctor -i lorrax.in` validates a deck; parsed as TOML, with `lorrax.toml` also accepted). On a Perlmutter runtime-image install, `lorrax-postinstall` runs the 4-GPU performance self-check (`INSTALL VERIFIED`).

From a developer clone (or `--in-place` install), run the bundled magnetic H₂⁻ end-to-end test suite (`tests/hsuite`), which takes about 5 min cold or 2.5 min warm on four A100 GPUs and ends with `1 passed`:

```bash
source config/perlmutter/gpu_env.sh
srun -N 1 -n 4 --gpus-per-node=4 .venv/bin/python -m pytest tests/hsuite -q -p no:cacheprovider
```

To run outside pytest and inspect every generated input and report in `<dir>/run/`, invoke `.venv/bin/python -m tests.hsuite.chain --out <dir>`. <span id="sizing"></span>Once the test suite passes, see [Running on clusters](clusters.md) for device-count rules, per-GPU memory budgets, and reference Perlmutter runs.

## Startup errors {: #refusals }

!!! warning "Common startup errors"
    - **`Could not locate liblorrax_ffi_host.so` or `liblorrax_ffi.so`:** A required native leg is missing. Build the leg or source the site environment.
    - **`HANDLER ABI MISMATCH`:** The Python source and native library disagree on the FFI ABI. Rebuild both legs from the same checkout.
    - **Partial or mixed sealed bundle:** Only one leg of a sealed pair is overridden, or the two legs come from different bundles. Unset both `LORRAX_FFI*_SO` variables or pin both legs from the same bundle.
    - **Native dependency closure mismatch:** The process mapped a different MPI, HDF5, or CUDA library than recorded in `.closure.json`. Remove conflicting `LD_PRELOAD` or `LD_LIBRARY_PATH` entries, or rebuild the leg.
    - **Unsupported JAX version:** JAX or jaxlib is outside `0.12.x` (or outside `0.12.x` and `0.9.1` on AMD ROCm); install the locked version from `uv.lock`.
    - **Missing `nvidia-mathdx` headers:** A CUDA run started without `nvidia-mathdx`; install the CUDA extras with `uv sync --extra cuda13` or `--extra cuda12`.
