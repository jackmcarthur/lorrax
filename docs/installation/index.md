# Installation

This page states what a LORRAX installation consists of, which installation
route is the default on which machine, and what refuses at startup when a
piece is missing. Read it before the page for your machine
([Perlmutter](perlmutter.md), [Frontier](frontier.md), or [Building the FFI
libraries](ffi-build.md) on any other site); the [Quickstart](../quickstart.md) assumes it is done.

## What an installation is

A LORRAX process needs three things.

1. **Python ≥ 3.12 with the JAX/JAXLIB 0.12 series** and the packages
   `pyproject.toml` pins. On NVIDIA GPUs the CUDA extra (`cuda12` or
   `cuda13`) also installs `nvidia-mathdx`, whose headers the k-convolution
   kernels are compiled from at run time ([k-convolution](../architecture/kconv.md)).
2. **The native FFI pair (from three legs: CUDA, ROCm, CPU)**:
   `liblorrax_ffi_host.so` (the CPU/host leg: ScaLAPACK, CBLAS, an FFTW3-ABI
   FFT, OpenMP `lg_project`, and parallel HDF5) paired on GPU runs with either
   `liblorrax_ffi.so` (the CUDA leg: cuSOLVERMp, cuBLASMp, cuBLAS, cuFFT, the
   NVRTC-built mathdx k-convolution and Fourier-plan kernels, `lg_project`, and
   parallel HDF5) or `liblorrax_ffi_rocm.so` (the ROCm leg: hipFFT, rocBLAS,
   rocSOLVER, optional ELPA, hipRTC k-convolution, `lg_project`, and parallel
   HDF5). The host/device pair is required at every process count, P = 1
   included, because there is no pure-JAX implementation of the k-convolution,
   the distributed linear algebra or the slab I/O to fall back to
   ([decisions](../architecture/decisions.md)). For single-node `P = 1`
   workstations without MPI or parallel HDF5, build either leg with
   `scripts/build_ffi.sh --leg <host|cuda|rocm> --mpi off`
   (`-DLORRAX_FFI_MPI=OFF`). Generic ROCm machines without ELPA can pass
   `--elpa off` (`-DLORRAX_ROCM_HAVE_ELPA=OFF`). How the pair is built,
   verified and sealed is [Building the FFI libraries](ffi-build.md); the
   design of the layer is [the FFI layer](../architecture/ffi_layout.md).
3. **A job launch placing one MPI rank on each device** (on Perlmutter,
   `srun -N 1 -n 4 --gpus-per-node=4 lorrax gw` — `lorrax` automatically
   handles 1-GPU-per-rank binding, physical-core thread affinity,
   line-buffered output, `MPICH_GPU_SUPPORT_ENABLED=0`, and
   `CUDA_CACHE_PATH`; `module load lorrax` or `lorrax-env.sh` sets
   `SLURM_NETWORK=no_vni` before multi-node `srun`). The machine pages own the
   site contracts ([Perlmutter](../environment/machines/perlmutter.md),
   [Frontier](frontier.md), [Frontera](../environment/machines/frontera.md)).

## The JAX contract {#jax}

LORRAX supports one JAX/JAXLIB window per platform leg
(`runtime.jax_support.SUPPORTED_WINDOWS`):

| leg | jax and jaxlib (one series) |
|---|---|
| CPU, CUDA | `>= 0.12.0, < 0.13.0` |
| ROCm | `>= 0.12.0, < 0.13.0`, or `== 0.9.1` (the validated [Frontier](frontier.md) environment) |

The leg is the one the startup configures (`lxkit.startup_gpu_leg`):
`JAX_PLATFORMS`'s first entry when it names a GPU leg, else the installed
jaxlib GPU plugin's leg, else CPU. A forced-CPU process in the Frontier
environment is therefore keyed ROCm.

The selected GPU leg's installed plugin and PJRT wheels must form complete
pairs with the same public version as JAXLIB, including every patch component.
Only a local vendor suffix such as `+rocm7.14.1` is ignored. Both metadata
preflight and runtime check this without importing a GPU plugin; CPU-only
environments need no GPU wheels.

Patch upgrades inside the 0.12 series are allowed; any other version
refuses, and there is no override. The window is narrow
because `common/jax_compile_cache.py` patches five `jax._src` private
functions whose signatures change between generations: a mismatched JAX does
not fail cleanly, it dies at the first compile. Three surfaces enforce the
windows:

1. `pyproject.toml` constrains the `cuda12`, `cuda13` and development
   installs to 0.12 and the base install to the union of the rows;
2. `tools/require_jax.py` checks the installed package metadata before a
   launcher's first JAX import, without importing JAX (it reads the table
   from `runtime/jax_support.py`);
3. `runtime.jax_support.enforce()`, step 5b of
   `runtime.initialize_communicator_stack` (after the first `jax.devices()`,
   before the first `jit`), checks both live packages and the parameter names
   of each private it patches (`REQUIRED_PRIVATE_PARAMS`, with the 0.9 rows
   of `PRIVATE_PARAMS_BY_SERIES` on 0.9.1). A mismatch refuses,
   except that at $P = 1$ the compile agreement's and the device-fit gate's
   rows only warn. The version string alone is not trusted: a date-stamped
   container build can report an allowed version over a different
   `jax._src`.

JAX does not certify a native library: the library's CUDA major, its
handler ABI and its dependency closure are checked separately when it loads
([the ABI rule](ffi-build.md#abi)).

## Runtime defaults {#defaults}

| platform | default route | page |
|---|---|---|
| NERSC Perlmutter (A100, CUDA 13, JAX 0.12.0.1) | shared runtime-image module (`module load lorrax`) or self-install (`install_deps.sh`, `source $SCRATCH/lorrax/lorrax-env.sh`), launched directly with `srun -N 1 -n 4 --gpus-per-node=4 lorrax gw`; a development clone builds its own FFI pair | [Perlmutter](perlmutter.md) |
| OLCF Frontier (MI250X, ROCm, JAX 0.9.1) | `bash config/frontier/setup_venv.sh` + bare-metal host/ROCm FFI pair (`source config/frontier/gpu_env.sh`, `srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax gw`) | [Frontier](frontier.md) |
| TACC Frontera (CPU) | a clone with the host leg from `config/frontera/build_ffi_host.sh`, run inside the site's apptainer image | [Frontera](../environment/machines/frontera.md), `config/frontera/README.md` |
| a workstation, laptop or rented GPU box (one node, NVIDIA driver) | a clone built with `config/local/` (canonical `src/ffi/cpp/build/` & `build_host/`; supports `--mpi off` for 30 s `P = 1` setup) or `scripts/build_ffi.sh --leg cuda\|host [--mpi off]` | `config/local/README.md` |
| any other machine (CUDA, ROCm, or CPU) | a clone: `uv sync` with the platform's JAX extra, then `scripts/build_ffi.sh --leg host\|cuda\|rocm [--mpi on\|off] [--elpa on\|off]` | [Building the FFI libraries](ffi-build.md) |

A site with a tuned stack keeps its recipes in one `config/<machine>/`
directory (`config/perlmutter/`, `config/frontera/`); `config/README.md`
explains how to port one.

## Startup refusals and their fix

| refusal | cause | fix |
|---|---|---|
| `Could not locate liblorrax_ffi_host.so (platform=cpu)` or `… liblorrax_ffi.so (platform=CUDA)`, with the paths searched | no library for this platform | build the leg the message names ([Perlmutter](perlmutter.md#build), [other sites](ffi-build.md)), or load a module that supplies the pair |
| `HANDLER ABI MISMATCH` | the library and the Python tree disagree on `LORRAX_FFI_ABI_VERSION` | rebuild and reseal both legs from the same tree ([the ABI rule](ffi-build.md#abi)) |
| `partial sealed-bundle override refused` | only one leg of the bundle's pair is pinned (`LORRAX_FFI_HOST_SO` with `LORRAX_FFI_SO` or `LORRAX_FFI_ROCM_SO`) | unset both, or pin both legs of one sealed bundle |
| `mixed native providers` | the two selected legs claim different bundle manifests | select both legs from one bundle |
| `GATE native-closure: got …; want …; fix: …` | the leg has no or a stale dependency record, or the process maps a library other than the recorded one, or two copies of one | the message's fix; the table in [the dependency closure](ffi-build.md#closure) |
| `JAX_ENV_REFUSED` (from `tools/require_jax.py`), or the `runtime.jax_support` refusal before the first `jit` | JAX or JAXLIB outside the leg's window, mismatched GPU plugin/PJRT wheels, or a `jax._src` of the wrong shape | install a coherent stack for the selected leg (§ [JAX contract](#jax)) |
| `GATE mathdx-headers` | a CUDA run without `nvidia-mathdx` in the venv | `uv sync --extra cuda13` (or `cuda12`) |

An unsealed library from a build tree loads with a `LEGACY-UNSEALED`
announcement and its hash. That is the normal state of a private development
build; only a sealed pair is a production provider
([sealing](ffi-build.md#seal)).
