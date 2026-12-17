# Installation

Loading the shared Perlmutter module or building LORRAX from source on Perlmutter, Frontier, and local Linux workstations.
{: .page-summary }

## Quick start on Perlmutter (Louie group) {: #perlmutter }

If you have access to `m4598` on NERSC Perlmutter, load the shared module—no build, virtual environment, or post-install step is needed:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax                               # defaults to 1.0.1 (lorrax/1.0 aliases to 1.0.1)

lorrax qe2wfn                                    # login node: *.save/ -> WFN.h5
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw       # compute node: 1 rank per GPU
```

The same modulepath also provides `louiegroup_qe7.6_env` — a unified GPU Quantum ESPRESSO 7.6 build with 4–8× faster NSCF/HSE06 exact exchange, large-band `ParO` + `cuSOLVERMp`, and the noncollinear SOC GGA fix ([Perlmutter QE 7.6 GPU guide](qe-76-perlmutter.md)).

## Building from source {: #routes }

### Perlmutter (NERSC)

Build the runtime image on a login node (~2–3 min, no allocation), then run the one-time GPU verification and NVRTC cubin precompilation (~6 min):

```bash
# 1. Login node (use --in-place on $SCRATCH for an editable developer checkout)
git clone --filter=blob:none https://github.com/jackmcarthur/lorrax && cd lorrax
bash config/perlmutter/install_deps.sh $SCRATCH/lorrax

# 2. Once per install, on one GPU node (prints INSTALL VERIFIED)
salloc -N 1 -C gpu -G 4 -q interactive -t 0:30:00 -A <project>_g \
  $SCRATCH/lorrax/bin/lorrax-postinstall
```

Source `$SCRATCH/lorrax/lorrax-env.sh` in your batch scripts before `srun`.

### Frontier (OLCF) {: #frontier }

**Slightly more testing is needed before this is available.**

Frontier's eight-GCD MI250X nodes run bare-metal JAX 0.9.1 with `rocm-sdk 7.14.1` and ELPA for distributed eigensolves. Create the pinned Python 3.12 virtual environment following [`docs/installation/frontier.md`](https://github.com/jackmcarthur/lorrax/blob/main/docs/installation/frontier.md#fresh-python-installation), then build and certify both FFI legs:

```bash
source config/frontier/gpu_env.sh
bash config/frontier/build_openblas_seq.sh       # first install only
bash config/frontier/build_ffi_host.sh
bash config/frontier/build_ffi_rocm.sh           # builds or reuses cached ELPA
bash config/frontier/verify.sh                   # inside a >= 4-GCD allocation
```

### Local Linux, WSL2, and CPU clusters {: #other }

On Ubuntu 22.04/24.04 or WSL2 (NVIDIA driver ≥ 580, ~15 GB free disk), install the MPI and linear-algebra toolchain once and run the local CUDA 13 builders:

```bash
sudo apt-get install -y build-essential gfortran git curl pkg-config python3.12-venv \
  libopenmpi-dev libscalapack-openmpi-dev libopenblas-dev
git clone --filter=blob:none https://github.com/jackmcarthur/lorrax && cd lorrax
bash config/local/setup_env.sh
bash config/local/build_ffi.sh && bash config/local/build_ffi_host.sh
lorrax gw                                        # single GPU or CPU
# bash config/local/launch.sh -n 4 lorrax gw     # four-GPU workstation
```

For CPU-only machines, run `uv sync` and compile `liblorrax_ffi_host.so` against your site MPI, parallel HDF5 ≥ 1.12, FFTW3-ABI, and ScaLAPACK. <span id="frontera"></span>**Slightly more testing is needed before TACC Frontera is available** (CPU host leg inside Apptainer via `config/frontera/`).

<span id="ffi"></span>

??? note "Runtime stack and native FFI libraries"
    Every LORRAX installation combines Python 3.12, JAX 0.12 (or validated JAX 0.9.1 with `rocm-sdk 7.14.1` on AMD ROCm), and a site-built pair of native FFI libraries from `src/ffi/cpp/`. All runs load `liblorrax_ffi_host.so` (ScaLAPACK, CBLAS, FFTW3-ABI, parallel HDF5 ≥ 1.12), while GPU runs add `liblorrax_ffi.so` (CUDA) or `liblorrax_ffi_rocm.so` (ROCm). NVIDIA GPU builds require an A100 (`sm_80`) or newer GPU, driver ≥ 580 for CUDA 13, and `uv.lock`-pinned cuSOLVERMp ≥ 0.9.1, cuBLASMp ≥ 0.10.0, and `nvidia-mathdx`. Each library ships a `<leg>.closure.json` manifest checked at startup so mismatched MPI, HDF5, or CUDA binaries halt cleanly instead of corrupting collectives.

<span id="check"></span>

??? note "Maintainer module wrapping & developer regression suite"
    Maintainers publishing a shared Perlmutter module wrap a verified image prefix with:

    ```bash
    bash config/perlmutter/module/install_image_module.sh \
      <prefix> /global/cfs/cdirs/<project>/modulefiles/lorrax/1.0.lua
    ```

    On developer checkouts, run the 4-GPU magnetic H₂⁻ regression suite (~2.5 min warm):

    ```bash
    source config/perlmutter/gpu_env.sh
    srun -N 1 -n 4 --gpus-per-node=4 .venv/bin/python -m pytest tests/hsuite -q -p no:cacheprovider
    ```

For Slurm templates, GPU memory sizing, and measured runtimes, see [Running on clusters](clusters.md).
