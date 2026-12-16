# LORRAX site configuration

This directory holds per-site installation, native FFI build, launch
environment, and network-transport profiles. It does not own JAX allocator,
preallocation, HDF5, compile-cache, or profiling policy;
[`runtime`](../src/runtime/__init__.py) is the single owner of those defaults.

For full installation guides and site defaults, see
[docs/installation/index.md](../docs/installation/index.md).

## Site layout (`config/<site>/`)

- **`config/perlmutter/`** — NERSC Perlmutter (CUDA 13 / Cray MPICH):
  - `install_deps.sh` — builds a node-local runtime image (`bin/lorrax-run`,
    `bin/lorrax-postinstall`, `lorrax-env.sh`) or an `--in-place` developer
    venv ([docs/installation/perlmutter.md](../docs/installation/perlmutter.md)).
  - `build_ffi_cuda.sh`, `build_ffi_host.sh`, `ffi_mpi.sh`, `ffi_site.cmake` —
    compile and verify the CUDA and host native FFI legs against the pinned
    Cray MPICH / HDF5 / LibSci and CUDA 13 wheel stack.
  - `gpu_env.sh`, `postinstall.sh` — per-shell GPU launch setup and
    compute-node self-check / NVRTC cubin prebuild.
  - `module/` — Lmod image-module renderer (`install_image_module.sh`,
    `image_module.lua.in`, `cubin_store.py`).
  - `build_mpiwrapper.sh`, `cpu_mpi_config.sh`, `cpu_mpi_env.sh` — pinned
    MPIwrapper adapter for CPU multi-process runs against Cray MPICH.
  - `site.toml` — Perlmutter Slurm/NCCL network profile.
- **`config/frontier/`** — OLCF Frontier (ROCm / HIP):
  - `build_ffi_rocm.sh`, `build_ffi_host.sh`, `build_elpa_hip.sh`,
    `build_openblas_seq.sh`, `rocm_env.sh`, `gpu_env.sh`, `ffi_mpi.sh`,
    `verify.sh`, and `site.toml`.
- **`config/frontera/`** — TACC Frontera (CUDA / CPU):
  - `stage_ffi_deps.sh`, `stage_runtime.sh`, `gpu_env.sh`,
    `build_ffi_host.sh`, `build_mpiwrapper.sh`, and
    [`config/frontera/README.md`](frontera/README.md).
- **`config/local/`** — Local Linux GPU workstation:
  - `setup_env.sh`, `stack.sh`, `build_ffi.sh`, `build_ffi_host.sh`,
    `launch.sh`, and [`config/local/README.md`](local/README.md).
- **`config/xc/`** — Optional exchange-correlation (`jax-xc`) patching
  helpers ([`config/xc/README.md`](xc/README.md)).

## Perlmutter quick start

Install a node-local runtime image and verify it on a GPU node:

```bash
bash config/perlmutter/install_deps.sh "$SCRATCH/lorrax"
salloc -N 1 -C gpu -G 4 -q interactive -t 0:30:00 -A <project>_g \
    "$SCRATCH/lorrax/bin/lorrax-postinstall"
source "$SCRATCH/lorrax/lorrax-env.sh"
srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m gw.gw_jax -i deck.in
```

In a developer checkout, rebuild the native FFI pair with:

```bash
bash config/perlmutter/build_ffi_host.sh
bash config/perlmutter/build_ffi_cuda.sh
```

First-party Python services are package dependencies in the root
`pyproject.toml`; do not enumerate their `src` directories manually when
running from an installed venv or runtime image.

## CPU multi-process runs (Perlmutter)

The CPU MPI adapter is a pinned MPIwrapper build against Cray MPICH:

```bash
bash config/perlmutter/build_mpiwrapper.sh --fresh
```

Source `config/perlmutter/cpu_mpi_env.sh` inside each CPU rank before
importing JAX. For validated geometry and launch details, see
[`docs/environment/machines/perlmutter.md`](../docs/environment/machines/perlmutter.md).

## Site profile (`site.toml`)

`config/<site>/site.toml` states what a site provides to a running job: the
Slurm network option a multi-node step needs, the site NCCL/RCCL transport
settings, and the measured collective cost model. `runtime.network_env` reads
it before collectives start and owns the policy: when each table applies, what
a caller's export overrides, and what refuses
([network transport at startup](../docs/environment/machines/perlmutter.md#network-transport-at-startup)).
The profile is selected by `LORRAX_SITE_PROFILE`, else `NERSC_HOST`.

## Ownership and portability

- `config/<site>/site.toml` owns the site's run-time network transport values.
- `config/<site>/build_ffi_*.sh` and `ffi_mpi.sh` own the site's native FFI
  build closure and MPI/HDF5 pinning.
- `docs/architecture/ffi_layout.md` owns native binding and ABI design.
- `docs/reference/env_vars.md` owns runtime environment variables.
- `docs/environment/machines/perlmutter.md` owns launch geometry and current
  machine verification.

When porting to a new machine, add a new `config/<site>/` directory with a
site build driver pair, environment script, and `site.toml`.
