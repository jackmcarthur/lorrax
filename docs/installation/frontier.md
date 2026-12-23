# Frontier (OLCF)

Frontier runs LORRAX directly on its MI250X GPUs (`gfx90a`), using a ROCm
Python environment and two native libraries: the ROCm device leg and the host
leg. The Python environment, native builds and launcher must agree; they are
separate parts of the installation. No container or CUDA environment is used.

## 1. Select the Python environment {#environment}

Use the validated Frontier environment with JAX/jaxlib 0.9.1 and the
`rocm-sdk` 7.14.1 wheels. All Frontier scripts (`setup_venv.sh`, `gpu_env.sh`,
`build_elpa_hip.sh`) default off Frontier's 50 GB NFS `$HOME` quota to
`${MEMBERWORK}/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lx-jax091-rocm7141`
when unset (falling back to existing installs such as
`$HOME/envs/lx-jax091-rocm7141` if present), while honoring explicit
`LORRAX_OLCF_VENV=...` or `VENV=...` overrides.

From the checkout:

```bash
source config/frontier/gpu_env.sh
```

The helper selects `LORRAX_OLCF_VENV` when set, otherwise `VENV`, otherwise
the active `VIRTUAL_ENV`, otherwise the Lustre default above. To choose another
validated ROCm environment, set `LORRAX_OLCF_VENV` (or `VENV`) before sourcing
it. It activates that environment, checks for the ROCm JAX plugin without
starting a device client, supplies the pinned host-library paths and ROCm
launch setup (including exporting `LORRAX_TENSILE_SRC` even on login nodes so
compute ranks auto-stage `*gfx90a*` Tensile files onto `/mnt/bb/$USER`), and
selects this checkout's Python source. Runtime adds the matching service packages.

### Fresh Python installation

Run `config/frontier/setup_venv.sh` from the checkout on a login node. It loads
`cray-python/3.12.12`, defaults off Frontier's 50 GB NFS `$HOME` quota whenever
`$MEMBERWORK`, `$SCRATCH`, or `/lustre/orion` is available (override with
`LORRAX_VENV_DIR`, `VENV`, or `--venv`), pins JAX 0.9.1 and the `rocm-sdk`
7.14.1 wheels through `config/frontier/constraints.txt`, installs every
workspace service in editable mode from `pyproject.toml`, and writes a freeze
manifest:

```bash
bash config/frontier/setup_venv.sh
# Or choose an explicit Lustre path:
LORRAX_VENV_DIR="$MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lx-jax091-rocm7141" \
  bash config/frontier/setup_venv.sh

export LORRAX_OLCF_VENV="$MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lx-jax091-rocm7141"
source config/frontier/gpu_env.sh
```

The editable package list comes from the checkout's workspace metadata;
there is no second service roster to maintain. Retain the freeze manifest
written inside the venv and, for an offline rebuild, the downloaded wheels with
hashes. The pins live in `config/frontier/constraints.txt`; export it as
`PIP_CONSTRAINT` for any later `pip install` in this environment so nothing
moves JAX off 0.9.1. The environment is not a uv environment: `uv sync`
manages the checkout's `.venv` from `uv.lock` (JAX 0.12) and must not be
pointed at it (`--active`, `UV_PROJECT_ENVIRONMENT`). JAX 0.9.1 is accepted
on the ROCm leg only; CPU and CUDA installations need the 0.12 series
(`runtime.jax_support.SUPPORTED_WINDOWS`).

## 2. Build the native pair {#build}

### Existing dependency installs

With the validated environment and dependency installs already present, a
new checkout needs only its own two LORRAX builds:

```bash
bash config/frontier/build_ffi_host.sh
bash config/frontier/build_ffi_rocm.sh
```

The scripts select the pinned compiler/MPI/HDF5 stack themselves and use
`LORRAX_OLCF_VENV` for the JAX FFI headers. They write:

| Native leg | File | Provides |
|---|---|---|
| host | `src/ffi/cpp/build_host/liblorrax_ffi_host.so` | Host MPI/HDF5 operations, CPU linear algebra and FFTW |
| ROCm | `src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so` | GPU operations through HIP, rocBLAS/rocSOLVER, ELPA and the ROCm FFT kernels |

A GPU process loads both. The current native contract is ABI 15, including
the explicit native ROCm eigensolver workspace result. Rebuild both legs
together when upgrading from an older ABI; an ABI-14 library cannot be
mixed with this pair. Each build also writes the library's
`<leg>.closure.json` and `PROVENANCE` records.

### First installation of the shared dependencies

Only when these dependency installs are absent or need replacing, build them
before the two commands above:

```bash
bash config/frontier/build_openblas_seq.sh
```

| Shared dependency | Default prefix |
|---|---|
| Sequential, locking OpenBLAS | `${MEMBERWORK}/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/openblas_seq/install` (falls back to existing `$HOME/software/openblas_seq/install`; override via `LORRAX_ROCM_BLAS_DIR` / `LORRAX_OPENBLAS_ROOT`) |
| ELPA (`OPENMP=0` RCCL default -> `libelpa.so.19`) | Content-keyed prefix under `${LORRAX_ELPA_ROOT:-${MEMBERWORK}/${SLURM_JOB_ACCOUNT:-mat280}/lorrax/elpa_builds}` (falls back to `$SCRATCH` or `/lustre/orion/...`; refuses to silently fill the 50 GB NFS `$HOME` quota) |

`build_ffi_rocm.sh` builds ELPA if its matching completed prefix is absent;
otherwise it verifies and reuses that prefix. `build_elpa_hip.sh` defaults to
`LORRAX_ELPA_ARCH_FLAGS=-march=native` and auto-detects Cray `cc`/`CC`/`ftn`
or standard `mpicc`/`mpicxx`/`mpif90`. For ELPA-less bring-up on generic
non-Frontier ROCm machines (such as MI300X workstations/clusters), build with
`scripts/build_ffi.sh --leg rocm --elpa off` (or `--mpi off` for single-node
`P = 1`). These dependency installs are shared across checkouts. A new
Python-only checkout does not require new OpenBLAS or ELPA builds. Do not use
`--fresh` or remove those caches merely to rebuild the two LORRAX libraries.

The site pins are in `config/frontier/ffi_mpi.sh` and the build scripts:

| Component | Tested version |
|---|---|
| Programming environment | `PrgEnv-gnu/8.7.0` |
| MPI | `cray-mpich/9.0.1` |
| Host BLAS/ScaLAPACK | `cray-libsci/25.09.0` |
| Parallel HDF5 | `cray-hdf5-parallel/1.14.3.7` |
| Host FFTW | `cray-fftw/3.3.10.11` |
| ROCm compile environment | `rocm/7.14.1` |

The ROCm module is used for compilation. At runtime, the JAX plugin and
native device leg use the **same wheel copies** of HIP, rocBLAS, rocSOLVER,
RCCL and rocFFT. The host leg uses the pinned MPI/HDF5/LibSci stack; the
device leg uses that same MPI/HDF5 with its OpenBLAS/ELPA stack.

## 3. Run {#run}

Login-node utilities (`lorrax qe2wfn`, `lorrax doctor`, `lorrax migrate`,
`lorrax --help`) run directly on a login node after sourcing
`config/frontier/gpu_env.sh`. Inside an active GPU allocation, launch from your
run directory containing `lorrax.in` (parsed as TOML; `lorrax.toml` is also
accepted):

```bash
source /path/to/lorrax/config/frontier/gpu_env.sh
srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax gw
```

`lorrax` auto-discovers `-i lorrax.in` and automatically handles line-buffered
output and per-rank thread/environment setup. `--threads-per-core=1` selects
one hardware thread per CPU core for each rank's seven cores. The
`--gpus-per-task=1` request supplies Slurm's `per_task:1` GPU binding,
keeping one GCD assigned to each MPI process when CPU affinities share a
NUMA domain. Keep this implicit binding; `--gpu-bind=closest` overrides it
with proximity-based selection ([Slurm's `srun` reference](https://slurm.schedmd.com/srun.html#OPT_gpus-per-task)).

Use one MPI process per visible GCD. Four processes form the tested 2 × 2
mesh on half a Frontier node. A complete node has eight GCDs, but eight
processes are not a square and are not a valid LORRAX mesh. Sixteen processes
form a 4 × 4 mesh across two complete nodes.

The launch helper prepares the wheel's unversioned HSA-library link before
`srun`. For a multi-node run, runtime applies the Frontier RCCL/OFI policy
from `config/frontier/site.toml`, including MPI initialization before the
first RCCL collective. No copied NVIDIA tuning or Perlmutter network setting
is needed. Keep the run directory on shared storage.

Check the startup report: ROCm/MI250X, four MPI processes and four devices,
a 2 × 2 mesh, and both native closures enforced. A checkout build also prints
`LEGACY-UNSEALED` and its file hash; that identifies a private build, not a
failed closure check. The environment helper does not itself certify the
native libraries or run a GPU calculation.

## 4. Verify linking and reuse {#build-reuse}

After building both legs, certify the pair inside an active Frontier
allocation with four free GCDs:

```bash
bash config/frontier/verify.sh
```

This command sources `gpu_env.sh`, verifies both recorded native closures
and the intended host FFTW, then compares native and XLA Fourier transforms
at four MPI processes. It refuses disabled acceptance checks. The host
build's `CMakeCache.txt` supplies the FFTW prefix; when reusing a copied
host leg without that cache, set the existing `LORRAX_FFTW3_STAGE` to its
verified FFTW prefix. No ROCm toolkit module or added library paths are
needed. A login-node check that skips runtime gates does not certify the
pair.

Each closure record names the exact library bytes and dependencies used by
its build. To inspect those records without running GPU transforms:

```bash
python -m lxkit.closure verify src/ffi/cpp/build_host/liblorrax_ffi_host.so
python -m lxkit.closure verify src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so
```

At startup the loader opens the recorded libraries and checks the process's
actual mappings. A missing, changed or duplicate MPI, HDF5, ROCm or BLAS
library refuses with `GATE native-closure`, naming the file and remedy. Fix
the conflicting installation or rebuild against the intended environment;
adding more library search paths does not repair an already mixed process.
[The native build contract](ffi-build.md#closure) explains the full checks.

Both native legs must share the pinned parallel HDF5 family. The normal
PyPI `h5py` wheel is supported: its private, hashed serial HDF5 libraries
form separate families, so no MPI-enabled `h5py` build is needed. The tested
environment has `h5py 3.16.0` with private HDF5 2.0.0 beside the native
pair's site HDF5 1.14.3.7. Runtime imports `h5py` before the native libraries
and enforces [file ownership](../architecture/slab_io.md#one-owner) between
the serial and collective handles; do not add library paths to combine them.

Reusing another checkout's native pair requires **both**:

1. Matching FFI sources, Frontier build configuration and JAX/jaxlib build
   environment. A matching ABI number alone is insufficient. The optional
   site source-key resolver records this match in `.lx_srckey`; it is site
   tooling, not a command installed by this repository.
2. Both libraries' recorded dependency closures still verify on this
   machine. A source-key match does not replace the closure check.

If either condition is unknown, build the two LORRAX legs in the new checkout
and retain the verified shared dependency installs. Rebuild after changes to
`src/ffi/cpp/`, the Frontier build inputs or the JAX FFI headers; revalidate
records after a wheel, MPI/HDF5 or shared-library update. A Python-only change
can reuse a verified matching pair. Do not stamp or override an older library
merely because it exists or has a closure JSON.

The machine wrapper runs `scripts/verify_ffi_build.sh` with the Frontier
pins before the four-process transform check; use the single wrapper
command for complete acceptance.

### Publish a sealed pair

After accepting both builds, package them from their clean source checkout
into a new persistent directory. Use the exact ELPA file named in the ROCm
leg's closure record:

```bash
python src/ffi/cpp/stage/seal_bundle.py \
  --rocm src/ffi/cpp/build_rocm/liblorrax_ffi_rocm.so \
  --host src/ffi/cpp/build_host/liblorrax_ffi_host.so \
  --private-lib /path/to/recorded/libelpa.so.19 \
  --output /path/to/new-persistent-bundle
export LORRAX_FFI_ROCM_SO=/path/to/new-persistent-bundle/lib/liblorrax_ffi_rocm.so
export LORRAX_FFI_HOST_SO=/path/to/new-persistent-bundle/lib/liblorrax_ffi_host.so
bash config/frontier/verify.sh
```

(If ELPA was built with the opt-in `LORRAX_ELPA_OPENMP=1` fallback, pass the
recorded `libelpa_openmp.so.19` path instead.)

Set both pins to the same bundle. The final verification runs in an allocation;
for copied legs, supply the already verified FFTW prefix as described above.
Sealing copies ELPA, while MPI, HDF5, OpenBLAS and the ROCm wheel libraries
remain attested machine dependencies. It preserves their recorded identities
and does not make the bundle portable to a different library stack. See
[the sealing contract](ffi-build.md#seal) for source provenance and refusal rules.

## 5. Large-Scale Multi-Node Launches (up to 512 Nodes / 4,096 GCDs) {#scale-512}

At 64–512 nodes (`P = 512–4096` GCDs), reading Python wheels, native `.so`
files, and `rocblas/library` Tensile code objects directly from shared NFS or
Lustre creates a multi-minute metadata storm. Use Frontier's per-node NVMe
burst buffer (`#SBATCH -C nvme`) and `config/frontier/sbcast_stage_frontier.sh`:

```bash
# Once on a login node (after building venv + FFI legs):
bash config/frontier/sbcast_stage_frontier.sh --pack \
  --tarball "$MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lorrax_frontier_stage.tar.gz"

# Inside your 512-node Slurm job (`#SBATCH -N 512 -C nvme`):
ulimit -n 65536
bash config/frontier/sbcast_stage_frontier.sh --stage \
  --tarball "$MEMBERWORK/${SLURM_JOB_ACCOUNT:-mat280}/lorrax_envs/lorrax_frontier_stage.tar.gz" \
  --emit-env "/mnt/bb/$USER/lorrax_stage/staged_env.sh"
source "/mnt/bb/$USER/lorrax_stage/staged_env.sh"

srun -N 512 -n 4096 -c 7 --threads-per-core=1 --gpus-per-task=1 \
  --network=disable_rdzv_get --mpi=cray_shasta --kill-on-bad-exit=1 \
  lorrax gw
```

Key 512-node launch contracts enforced by LORRAX:

- **`-C nvme` + `sbcast` staging:** broadcasts the packed venv, LORRAX legs,
  and `*gfx90a*`-filtered Tensile library once per allocation onto
  `/mnt/bb/$USER`, cutting 4,096-rank boot from 15+ min to `< 60 s`. Even
  without `sbcast`, `rocm_env.sh` exports `LORRAX_TENSILE_SRC` on login nodes
  so `select_gpu.sh` and `runtime.launch_env` auto-stage only `*gfx90a*` +
  metadata onto writable `/mnt/bb/$USER` under `flock`.
- **`--network=disable_rdzv_get` + Slingshot CXI & RCCL launch-order hardening:**
  `config/frontier/site.toml` pins
  `NCCL_NET_PLUGIN = "/sw/frontier/rccl-plugins/aws-ofi-nccl/1.19.2/rocm/7.14.1/lib/librccl-net.so"`
  alongside OLCF's large-scale CXI overflow hardening (`FI_CXI_OFLOW_BUF_COUNT=6`,
  `FI_CXI_REQ_BUF_SIZE=12582912`, `FI_CXI_REQ_BUF_MIN_POSTED=10`) and RCCL
  launch-order serialization (`NCCL_LAUNCH_ORDER_IMPLICIT=1`,
  `NCCL_LAUNCH_MODE=GROUP`). Both `config/frontier/rocm_env.sh` and
  `sbcast_stage_frontier.sh`'s `staged_env.sh` default
  `SLURM_NETWORK=disable_rdzv_get` outside numeric Slurm steps (preserving any
  caller override) so CXI `alt_read` always matches `rdzv_get_en=0`.
- **Canonical `lxkit.all_to_all` `O(sqrt(P))` 2D factoring & single-peer ring lowering:**
  all mesh `all_to_all` collectives route through `lxkit.all_to_all`, which
  factors 2D `('x', 'y')` exchanges into sequential `'x'` then `'y'` steps at
  large scale (eliminating `O(P^2)` full-mesh P2P channels up to `P = 4096`)
  and lowers 1D ROCm exchanges (`p >= 6`) to direct single-peer shift-by-`k`
  `ppermute` steps (`1.00x` network volume, `O(N / p)` transient scratch),
  eliminating RCCL 2.30.4 / Slingshot CXI multi-peer proxy deadlocks at
  `P = 64..4096`.
- **Open-file & warmup scaling:** `runtime` raises soft `RLIMIT_NOFILE` up to
  `65536` (refusing below `max(2*P + 2048, 16384)` at `P >= 256`), allocates
  only the local `(1, 1, P)` shard (`32 KiB` at `P = 4096`) in `nccl_warmup`,
  and skips forced full-mesh `all_to_all` at `P >= 64` unless
  `LORRAX_WARMUP_ALL_TO_ALL=1`.

### Verified Scale Matrix & Post-v1.0.9 Follow-ups {#scale-status-v109}

Verified live on Frontier MI250X silicon as of `v1.0.9`:

- **`1N (P = 1..4)`:** zero-spill `kconv-outer-v7` (`0 B` scratch, `1.14×–1.93×`
  speedup) and 3-pass `rocprofv3` hardware-PMU roofline.
- **`8N (P = 64)`:** full `zno_b3` `gw_jax` cold (`325.57 s`) + warm (`251.61 s`),
  `HEALTH OK`, `12.56 GB/rank` peak HBM, exact `eqp1.dat` gap parity (`2.285 eV`)
  against `P = 16`.
- **`32N (P = 256)`:** NVMe `sbcast` boot (`19.1 s`), `PHDF5` (`SlabIO` fallback,
  `0.00e+00` error), `CALU` (`n = 4096..24576`, `rel_res <= 7.84e-15`), `ELPA`
  (`n = 8192, 16384`, `max_dw = 0.000e+00`), stock `site.toml` + `lxkit.all_to_all`
  (`ppermute`-ring + 2D factoring), and `zno_b3` ISDF basis (`2.6 s` warm,
  `0.79 GB/rank` peak HBM).

Remaining Frontier post-`v1.0.9` TODOs (tracked in
[open seams](../architecture/open_seams.md#scaling-seams)):

1. **Close the `32N (P = 256)` `zeta_mubatch.py:952` (`use_2gemm = False`,
   `_face_step_kernel`) `recvProxyProgress` hang** by isolating `_b_bh` vs
   `_face_coulomb_gram` (`panel_matmul(..., transb="T", c=V, beta=1.0)`) vs
   `_gather_shell_from_face` on `(8, 7424, 2560)` at `16×16`, then capture full
   `32N` `zno_b3` cold+warm + `eqp1.dat` parity.
2. **Benchmark `128N–512N (P = 1024–4096)`** `lxkit.all_to_all` compile and wall
   time (`64×64` `ppermute`-ring, `126` shift steps per 2D exchange) on live
   Frontier silicon.
3. **Re-pack NVMe `sbcast` tarball after any future C++/HIP FFI rebuild**
   (`config/frontier/sbcast_stage_frontier.sh --pack`; Python-only edits on
   `PYTHONPATH` do not need repacking) and run `python -m runtime.perfcheck`
   once per install on a 1-node GPU allocation.

## 6. CPU-MPI Setup on Frontier (Cray MPICH + LibSci ScaLAPACK) {#cpu-mpi}

For pure-CPU MPI jobs (e.g. reference verification or CPU-only allocations),
build the unmodified Cray-MPICH `MPIwrapper` adapter once and source the
Frontier CPU prelude before Python:

```bash
bash config/frontier/build_mpiwrapper.sh

# Inside a Frontier CPU Slurm step:
source config/frontier/cpu_mpi_env.sh
srun -N 1 -n 4 -c 14 --threads-per-core=1 --cpu-bind=cores --mpi=cray_shasta \
  lorrax gw
```

`config/frontier/cpu_mpi_env.sh` verifies the immutable read-only adapter
manifest, preloads `/opt/cray/pe/lib64/libpmi.so.0`, places the pinned Cray
MPICH (`9.0.1`) and Cray LibSci (`25.09.0`) libraries on `LD_LIBRARY_PATH`,
and exports `JAX_PLATFORMS=cpu`, `JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`,
`MPICH_MAX_THREAD_SAFETY=multiple`, and `MPICH_ASYNC_PROGRESS=1`.

## 7. Hardware-PMU Roofline & `rocprofv3` Profiling (`P = 1` Only) {#profiling}

`rocprofv3` deadlocks RCCL collectives above `P = 1` (`runtime.check_profiler_ranks`
refuses `P > 1`). At `P = 1`, `runtime.finalize_process` detects active
`rocprofv3` / `nsys` / `ncu`, synchronizes the GPU via `RTLD_NOLOAD`, restores
`fd 2`, and exits cleanly via `libc exit(rc)` (running C++ `.fini_array` without
`Py_FinalizeEx` background-thread stalls) so `.db` / `.csv` / `.pftrace` files
flush completely.

> **ROCm 7.14.1 `--stats` teardown caveat on `gw_jax`:** On Frontier ROCm 7.14.1,
> passing `--stats` together with `--output-format rocpd` on full `gw_jax` (`P = 1`)
> can hang during process teardown inside rocprofiler-sdk
> (`queue_interposition.cpp:374`). Omit `--stats` when capturing `rocpd` SQLite
> databases on full drivers (`tools/rocprof_analyze.py` computes full kernel,
> register/scratch, and ROCTX stage summaries directly from `*_results.db` without
> `--stats`).

```bash
# 1. Generate the 3-pass gfx90a hardware PMU input file (YAML/JSON/TXT):
python3 tools/rocprof_analyze.py --emit-pmc-input gfx90a_pmc.yaml

# 2. Micro-benchmark suite + true hardware PMU counters at P = 1:
srun -N 1 -n 1 -c 7 --gpus-per-task=1 --mpi=cray_shasta \
  rocprofv3 -i gfx90a_pmc.yaml --kernel-trace --memory-copy-trace \
  --output-format rocpd csv -d ./rocprof_micro -- \
  python3 -u tools/frontier_profile_suite.py --mode micro --out-json micro.json --out-md micro.md

# 3. Full driver run with zero-source-edit ROCTX stage hooks (P = 1 only; omit --stats):
srun -N 1 -n 1 -c 7 --gpus-per-task=1 --mpi=cray_shasta \
  rocprofv3 --kernel-trace --marker-trace --memory-copy-trace \
  --output-format rocpd -d ./rocprof_gw -- \
  python3 -u tools/roctx_driver.py gw_jax -- -i lorrax.in

# 4. Compute true MFMA FP64 TF/s (% 47.9 TF/s), VALU TF/s (% 23.9 TF/s),
#    HBM2e GB/s (% 1,638.4 GB/s), L2 hit %, register/scratch bytes, and GPU busy %:
python3 tools/rocprof_analyze.py --db ./rocprof_micro --csv ./rocprof_micro \
  --out-json roofline.json --out-md roofline.md
```
