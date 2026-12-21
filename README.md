# LORRAX: The LOw-scaling Real-space Real-Axis eXcited state package in BerkeleyGW

> **Start here:** **[Docs Register (`docs/index.md`)](docs/index.md#register)** · [Codebase Map (`docs/codebase.md`)](docs/codebase.md) · [Drivers](docs/drivers.md) · [Quickstart](docs/quickstart.md)

LORRAX is a multi-GPU / multi-CPU JAX package implementing an $O(N^3)$-scaling real-frequency-axis formalism for full-frequency GW/QSGW (production route: QSGW with the [tangential $W$](docs/theory/tangential-w-model.md)), contour deformation, plasmon-pole, static COHSEX, four-current (bispinor) GW, and $O(N^4)$ $QSG\hat{W}$ ladder vertex corrections ($W_\mathrm{BSE}$), together with iterative Tamm–Dancoff and structure-preserving full Bethe–Salpeter equation (BSE) solvers, finite-$\mathbf{Q}$ exciton dispersion, quasiparticle band interpolation (`lorrax bands`), and real-time TD-aGW (`lorrax tdgw`). This provides large speedups relative to the canonical $O(N^4)$ plane-wave formalism in BerkeleyGW while operating directly on the real frequency axis.

Besides these reduced scaling exponents, LORRAX gets its name from: 1.) our real-space framework for evaluating diagrammatic quantities, with the basis size compressed by interpolative separable density fitting (ISDF), and 2.) real-frequency-axis integrations for $\chi(\omega)$ and $\Sigma(\omega)$, avoiding ill-conditioned analytic continuation. Real-axis frequency cost is kept comparable to imaginary-axis methods through certified minimax and tangential quadrature schemes.

LORRAX is developed primarily by Jack McArthur and supervised by Prof. Steven Louie at UC Berkeley, under whom the public BerkeleyGW package has been developed and maintained since 2011. Interoperability with the outputs of the BGW executables `epsilon.x`, `sigma.x`, `kernel.x`, and `absorption.x` (including `eps0mat.h5`/`epsmat.h5` and `bsemat.h5` export/import) is built in. We use heavily and continue to expand the role of agentic coding platforms in the development of LORRAX, namely Anthropic's Claude Code and OpenAI's Codex; both have been collaborators of great importance in bringing LORRAX to its current state.

## Architecture highlights (1.0.0)

- **Single `lorrax` CLI & `lorrax.in` deck:** LORRAX 1.0.0 installs `lorrax` as the single CLI command (`lorrax --version` → `lorrax 1.0.0`; legacy `lorrax-*` console scripts are retired). Every workflow step runs through `lorrax <command>` (`qe2wfn`, `interp-points`, `onebody`, `gw`, `bands`, `bse`, `exciton-bands`, `downfold`, `epsmat`, `bsemat`, `rotate-wfn`, `tdgw`, `doctor`, `migrate`) driven from a single `lorrax.in` file (TOML syntax; `lorrax.toml` is also accepted as an alias)—auto-discovered by every `lorrax <subcommand>`, with no wrapper scripts or manual environment plumbing.
- **Three portable native platform legs (CUDA / ROCm / CPU):** one C++ FFI tree (`src/ffi/cpp/`) builds `liblorrax_ffi.so` (NVIDIA CUDA: NVRTC cuFFTDx/cuBLASDx, DMMA active-range GEMM, cuSOLVERMp), `liblorrax_ffi_rocm.so` (AMD ROCm: hipRTC $O(N\log N)$ `kdft`, MFMA active-range GEMM, optional ELPA, rocSOLVER), and `liblorrax_ffi_host.so` (CPU: FFTW3, CBLAS, ScaLAPACK, OpenMP `lg_project`), all sharing parallel HDF5 (`SlabIO`) and seven standalone substrate services under `services/`. Build any leg portably with `scripts/build_ffi.sh --leg host|cuda|rocm [--mpi on|off] [--elpa on|off]` (including single-node `P=1` `--mpi off` mode). See [`docs/architecture/ffi_layout.md`](docs/architecture/ffi_layout.md), [`docs/installation/ffi-build.md`](docs/installation/ffi-build.md), and [`docs/architecture/rocm_leg.md`](docs/architecture/rocm_leg.md).
- **Coulomb-refined ISDF defaults & symmetry cascade:** `lorrax interp-points` defaults to `[interp_points] n_points = "auto"` (calibrated count rule for `[interp_points]` / `[gw]` `p_tolerance` / `--tolerance`, default `5.0`, continuous float in `1.0`–`10.0` meV bare-exchange RMS; values outside `[1.0, 10.0]` are rejected) and `--refine auto` (Coulomb-weighted L-BFGS refinement on a symmetry-closed fine invariant lattice evaluated via native JAX Barnett ES-NUFFT; see [`docs/architecture/coulomb_refinement.md`](docs/architecture/coulomb_refinement.md)). LORRAX reads scalar (`nspinor = 1`) and full-spinor (`nspinor = 2`) BerkeleyGW `WFN.h5` directly on Quantum ESPRESSO's symmetry-reduced `K_POINTS automatic` grids ([Preparing inputs from DFT](docs/preprocessing.md)). When the centroid set is orbit-closed (the default whenever the crystal has >1 symmetry operation; `--no-symmetries` disables it), the ζ-fit factorizes $C_q$ and solves $\zeta_q$ only on the irreducible q-wedge (`write_ibz_only`), with $V_q$, $W_q$, and $\Sigma$ unfolded from it — a ~6–12× reduction on typical hexagonal cells ([Symmetry](docs/theory/symmetry.md)).
- **Static quality & verification gates:** `bash tools/release_check.sh` auto-discovers all static AST lint suites in `tools/lint/` (layering, startup/compile hygiene, rank-ordered reductions, no raw `device_put`, no replicated $O(N_\mu^2)/O(N_k N_b^2)$ tensors, eigensolver/FFT owners, env grammar & registry, docs register) plus `pyflakes`, `input_reference.md` drift, blob, and secret scans. Every GPU change is verified at P=4 by `tests/hsuite` ([Contributing](docs/contributing.md#the-test-suite)).

The drivers, in chain order, are listed in [`docs/drivers.md`](docs/drivers.md); the full source map is [`docs/codebase.md`](docs/codebase.md).

## Quick start

On **NERSC Perlmutter** (after `module load lorrax` or `source $SCRATCH/lorrax/lorrax-env.sh`):

```bash
# Login node (no allocation needed)
lorrax qe2wfn                         # auto-detects *.save/ -> WFN.h5, auto workers (or --save-dir Si.save)
lorrax doctor -i lorrax.in            # validates deck (TOML; .toml also accepted)

# Compute node (4 A100 GPUs; lorrax binds 1 GPU and physical cores per rank)
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

- **NERSC Perlmutter (CUDA 13):** [`docs/installation/perlmutter.md`](docs/installation/perlmutter.md) (`module load lorrax` or `install_deps.sh`, `srun -N 1 -n 4 --gpus-per-node=4 lorrax gw`) · [`docs/environment/machines/perlmutter.md`](docs/environment/machines/perlmutter.md).
- **OLCF Frontier (ROCm / MI250X):** [`docs/installation/frontier.md`](docs/installation/frontier.md) (`bash config/frontier/setup_venv.sh`, `source config/frontier/gpu_env.sh`, `srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax gw`).
- **TACC Frontera (CPU):** [`docs/environment/machines/frontera.md`](docs/environment/machines/frontera.md) · [`config/frontera/README.md`](config/frontera/README.md).
- **Local workstation / generic cluster:** `scripts/build_ffi.sh --leg host|cuda|rocm [--mpi off] [--elpa off]` or `config/local/` (`--mpi off` for fast single-node `P=1` setup) -> `lorrax gw` or `bash config/local/launch.sh -n 4 lorrax gw` · [`config/local/README.md`](config/local/README.md) · [`docs/installation/ffi-build.md`](docs/installation/ffi-build.md).
- **First calculation & runtime defaults:** [Quickstart](docs/quickstart.md) · [Installation](docs/installation/index.md) · [runtime defaults](docs/installation/index.md#defaults).

## Documentation & citation

Start at **[`docs/index.md`](docs/index.md#register)** (the documentation register mapping every fact to its single authoritative page) or **[`docs/codebase.md`](docs/codebase.md)** (the full `src/`, `services/`, and `tools/lint/` module map). Build the site locally with `uv run --extra docs mkdocs serve`; users upgrading from an earlier `main` should read [`UPGRADE_NOTES.md`](UPGRADE_NOTES.md).

Contributors and coding agents working in this repository should read [`AGENTS.md`](AGENTS.md), [`docs/dev/QUALITY_PATTERNS.md`](docs/dev/QUALITY_PATTERNS.md), and [`docs/codebase.md`](docs/codebase.md) before editing code. Academic citation metadata lives in [`CITATION.cff`](CITATION.cff).
