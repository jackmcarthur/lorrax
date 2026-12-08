# LORRAX: The LOw-scaling Real-space Real-Axis eXcited state package in BerkeleyGW

> **Start here:** **[Master Index (`docs/master_index.md`)](docs/master_index.md)** · [Docs Register (`docs/index.md`)](docs/index.md#register) · [Support-Module Recipes](docs/architecture/support_modules_index.md) · [Drivers](docs/drivers.md) · [Quickstart](docs/quickstart.md)

LORRAX is a multi-GPU / multi-CPU JAX package implementing an $O(N^3)$-scaling real-frequency-axis formalism for full-frequency GW/QSGW (production route: QSGW with the [tangential $W$](docs/theory/tangential-w-model.md)), multipole (MPA), contour deformation, plasmon-pole, static COHSEX, four-current (bispinor) GW, and $O(N^4)$ $QSG\hat{W}$ ladder vertex corrections ($W_\mathrm{BSE}$), together with iterative Tamm–Dancoff and structure-preserving full Bethe–Salpeter equation (BSE) solvers, finite-$\mathbf{Q}$ exciton dispersion, quasiparticle band interpolation (`htransform`), and real-time TD-aGW (`tdagw`). This provides large speedups relative to the canonical $O(N^4)$ plane-wave formalism in BerkeleyGW while operating directly on the real frequency axis.

Besides these reduced scaling exponents, LORRAX gets its name from: 1.) our real-space framework for evaluating diagrammatic quantities, with the basis size compressed by interpolative separable density fitting (ISDF), and 2.) real-frequency-axis integrations for $\chi(\omega)$ and $\Sigma(\omega)$, avoiding ill-conditioned analytic continuation. Real-axis frequency cost is kept comparable to imaginary-axis methods through certified minimax and tangential quadrature schemes.

LORRAX is developed primarily by Jack McArthur and supervised by Prof. Steven Louie at UC Berkeley, under whom the public BerkeleyGW package has been developed and maintained since 2011. Interoperability with the outputs of the BGW executables `epsilon.x`, `sigma.x`, `kernel.x`, and `absorption.x` (including `eps0mat.h5`/`epsmat.h5` and `bsemat.h5` export/import) is built in. We use heavily and continue to expand the role of agentic coding platforms in the development of LORRAX, namely Anthropic's Claude Code and OpenAI's Codex; both have been collaborators of great importance in bringing LORRAX to its current state.

## Architecture highlights (1.0)

- **Three portable native platform legs (CUDA / ROCm / CPU):** one C++ FFI tree (`src/ffi/cpp/`) builds `liblorrax_ffi.so` (NVIDIA CUDA: NVRTC cuFFTDx/cuBLASDx, DMMA active-range GEMM, cuSOLVERMp), `liblorrax_ffi_rocm.so` (AMD ROCm: hipRTC $O(N\log N)$ `kdft`, MFMA active-range GEMM, ELPA, rocSOLVER), and `liblorrax_ffi_host.so` (CPU: FFTW3, CBLAS, ScaLAPACK), all sharing parallel HDF5 (`SlabIO`) and seven standalone substrate services under `services/`. See [`docs/architecture/ffi_layout.md`](docs/architecture/ffi_layout.md) and [`docs/architecture/rocm_leg.md`](docs/architecture/rocm_leg.md).
- **Coulomb-refined ISDF defaults & symmetry cascade:** `centroid.kmeans_cli` (`lorrax-centroids`) defaults to `n_centroids auto` (calibrated count rule for `--tolerance`, default 5 meV RMS bare exchange) and `--refine auto` (Coulomb-weighted L-BFGS refinement on a symmetry-closed fine invariant lattice evaluated via native JAX Barnett ES-NUFFT; see [`docs/architecture/coulomb_refinement.md`](docs/architecture/coulomb_refinement.md)). LORRAX reads scalar (`nspinor = 1`) and full-spinor (`nspinor = 2`) BerkeleyGW `WFN.h5` directly on Quantum ESPRESSO's symmetry-reduced `K_POINTS automatic` grids ([Preparing inputs from DFT](docs/preprocessing.md)). When the centroid set is orbit-closed (the default whenever the crystal has >1 symmetry operation; `--no-symmetries` disables it), the ζ-fit factorizes $C_q$ and solves $\zeta_q$ only on the irreducible q-wedge (`write_ibz_only`), with $V_q$, $W_q$, and $\Sigma$ unfolded from it — a ~6–12× reduction on typical hexagonal cells ([Symmetry](docs/theory/symmetry.md)).
- **Static quality & verification gates:** `bash tools/release_check.sh` auto-discovers all **15** static AST lint suites in `tools/lint/` (layering, startup/compile hygiene, rank-ordered reductions, no raw `device_put`, no replicated $O(N_\mu^2)/O(N_k N_b^2)$ tensors, eigensolver/FFT owners, env grammar & registry, docs register) plus `pyflakes`, `input_reference.md` drift, blob, and secret scans. Every GPU change is verified at P=4 by `tests/hsuite` ([Contributing](docs/contributing.md#the-test-suite)).

The drivers, in chain order, are listed in [`docs/drivers.md`](docs/drivers.md); the full source map is [`docs/codebase.md`](docs/codebase.md).

Available as console commands: `gw_jax`, `lorrax-gw`, `lorrax-centroids` (`centroid.kmeans_cli`), `lorrax-downfold` (`gw.downfold_cli`).

## Quick start

[Try it](docs/index.md#try-it) runs every driver on the bundled test fixture, and the [Quickstart](docs/quickstart.md) walks through it and through a first calculation on your own `WFN.h5`. The native FFI pair is required at every process count ([Installation](docs/installation/index.md)).

- **NERSC Perlmutter (CUDA 13):** [`docs/installation/perlmutter.md`](docs/installation/perlmutter.md) (`uv sync --extra cuda13`, two build scripts, `srun`) · [`docs/environment/machines/perlmutter.md`](docs/environment/machines/perlmutter.md).
- **OLCF Frontier (ROCm / MI250X):** [`docs/installation/frontier.md`](docs/installation/frontier.md) (`source config/frontier/gpu_env.sh`, ROCm + host FFI builds).
- **TACC Frontera (CPU / RTX):** [`docs/environment/machines/frontera.md`](docs/environment/machines/frontera.md) · [`config/frontera/README.md`](config/frontera/README.md).
- **Runtime defaults per machine:** [runtime defaults](docs/installation/index.md#defaults).

## Documentation & citation

Start at **[`docs/master_index.md`](docs/master_index.md)** (the single-page Index of Indexes) or **[`docs/index.md`](docs/index.md)** (the documentation register mapping every fact to its single authoritative page). Build the site locally with `uv run --extra docs mkdocs serve`; users upgrading from an earlier `main` should read [`UPGRADE_NOTES.md`](UPGRADE_NOTES.md).

Contributors and coding agents working in this repository should read [`AGENTS.md`](AGENTS.md) and [`docs/architecture/support_modules_index.md`](docs/architecture/support_modules_index.md) before editing code. Academic citation metadata lives in [`CITATION.cff`](CITATION.cff).
