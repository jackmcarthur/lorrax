# LORRAX

LORRAX (**LO**w-scaling **R**eal-space **R**eal-**A**xis e**X**cited-state
package) computes GW quasiparticle energies and Bethe–Salpeter excitons from
plane-wave DFT wavefunctions. It compresses every pair density onto an ISDF
basis of $N_\mu$ interpolation points, so GW costs $O(N^3)$ and BSE $O(N^4)$
in system size, and it integrates χ and Σ on the real frequency axis, so no
analytic continuation is needed. It is written in JAX for many GPUs or CPUs,
reads BerkeleyGW-format `WFN.h5`, and its production calculation is
full-frequency QSGW with the [tangential W](theory/tangential-w-model.md).
To use it, go in order: [install](installation/index.md), run the
[Quickstart](quickstart.md), then set up [production QSGW](how-to/production-qsgw.md);
the [drivers](drivers.md) and the [input reference](input_reference.md) are
the reference for every step.

## Try it

Install LORRAX and build or load the native FFI pair, then run every driver
on the bundled test fixture. The native pair is required on every platform,
at every process count; a missing library refuses at startup with
`Could not locate liblorrax_ffi_host.so` or `… liblorrax_ffi.so`
([Installation](installation/index.md)).

| platform | install | then |
|---|---|---|
| Perlmutter, a clone | [Perlmutter §3](installation/perlmutter.md#clone), steps 3.1–3.2 | its step 3.3 runs the suite |
| Perlmutter, a published module | `module load` ([Perlmutter §2](installation/perlmutter.md#using-the-module)) | the suite, as below |
| Frontera, another site | [Installation](installation/index.md) | [Quickstart](quickstart.md) |

On Perlmutter, from a clone, inside an allocation `JOBID`:

```bash
source config/perlmutter/gpu_env.sh
srun --jobid=$JOBID -N 1 -n 4 --gpus-per-node=4 src/ffi/cpp/select_gpu.sh \
  .venv/bin/python -m pytest tests/hsuite -q -p no:cacheprovider
```

With a module, run the same `srun` line from `$LORRAX_ROOT`, without the
`source` line (the module sets those variables) and with `python` in place of
`.venv/bin/python`. The fixture chain alone, on one GPU with its
output on a shared filesystem, is

```bash
source config/perlmutter/gpu_env.sh
srun --jobid=$JOBID -N 1 -n 1 --gpus-per-node=1 \
  .venv/bin/python -m tests.hsuite.chain --out "$SCRATCH/lorrax_quickstart_$(date +%s)"
```

The [Quickstart](quickstart.md) walks through the same chain step by step.

## High-level pipeline

LORRAX starts from a BerkeleyGW-format `WFN.h5`; producing one from a crystal is
[Inputs from DFT](preprocessing.md).

1. [Select ISDF points](theory/centroid-selection.md) from the requested band-pair feature metric.
2. Load the plane-wave wavefunctions and evaluate them at the centroids
   $r_\mu$, stored as 2-D sharded faces $\psi_{n\mathbf k}(\mu)$ (centroids on
   one mesh axis, bands on the other).
3. [Fit the right-hand side $Z_q$ of the normal equations $C_q\zeta_q = Z_q$ in G space and solve for the interpolation vectors $\zeta_q$](architecture/zeta_fit_mubatch.md) in centroid batches.
4. [Build $V_q$](theory/isdf-zeta-vq.md) from the interpolation vectors and Coulomb kernel.
5. Build the Green's function $G$ and (optionally) $\chi_0$ and screened interaction $W$.
6. Form the requested self-energy and project to the band representation $\Sigma_{kij}$.

## Where each fact lives {#register}

Each row names the single authoritative owner for a class of fact;
`tools/lint/test_docs_register.py` checks every link in this table and the
`mkdocs.yml` site navigation. Across the whole repository, documentation is split
into three non-overlapping tiers:

| Documentation tier | Authoritative for |
|---|---|
| **`manual/docs/`** (`manual/docs/llms.txt`) | **LORRAX 1.0 user UX** (TOML `lorrax.in`, `lorrax <subcommand>`, defaults, user tutorials), **`bse_ladder` (`w_bse`) theory** (`manual/docs/theory/ladder-w.md`), and **`lxkit` public service API** (`manual/docs/developers/lxkit.md`). |
| **`docs/theory/` + [Self-consistency](self_consistency.md) + `src/psp/orbital_magnetization_THEORY.md`** | **Agent physics/math implementation** (sign conventions, BGW parity traps, antiunitary spinor phases, 4c bispinor, TD-aGW, metals $\chi_{\rm FS}$/Form A/wings, on-shell $\Sigma_c$ slot swaps, quadrature proofs — **not** subsumed by `manual/docs/`). |
| **`docs/architecture/` + `docs/services/` + `docs/dev/`** | **Sharding, FFI, CUDA/ROCm quirks, memory floors, SlabIO, [open v1.1 seams](architecture/open_seams.md), and `GATE` contracts.** |

### Use

| If you want to know… | The owner is | It is authoritative for |
|---|---|---|
| **how to install, and which runtime is the default on which machine** | [Installation](installation/index.md) · [Perlmutter](installation/perlmutter.md) · [Frontier](installation/frontier.md) | the runtime default per platform and the startup refusals with their fix; the clone build and the module (use and publication) on Perlmutter; the ROCm MI250X build and launcher contract on Frontier. |
| **how to verify that an install or node runs at reference speed** | [Performance self-check](installation/perf_check.md) | `scripts/perf_check.py`: reference throughput checks, slow-cache-root diagnosis, and post-install stamp contract. |
| **which JAX generation may run** | [the JAX contract](installation/index.md#jax) | the JAX/JAXLIB 0.12 series contract (with 0.9.1 still accepted on ROCm) and its package, preflight and runtime enforcement. |
| **how the native FFI pair is built, verified and sealed** | [Building the FFI libraries](installation/ffi-build.md) | the two legs and why they must agree, the dependencies and where each comes from, the per-site build, the verify contract, sealing, how a run selects the pair, the ABI rule and porting. The design is the FFI-layer row. |
| **how to run a first calculation** | [Quickstart](quickstart.md) | the bundled fixture chain, the minimal deck, the step order from `WFN.h5` to quasiparticle energies, and the next steps (QSGW, bands, BSE). |
| **how a crystal becomes a `WFN.h5`** | [Inputs from DFT](preprocessing.md) | what `WFN.h5` must contain, the QE and `pw2bgw` namelists, the patched `pw2bgw` for magnetic spinors, and where the tools are on Perlmutter. |
| **what the production GW calculation is, its options and its error budget** | [Production QSGW](how-to/production-qsgw.md) | the route (full-frequency QSGW with the tangential W), the keys it sets, the project lead's production requirements, the error budget in its two classes (controllable to about 1 meV; systematic, reported apart) with measured sizes and scope, and which parts are on main and what is open. The ruling itself: [decisions](architecture/decisions.md#production-gw-route). |
| **how to set up a GW or QSGW run on a metal** | [Metals how-to](how-to/metals.md) | the metal rules (Fermi–Dirac, tangential W, the one band support), the choices a request leaves open and their defaults, what the code derives, what refuses, and a worked deck. It links the theory and the SC rules; it does not restate them. |
| **how self-consistent GW converges and when it refuses** | [Self-consistency](self_consistency.md) | the QSGW map, band treatment, one-evaluation Anderson and its CONVERGED / STALLED / NOT UNIQUE verdicts, the Σ grid and frozen quadrature across maps, metals, seeding and outputs. |
| **how the BSE is built and solved, and where its screened W comes from** | [BSE](architecture/bse.md) | the inputs and their authentication, the stored or rebuilt static W(0) and its q = 0 head, the Hamiltonian and the trial-stack matvec with its W-term kernel routes, the solvers, the dipoles and absorption with the σ± helicity convention of the per-state dipoles, `eigenvectors.h5`, the `w_bse` handoff, the named refusals and the open limits. CLI flags: [drivers](drivers.md#bse-bsebse_jax). |
| **how band structures and exciton bands are interpolated** | [Band interpolation and exciton bands](how-to/htransform-and-exciton-bands.md) | htransform's Galerkin basis and f-transform, the QP routes, `bandstructure.dat`, band character and moments (`--color`, `--moments-grid`), exciton bands $E_S(Q)$ with their exchange routes and certification, the flags and the refusals. |
| **how to go from a GW run to a real-time TD-aGW drive** | [TD-aGW end to end](how-to/td-agw-workflow.md) | the order of the steps (GW bundle with a static W, TDGW input directory and header, the three ΔΣ routes `tdagw.tdgw_jax` / `tdagw.tdgw_bridge` / `tdagw.kernel_export`, `tdgw-pp`), what each step needs from the one before, and a σ± drive deck. It links the propagation, interaction and ε⁻¹-export pages; it does not restate them. |
| **how to run a TD-aGW propagation: example drives, reading its log, which integrator** | [Running TD-aGW](how-to/td-agw-run.md) | the run command and outputs, three example decks (δ kick for linear response, a σ+ Gaussian pulse, a pulse matched to a broadening, τ = 1.177 ħ/HWHM), the run log `tdagw.out` section by section, and the integrator to pick with its measured cost on the 30×30 CrI3 model. Keys: the input reference; the schemes: TD-aGW propagation. |
| **how to get a WFN with every band of the plane-wave basis** | [Complete-basis WFN](how-to/complete-basis-wfn.md) | `psp.run_dense_h`: the dense H_k build and full eigh, the output WFN, the patched `jax_xc` requirement, the `[dense_h:<rule>]` preflight refusals, the per-k memory and time cost, and when to use it. |
| **how to get forces on the atoms from a GW or BSE run** | [Forces how-to](how-to/forces.md) | what the DFT and GW runs must be, the keys for the ground state and for excited electrons and holes, how to average many excitons, the two output files, and how to add them to the DFT forces. Keys: the input reference; equations and refusals: the forces rows under Theory. |
| **where a dense solve or GEMM runs on P devices, and which stage takes which plan** | [Dense solves and GEMMs on P devices](architecture/dense_linear_algebra.md) | the square-mesh face/slab/batch layouts and their exchanges (including why `ROUTE_BATCH_RESHARD` hits $O(P)$ HBM and $n_b < P$ idle walls), GSPMD/Shardy invariants, the SUMMA product (`panel_matmul`, `batch_gram`), `common.contract_bands`, the per-stage automatic routing plans, and the dense-LA algorithmic meta (`chol_qr2`, rSVD, Lanczos, Newton–Schulz). Service API, `analytic_op_bytes`, round-off, and backend matrix: [`distrib_la`](services/distrib_la.md); worked CrI3 P64 byte budget: [bispinor sectors](architecture/bispinor_tangential_w.md#sector-byte-budget); budget itself: the memory-model row. |
| **what each driver reads, computes and writes** | [Drivers](drivers.md) · [Downfold](downfold.md) | invocation, the flags and keys that change the result, outputs and refusals of each driver in chain order; the downfold equations, procedure, outputs and refusals. |
| **what a deck key does** | [Input reference](input_reference.md) | generated from the parser; the deck is the record for anything that changes the numbers. |
| **what each GW output file contains, and how LORRAX maps to BerkeleyGW** | [BerkeleyGW users](how-to/berkeleygw-users.md) | BerkeleyGW input keys and their deck counterparts; the format, columns, units, band and k conventions of `eqp0.dat`/`eqp1.dat`, `sigma_diag.dat`, `sigma_mnk.h5`, the restart bundle, `qp_wfn_rotations.h5`, `WFN_qp.h5`, the dipole files and `gwjax.out`; the conventions that move numbers between the codes; the measured agreement; the BSE comparison conventions. |
| **what an environment variable is called and what it defaults to** | [Environment variables](reference/env_vars.md) | **spelling, default, class and parse grammar, and nothing else.** Machine-enforced by `tools/lint/test_env_registry.py`. Every row's explanation lives on the owner page it links to. |
| **what a particular run actually resolved** | **the driver report** (`kmeans.out` for centroid selection; `gwjax.out` for GW; `downfold.out` for downfold; `bse.out` / `htransform.out`), with the exhaustive runtime inventory behind `LORRAX_DEBUG_PRINT=1`: [annotated startup formats](environment/overview.md#startup-block) | the report records the active calculation pathways; debug adds allocator, library and capability forensics. Both outrank static defaults. |
| **what the machine provides, and what breaks when a layer is missing** | [Environment overview](environment/overview.md) · [Frontera](environment/machines/frontera.md) · [Perlmutter](environment/machines/perlmutter.md) | the layered dependency tree, the shared JAX configuration, the GPU memory pool, and the per-machine facts. |
| **why CPU collectives run on `impl=mpi`** | [Collective transports](environment/transports.md) | the gloo corruption evidence, the jaxlib guard and clique warm-up, the thread level and the MPIwrapper recipe. |
| **what changed between releases** | `UPGRADE_NOTES.md` (repository root) | every change that moves results, breaks a deck or invalidates an artifact. Every other page states present behaviour only. |

### Theory

| If you want to know… | The owner is | It is authoritative for |
|---|---|---|
| **the equations every GW mode shares, and their cost** | [Theory map](theory/overview.md) · [Core ISDF and GW theory](theory/physics.md) | the chain common to every mode, the size symbols and scalings, and the hand-off to each owning theory page. |
| **what centroid selection optimizes** | [Centroid selection](theory/centroid-selection.md) | periodic quantization, positive feature Grams, the sketched QRCP prune and its measured cost, global pivoting costs and the off-grid geometry contract; proposed alternatives are explicitly distinguished from production. |
| **how many centroids the exchange needs for a given Σ band range** | [ISDF exchange accuracy](theory/isdf-exchange-accuracy.md) | the measured Σ_x error of the ISDF basis against an exact plane-wave sum, as a function of N_μ, the band range B and the pair-set rank r(B); the N_μ rule for 1 meV and 0.1 meV; why selection on the wrong pair set fails at any count; the rule that the basis is selected on the band window Σ_c and χ₀ consume, with its selector and fit-window checks. |
| **how the space group acts on ψ, G, ζ, V and W, and which tables carry it** | [Symmetry](theory/symmetry.md) · [Symmetry register](architecture/symmetry_register.md) | the Seitz action, parent-k domain and trivial view, antiunitary rows and the pair-transpose rule, orbit-packed centroids (theory); the tables, their builders, shapes, kernels and refusals (register). |
| **how the direct Hartree field is built** | [Direct Hartree field](theory/hartree.md) | sources, G-space solves, zero mode, band matrix, and self-consistent rebuild. |
| **how the imaginary-time χ₀ is integrated** | [Minimax quadrature](theory/minimax-quadrature.md) · [response rules](theory/response-laplace.md) | the gapped Laplace χ₀ behind static and PPM screening, the rules it consumes, the derived 1/d time rules on Σ's boxes, and the compact noncrossing response rule. |
| **the q→0 response tensor and the exchange head** | [S-tensor convention](theory/s-tensor-convention.md) · [LT exchange head](theory/lt-exchange-head.md) | the canonical rank-two $S_{ab}(\omega)$; the nonanalytic electron-hole exchange head and longitudinal-transverse splitting. |
| **what the velocity operator is, and how Berry curvature builds the QSGW `[A_k, Sigma_k]` velocity** | [The velocity operator](theory/qp-velocity.md) | $v = \partial_k H$ with the nonlocal and DFT+U terms and their sign; the QSGW term $D_k\Delta H = \partial_k \Delta H - i[A_k, \Delta H]$; Berry-curvature links, the covariant derivative and the outer band set; the Marzari–Vanderbilt stencil and collapsed axes; the link error and its per-map bound; the heads (`off`, `dft_velocity`, `parallel_transport`, `interband_commutator`); the four-current case; the `parallel_transport.h5` schema. |
| **how a coarse-grid W is densified onto the BSE's fine k grid** | [SR/LR densification](theory/w-srlr-densification.md) | the long-range channels, the exact dressed split $W=J+\tilde F^\dagger D\tilde F$ at every coarse q, the fitted model and the assembly that keeps coarse tiles exact; c1's analytic head is `gw.head_densify`. |
| **how HL-PPM is defined** | [HL-GPP derivation](theory/hl-gpp-derivation.md) | the single-pole ansatz of `compute_mode = hl_ppm` and its two fitted parameters. |
| **how GN-PPM is derived when the imaginary-axis matrix is non-Hermitian** | [Non-Hermitian GN-PPM](theory/gn-ppm-nonhermitian.md) | the two-residue model on a magnet, which residue each Σ branch consumes, the crossing closure's premise, and the ordered multipole fit. |
| **archival MPA theory and shared dynamic-Σ box-rule background** | [Multipole frequency integration](theory/THEORY_mpa_implementation.md) | archival theory and shared dynamic-Σ window/box-rule background (elementwise body MPA deck mode is removed; production full-frequency GW uses tangential W or CD). Rule construction: the Σ quadrature row. |
| **what the tangential W is and how many poles it needs** | [Tangential screened interaction](theory/tangential-w-model.md) | the model; its implementation is the tangential row under Architecture. |
| **how the optical GW preset chooses frequencies and compresses the pole tail** | [Shared-pole screening for a quasiparticle energy window](theory/quasiparticle-window-screening.md) | The two GW denominators, spatial directions, Hermite fit, reciprocal and magnetic tail rules, error bounds and measured quasiparticle accuracy. |
| **the Sigma quadrature problem and its constraints** | [The Sigma(omega) quadrature problem](theory/sigma-quadrature-problem.md) | separability and per-node cost, product windows, the two error currencies, node laws, acceptance, the grouped rule set per map and its request scope, the SC freeze, and refusals. |
| **how the Σ_c band sum is extrapolated past `number_bands_sigma`** | [Band extrapolation](theory/band-extrapolation.md) | where it runs (GN/HL-PPM, the scalar tangential route, and both bispinor tangential routes), the three bracket sums from one pass and their default cuts, the pooled denominator-shell model `spectral_shell` and its fit, the no-tail rule, cost, and the measured Si errors with their scope. Deck keys: the input reference. |
| **how W is completed with the bands above `number_bands`** | [Band tail of W](theory/band-tail.md) | closure moments, the static part in the Coulomb matrix, the three common poles, scaling, limits |
| **how the RPA forces are computed for all atoms at once** | [Forces from one backward pass](theory/rpa-forces.md) | the two energies and the slope as a list of cotangents, frequencies and times, the tail functional and its cotangents, stored and omitted bands backwards and what is left out between them, how states follow the atoms, the one response problem, cost, accuracy, limits. |
| **what the force of an excited electron, a hole, an exciton or a mixture of excitons is** | [Forces of excited electrons and holes](theory/exciton-forces.md) | what the weights mean, the rule for carriers that can emit an excitation, screening next to the real axis, exchange and attraction of electron and hole, what is missing, accuracy, limits. |
| **what the dynamic Σ stage delivers (the on-shell pair and diagonals, not an ω grid)** | [On-shell Σ_c](theory/sigma-on-shell.md) | the fold, the evaluation tables and their read rules, Z from the exact derivative, the antiunitary slot swap, extrapolation and head on shell, the `sigma_mnk.h5` layout, and what retired with the ω grid. |
| **how metallic (finite-occupation) screening works** | [Metallic screening](theory/metallic-mpa-screening.md) | Fermi-Dirac occupations, the occupation-weight factorization and its cancellations, occupation-window supports, the two `q->0` heads and their order of limits, and the occupation-weighted Σ. Metallic self-consistency: the Self-consistency row. |
| **how a metal's q→0 head is modelled (scalar and four-current)** | [The metallic q→0 head](theory/metal-q0-head.md) | the anisotropic Fermi-surface Lindhard response of the band velocities, the Taylor-radius intraband/interband split, the Hall part of near-degenerate pairs, the Voronoi-cell average and how the head enters Σ. |
| **what bispinor (four-current) GW is, its 1/c counting, and which terms each `bispinor_gw` route keeps** | [Bispinor (four-current) GW](theory/bispinor-gw.md) | the carrier of every vertex (two-component charge, raw-lift Pauli current) and why the charge is two-component, the charge and current sources, the Coulomb-gauge propagator, the $1/c$ order of every $\Pi$ and $W$ block and $\Sigma$ term, why `bare_transverse` is the default and exactly what it omits, the route table with its code owners, the two-centroid ISDF, the static Hall term and why it is quantized, the code contracts of the Γ head (`gw.head_correction`), the Dyson solve and the Σ entry, and which route to use. |
| **how the four-current (bispinor) self-energy treats q→0 and frequency** | [Four-current heads and frequency](theory/four-current-head-corrections.md) | the Γ-cell head of every Lorentz channel (charge `S(ω)` and its Schur fold, the bare TT tensor head, the packed static photon head with its Hall term), the `full_tangential` direct bulk head, which frequency model each channel carries, and what time-reversal breaking changes. |
| **how real-time TD-aGW is propagated in TDGW's conventions, and which integrator to use** | [TD-aGW propagation](theory/td_agw_propagation.md) · [TD-aGW interaction](theory/td_agw.md) | the equation of motion with its intraband term, the injected ΔΣ[ρ] contract and its models, the integrators (`dp54` takes TDGW's RK45 steps; `rk4`, `etdrk4`, `magnus2`, `cfm4`) and their operating points, the k-sharded layout and the `tdgw.h5` output `tdgw-pp` reads (propagation; the choice for a production run and the run log: Running TD-aGW); the ISDF COHSEX interaction ΔΣ[ρ] and the TDGW kernel export (interaction). Deck keys: the input reference. |
| **how a bundle's static W becomes BerkeleyGW `eps0mat.h5` / `epsmat.h5`, and BerkeleyGW's ε⁻¹ is projected back** | [BerkeleyGW ε⁻¹ export](theory/bgw_epsmat_export.md) | the RPA closure that makes the map exact, Coulomb whitening and passivity, the eps-sphere block, the reverse projection, the q → 0 body, wings and head, the file conventions and the cost. |
| **how a bundle's static W becomes a BerkeleyGW `bsemat.h5` kernel file** | [BerkeleyGW `bsemat.h5` export](theory/bgw-bsemat-export.md) | `bse.bsemat_export`: assembling TDA or `extended_kernel` BerkeleyGW 4.0 BSE matrices directly from ISDF pair amplitudes and static W without plane-wave pair densities. |
| **how an instantaneous GW self-energy and its collision term enter TD-aGW, and what a refresh costs** | [TD-aGW dynamical self-energy](theory/td_agw_dynamical.md) | the frozen/active split of G and χ0 (cross term included), the column-sampled one-sided MGKBA collision operator and its held coefficients and counterterm, the static limit (= Kδρ), conservation, the screening snapshots and lossless transition-bath realization, the t = 0 check on CrI3 516, and the cost per refresh. |
| **how the orbital magnetic moment is computed** | `src/psp/orbital_magnetization_THEORY.md` (in the source tree) | the modern-theory sum-over-states moment from the analytic $dH/dk$, its units and sign against the spin moment, the chemical potential and Chern term, metallic occupations, and the QSGW velocity it takes. htransform's `--color orbital` and `--velocity` totals use it ([how-to](how-to/htransform-and-exciton-bands.md)). |

### Architecture

| If you want to know… | The owner is | It is authoritative for |
|---|---|---|
| **why the code does something the way it does** | [Design decisions](architecture/decisions.md) | dated, binding rulings of the project lead. Overrides older prose *anywhere* in the tree, including this table's other rows. |
| **where a module may live, and what it may import** | [The three levels](architecture/layers.md) | L1/L2/L3 assignment, the import direction, the sanctioned exceptions, and what deliberately is *not* unified. |
| **where a source module or service package lives** | [Codebase](codebase.md) | every `src/` package and service: what it owns, its entry points, its level and its importers, one line per module, and all auto-discovered static AST lint gates (`tools/lint/`). |
| **how LORRAX reaches a vendor library** | [The FFI layer](architecture/ffi_layout.md) | every native target (the kernel catalog), the five layers, the one C++ tree and its three legs (CUDA, ROCm, CPU), which library serves each engine on each machine ([dependency matrix](architecture/ffi_layout.md#3a-the-dependency-matrix)), which cuSOLVERMp selects which communication path, which FFT engine the host library binds, the C++ phdf5 defaults, the FFI gate and vendor-GEMM contracts, the native failure modes and hard invariants, and the [`LocalFourierPlan`](architecture/ffi_layout.md#local-fourier-plan-localfourierplan) contract and CUDA/ROCm legs. |
| **which kernel computes an operation, on which hardware** | [Kernel operations](architecture/ffi_layout.md#kernel-operations) | every core kernel operation (the χ₀ and Σ k-convolutions, the W/V wedge transform, the ζ-fit and route-G kernels, the k-axis and spatial FFTs, the Green build and band-projection GEMMs, eigh, the Dyson solve, the active subspace, the contour accumulator, spin rotation, slab I/O): where the physics uses it, its CUDA, ROCm, and CPU engines with their limits, whether a plain-XLA route exists, its gate and its code. |
| **how a k-axis convolution or transform is computed** | [k-convolution](architecture/kconv.md) | the pair-convolution operation and why it runs as one fused shared-memory pass, the router (one route per platform), the factories and the twelve modes, the k-box stage, unfold on load, row passes and the `live` operand, scratch and the tile-table load, cost, refusals, what decides each kernel's NVRTC image, the numerical contract, and how to add a mode. |
| **what is compiled, when, and at what cost** | [Compilation](architecture/compilation.md) | the three kinds of compiled code (native kernels, NVRTC images, XLA programs) and the key of each; the NVRTC build service, shared `rtc::PrewarmPool`, cubin cache, release store and CUDA/ROCm ready stamps; the path of a jitted call to its executable; the persistent compile cache (armed at step 6 before mesh warmup, single-node writer short-circuit, node-local writers, warm-hit agreement and host trim), what makes it cold, its pruning, cross-rank compile agreement and the runtime's XLA flags; measured compile cost, `compile_ahead` / `compile_ahead_once`, compile-count discipline, levers, and log lines. What decides a k-convolution image is the k-convolution row; the variables are the environment-variable row. |
| **when host code may wait on, read or place a device value, and PJRT/sync barrier rules** | [Host–device sync](architecture/host_device_sync.md) | the rules (no host decision on a device value or raw `device_put` in a hot path, static trip counts, opt-in timing waits, rank-uniform compiles, no new resident copies), the PJRT strip law and master sync/flush barrier table, `LORRAX_STAGE_SYNC`, host KV-store control gathers, `transfer_guard` gates, placement cache (`device_put_process_local`) + `device_index` + `host_tree` (`test_no_raw_device_put`), one-word device decisions, While/cond/fori_loop costs and leg-specific host reads. |
| **how multi-rank reductions, rank-0 broadcasts, and tier invariance behave** | [Determinism](architecture/determinism.md) | the bitwise gate, native hardware `lxkit.ordered_psum` / `ordered_psum_scatter` wrappers (`0` slab overhead, `~1e-11–1e-12` cross-rank tolerance), rank-0 `broadcast_from_process` for replicated `eigh`, bit-exact tier invariance, and uncovered sites. |
| **when the environment may be written, what makes a shared cache safe, and how a checkout finds its FFI build** | [Start-up, environment and caches](architecture/startup_environment.md) | the full `initialize_communicator_stack()` startup order (compile cache at step 6 before 6-op `nccl_warmup`, PEP 562 lazy `__init__.py`s, host KV-store startup gathers), the env freeze at step 7b and the rc 139 root cause, the four cache rules + `lxkit.cache.atomic_write_bytes`, the node-local `0o700` flock-locked SHA-256 cache + lock-free ELF64 `PT_DYNAMIC` unbuffered front-page SONAME inspection, ROCm preload/communicator ownership, CPU malloc arenas, and the FFI source key for site recipes. |
| **which native kernels the ROCm leg runs, and each one's CUDA twin** | [ROCm leg](architecture/rocm_leg.md) | the device-bounds active-range GEMM with double-buffered XOR-swizzled FP64 MFMA tiles, $O(N\log N)$ `kdft` ($N \le 40$) k-box parity, `lorrax_lg_project`, the rocSOLVER batched eigh, the device-descriptor active subspace, and ROCm leg rules. |
| **how sharded arrays and rank-local spills reach host RAM or disk** | [SlabIO](architecture/slab_io.md) | the tile contract, `SlabIO` collective/contiguous async POSIX API **and what a call site may and may not assume of it**, close-time error agreement and the commit receipt, **the one-owner-per-file rule and the refusal that enforces it**, the launcher requirement, the striping and collective-I/O rules, the restart-read path, **the per-rank streamed & scratch offload tier** (`RankLocalScratchFile`, `QHostSpill`, `QDiskSpill`, `ZDiskSpill`, `DiskPoleSource`, `DiskVStaticSource`, `StreamedBank`, `AsyncQHostWriter`), **the HDF5 operation journal**, and SlabIO's refusals. |
| **how a logical array axis becomes a mesh-legal carrier** | [Mesh-padded axes](architecture/padding.md) | the `PaddedAxis` receipt, producer pad / consumer strip rule, spec-derived divisors, restart metadata, logical band-window provenance (`file_io.tagged_arrays.{build,write,verify}_artifact_identity`), axis-family inventory, and the complete remaining-refusal register. |
| **how restart artifacts stamp completion receipts and identity provenance** | [SlabIO §4](architecture/slab_io.md#commit) · [Mesh-padded axes §1](architecture/padding.md#contract) | `COMMIT_STATE = "lorrax_io_committed"` (`int32[1]` dataset verified by `commit_state.assert_committed`, separate from format tags) and logical-extent provenance via `file_io.tagged_arrays.{build,write,verify}_artifact_identity`. |
| **how much memory a stage needs, the 4-Class execution taxonomy, and the 3 Residency Tiers** | [Memory model](architecture/memory-model.md) | the per-rank budget and `lxkit.memory` admission, the **4-Class execution & memory taxonomy** (Class I `1× psi_parent` + 2D sub-tile, Class II `q`-parallel dense LA & 1-$q$ offload, Class III `G`-vector/WFN streaming, Class IV BSE resident $W_R$), the **3 Residency Tiers** (Tier 1 GPU, Tier 2 Host RAM, Tier 3 Disk `QStore`/`staged_q_sweep`), per-stage closed forms (route-G charge fit, 2-GEMM `V_q`, `mb <= 1020` / donated Dyson & `eigh`, 2D sub-tile `Σ`), invisible allocations, and the communication/weak-scaling model. |
| **when a rank/spectrum may be truncated, and what refuses if it may not** | [Rank truncation](architecture/rank_truncation_policy.md) | the one criterion (`common/rank_criterion`), the degeneracy closure (`common/spectral_closure`) and its band-axis twin (`common/band_degeneracy`); the certified κ ceiling and its measurements; **what gates nothing**; the site register with each site's certification status; and the two dials. |
| **how Coulomb centroid refinement works (`--refine auto\|coulomb`, ES-NUFFT, fine lattice)** | [Coulomb centroid refinement](architecture/coulomb_refinement.md) | the Coulomb-weighted objective and probe estimator ([physics](architecture/coulomb_refinement.md#physics)), the auto-count / density-start / L-BFGS pipeline ([pipeline](architecture/coulomb_refinement.md#pipeline)), the 2-D sharded face-step evaluation & gradient ([refine_face](architecture/coulomb_refinement.md#refine-face)), bounded device caches & native JAX ES-NUFFT evaluation ([caches](architecture/coulomb_refinement.md#caches)), and exact fine-lattice orbit closure & downstream gates ([symmetry](architecture/coulomb_refinement.md#symmetry)). |
| **how the ζ fit runs and shards data (route G & face-ψ)** | [μ-batch & face-ψ ζ fit](architecture/zeta_fit_mubatch.md) | the `C_q` normal equations, factor tiers, μ-batch route G (G-space pair GEMM, plane k-convolution, `ZStore`/`ZDiskSpill`, 2-GEMM/3-GEMM `V_q` finalize), current-channel tile loops, local/distributed solve boundaries, and planner per-rank costs. |
| **how exact finite-occupation response uses the two-face carrier** | [Fractional χ₀ response face](architecture/fractional_chi0_response_face.md) | the contour kernel and ordered-pair scan, carrier layouts, band-weight supports, schedule, communication, cost and refusals. |
| **how the tangential W is sampled, reduced, stored and consumed** | [Tangential model](architecture/tangential_model.md) | route admission, the response bank (shared-node group rules, line-support panels selected in the producer), the scalar local and face rounds, the store schema, the scalar Σ consumer, and the per-phase byte model. The model itself: [tangential W](theory/tangential-w-model.md). |
| **how the bispinor (four-current) tangential W is built and consumed** | [Tangential W for bispinor sectors](architecture/bispinor_tangential_w.md) | the CC/TT/CT sector model and its treatment ceiling, the sector carrier, the photon bank, the per-map route (q-local or staged rounds of min(n_q, P) parents), the staged construction (GEMM stages, eigh stacks on route (c) or the mesh), the sector store and residence, the sector Σ consumer (three windows, W(τ) on the irreducible q, the constant, the Γ head, factor placement), and a worked CrI3 P64 byte budget. |
| **what the four-current (bispinor) layer calls, and what each object's shape and sharding is** | [Four-current wiring](architecture/four_current_wiring.md) | the five routes and their admission, the stage-by-stage objects (ζ fits by channel, `V_q` tiles, packed `χ_0`, the Dyson solve, the Γ completion, Σ) with producer, shape and sharding, the envelope, and the refusals. Physics belongs to the theory rows. |
| **how fixed-memory Davidson is planned** | [Planned Davidson](architecture/iterative_eigensolvers.md#planned-davidson) | the callable and data API, fixed-capacity storage, scratch planning, status and the device contract. |
| **how the full (non-TDA) BSE is solved iteratively** | [Structure-preserving Davidson](architecture/iterative_eigensolvers.md#structure-preserving-davidson) | the paired trial space and its projected pencil, what it guarantees, the stability margin and the unstable-root solve, the host loop on planned buffers with its collective table, and the measured domain. Its BSE route and input keys: [BSE](architecture/bse.md#solvers). |
| **what known engineering & physics limits remain open for v1.1** | [Open seams & v1.1 limits](architecture/open_seams.md) | tracked register of active engineering ceilings and physics gaps (tangential Stage-4 `20×M` & `model.h5:factor` residency, WFN synchronous Lustre floor, DFT+U `hubbard_ops.py` zero-test prototype warning, QE SOC HSE06 Kramers noise, `w_bse` `W_R` ceiling, `exciton_bands`/non-TDA limits, metals limits, C++ `KleadChiUnfoldQ` `1 GiB` forwarder). |
| **how the opt-in ISDF-free plane-wave GW stages work** | [Real-space (ISDF-free) GW](architecture/plane_wave_gw_stages.md) | unwired `gw.plane_wave_pipeline` / `gw.plane_wave_screening` / `gw.mixed_basis_pair_convolution`: CLI flags, normalizations, limits, validation against ISDF/BGW, and live `GATE`s (`GATE pw-pipeline-antiunitary`, `GATE pairconv-scalar-partner`, `GATE screened-coulomb-cutoff`). |
| **how compact pseudopotential coupling is applied** | [The NSCF Hamiltonian](architecture/nscf_hamiltonian.md) | how `psp.run_nscf` applies $H_k$: the compact nonlocal coupling with its canonical SOC channel blocks, the batched application and the per-k schedule. |

### Services

| If you want to know… | The owner is | It is authoritative for |
|---|---|---|
| **which capabilities are services** | [Substrate services](architecture/services.md) | the service inventory, layering boundary, and which services expose or hide backend choice. Individual caller contracts live on the service pages below. |
| **how distributed dense linear algebra is requested** | [`distrib_la`](services/distrib_la.md) | the layouts, plan/factor/solve and matmul contracts, panel and face products, the polar factor, workspace queries and refusals, which library serves each operation, automatic `decide_route` routing, the guard ladder and how to add a backend. |
| **how GEMM contracts active intervals in fixed distributed buffers** | [Active ranges](services/distrib_la.md#active-ranges) | the interval API, descriptor views, batch support, native workspace and validation. |
| **how shared subspace algebra is planned** | [Active subspace](services/distrib_la.md#cgs2) | the fixed-capacity buffers, the store / projected eigh / project / reconstruct / Gram operations, memory and synchronization. |
| **how reusable block orthogonalization is planned** | [CGS2 orthogonalization](services/distrib_la.md#cgs2) | the CGS2 interval API, native coefficient reductions, aliases and workspace scope. |
| **how crystal symmetry data is represented and applied** | [`symmetry_maps`](services/symmetry_maps.md) | the top-level API, canonical maps and actions, storage boundaries, unfold contracts, and TRS checks. |
| **how Coulomb kernels and q=0 cell averages are selected** | [`vcoul`](services/vcoul.md) | dimensional kernels, exact slab q=0 rule (`wigner_seitz_polygon`), tensor-cell sampling, and refusals. |
| **how wavefunctions are loaded** | [`wfn_loader`](services/wfn_loader.md) | header and coefficient surfaces, eager/collective backends, raw-row metadata, and loader validation. |
| **how ζ files are read** | [`zeta_loader`](services/zeta_loader.md) | the `zeta_q.h5` format contract, the header surface, the collective slab read and the local read. |
| **how frequency quadrature rules are obtained** | [`minimax`](services/minimax.md) | the single public `minimax` namespace and its target-specific contracts: screening, MPA damped line/rectangles, Sigma denominator boxes, tangential value/derivative response, finite-temperature Matsubara response, GN-PPM odd-node augmentation, and the analytic damped-line reciprocal constructor. It owns node selection and certificates; drivers own physical geometry and units. |

### Developer

| If you want to know… | The owner is | It is authoritative for |
|---|---|---|
| **how to run the test suite and what a change must pass** | [Contributing](contributing.md) | the suite command, the static gates and the pre-push checklist. |
| **what each test file checks, and how a test process seals the source closure** | `tests/README.md` (repository) | the `conftest.py` source-closure seal, the static AST suites, the hsuite fixture and one line per focused CPU test. |
| **what runtime traps, GPU micro-patterns, and systemic bug classes to avoid** | [`docs/dev/QUALITY_PATTERNS.md`](dev/QUALITY_PATTERNS.md) | 5 LORRAX runtime traps, 10 systemic bug classes ([`#systemic-bug-classes`](dev/QUALITY_PATTERNS.md#systemic-bug-classes), anchors `#bug-class-1`–`#bug-class-10` with AST vs unit/stress enforcement and BAD-vs-GOOD failure signatures), GPU data-movement micro-patterns ([`#gpu-data-movement`](dev/QUALITY_PATTERNS.md#gpu-data-movement)), and the GATE refusal format. |
| **what the GW driver and `gw.gw_config` guarantee to their callers** | [GW driver and configuration contracts](dev/gw_config_contracts.md) | the driver invariants of `gw.gw_jax` and the parsing, self-energy, screening, layout, band-count, four-current and head contracts of `gw.gw_config`. Deck keys and their defaults are the input reference. |
| **how contour-deformation $\Sigma_c$ (`compute_mode = cd`) is integrated and streamed** | [CD frequency integration](dev/cd_frequency_integration.md) | the `gw.cd` contour identity, bank $\chi^0$ rules and band windows, banded Hermite residues, chunk/band-tile streaming (`LORRAX_CD_BAND_TILE`), checkpoints, and parse/runtime gates. |
| **how to rename a deck key, flag, identifier or HDF5 name** | [Renaming](dev/renaming.md) | the four retirement registries (`src/runtime/renames.py`, `src/common/deck_toml.py`, `src/gw/downfold_config.py`, `src/bse/bse_deck.py`) plus the sweep (an old deck key, value or flag refuses with "`old` is now `new`", old HDF5 names stay readable), the procedure, its checks and how it lands on a moved main. |

`docs/dev/` holds the developer notes linked above. It is not part of the
rendered site (`exclude_docs` in `mkdocs.yml`), so read those pages in a
checkout. Contributors and coding agents should also read `AGENTS.md` in the
repository root for the 4-Class architecture, pre-code invariants, and Task → Owner router (full module map: [Codebase](codebase.md)).

> **No page here can tell you what a run resolved.** Several knobs interact,
> and two of them (`XLA_PYTHON_CLIENT_ALLOCATOR`,
> `XLA_PYTHON_CLIENT_PREALLOCATE`) are read only before the backend starts,
> after which `os.environ` is a false witness: two runs with byte-identical
> environments have reported `bytes_limit` 11.805 GB and 0.000 GB. The
> driver report records the active scientific choices from the resolved
> runtime; when allocator, library or capability detail matters, rerun with
> `LORRAX_DEBUG_PRINT=1`, which renders the full measured inventory
> ([an annotated example](environment/overview.md#startup-block)).
