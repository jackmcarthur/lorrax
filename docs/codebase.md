# Codebase map

This page says where each part of LORRAX lives: every package under `src/`
and `services/`, what it owns, how it is entered, and who imports it, then
one line per module. It is for a developer or agent about to read or change
the source. For substrate service boundaries and single-owner backends, see
[substrate services](architecture/services.md). What a
module may import is a rule, owned by [the three levels](architecture/layers.md);
contracts, equations and run policy live on the owner pages of the
[documentation register](index.md#register).

## The tree

| directory | holds |
|---|---|
| `src/` | the application: 15 packages, importable with `src/` on `PYTHONPATH` |
| `services/<name>/src/<name>/` | 7 standalone packages, each with its own `pyproject.toml`; some add `bench/` drivers and `docs/` |
| `tests/` | the driver-level suite `tests/hsuite` and the static rule gates ([contributing](contributing.md)) |
| `config/` | machine recipes: environment, native builds, the Perlmutter module |
| `tools/`, `scripts/` | generators and maintenance scripts (for example `tools/gen_input_reference.py`) |
| `docs/` | this documentation |

## Packages at a glance

Each package has a level (L1 physics, L2 numerical routines, L3 substrate;
`tools/lint/test_layering.py`). Imports run downhill only, so an L3 package may be
imported by anything, an L2 package by L1 and L2 code, and an L1 package only
by L1 code. A service is reached through its top-level package and nowhere
else.

| package | level | owns | entry points | imported by |
|---|---|---|---|---|
| `gw` | L1 | the GW and QSGW driver: ζ orchestration, $V_q$, screening (tangential, contour deformation, plasmon pole, ladder), Σ, the $q\to0$ heads, SC maps, downfolding | `python -m gw.gw_jax`, `gw.kin_ion_io`, `gw.downfold_cli`, `gw.epsmat_cli`, `gw.eqp_bgw`, `gw.plane_wave_pipeline` (opt-in) | `bse`, `bandstructure`, `file_io`, `psp`, `centroid`, `isdf`, `lxkit.deck_doctor` |
| `bse` | L1 | the Bethe–Salpeter equation: kernels, TDA and full solvers, absorption, exciton bands, the $W_\mathrm{BSE}$ ladder | `python -m bse.bse_jax`, `bse.exciton_bands`, `bse.bse_w_exact` | `gw.screening_bse`, `file_io.restart_bundle` (both lazily) |
| `bandstructure` | L1 | band interpolation (htransform), fine-k wavefunctions for the BSE, band operators | `python -m bandstructure.htransform` | `bse` |
| `centroid` | L1 (`kmeans_isdf` L2, `distribution` L3) | ISDF centroid selection: weighted k-means, sketched QRCP pruning, the sampling metric | `python -m centroid.kmeans_cli` | `gw`, `bandstructure` (htransform nodes) |
| `isdf` | L1 | ζ-fit primitives (pair Grams, $C_q$ conditioning, the μ-batch route) and the nodal htransform basis | library | `gw`, `bandstructure`, `bse`, `centroid` |
| `psp` | L1 | the plane-wave DFT layer: $T$, $V_\mathrm{loc}$, $V_\mathrm{NL}$, DFT+U and XC operators, pseudopotentials, radial tables, the preprocessing and mean-field drivers | `python -m psp.get_onebody_mtxels`, `psp.get_dipole_mtxels`, `psp.run_nscf`, `psp.run_dense_h`, `psp.run_sternheimer`, `psp.orbital_magnetization` | `gw`, `bandstructure`, `common`, `file_io`, `solvers` |
| `cli` | L1 (pure stdlib) | unified `lorrax <subcommand>` command-line dispatcher | `lorrax`, `python -m cli` | nothing |
| `postprocess` | L1 | WFN → `WFN_qp.h5` rotation | `python -m postprocess.rotate_wfn_to_qp` | nothing |
| `tdagw` | L1 | real-time TD-aGW in TDGW's conventions: the equation of motion, the injected ΔΣ[ρ] models (TDGW kernel, low-rank, the ISDF COHSEX model of a GW restart), the jitted k-sharded propagator, TDGW's file formats | `python -m tdagw.tdgw_jax`, `tdagw.kernel_export`, `tdagw.tdgw_bridge` | nothing |
| `file_io` | L1 readers and writers; L3 transport | SlabIO (the sharded HDF5 transport) and every format: the restart bundle, Σ outputs, model stores, `dipole.h5`, `kin_ion.h5`, WFN | library | `gw`, `bse`, `psp`, `bandstructure`, `centroid` |
| `common` | mixed: L1 physics helpers, L2 `rank_criterion`, `spectral_closure`, `pivoted_cholesky`, L3 collectives and glue | shared helpers: collectives, sharding and FFT glue, timing, units, WFN transforms, parallel-transport kernels | library | every package |
| `solvers` | L2 | iterative eigensolvers and spectral methods with no physics: Davidson, simple Lanczos, KPM, pseudobands, Sternheimer CG | library | `bse`, `psp` |
| `mixing` | L2 | fixed-point acceleration: Anderson | library | `gw.sc_iteration` (the SC loop) |
| `runtime` | L3, except two modules (below the table) | process bootstrap, the driver session and report stream, padding receipts, compiled-memory checks, environment grammar & freeze, source closure, in-process chain runner, the fixed streaming tile | library; every driver calls `runtime.initialize_communicator_stack()` first (`python -m runtime.chain` for in-process chains) | every driver |
| `ffi` | L3 | the bridge to native libraries: loading and attestation, capability gates, FFT and k-convolution router, GEMM, parallel HDF5, the contour accumulator; the C++ sources | library; `ffi/cpp/stage/seal_bundle.py` seals a native bundle | `gw`, `bse`, `common`, `file_io`, `psp`, `bandstructure` |

`runtime.chain` and `runtime.cli_seam` are not named in the
layer map (`tools/lint/test_layering.py`), so they take the L1 default; the
rest of `runtime` (including `runtime.tiles`) is L3.

## `src/gw`

| Module | Role |
|---|---|
| `__init__.py` | Package marker for GW and COHSEX drivers. |
| `_bank_coulomb.py` | Coulomb resource authentication, root algebra, staged roots, and multi-group root holder extracted from `response_bank.py`. |
| `_bank_moments.py` | High-frequency exact bare moments and moment-bank stage extracted from `response_bank.py`. |
| `band_tail.py` | Bands above `number_bands` in W (`w_band_tail`): the two stages around the tangential W model and the common-pole Σ_c sweep ([theory](theory/band-tail.md)). |
| `band_tail_algebra.py` | Dense algebra of the band tail for a group of q: moments to the static response, pole model to the common-pole residues; on mesh faces, or whole matrices per device. |
| `band_tail_crystal.py` | The band tail's q-independent part: the edge, the rebuilt Kohn-Sham potential, projectors and orbital tables. |
| `band_tail_electrons.py` | The bands above `number_bands_sigma` in the sum over G (`sigma_band_tail`): one Ritz trial for all states, closures minus stored bands ([theory](theory/band-tail.md#electrons)). |
| `band_tail_fields.py` | Potentials of the interpolation vectors against the band tail's orbital tables, one q at a time: the moment matrices, and the transpose that turns matrices into tables. |
| `band_tail_moments.py` | What the band tail's closure moments need that does not depend on q: orbital tables on the FFT grid and per-atom nonlocal kernels. |
| `band_tail_orbitals.py` | The band tail's orbitals split over the ranks: density, tables, and the values of single states. |
| `band_tail_samples.py` | W from eight complete samples on the imaginary axis with the band tail in them (`w_imaginary_samples`): fixed frequencies and energies, the stored bands' response from exponential sums, the two stages of the algebra, Σ_c of the stored internal states as weighted exchange sums ([theory](theory/band-tail.md#samples)). |
| `_bank_quadrature.py` | Response quadrature rules, frequency stream binding, SubTile2D selection, and group integration extracted from `response_bank.py`. |
| `_screening_io.py` | 1-q host/disk screening I/O, SlabIO/SlabPrefetcher pooling, and operator staging helpers extracted from `screening.py`. |
| `_screening_plan.py` | Automatic host-staging planner, memory peak estimators, and Class II ψ-face vacation extracted from `screening.py`. |
| `_tdgw_window_sigma.py` | Band-window dynamical $\Sigma_c$ and non-equilibrium populations for TD-aGW extracted from `ppm_sigma.py`. |
| `band_extrapolation.py` | Plans and evaluates self-energy band-window extrapolations. |
| `band_partition.py` | Builds the three-way QSGW band partition. |
| `cd/__init__.py` | Contour-deformation frequency integration for the GW driver (production route). |
| `cd/chi0_rules.py` | χ₀ rules of the contour-deformation route (bank quadrature on the CD axis). |
| `cd/laws.py` | Contour-deformation laws for Σ_c in the full-matrix layout. |
| `cd/rule.py` | Imaginary-axis quadrature of the CD route: two-panel tan-mapped Gauss–Legendre rule. |
| `cd/sigma.py` | Σ_c(ω) by contour deformation on the ISDF W(z). |
| `centroid_k_unfold.py` | Contracts raw-parent k blocks on the orbit-packed centroid basis. |
| `chi0_kernels.py` | Independent-particle $\chi_0$ kernels (minimax, fractional-contour, and 4-current face streams) extracted from `w_isdf.py`. |
| `cohsex_sigma.py` | Orchestrates the static self-energy path. |
| `comm_model.py` | O(1) collective cost model used by the planners. |
| `compute_vcoul.py` | Dispatches Coulomb-matrix construction by dimensionality. |
| `contour_accumulator.py` | The contour accumulator `A[o] += p[o]·c` of the response-bank streams, in XLA. |
| `degen_average.py` | Averages band quantities over degeneracy blocks. |
| `downfold.py` | Builds and applies reduced interaction bases. |
| `downfold_cli.py` | Command-line entry point for interaction downfolding. |
| `downfold_config.py` | Parses and validates downfold configuration. |
| `downfold_report.py` | Rank-zero 92-column report and host-only preflight for downfolding. |
| `downfold_run.py` | Orchestrates the 1-q Q_ibz streaming downfold pipeline and W0_lr backfill. |
| `dynamic_sigma.py` | Post-processes frequency-dependent self-energy data. |
| `efermi.py` | Resolves occupations and Fermi levels. |
| `epsmat_cli.py` | Driver: BerkeleyGW `eps0mat.h5` / `epsmat.h5` from a bundle's static W (`mode = export`), or BerkeleyGW's ε⁻¹ projected on the bundle's ζ (`mode = project`); `python -m gw.epsmat_cli`. |
| `epsmat_config.py` | Parses and validates the `[epsmat]` input file. |
| `epsmat_export.py` | The ζ-space W ↔ BerkeleyGW ε⁻¹(G, G′) maps, one q at a time: Coulomb whitening, the eps-sphere block, the reverse projection. |
| `eqp_bgw.py` | Writes BerkeleyGW-compatible quasiparticle tables. |
| `fermi_surface.py` | Builds finite-occupation Fermi-surface quadrature. |
| `forces/driver.py` | Forces from one backward pass (`rpa_forces`, `gw_density_file`): reads the weights of the carriers, runs both energies and writes the two files ([theory](theory/rpa-forces.md)). |
| `forces/bands.py` | Stored bands in the forces: the separable terms of χ₀ and Σ, the first-order mixing of states, and the two operators that act on internal and outer states. |
| `forces/closure.py` | Omitted bands in the forces: the band tail's closure run backwards, by JAX through its functions of one orbital. |
| `forces/exterior.py` | Pairs of omitted transitions outside of the interpolation space in the RPA correlation energy (`rpa_forces_outside`): second order in the interaction in closed form from the density and the kinetic-energy density, and its slope as an addition to the closure's table ([equations](theory/rpa-forces.md#outside)). |
| `forces/energies.py` | The RPA correlation energy, $E_x-E_{xc}$ and the GW energy of electrons and holes, each with its slope. |
| `forces/head.py` | The cell of the q grid around Γ in the forces (`head_correction = full`): dielectric tensor with wings, its average over the cell, and what velocity, wings and energies leave on the orbitals ([equations](theory/rpa-forces.md#head)). |
| `forces/kernel.py` | Exchange and attraction of electron and hole in the forces: reads `exciton_gradient.h5` of `bse.bse_gradient` and makes what the backward pass takes, the slopes in the orbitals on the FFT grid ([equations](theory/exciton-forces.md#kernel)). |
| `forces/matrices.py` | Matrices of one q and one frequency for the forces: response, screening, the tail functional, and their cotangents. |
| `forces/meanfield.py` | From the slope of an energy to forces: one linear response problem for all atoms, the ionic potential, the average over the space group. |
| `forces/planewaves.py` | Orbitals as plane-wave rows split over all ranks: products with matrices, overlaps, products on the FFT grid summed over k. |
| `forces/preparation.py` | What all forces of one ground state share: levels, fields, closure moments, sums over stored bands, and matrices that wait on the host. |
| `forces/quadrature.py` | Frequencies and times of the forces: χ₀ on the imaginary axis, and the internal line of Σ_c for carriers inside the bands. |
| `gflat_memory_model.py` | The route-G ζ-fit planner and the centroid-load tile rule. |
| `greens_function_kernel.py` | Builds the parent Green operators (`build_G_parents`, `build_G_tau`, the `face_green_product` SUMMA) and moves them with symmetry actions. |
| `gw_config.py` | Defines, parses, and validates GW runtime configuration. |
| `gw_init.py` | Loads inputs and orchestrates initialization stages. |
| `gw_init_vcoul.py` | Bare-Coulomb `V_q` initialization, validation, and host/disk staging extracted from `gw_init.py`. |
| `gw_jax.py` | Main GWJAX command-line driver. |
| `gw_output.py` | Serializes driver results and provenance. |
| `hartree.py` | The direct (Hartree) field of the occupied states, as band matrices. |
| `head_channel.py` | Places head-channel data on nonzero-q layouts. |
| `head_correction.py` | Constructs the Gamma-point head correction. |
| `head_densify.py` | Densifies arrays whose divergent head is stored separately. |
| `head_fit.py` | Host-only scalar pole fitting for the $q \to 0$ Coulomb head (pure NumPy/LAPACK, zero JAX imports). |
| `hl_ppm.py` | True G-space $f$-sum-rule Hybertsen–Louie plasmon-pole model (HL-PPM) projected into ISDF. |
| `isdf_fitting.py` | Runs the route-G ζ fit and writes `zeta_q.h5` (`fit_zeta_to_h5`). |
| `kin_ion_io.py` | Produces and reads kinetic-plus-ionic matrices. |
| `ladder_head_fit.py` | Certified scalar head for the tangential physical density ladder. |
| `ladder_tangential.py` | Feeds physical R/A ladder samples, exact slopes/moments and a matched Γ head into the common tangential constructor and Σ path. |
| `lr_channels.py` | Dressed long-range channels of the static W at every coarse q. |
| `minimax_config.py` | Defines shared minimax and sigma-quadrature settings. |
| `minimax_screening.py` | Adapts certified minimax rules to screening windows and fitted kernels. |
| `mixed_basis_pair_convolution.py` | Pair convolution of two plane-wave-sphere operators onto a response sphere; real-space path only. |
| `mpa/__init__.py` | Package for pole-model and tangential Σ execution. |
| `mpa/poles.py` | Pole storage backends (`MemoryPoleSource`, `DiskPoleStore` / `DiskPoleSource` over `RankLocalScratchFile`) for GN/HL-PPM and tangential Σ. |
| `mpa/sector_sigma.py` | Ordered photon sectors in the common Σ frequency-quadrature executor. |
| `mpa/sigma.py` | Executes a tangential/PPM Σ plan with the GN spatial kernel (facade + dispatch). |
| `mpa/sigma_pole_source.py` | Pole-source adapters and 1-q / subtile pole staging for `mpa/sigma.py`. |
| `mpa/sigma_synthesis_tau.py` | Tau-kernel bracket loops and on-shell/band-count reducers for `mpa/sigma.py`. |
| `mpa/sigma_tangential.py` | Tangential W synthesis and window-realization paths extracted from `mpa/sigma.py`. |
| `mpa/sigma_windows.py` | Derives dynamic Σ frequency windows from the fitted pole geometry. |
| `photon_direct_head.py` | First-order direct bulk photon head from the dipole vertex. |
| `photon_layout.py` | Defines the packed current-channel array layout. |
| `photon_sigma.py` | Evaluates self-energy contributions in the packed current layout. |
| `plane_wave_pipeline.py` | One-shot real-space (ISDF-free) GW stages, ψ(G) → χ₀ → W → Σ_x, Σ_c(ω); `python -m gw.plane_wave_pipeline` (not wired). |
| `plane_wave_screening.py` | Screened interaction W_q(G, G') on the plane-wave response sphere, per wedge q (not wired). |
| `ppm_accumulators.py` | Accumulates plasmon-pole self-energy terms. |
| `ppm_pipeline.py` | Orchestrates plasmon-pole setup and evaluation. |
| `ppm_sigma.py` | Evaluates the GN-PPM correlation self-energy. |
| `ppm_tau_kernel.py` | The shared device τ kernel of dynamic Σ (plasmon pole, tangential). |
| `ppm_windows.py` | Dynamic-Σ branch records and the Σ broadening (η) resolver. |
| `production_report.py` | Renders the human-readable production configuration report. |
| `qgrid_symmetry.py` | Resolves q-grid symmetry policy and index tables. |
| `qp_support.py` | The sampled Σ(ω) support: where the dynamic Σ grid reaches, padded then held. |
| `qsgw_density.py` | Builds density state for QSGW iterations. |
| `qsgw_head.py` | Builds finite-link velocity and head data for QSGW. |
| `qsgw_utils.py` | The QSGW Σ_xc build, the one-shot `solve_qp` seam (Σ_xc + V_H, no QP root) and matrix I/O helpers. |
| `quadrature_log.py` | Records the quadrature rules a run used, for the production report. |
| `response_bank.py` | Response-bank algebra for the tangential construction. |
| `response_pencil.py` | Device-side Hankel shift pencils (`batched_chol_qr2` + Hermitian dilation `eigh_local`) for tangential rule construction. |
| `restart_q_storage.py` | Stores the producer's q parents and the record that authenticates their unfold. |
| `restart_state.py` | Structured GW restart state machine, requested-output reconciliation, and rank-0 metadata checklist. |
| `sc_iteration.py` | Runs one self-consistent iteration map. |
| `start_levels.py` | Filled levels of the DFT start at another energy in $G$ and $W$ (`level_shift`). |
| `sc_report.py` | Self-consistent loop main-log formatting: map rows and convergence table. |
| `sc_state_identity.py` | Map-0 QP identities from multiplet-projector overlaps. |
| `scissor.py` | Applies and reports scissor corrections. |
| `screening.py` | Plans and executes screening calculations. |
| `screening_bse.py` | The GW-side stage of `screening_diagrams = w_bse` / `w_rpa_resolvent`. |
| `sigma_box_plan.py` | Denominator-box quadrature plan for dynamic Σ(ω). |
| `sigma_dispatch.py` | Dispatches one self-energy call per resolved compute mode. |
| `sigma_x_bispinor.py` | Implements bare-current exchange routes for spinor inputs. |
| `stage_inventory.py` | Pre-run GN-PPM / shared GW stage memory inventory from deck sizes. |
| `static_gauge_response.py` | Builds packed static-gauge response inputs. |
| `static_screening.py` | Static W(0) and its q→0 head: an RPA Dyson solve for a BSE restart without W0, or the retained tangential model at ω = 0 for the W0 persist. |
| `subtile_stream.py` | A node rule evaluated sub-tile by sub-tile: the loop of the direct χ₀ stream and of Σ τ, with orbit-cut row passes. |
| `tangential_capacity.py` | Device-byte accounting for one tangential construction. |
| `tangential_constructor.py` | Constructs the physical tangential W (Hermite/Ritz). |
| `tangential_directions.py` | Selects directions and builds the per-parent state panels. |
| `tangential_execution.py` | Runs tangential equations on the full x/y mesh. |
| `tangential_gates.py` | Measured gates and diagnostics of a constructed tangential model. |
| `tangential_head.py` | Evaluates current Gamma tangential W and routes its scalar head through the common head and `gw.mpa` pole-sigma owners. |
| `tangential_head_scalar.py` | Scalar-port head adapter to the common Hermite/Ritz construction. |
| `tangential_incident.py` | Resolves the two-eV incident screening weight for the ordered optical parent. |
| `tangential_local.py` | Runs tangential parent rounds, one parent per rank. |
| `tangential_ordered_batch.py` | Projects complete ordered positive branches on their q-owning devices. |
| `tangential_ordered_delivery.py` | Constructs and checks positive ordered optical branches before native publication. |
| `tangential_ordered_support.py` | Finite passive-RPA spectral support from the first two bare FFT moments. |
| `tangential_ordered_tail.py` | Nested optical and exterior projection of one stored positive ordered-GW branch. |
| `tangential_pencil.py` | Builds resolvent-identity pencil columns for the tangential construction. |
| `tangential_recipe.py` | Tangential-model input recipe and gate table. |
| `tangential_reduction.py` | Ritz reduction of the tangential pencils. |
| `tangential_screening.py` | Deck-driven tangential screening stage. |
| `tangential_sectors.py` | Charge/current cross pencils on parent-local stacks. |
| `tangential_tail.py` | Positive high-frequency resolvent reduction for the reciprocal charge response. |
| `v_q_bispinor.py` | Builds the packed bare-current interaction operator. |
| `v_q_g_flat.py` | Builds Coulomb matrices from flattened reciprocal-space data. |
| `v_source.py` | Unified `VSource` streaming contract for GPU-resident, `QHostSpill`, and `DiskVStaticSource` (`SlabIO`) bare-Coulomb `V_q` faces. |
| `w_dyson.py` | Distributed/local Dyson solvers and `W_q` post-processing extracted from `w_isdf.py`. |
| `w_isdf.py` | Orchestrates independent-particle response and screened interaction stages (facade). |
| `w_photon.py` | Four-current / transverse photon screening helpers extracted from `w_isdf.py`. |
| `wavefunction_bundle.py` | Bundles wavefunction arrays and band-basis projections. |

## `src/common`

| Module | Role |
|---|---|
| `__init__.py` | PEP 562 lazy top-level re-exports (`Meta`, `get_enk_bandrange`, `RYD_TO_EV`, `EV_TO_RYD`). |
| `async_io.py` | A single-worker host dispatcher with bounded back-pressure. |
| `band_degeneracy.py` | Finds degeneracy blocks and validates band-window boundaries. |
| `bispinor_diag.py` | The one diagnostic environment switch of the bispinor (four-current) path. |
| `bispinor_init.py` | The two bispinor carriers: the raw kinetic-balance lift (current vertices) and the large-block carrier $[\psi_L;0]$ (charge vertices). |
| `centroid_basis.py` | The in-memory centroid order: whole symmetry orbits per shard. |
| `chi_from_dipole.py` | Builds response data from dipole matrix elements. |
| `collectives.py` | Wraps process collectives, KV-store metadata gathers, host spills, and communicator warm-up. |
| `contract_bands.py` | Contracts band axes under explicit chunking with `ordered_psum_scatter`. |
| `coulomb_sphere.py` | The per-q bare-Coulomb G-sphere in the padded WFN layout. |
| `deck_toml.py` | Unified `lorrax.in` / `lorrax.toml` TOML deck parser and BerkeleyGW-aligned schema mapper (pure stdlib). |
| `device_index.py` | Replicated `int32` device scalars placed once per `(mesh, i)` with 0 XLA compiles. |
| `fft_helpers.py` | Provides the canonical sharded real/reciprocal FFT factories and re-exports the k-conv router. |
| `four_current_model.py` | Defines shared packed-current model vocabulary and validation. |
| `fourier_plan.py` | `LocalFourierPlan`: one local separable DFT with restricted per-axis supports. |
| `gamma_matrices.py` | Supplies spinor gamma-matrix conventions. |
| `gpu_utils.py` | The run budget from this card's readers (`lxkit.memory.resolve`), the room, and host memory detection. |
| `grouped_layout.py` | Describes grouped array layouts and transformations. |
| `gvec_fft_box.py` | Maps reciprocal-vector spheres to and from FFT boxes. |
| `host_read.py` | `host_tree`: one bit-exact device-to-host read of a pytree of small replicated device arrays. |
| `host_spill.py` | Host and rank-local disk spill plumbing (`HostSpill`, `QHostSpill`, `QDiskSpill`, `QDiskSpillRowView`; L3, zero collectives). |
| `input_preflight.py` | Upfront rank-0 input-file existence/size/HDF5 preflight and shared `INPUT FILES` table via `rank0_read`. |
| `jax_compile_cache.py` | Configures and audits JAX compilation caches, compile agreement, and `compile_ahead`. |
| `jax_profile.py` | Controls bounded JAX profiling captures. |
| `kq_mapping.py` | Builds k/q index mappings. |
| `log.py` | The `lorrax.*` loggers, their structured extras, and the three handlers a driver session installs (main log, rank stream, JSON sidecar). |
| `memory_plan.py` | Unified pre-run `MEMORY PLAN` evaluator (`_evaluate_gw_stage_model`, `build_downfold_memory_plan`) shared with runtime admission. |
| `meta.py` | Stores system metadata shared by calculation stages. |
| `mtxel_sweep.py` | Evaluates matrix elements in bounded sweeps. |
| `parallel_transport.py` | Constructs band-subspace parallel-transport links. |
| `pivoted_cholesky.py` | Implements shared pivoted-Cholesky selection helpers. |
| `preprocessing_output.py` | Writes preprocessing reports and provenance. |
| `production_report.py` | The rank-zero main log every driver report subclasses: stream, header, Devices, files table, closing line. |
| `progress.py` | Renders rank-aware progress lines on the `lorrax.progress` logger. |
| `provenance.py` | Defines provenance stamps and validation helpers. |
| `psi_G_store.py` | Maintains the host-resident reciprocal-wavefunction cache. |
| `q_store.py` | Unified 3-tier `QStore` abstraction (`DeviceQStore`, `HostQStore`, disk-backed `QStore`; L3) for leading-q sharded tensors. |
| `q_sweep.py` | `staged_q_sweep`: canonical bounded `B_q = k·P` / 1-$q$ host/disk-staged $q$-sweep engine with overlapped `.prefetch()` and async D2H writeback. |
| `rank_criterion.py` | Applies the shared numerical-rank criterion. |
| `report_blocks.py` | Pure text blocks of the main log (header, Devices, outputs table, closing line) and their primitives. |
| `sanity.py` | Runs scientific sanity checks and diagnostics. |
| `scientific_output.py` | Formats shared scientific output records. |
| `sharding_fit.py` | A `PartitionSpec` that divides the extents in hand. |
| `spectral_closure.py` | Closes truncation cuts over spectral degeneracies. |
| `sphere_fft.py` | `SphereBoxPlan`: canonical owner of 3-D wavefunction G-sphere ↔ FFT-box & off-grid NUFFT transforms. |
| `stage_plan.py` | Static up-front stage memory planner (`StagePlan`, `choose_q_tier`; L3) decided once at stage entry. |
| `staged_reshard.py` | Implements staged collective reshards. |
| `timing.py` | Records scoped timing measurements. |
| `units.py` | Defines unit conversions. |
| `wfn_layout.py` | Describes wavefunction shardings and layout conversions. |
| `wfn_transforms.py` | Loads and transforms wavefunctions in band chunks. |
| `ws_images.py` | Per-pair Wigner–Seitz images of a coarse k-grid supercell. |

## `src/centroid`

| Module | Role |
|---|---|
| `__init__.py` | Package marker for centroid selection. |
| `candidates.py` | The prune's candidate plumbing: WFN faces at the candidates, k batches, orbit emission and the select refusal. |
| `charge_density.py` | Averages a grid field over the space group (`symmetrize_on_grid`). |
| `count_rule.py` | Charge ISDF centroid count rule from density overlap tolerance. |
| `distribution.py` | Distributes centroid work and selected points. |
| `es_nufft.py` | Native JAX Barnett Exponential-of-Semicircle (ES) Type-2 3D NUFFT. |
| `face_gram.py` | General tiled TRS and Hermitian $k+q$ Gram contraction for the FACE owners route. |
| `face_grid.py` | Single-pass orbital sampling, pullback, and shared L2 FACE device primitives. |
| `face_projection.py` | General band-parallel FACE probe projection across arbitrary `(nk, nq, ns, nb, P)`. |
| `face_split.py` | General load-balanced multi-GPU owner Cholesky and probe split for FACE. |
| `kmeans_cli.py` | Command-line entry point for centroid generation. |
| `kmeans_isdf.py` | Density-weighted periodic k-means (Lloyd) of the selection. |
| `kmeans_plot.py` | Produces centroid diagnostics and plots. |
| `production_output.py` | Writes centroid-production reports and provenance. |
| `refine_descent.py` | `--refine coulomb`: L-BFGS of an orbit-closed set in its reduced orbit variables, rows on the fine lattice. |
| `refine_face.py` | Gen-2 2-D sharded 1-$q$ face Coulomb-refinement step: TRS `9→5`, real TRIM `dpotrf`/`dpotrs`, all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG, streamed `FACE_NUFFT` ([refine face step](architecture/coulomb_refinement.md#refine-face)). |
| `refine_probes.py` | `--refine coulomb`: Coulomb-coloured probes projected onto the pair densities on the mesh. |
| `refine_sketch.py` | Band-sketch projections (`ChunkMixer`, `mix_band_chunks`, `spread_mixed`, `ShardedCarriedBands`) for `refine_face` wavefunction intake. |
| `refine_stage.py` | `--refine coulomb`: the stage (the run's Coulomb kernel, q stars, refusals, closure verdict, receipt). |
| `sampling_metric.py` | Resolves stored-k sampling weights and quadrature tables. |
| `sketch_select.py` | Prunes the candidate pool by orbit-blocked QRCP on a Gaussian sketch of the q = 0 pair matrix. |

## `src/file_io`

| Module | Role |
|---|---|
| `__init__.py` | PEP 562 lazy top-level file-I/O re-exports. |
| `_collective_io_guard.py` | Canonical transferable async/deferred I/O lifecycle guard (`CollectiveIOGuard`, L3). |
| `_disk_spill.py` | Internal rank-local async POSIX disk spill containers (`QDiskSpill` and `ZDiskSpill`, L3). |
| `_rank_local_scratch.py` | `RankLocalScratchFile`: single owner of ephemeral rank-local POSIX scratch spills (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`; `unlink_on_open=True`, `<= 256 MiB` stage cap). |
| `_slab_io_contig.py` | Internal contiguous async POSIX I/O engine behind `SlabIO` (`open_prefetch`, `async_contig`, `early_alloc`, `QDiskSpill`, `ZDiskSpill`). |
| `_slab_io_ffi.py` | Implements the native SlabIO transport binding. |
| `_slab_io_rank.py` | SlabIO's per-rank streamed tier: an operator written segment by segment and read back by output. |
| `_slab_io_serial.py` | Implements serial SlabIO transport. |
| `bgw_bsemat.py` | BerkeleyGW 4.0 `bsemat.h5`: schema, header, and matrix datasets. |
| `bgw_epsmat.py` | The BerkeleyGW 4.0 `epsmat.h5` / `eps0mat.h5` format: schema, G order, writer. |
| `centroids.py` | Loads centroid tables through one format and symmetry entry point. |
| `commit_state.py` | Persistent completion receipt for collective artifact writes. |
| `dipole.py` | The `dipole.h5` format: the q → 0 velocity matrix, band energies, finite-q terms. |
| `epsreader.py` | Reads BerkeleyGW `eps0mat.h5` / `epsmat.h5` (the `wcoul0_source = epshead` head). |
| `h5_journal.py` | Records bounded HDF5 operation journals. |
| `hdf5_owner.py` | Enforces one process owner for an HDF5 file. |
| `hybrid_metadata.py` | Single-source-of-truth hybrid DFT starting-point provenance (`exx_fraction`, screening, functional metadata on `WFN.h5`). |
| `io_timing.py` | Optional per-rank SlabIO wall trace. |
| `isdf_header.py` | Reads and validates ISDF HDF5 headers. |
| `kin_ion.py` | Writes `kin_ion.h5`; its readers are in `restart_bundle`. |
| `mf_header.py` | Reads mean-field metadata headers. |
| `onebody.py` | Canonical container helpers for unified `onebody.h5` artifacts (`/kin_ion`, `/dipole`, `/parallel_transport`, optional `/hall`; L3-clean). |
| `parallel_transport.py` | Reads and writes parallel-transport data. |
| `paths.py` | Resolves configured input and output paths. |
| `qe_save_reader.py` | Reads bounded Quantum ESPRESSO save-directory metadata. |
| `qe2wfn.py` | Direct parallel QE `*.save/` → BerkeleyGW `WFN.h5` converter (`O_DIRECT` / `SlabIO` / `h5py-mpio` backends; `python -m file_io.qe2wfn`). |
| `qp_wfn.py` | Reads and writes quasiparticle wavefunction data. |
| `restart_bundle.py` | Reads the GW restart bundle (`file_io` re-exports `read_bgw_vcoul` from `vcoul`). |
| `tangential_store.py` | Tangential model and construction-scratch I/O. |
| `sigma_checkpoint.py` | The sweep-checkpoint schema, written by a one-shot tangential sweep: on shell `tmp/sigma_checkpoint_oneshot_on_shell.h5` (pair and slots), under `sigma_omega_grid_debug = true` `tmp/sigma_checkpoint_oneshot.h5` (cubes); and the SC loop's `sc_seed/sc_checkpoint.h5`. |
| `sigma_output.py` | Writes self-energy and quasiparticle outputs. |
| `slab_io.py` | Exposes sharded slab reads and writes. |
| `static_gauge_head.py` | Reads and writes static-gauge head data. |
| `tagged_arrays.py` | Writes the restart bundle: restart state, W0, head scalars, parent wavefunctions, and artifact provenance (`build_artifact_identity`, `write_artifact_identity`, `verify_artifact_identity`). |
| `wfn_basis.py` | Provenance of wavefunctions sampled on an ordered centroid basis (`WavefunctionBasisReceipt`). |
| `wfn_writer.py` | Writes wavefunction files. |

## `src/bse`

The BSE contract is [BSE](architecture/bse.md); this table only says where each part lives.

| Module | Role |
|---|---|
| `__init__.py` | Package marker for the BSE. |
| `absorption_common.py` | Shared absorption helpers: dipole slicing to the window, the ⟨0\|r̂\|S⟩ contraction, Lorentzian, JDOS, Kramers–Kronig, `.dat`/`.h5` writers. |
| `absorption_haydock.py` | ε₂(ω) by the Haydock continued fraction on the TDA BSE; library code that `bse.bse_jax` calls with `haydock = true`. |
| `bse_davidson_helpers.py` | Start subspace and diagonal preconditioners for `solvers.davidson.davidson` on the BSE vector layout. |
| `bse_deck.py` | BSE deck keys: BerkeleyGW `absorption.x` and `kernel.x` names, read from the deck. |
| `bse_densify.py` | Coarse-to-fine densification of the BSE bundle under `kgrid_fine`, its window dipoles included. |
| `bse_gmres.py` | Shared matvec operands, the GMRES resolvent solve with the spectral deflation the W_BSE ladder reuses, and the diagonal preconditioner. The FEAST eigensolver was retired 2026-11-27; the file name is historical. |
| `bse_gradient.py` | What the forces need of excitons (`exciton_weights`): amplitudes, density matrix and pair distribution, the slope of the TDA energy in $W(0)$, in `exciton_gradient.h5` for `gw.forces`. |
| `bse_head.py` | The q = 0 Coulomb head: its scalars and their rank-one injection. |
| `bse_io.py` | Compatibility facade: re-exports names from `bse_window`, `bse_head`, `bse_densify`, `bse_loading` and the window names of `common.band_degeneracy`. |
| `bse_jax.py` | The BSE driver: `python -m bse.bse_jax`. |
| `bse_solve.py` | `solve_bse_sharded`: the TDA Davidson; non-TDA hands off to `bse_nontda` (dense, or the Davidson with `full_solver='davidson'`). |
| `bse_loading.py` | Reads a GW restart into a BSE bundle: window, padding and q = 0 head; builds a missing static W(0) through `gw.static_screening` when the restart has none. |
| `bse_nontda.py` | Structure-preserving full (non-TDA) eigensolver: the Davidson route (`full_bse_solver = davidson`, the default) and the dense build (`full_bse_solver = dense`, the reference). At a finite pair momentum (`data['partner']`) it builds the two operand sets of $\mathcal K$ (`operand_sets`), measures all four dense blocks and runs the Davidson's unpaired form. |
| `bse_preconditioner.py` | Transition energies, the exchange pair amplitude and the exchange spin weight. |
| `bse_qp_rotation.py` | Quasiparticle-rotated BSE transition basis (`bse_jax qp_rotations_file`). |
| `bse_ring_comm.py` | The BSE mesh, shardings, folded RPA control, and physical R/A density-response matvec with one shared direct-rung field for both bra decodes. |
| `bse_stack_matvec.py` | The trial-stack TDA matvec, the non-TDA pair applier (with `partner` an independent antiresonant input and second exchange vertex; with `head_tensor` the exchange head in both blocks), and the full-BSE matvec built on it. |
| `bse_w_exact.py` | Finite-q physical pair payloads and the shared shifted solves, exact slopes/moments, density sources/readouts; also the folded RPA control. |
| `bse_window.py` | The band window, its padding, the `eqp_corrections` re-slice and the `eigenvectors.h5` writer. |
| `bsemat_algebra.py` | BerkeleyGW head/wing/body of the static W from stored ISDF tensors. |
| `bsemat_cli.py` | Driver (`python -m bse.bsemat_cli`): LORRAX static W → BerkeleyGW 4.0 `bsemat.h5`. |
| `bsemat_export.py` | LORRAX static W → BerkeleyGW 4.0 `bsemat.h5` (TDA or extended). |
| `exchange_path.py` | Exchange tiles V_Q along an exciton momentum path. |
| `exciton_bands.py` | Finite-momentum exciton bands E_S(Q), Tamm–Dancoff or, with `full_bse = true`, the full BSE; `python -m bse.exciton_bands`. |
| `head_resolvent.py` | The ladder's q = 0 micro-reducible tensor Ξ_ij(z), with matched physical velocity source/readout. |
| `qp_apart.py` | `python -m bse.qp_apart`: quasiparticle states of the filled and of the empty bands, each kind for itself, for `qp_rotations_file`. |
| `report_lines.py` | Pure text blocks of the BSE and exciton-band main logs: facts in, lines out. |
| `vq_interp.py` | Arbitrary-Q bare-exchange tile V_Q. |
| `w_ladder.py` | Ladder-corrected W_BSE(z) for `screening_diagrams = w_bse`. |
| `w_omega_chain.py` | W_q(ω) from one block-Lanczos chain; called by `bse_w_exact`. |

## `src/bandstructure`

The method and the flags: [band interpolation and exciton bands](how-to/htransform-and-exciton-bands.md).

| Module | Role |
|---|---|
| `__init__.py` | Package marker. |
| `_chunk_eval.py` | Shared chunked `f(H)` evaluation engine (`should_force_face_route`, `size_qbatched_batch`, `size_face_batch`, `run_chunked_eval`) for `bse_setup` and `fh_interp`. |
| `htransform.py` | The htransform driver: `python -m bandstructure.htransform`; band coloring and grid moments. |
| `fh_interp.py` | The $f(H)$ interpolation library: the node set (`htransform_nodes`), the $f$-transform, `build_fH_R` (with the back-map), the per-pair WS code tables, the top-block solve and its route admission, the path solve, Newton inversion, the QP rotation of the compact state. |
| `bse_setup.py` | Fine-k wavefunctions at the coarse centroids from the same $f(H)$ (`compute_wfns_fi`), for BSE densification and exciton bands. |
| `orbital.py` | Band operators (spin, orbital character, the stored velocity), their interpolation, the path orbital moments and coarse orbital totals, and the grid spin moments. |
| `production_report.py` | The rank-0 report `htransform.out`. |

## `src/isdf`

| Module | Role |
|---|---|
| `__init__.py` | Exposes the ζ-fit and centroid-Gram primitives. |
| `core.py` | ISDF primitives: ψ and centroids → ζ interpolation vectors, pair Grams ([μ-batch & face-ψ ζ fit](architecture/zeta_fit_mubatch.md)). |
| `cplus.py` | $C_q^+$ by rank truncation: the one conditioning seam of the charge fit. |
| `pair_kernels.py` | The pair-projector GEMM of the μ-batch ζ fit. |
| `route_g.py` | Route-G μ-batch pair-Gram and plane-FFT kernels extracted from `zeta_mubatch.py`. |
| `zeta_mubatch.py` | The μ-batch ζ fit, route G: $Z_q(G)$ by centroid batches ([μ-batch fit](architecture/zeta_fit_mubatch.md)). |
| `zstore.py` | `ZStore` / `ZDiskSpill` host- and disk-backed ζ-fit storage extracted from `zeta_mubatch.py`. |
| `galerkin.py` | The nodal basis of htransform: values at an orbit-closed node set, the orbit-tied quadrature metric, the Löwdin frame, the back-map targets, its artifact. |

## `src/psp`

A namespace package (no `__init__.py`).

| Module | Role |
|---|---|
| `dft_operators.py` | The plane-wave DFT Hamiltonian: build, apply, differentiate (kinetic velocity included). |
| `dft_precond.py` | Davidson preconditioner and initial guess for the DFT Hamiltonian. |
| `dft_scalars.py` | Scalar DFT matrix-element normalization, kinetic diagonal, and spin degeneracy. |
| `get_dipole_mtxels.py` | The dipole driver: the q → 0 velocity matrix `dipole.h5` and the parallel-transport artifact. |
| `get_onebody_mtxels.py` | Unified single-pass one-body preprocessing driver: writes `/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall` into `onebody.h5`. |
| `gvec_utils.py` | G-vector bookkeeping. |
| `h_dft.py` | $H\psi$ as a black box for Davidson. |
| `hubbard_ops.py` | QE's DFT+U operator $V_U(k)$ and its k derivative. |
| `ionic_gspace.py` | G-space setup of the ionic potentials and core charge, and their gradient in the positions of the atoms. |
| `nscf_input.py` | Parses an NSCF input file. |
| `operator_checks.py` | Preflight checks before DFT operators are built. |
| `orbital_magnetization.py` | Orbital magnetization (modern theory) from a spinor WFN; a driver. Theory: `psp/orbital_magnetization_THEORY.md`. |
| `orbital_response.py` | Orbital moments from a given velocity. |
| `pseudos.py` | Pseudopotential loading, element lookup, atom assignment. |
| `radial_tables.py` | Builds the radial Hankel tables from the species data. |
| `run_dense_h.py` | The complete-basis WFN: dense $H_k$, full eigh, every band ([complete-basis WFN](how-to/complete-basis-wfn.md)). |
| `run_nscf.py` | NSCF driver: Davidson eigenstates and pseudobands → `WFN.h5`. |
| `run_sternheimer.py` | Insulating Sternheimer driver for the $G = 0$ source column $\chi_{G'0}(q, 0)$. |
| `scf_potential.py` | Builds the self-consistent DFT potential, and the ionic potential of `kin_ion` with the xc of the core charge (`nlcc`). |
| `species.py` | Radial data from UPF files. |
| `vnl_ops.py` | The nonlocal pseudopotential operator and its analytic k derivative. |
| `xc.py` | Exchange–correlation potentials by automatic differentiation. |
| `radial/` | Radial transforms (`radial_jax`), QE-convention solid harmonics (`solid_harmonics`), spin–orbit projector algebra (`build_projectors_qe`). |
| `upf/` | UPF parsing: `load_upf`, `normalize`, and the generated data model `upf_model_2_0_1` of the UPF 2.0.1 schema (`qe_pp-2.0.1.xsd`, `UPF-v.2.0.1-format.md` beside it). |

## `src/solvers`

Level L2: none of these modules knows what a band or a k point is.

| Module | Role |
|---|---|
| `__init__.py` | Exposes the KPM and Chebyshev helpers. |
| `davidson.py` | Host API of the one planned Davidson implementation. |
| `davidson_fixed.py` | Planned block Davidson with local or distributed vector storage. |
| `lanczos.py` | `simple_lanczos_eig` (spectral bounds) and the physical-support start block. |
| `bse_sp_davidson.py` | Structure-preserving block Davidson for the full BSE problem over a pair applier: paired eigenvectors, stability margin, unstable roots; `paired=False` is the form for $\mathcal K z = \Omega\Sigma z$ at a finite pair momentum, and the preconditioner can apply the Olsen correction. |
| `moment_tail.py` | Positive spectral tail from four moments: Ritz sum, confinement of the zeroth moment, common-pole residues. |
| `subspace_numerics.py` | Scale-relative rank discovery shared by the eigensolvers. |
| `chebyshev.py` | Chebyshev expansion and KPM utilities. |
| `dos.py` | Matrix-free density of states by KPM. |
| `pseudobands_v2.py` | Galerkin–Ritz pseudobands with Gauss-quadrature energies. |
| `projectors.py` | Jitted subspace projectors for the Sternheimer solve. |
| `sternheimer_precond.py` | Teter–Payne–Allan preconditioner. |
| `sternheimer_solve.py` | The level-shifted CG Sternheimer solve; it applies `psp.dft_operators` (a registered layer exception). |
| `time_integrators.py` | Jitted ODE steppers: SciPy-exact Dormand–Prince 5(4) with dense output, RK4, Krogstad ETDRK4, exponential midpoint and CFM4 Magnus steps, Strang splitting, the fixed-step scan. |

## `src/tdagw`

Real-time TD-aGW ([propagation](theory/td_agw_propagation.md),
[interaction](theory/td_agw.md)). The propagator modules and the interaction
modules meet at one contract, ΔΣ = `apply(params, rho, t)`.

| Module | Role |
|---|---|
| `__init__.py` | Package marker for the TD-aGW interaction model and propagator. |
| `tdgw_jax.py` | Driver: TDGW deck in, `tdgw.h5` + `tdgw.toml` out. |
| `td_config.py` | Parses and validates the TD-aGW deck (TDGW's `tdgw.toml` plus `[lorrax]`). |
| `stages.py` | The driver's stages: header and operators, ΔΣ model, outputs, propagation, report. |
| `td_system.py` | Builds the TD system, energies and position operators from a GW restart bundle. |
| `td_log.py` | The resolved run report, progress rows and collision refresh receipts. |
| `eom.py` | The equation of motion, the intraband commutator and TDGW's measurements. |
| `propagate.py` | The jitted, k-sharded chunk program around the integrators of `solvers.time_integrators`. |
| `collision.py` | The column-sampled one-sided MGKBA branch operator, equilibrium counterterm and held affine collision flow. |
| `dynsig.py` | The instantaneous self-energy stages and collision refresh: frozen/active sweeps, basis dressing and screening snapshots ([theory](theory/td_agw_dynamical.md)). |
| `keldysh_rational.py` | Small-matrix transfer products, sharp, retarded Dyson feedback and causal Schur/Sylvester projection, independently checked against real-frequency integration. |
| `snapshot_screening.py` | Full-rho projected polarization with bounded joint Loewner/causal-basis refits, or explicit spectral-pinched lossless transition-bath screening; screened response/noise checks and paired Keldysh realizations ([theory](theory/td_agw_dynamical.md#lossless-transition-bath)). |
| `snapshot_collision.py` | General biorthogonal interaction factors and column-sampled GW coefficients in projected density vertices. |
| `snapshot_runtime.py` | Distributed Coulomb projection, streamed full-band vertices and converged joint/frozen snapshots. `hf_reference_window` authenticates the captured kinetic/ionic + Hartree + Fock baseline; `bare_hf_coherent_model` installs routed bare exchange, its exact head increment and the explicit HF/reference convention. |
| `self_energy.py` | The ΔΣ[ρ] contract and its models: none, dense TDGW kernel, low-rank, the ISDF adapter. |
| `tdgw_io.py` | TDGW's formats: header reader, operator rebuild, `kernel.h5`, `tdgw.h5` writer, the field expressions. |
| `model.py` | The ISDF COHSEX interaction ΔΣ[Δρ] of a GW restart bundle. |
| `kernel_export.py` | Writes a dense TDGW `kernel.h5` from the ISDF model. |
| `tdgw_bridge.py` | Runs TDGW with the ISDF model as its ΔΣ. |

## `src/cli`, `src/mixing`, and `src/postprocess`

| Module | Role |
|---|---|
| `cli/__init__.py` | Unified `lorrax <subcommand>` command-line dispatcher (pure stdlib at import time). |
| `cli/__main__.py` | Enables `python -m cli <subcommand>` invocation alongside the `lorrax` console script. |
| `mixing/__init__.py` | Package marker for fixed-point acceleration. |
| `mixing/acceleration.py` | Anderson acceleration (the SC loop). |
| `postprocess/__init__.py` | Package marker for postprocessing utilities. |
| `postprocess/rotate_wfn_to_qp.py` | `WFN.h5` + `qp_wfn_rotations.h5` → `WFN_qp.h5`, on the WFN's own k wedge. |

## `src/runtime`

| Module | Role |
|---|---|
| `__init__.py` | `initialize_communicator_stack()`: the one startup call every driver makes before importing JAX. |
| `aot_memory.py` | The compiled per-rank peak memory of a kernel, cuFFT/hipFFT/kminor scratch included. |
| `blas_env.py` | OpenBLAS spin tuning (`OPENBLAS_THREAD_TIMEOUT`) and CPU malloc arena cap (`M_ARENA_MAX=2`), verified per library (`GATE blas_spin`). |
| `chain.py` | In-process multi-stage LORRAX driver chain (`python -m runtime.chain`). |
| `cli_seam.py` | Answers `--help` and refuses bad arguments before the runtime starts. |
| `env_flags.py` | The canonical boolean environment-variable grammar. |
| `env_guard.py` | Freezes process-environment key additions at startup step 7b (`GATE env-frozen`). |
| `jax_support.py` | Refuses a JAX/JAXLIB stack outside the supported leg windows (0.12 series; 0.9.1 also accepted on ROCm). |
| `launch_env.py` | Self-sufficient per-rank launch environment setup (GPU binding, MPICH/CUDA cache/cudart shim defaults; pure stdlib). |
| `network_env.py` | Launch topology, Slurm host lists and the site profile (`config/<site>/site.toml`) applied before JAX and NCCL start. |
| `ordered_exit.py` | Ordered collective process teardown for every `P > 1` entry point. |
| `padding.py` | Mesh-padded axes: logical-to-carrier receipts, zero padding, masks ([padding](architecture/padding.md)). |
| `pjrt_log_filter.py` | Removes known benign runtime notices from stderr. |
| `production_stream.py` | One production stdout stream per driver invocation. |
| `renames.py` | Single table of renamed deck keys, values, CLI flags, and HDF5 names. |
| `run_session.py` | One driver invocation: report, stdout, timing, refusal, file table. |
| `source_closure.py` | Seals one coherent source tree of the application and its services (stdlib-only). |
| `tiles.py` | The fixed 1 GiB tile (`TILE_BYTES`), `tile_units`, and compile-safe budget cap `static_cap_bytes`. |
| `vendor_kernels.py` | Vendor first-use policy: persistent kernel stores (rocFFT) and synchronous ROCm `rocblas_initialize` preload. |
| `xla_memory.py` | XLA's GPU memory pool: its configuration and whether its numbers are real. |

## `src/ffi`

The design, every native target and the build: [the FFI layer](architecture/ffi_layout.md).

| Module | Role |
|---|---|
| `__init__.py` | The per-process FFI dials, by name. |
| `_services.py` | Puts the service packages on the import path for bare-source imports. |
| `gate.py` | `Gate`: one environment-gated, rank-local native capability; announce or refuse. |
| `fft.py` | Batched flat-k 3-D FFT and the k-convolution router. |
| `gemm.py` | Vendor-BLAS batched GEMM. |
| `lg_project.py` | Fused shard-local little-group Reynolds projector (`lorrax_lg_project`: CUDA NVRTC, ROCm hipRTC, CPU OpenMP) with exact XLA reference. |
| `io.py` | Parallel-HDF5 (MPI-IO) transport, behind SlabIO. |
| `common/` | Locating, loading and registering the shared libraries (`ffi_loader`, `families`); dtype helpers; a byte-exact broadcast through the JAX distributed store. |
| `cpp/` | The C++ sources by target (`cufft`, `kdft`, `hipfft`, `fftw`, `cublas`, `cblas`, `active_gemm`, `cusolvermp`, `rocsolver`, `scalapack`, `elpa`, `mesh`, `phdf5`, `lg_project`, `active_subspace`), the build scripts, the build gates, and `stage/seal_bundle.py`, which seals a two-library bundle. |

## `services/`

Each service is a standalone package at `services/<name>/src/<name>/`; LORRAX
reaches it through its top-level package only. The linked pages own the
caller contracts ([substrate services](architecture/services.md)).

| service | level | owns | extras |
|---|---|---|---|
| `distrib_la` | L3 | distributed dense linear algebra on the `('x','y')` mesh: plans, GEMM and SUMMA panels, eigh, Cholesky, LU, polar factor, with cuSOLVERMp, rocSOLVER, ScaLAPACK, ELPA and pure-JAX (`native2d`) backends ([contract](services/distrib_la.md)) | `bench/` |
| `lxkit` | L3 (`deck_doctor` L1) | the foundation the services share: capability gates, the absent-versus-broken probe vocabulary, loop-carry marking (`mark_varying`), process-local placement, native-provider attestation, the cache root; `python -m lxkit.deck_doctor` preflights a deck | |
| `minimax` | L1 | runtime quadrature rules: screening, Σ box rules, response-bank rules, their certificates ([contract](services/minimax.md)) | |
| `symmetry_maps` | L1 | the space group of a deck: k-grid reduction, IBZ ⇄ full-BZ tables, unfolds, q-grid time-reversal policy, the QE-schema binding ([contract](services/symmetry_maps.md)) | |
| `vcoul` | L1 | the bare and truncated Coulomb interaction, mini-BZ averages, the Coulomb sphere, BerkeleyGW `vcoul` parsing ([contract](services/vcoul.md)) | |
| `wfn_loader` | L1 | ψ(G) from `WFN.h5`, by host read or collective MPI-IO ([contract](services/wfn_loader.md)) | |
| `zeta_loader` | L1 | the `zeta_q.h5` reader and format contract ([contract](services/zeta_loader.md)) | |

## Static AST lint gates (`tools/lint/`)

All auto-discovered `tools/lint/test_*.py` suites are run by `bash tools/release_check.sh` (no GPU required):

| gate | enforces |
|---|---|
| `test_layering.py` | L1 → L2 → L3 import direction and service top-level-only boundaries |
| `test_startup_hygiene_lint.py` | blocks startup latency regressions: no import-time `initialize_communicator_stack()` in libraries/new CLIs, PEP 562 lazy `__init__.py` hubs (zero top-level JAX/NumPy/SciPy/h5py), no `multihost_utils.process_allgather` in startup/FFI, no `invalidate_caches()` in loops or `packages_distributions()`, no blocking `.wait()` in NVRTC staging/runtime, `ensure_jax_compile_cache()` before `prepare_mesh()`, no top-level NumPy in CLI pre-runtime modules |
| `test_compile_hygiene_lint.py` | blocks compile-time/HLO regressions: no `jax.jit` inside runtime loops, no banned dynamic `static_argnames`/`static_argnums`, no Python-unrolled bracket loops in Sigma kernels, no multi-axis `>= 4`-index `jnp.arange` fancy indexing, no `> 4`-operand `jnp.einsum`, no unjitted eager `shard_map(...)(...)`, XLA GPU `HloEvaluator` scan-barrier hygiene |
| `test_collective_determinism_lint.py` | no raw `lax.psum` / `psum_scatter` / `pmean` outside `lxkit.collectives` (must use `ordered_psum` / `ordered_psum_scatter` or `# exact-reduce:`), plus cross-rank collective determinism |
| `test_host_transfer_chunking_lint.py` | no direct `.copy_to_host_async()` outside `common/collectives.py` (enforces `<= 512 MiB` PJRT pinned-pool cap) |
| `test_hdf5_slab_io_hygiene.py` | all bulk HDF5/POSIX contiguous I/O goes strictly through `SlabIO`; zero raw `pread`/`pwrite`/`H5Dget_offset`/`ALLOC_TIME_EARLY` or silent `OSError`/`KeyError` drops |
| `test_no_raw_device_put.py` | no new raw `jax.device_put` outside `lxkit.placement` / `common.collectives` |
| `test_no_replicated_nb2.py` | Invariant #8: no replicated `O(N_k N_b²)` / `O(N_μ²)` shardings, whole-matrix host gathers, or pickling sharded arrays |
| `test_no_device_array_global_caches.py` | no module-level/global caches retaining concrete `jax.Array` handles or recycled `id()` keys |
| `test_numpy_mixed_indexing_lint.py` | forbids mixed basic+fancy NumPy indexing shape-transposition traps |
| `test_mesh_divisibility_lint.py` | enforces mesh-divisible padding and forbids upward exact-divisor loops on rough extents |
| `test_ram_fs_agreement_lint.py` | single owner `common/gpu_utils.py` for `/proc/meminfo`/cgroup/SLURM RAM probes; cross-rank agreement on memory and filesystem branches |
| `test_thread_collective_safety_lint.py` | zero off-main-thread JAX/NCCL/MPI/collective-HDF5 dispatch; unconditional future drains |
| `test_collective_temp_and_slice_lint.py` | enforces chunked `lax.scan` gathers and bans unchunked trailing slices on collectives |
| `test_chunk_scaling_lint.py` | scale-proof chunk & block sizing (`80 Ry` / `200k` safe; no `max(1, cap // big_dim)` floors) |
| `test_delete_aliasing_lint.py` | guards potentially aliasing `.delete()` calls (`out is not inp`) and ownership contracts |
| `test_dense_la_and_shardy_lint.py` | enforces Dense-LA Meta and Shardy panel-sharding invariants across `src/` and `services/*/src/` |
| `test_hardcoded_cap_and_headroom_lint.py` | requires explicit `headroom_target_bytes=` on `select_subtile_2d_grid` and blocks unguarded `1×1 axis` short-circuits before subtile routing |
| `test_internal_imports_and_callbacks_lint.py` | enforces internal-import boundaries, lazy-export tables, module attributes, and `make_array_from_callback` hygiene |
| `test_solver_and_error_hygiene_lint.py` | zero discarded FFI solver `info`, zero silent `except: pass` on physics/budget/provenance, `.success` checks on `least_squares`, zero module-level `jax.jit`, C++ NVRTC `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` & `lock_wait_ms` |
| `test_spill_and_backend_hygiene_lint.py` | Rules 9A–9E & 10C.3: `RankLocalScratchFile` single scratch-spill owner, concrete `QHostSpill`/`QDiskSpill`/`QDiskSpillRowView` guard, `<= 256 MiB` stage cap, PHDF5 `has_side_effect=True`, `COMMIT_STATE=1` abort guard, CUDA/ROCm backend hygiene |
| `test_wave32_canonical_guards_lint.py` | Rules 10A–10E: zero blocking memory/collective probes inside traced JAX bodies, zero unbucketed live `room` in compiled cache keys, single owners for `_scratch_dir` & room helpers, logical `b4_logical`/`b_id_4_user` provenance, strict face->`None` `real_rows` polarity, `QDiskSpill` prefetch/sweep discipline, and multi-node `src/ffi/fft.py` KV locality (`_cubin_cache_locality`, `host_tag`, `eff_rank`) |
| `test_wfn_fft_centralization_lint.py` | centralizes wavefunction 3-D G-sphere ↔ FFT-box transforms in `common.sphere_fft.SphereBoxPlan` and forbids ad-hoc direct-DFT phase GEMMs |
| `test_eigh_owner.py` | no direct `jnp.linalg.eigh` in `src/` (must call `distrib_la.eigh_local`) |
| `test_fft_shardmap_context.py` | `local_{i,}fftn3` called only inside a `shard_map` builder (or ratcheted exception) |
| `test_runtime_first.py` | `runtime` (and `blas_env.tune_at_import`) imported before `numpy`/`scipy`/`jax`/`h5py` |
| `test_runtime_cli_imports.py` | runtime library modules never import standalone CLI drivers |
| `test_env_grammar.py` | single boolean env-var grammar (`runtime.env_flags`) |
| `test_env_registry.py` | every `LORRAX_*` env read has a `docs/reference/env_vars.md` row |
| `test_nested_call_arity.py` | every call to a nested `def` supplies all required parameters |
| `test_crossfile_requests.py` | single `initialize_communicator_stack()` per driver and cross-file contracts |
| `test_docs_register.py` | every published doc is in `mkdocs.yml` `nav:` and every `docs/index.md` register link/anchor resolves |
