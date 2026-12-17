# LORRAX 1.1 Roadmap & Engineering Backlog

Tracked engineering backlog following the LORRAX `v1.0.0` (`898cd9848`) and `v1.0.1` releases. Completed `v1.0.1` milestones are marked `[x]`; remaining items are grouped by priority for `v1.1`.

## Completed in `v1.0.1`

- [x] **HSE06 exact-exchange velocity commutator (`v_hyb = v_DFT + D_k(alpha * Sigma^x_hyb)`):** `lorrax qe2wfn` stamps `dft_functional`/`exx_fraction`/`screening_parameter` onto `WFN.h5` (with `data-file-schema.xml` fallback), and `lorrax gw` automatically computes the ISDF $\Sigma^x_{\mathrm{hyb}}$ Berry-link commutator so `head_correction = "full"` works directly on hybrid-functional starting points.
- [x] **QSGW rotated-orbital `downfold` & accuracy-sized CUR (`n_points = "auto"`):** Both `mode = "overlap"` and `mode = "cur"` rotate into the QSGW eigenbasis via `sigma_mnk.h5` (`/qp_rotations`), accuracy-sized CUR replaces rank-only `AUTO_HAZARD`, and `lorrax bse` consumes downfolded QSGW bundles directly with sub-meV parity.
- [x] **BSE Haydock–Nex square-root terminator, adaptive early stopping & Haydock-only mode (`number_eigenvalues = 0`):** Eliminates fine-broadening Gibbs ringing, stops early once the spectrum converges within `haydock_tol`, and allows skipping Davidson cleanly.
- [x] **`hsuite` migrated to canonical 1.0 pathways:** All 20 stages run on `lorrax.in` TOML + `onebody.h5` with `:qp_rotations/` verified end-to-end.
- [x] **Metal `TODO(metal-*)` occupation-support hygiene & output-log polish:** Replaced integer `ifmax` assumptions in `meta.py`/`head_correction.py`/`ppm_sigma.py` (catching Gamma-only and MP metals), fixed `qsgw` auto `sc_head_update` discovery of `onebody.h5`, and tightened driver logs.
- [x] **Perlmutter CFS `lorrax/1.0.1` & `louiegroup_qe7.6_env/7.6` modules verified post-maintenance.**

## High Priority (for `v1.1`)

1. **Expand `hsuite` (`tests/hsuite/chain.py`) coverage**
   - Core 1.0 migration (`lorrax.in` TOML, `onebody.h5`, `:qp_rotations/`) shipped in `v1.0.1`.
   - Remaining: add GPU E2E stages for `onebody --with-hall`, `downfold`, `rotate-wfn`, `w_bse`, `cd`, `exciton-bands --vq-mode refit`, and `interp-points --density-mode current`.

2. **Lower Tangential Stage-4 HBM ceiling (`20× M`), `v1.0.1` perf hotspots & Wave 32 deferrals**
   - Compress/stream `spole.gram_reduction` and `passivity_held` (`src/gw/screening.py:331-343`, currently ~20× $16 N_\mu^2/P$, capping 1-node tangential band capacity at ~60% of GN-PPM) toward GN-PPM's ~5× $M$ envelope.
   - Stream tangential `model.h5:factor` per `(b, c)` slab inside Seam D `SubTile2DGrid` `"axis"` $\Sigma^c$ (`docs/architecture/execution_taxonomy.md:173-176`).
   - Fuse static + probe $\chi^0(0, i\omega_p)$ into a single sweep (halving GN-PPM $\chi^0$ GEMMs/gathers) and add async `SlabIO.open_prefetch` for WFN band chunks.
   - **Preproc & host-RAM hotspots observed in `v1.0.1` 16-GPU CrI₃ (`600b`, `30.2 GB WFN.h5`):** (a) rank-0 serial k-means took ~145 s before Coulomb refinement while ranks 1–15 waited on `lorrax/host-gather/v1/8`; (b) refinement probe construction read all `1,260` WFN bands (`65 s`) rather than capping at `number_bands = 600`; (c) host RSS peaked at `60.98 GB/rank` (`244 GB/node`, dangerously close to 40GB-node `256 GB` RAM) during setup/WFN I/O vs `4.06 GB/rank` estimated; (d) cold QSGW compiled `531` XLA programs (`51 s`) and `Sigma_c head, at-DFT & I/O` spent `40.4 s` across 8 iters (`5 s/iter`); (e) add per-frequency progress and verify 16-GPU scaling inside `w_bse` `ladder W_BSE body` (ran >30 min silently on 200-band 6×6 MoS₂).

3. **Implement true $\mathbf{G}$-space $f$-sum rule HL-PPM projected into ISDF**
   - Replace the current 200 Ry real-frequency probe approximation with the genuine $\mathbf{G}$-space Hybertsen–Louie $f$-sum rule built from $\rho(\mathbf{G}-\mathbf{G}')$ and $\varepsilon^{-1}(\mathbf{G},\mathbf{G}')$, then project into the ISDF representation so LORRAX HL-PPM matches BerkeleyGW `frequency_dependence 1`.

4. **Audit BerkeleyGW `epsmat` import (`mode = "project"`) for GW & BSE head pathways**
   - Audit `src/gw/epsmat_export.py` (`run_epsmat_projection`, `L1933-2195`): currently accepts only static (`0`) and GN-PPM (`3`), drops the $\Gamma$ $\mathbf{G}=0$ row/column (wings + head), stores only scalar `bgw_epsinv_head` for GW (`screening_source = "bgw_epsmat"`), and leaves the producer's `whead` untouched for BSE (which fails or is absent when the producer was a cheap `frequency_dependence = "hf"` run, and leaves `W0_lr` / `head_wing_L/R` absent for `kgrid_fine` BSE).
   - Implement system-specific BGW $\mathbf{q}\to 0$ head/wing projection pathways into `interactions.h5`: (a) 3D bulk semiconductor (`cell_slab_truncation = 0`: `whead = vc0 * epsinv_00(q0, 0)` + projected $\mathbf{G}=0$ wings), (b) 2D slab (`cell_slab_truncation = 6`: read NNS `subsampled` `eps0mat.h5` weights or fit $\alpha_{2\mathrm{D}}$ to populate `whead` + `W0_lr` for fine-grid `srlr` BSE), (c) 3D metal (preserve finite $\mathbf{G}=0$ Thomas–Fermi/Drude head instead of `drop_head=True`), and (d) allow static $\omega=0$ projection from `freq_dep = 1` (HL-PPM) and `freq_dep = 2` (full-frequency) `epsmat` files for BSE.
   - Complete matched code-to-code BerkeleyGW parity benchmarks for a 2D slab (MoS₂) and a metal.

## Medium Priority (Physics, Features & Clusters)

5. **Metals completeness (ISDF refinement, 2D slabs, Fermi-surface interpolation, dynamic Lindhard, BSE/QSGW)**
   - **Off-grid Coulomb refinement for metals:** Generalize `J_x` in `src/centroid/refine_stage.py:165-176` beyond $\mathbf{k}$-independent occupied band-index projectors so metals no longer fall back to unrefined FFT-grid points ($1.65\times$ larger $N_\mu$, $\sim 2.7\times$ memory, $\sim 4.5\times$ dense LA).
   - **2D metallic slabs (graphene, metallic TMDs):** Implement 2D metallic/Thomas–Fermi screening and 2D $\sqrt{q}$ plasmon head quadrature in `Slab2D.q0_average_screened` to lift `GATE slab_2d_scalar_metal_unsupported` (`src/gw/gw_config.py:4490-4505`).
   - **Dense / H-transform Fermi-surface interpolation:** Lift `GATE head_dense_metal` (`src/gw/qsgw_head.py:6989`) so sharp Fermi pockets do not rely strictly on coarse GW $\mathbf{k}$-grid tetrahedra (eliminating $N_k^{-1/3}$ coarse-grid Padé plasmon bias and $T=0$/finite-$T$ weight mismatch).
   - **Scalar dynamic anisotropic Lindhard head:** Extend per-sample $\mathbf{q}$-resolved anisotropic Lindhard Landau-continuum quadrature (currently 4c `photon_direct_head` only) to the bulk scalar metallic head (currently generalized Drude $D\,r(z)/z^2$).
   - **Collinear `nspin = 2`, metallic/doped BSE & QSGW checks:** Evaluate collinear spin-polarized metal support, fractional-occupation Pauli-blocked metallic/doped BSE (`GATE bse_metal_unsupported`) & `bse_ladder`, and QSGW metallic Luttinger-volume / Fermi-surface drift checks.

6. **HSE06 TRS noise and DFT+U scalar support**
   - **HSE06:** address QE nonmagnetic SOC HSE06 Kramers noise (`~2e-6` vs `1e-6` TRS gate). (Exact-exchange velocity commutator shipped in `v1.0.1`.)
   - **DFT+U:** add scalar (`nspinor = 1`) support and numerical/behavioral regression tests for `src/psp/hubbard_ops.py` (currently noncollinear-only prototype with zero numerical tests).

7. **BSE `full_bse` Haydock & `exciton-bands` completeness**
   - **Pseudo-Hermitian Haydock (`full_bse = true`):** Add Grüning–Marini–Gonze (2011) recursion for non-TDA spectra. (Haydock–Nex terminator and adaptive early stopping shipped in `v1.0.1`.)
   - Add QSGW `/qp_rotations` support, nonzero `kshift_fine`, and a fast 3D finite-$\mathbf{Q}$ $V_\mathbf{Q}$ interpolation mode in `src/bse/exciton_bands.py` (currently 2D-only for `--vq-mode interp`, forcing expensive untested `--vq-mode refit` in 3D).
   - Implement `use_tda = 0` eigenvector loading (`src/bse/absorption_common.py:396-407`) and QSGW Haydock support where physically applicable.

8. **`bse_ladder` (`w_bse`) extensions**
   - Lift TRS-only restriction (`GATE w_bse_requires_measured_trs`) for magnetic $\mathrm{QSG}\hat{W}$.
   - Store `W0_lr` / `W0_ladder_qmunu` on tangential `w_bse` runs so downstream `bse_screening_diagrams = "w_bse"` supports `kgrid_fine` and `bsemat` export.
   - Replace GPU-resident `W_R` ceiling (`GATE w_bse_memory_limit`, ~30 atoms on 4×A100) with streamed tiles.

9. **OLCF Frontier (ROCm) and TACC Frontera certification**
   - Land ROCm dense-LA donation (`6M → 4M`) and ROCm local LU workspace query (`services/distrib_la/src/distrib_la/workspace.py:522`).
   - Run full end-to-end Frontier and Frontera verification suites and remove the "Slightly more testing is needed" notices from `clusters.md` and `installation.md`.

10. **`4c` Dirac-current, `cd`, `0D box`, and `rotate-wfn` polish**
    - Port `4c` `photon_subtiles` / `sector_node` onto `SubTile2DGrid` `"axis"` (`src/gw/photon_sigma.py:311-338`), calibrate `current`-mode centroid count rule, and consider transverse CT/TC/TT BSE kernels.
    - Add head correction, band extrapolation, and QSGW support to `compute_mode = "cd"`.
    - Complete `0D box` Coulomb truncation for $q \ne 0$ (`services/vcoul/src/vcoul/box_0d.py`).
    - Wire `lorrax rotate-wfn` to auto-read `lorrax.in` instead of requiring raw positional arguments.

## Lower Priority (Demoted)

11. **`tdgw` / TD-aGW 1.0 alignment**
    - Add `[tdgw]` support in `src/common/deck_toml.py` and `onebody.h5` auto-discovery.
    - Fix `src/tdagw/dynsig.py:818-904` (`_copy_gw_deck`) which currently appends `write_restart_tensors = false` at EOF (breaking multi-table TOML `lorrax.in`) and symlinks only `dipole.h5` (missing `onebody.h5`, `interp_points.dat`, `data-file-schema.xml`).
    - Implement `collision_screening = "refreshed" | "tangential"` (currently hard-refused).

12. **`nscf` (`src/psp/run_nscf.py`) cleanup & bug fixes**
    - Fix the unguarded QE G-order mismatch in `_load_deterministic_bands` (`src/psp/run_nscf.py:152-156`, corrupting pseudobands-only runs).
    - Replace `P`-linear `all_gather_processes(..., tiled=False)` (`L398-408`) and redundant serial rank loop in pseudobands (`L508-532`), migrate onto `RunSession`, and add execution tests.
