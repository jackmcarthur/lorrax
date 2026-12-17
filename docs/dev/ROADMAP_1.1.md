# LORRAX 1.1 Roadmap & Engineering Backlog

Tracked engineering backlog following the LORRAX `v1.0.0` release (`898cd9848`). Items are grouped by priority based on user impact, numerical rigor, and scaling leverage.

## High Priority

1. **Migrate `hsuite` (`tests/hsuite/chain.py`) to canonical 1.0 user pathways**
   - Move `chain.py` off legacy `[cohsex]` INI decks and split `gw.kin_ion_io` / `psp.get_dipole_mtxels` onto `lorrax.in` TOML + `lorrax onebody` (`onebody.h5`).
   - Stop excluding `:qp_rotations/` from HDF5 comparisons (`chain.py:95`).
   - Add GPU E2E stages for `onebody` (including `--with-hall`), `downfold`, `rotate-wfn`, `w_bse`, `cd`, `exciton-bands --vq-mode refit`, and `interp-points --density-mode current`.

2. **Fix QSGW `downfold` accuracy sizing (`mode = "cur"`, `n_points = "auto"`)**
   - On QSGW parents, `mode = "overlap"` refuses (`src/gw/downfold_run.py:2237-2243`) and `"auto"` falls back to `"cur"`, where `n_points = "auto"` sizes by eigenvalue rank rather than observable accuracy (`AUTO_HAZARD` in `src/gw/downfold.py:203-282` documents a silent 2.087 eV BSE error).
   - Build an accuracy-sized `cur` selector (or support rotated-orbital `"overlap"` on QSGW) and add `hsuite` coverage.

3. **Lower Tangential Stage-4 HBM ceiling (`20× M`) & land Wave 32 scaling deferrals**
   - Compress/stream `spole.gram_reduction` and `passivity_held` (`src/gw/screening.py:331-343`, currently ~20× $16 N_\mu^2/P$, capping 1-node tangential band capacity at ~60% of GN-PPM) toward GN-PPM's ~5× $M$ envelope.
   - Stream tangential `model.h5:factor` per `(b, c)` slab inside Seam D `SubTile2DGrid` `"axis"` $\Sigma^c$ (`docs/architecture/execution_taxonomy.md:173-176`).
   - Fuse static + probe $\chi^0(0, i\omega_p)$ into a single sweep (halving GN-PPM $\chi^0$ GEMMs/gathers) and add async `SlabIO.open_prefetch` for WFN band chunks.

4. **Implement true $\mathbf{G}$-space $f$-sum rule HL-PPM projected into ISDF**
   - Replace the current 200 Ry real-frequency probe approximation with the genuine $\mathbf{G}$-space Hybertsen–Louie $f$-sum rule built from $\rho(\mathbf{G}-\mathbf{G}')$ and $\varepsilon^{-1}(\mathbf{G},\mathbf{G}')$, then project into the ISDF representation so LORRAX HL-PPM matches BerkeleyGW `frequency_dependence 1`.

5. **Audit BerkeleyGW `epsmat` import (`mode = "project"`) & complete BGW parity suite**
   - Audit `src/gw/epsmat_export.py` (`run_epsmat_projection`, `L1933-1995`): currently accepts only static (`0`) and GN-PPM (`3`), drops $\Gamma$ $\mathbf{G}=0$ wings, imports only scalar `bgw_epsinv_head` for GW, and retains the producer's `whead` for BSE. Verify full 3D and 2D slab head/wing parity and decide whether to add HL-PPM / full-frequency import.
   - Complete matched code-to-code BerkeleyGW parity benchmarks for a 2D slab (MoS₂) and a metal.

6. **Perlmutter CFS `lorrax/1.0` module rebuild**
   - Immediately after NERSC Perlmutter maintenance ends, rebuild `/global/cfs/cdirs/m4598/jackm/software/lorrax-1.0` from `origin/main` so the shared module includes Waves 31.6–36.6, `eqp_tolerance`, and 1.0 manual/example updates.

## Medium Priority (Physics, Features & Clusters)

7. **Metals completeness (ISDF refinement, 2D slabs, Fermi-surface interpolation, dynamic Lindhard, BSE/QSGW)**
   - **Off-grid Coulomb refinement for metals:** Generalize `J_x` in `src/centroid/refine_stage.py:165-176` beyond $\mathbf{k}$-independent occupied band-index projectors so metals no longer fall back to unrefined FFT-grid points ($1.65\times$ larger $N_\mu$, $\sim 2.7\times$ memory, $\sim 4.5\times$ dense LA).
   - **2D metallic slabs (graphene, metallic TMDs):** Implement 2D metallic/Thomas–Fermi screening and 2D $\sqrt{q}$ plasmon head quadrature in `Slab2D.q0_average_screened` to lift `GATE slab_2d_scalar_metal_unsupported` (`src/gw/gw_config.py:4490-4505`).
   - **Dense / H-transform Fermi-surface interpolation:** Lift `GATE head_dense_metal` (`src/gw/qsgw_head.py:6989`) so sharp Fermi pockets do not rely strictly on coarse GW $\mathbf{k}$-grid tetrahedra (eliminating $N_k^{-1/3}$ coarse-grid Padé plasmon bias and $T=0$/finite-$T$ weight mismatch).
   - **Scalar dynamic anisotropic Lindhard head:** Extend per-sample $\mathbf{q}$-resolved anisotropic Lindhard Landau-continuum quadrature (currently 4c `photon_direct_head` only) to the bulk scalar metallic head (currently generalized Drude $D\,r(z)/z^2$).
   - **Collinear `nspin = 2`, metallic/doped BSE & QSGW checks:** Evaluate collinear spin-polarized metal support, fractional-occupation Pauli-blocked metallic/doped BSE (`GATE bse_metal_unsupported`) & `bse_ladder`, and QSGW metallic Luttinger-volume / Fermi-surface drift checks; clean up remaining `TODO(metal-*)` integer `ifmax` splits (`src/common/meta.py:177`, `src/gw/head_correction.py:552`, `src/gw/ppm_sigma.py:865`).

8. **HSE06 and DFT+U starting points**
   - **HSE06:** compute the exact-exchange starting-point contribution (energy / velocity commutator) directly inside LORRAX's own ISDF $\Sigma^x$ pathway—which is substantially faster than any external route—so HSE06 no longer forces `head_correction = "off"` (+0.7 eV NiO error otherwise). Also address QE nonmagnetic SOC HSE06 Kramers noise (`~2e-6` vs `1e-6` TRS gate).
   - **DFT+U:** add scalar (`nspinor = 1`) support and numerical/behavioral regression tests for `src/psp/hubbard_ops.py` (currently noncollinear-only prototype with zero numerical tests).

9. **BSE Haydock upgrades, `exciton-bands`, & `full_bse` completeness**
   - **Haydock recursion (`src/bse/absorption_haydock.py`):** Add the Haydock–Nex asymptotic $(a_\infty, b_\infty)$ square-root terminator (damping Gibbs ringing at fine meV broadenings and halving continuum iterations), add adaptive convergence stopping checked on `[omega_min, omega_max]` every ~20 steps (instead of fixed `number_iterations`), and add pseudo-Hermitian Haydock recursion (Grüning–Marini–Gonze 2011) for `full_bse = true`.
   - Add QSGW `/qp_rotations` support, nonzero `kshift_fine`, and a fast 3D finite-$\mathbf{Q}$ $V_\mathbf{Q}$ interpolation mode in `src/bse/exciton_bands.py` (currently 2D-only for `--vq-mode interp`, forcing expensive untested `--vq-mode refit` in 3D).
   - Implement `use_tda = 0` eigenvector loading (`src/bse/absorption_common.py:396-407`) and QSGW Haydock support where physically applicable.

10. **`bse_ladder` (`w_bse`) extensions**
    - Lift TRS-only restriction (`GATE w_bse_requires_measured_trs`) for magnetic $\mathrm{QSG}\hat{W}$.
    - Store `W0_lr` / `W0_ladder_qmunu` on tangential `w_bse` runs so downstream `bse_screening_diagrams = "w_bse"` supports `kgrid_fine` and `bsemat` export.
    - Replace GPU-resident `W_R` ceiling (`GATE w_bse_memory_limit`, ~30 atoms on 4×A100) with streamed tiles.

11. **OLCF Frontier (ROCm) and TACC Frontera certification**
    - Land ROCm dense-LA donation (`6M → 4M`) and ROCm local LU workspace query (`services/distrib_la/src/distrib_la/workspace.py:522`).
    - Run full end-to-end Frontier and Frontera verification suites and remove the "Slightly more testing is needed" notices from `clusters.md` and `installation.md`.

12. **`4c` Dirac-current, `cd`, `0D box`, and `rotate-wfn` polish**
    - Port `4c` `photon_subtiles` / `sector_node` onto `SubTile2DGrid` `"axis"` (`src/gw/photon_sigma.py:311-338`), calibrate `current`-mode centroid count rule, and consider transverse CT/TC/TT BSE kernels.
    - Add head correction, band extrapolation, and QSGW support to `compute_mode = "cd"`.
    - Complete `0D box` Coulomb truncation for $q \ne 0$ (`services/vcoul/src/vcoul/box_0d.py`).
    - Wire `lorrax rotate-wfn` to auto-read `lorrax.in` instead of requiring raw positional arguments.

## Lower Priority (Demoted)

13. **`tdgw` / TD-aGW 1.0 alignment**
    - Add `[tdgw]` support in `src/common/deck_toml.py` and `onebody.h5` auto-discovery.
    - Fix `src/tdagw/dynsig.py:818-904` (`_copy_gw_deck`) which currently appends `write_restart_tensors = false` at EOF (breaking multi-table TOML `lorrax.in`) and symlinks only `dipole.h5` (missing `onebody.h5`, `interp_points.dat`, `data-file-schema.xml`).
    - Implement `collision_screening = "refreshed" | "tangential"` (currently hard-refused).

14. **`nscf` (`src/psp/run_nscf.py`) cleanup & bug fixes**
    - Fix the unguarded QE G-order mismatch in `_load_deterministic_bands` (`src/psp/run_nscf.py:152-156`, corrupting pseudobands-only runs).
    - Replace `P`-linear `all_gather_processes(..., tiled=False)` (`L398-408`) and redundant serial rank loop in pseudobands (`L508-532`), migrate onto `RunSession`, and add execution tests.
