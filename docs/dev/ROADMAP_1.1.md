# LORRAX 1.1 Roadmap & Engineering Backlog

Tracked engineering backlog following the LORRAX `v1.0.0` (`898cd9848`), `v1.0.1` (`38b44b33f`), `v1.0.2` (`a8d0e1354`), and `v1.0.3` releases. Completed `v1.0.x` milestones are marked `[x]`; remaining items are grouped by priority for `v1.1`.

## Completed in `v1.0.3`

- [x] **HL-PPM 2D-sharded scaling, `gn_ppm` HBM parity, hoisted `T_I` speedup, logging & one-shot gate:** Rewrote `src/gw/hl_ppm.py` onto full 2D `P(None, ('x','y'))` sharding, hoisted `Z_I^H @ T_I` out of `(I, J)` tile pairs (`10×–100×` fewer $O(N_\mu^2)$ GEMMs), capped peak HBM at `<= 4 M + O(N_G^0)` (exact parity with `gn_ppm` via dynamic `K_blk` pole batching, donated pole-by-pole finalize, `_HostZeta1Q` streaming, and Tier-2/Tier-3 spills), eliminated `+1 QM` retained `ZetaG.L_q` GPU HBM, fused resident `SharedPoleSource` `Sigma_c` into 1 tau sweep with 1D scalar `Omega`, added `LoopProgress` + `emit_milestone` + `GWProductionReport` row, and enforced `GATE hl_ppm_one_shot_only` refusing QSGW + `hl_ppm`.
- [x] **Deep `src/centroid/` & inline preprocessing hang/host-RAM hardening:** Closed 1-ULP Cholesky divergence deadlock in `sketch_select.py` (`lax.pmin`), 4 multi-rank hang paths in `refine_descent.py` (`_CMD_ERR`, `_agree_callback`, `status_local=3`), single-rank `ValueError` rollback deadlock & `lxkit.memory.reset()` wipe in `get_onebody_mtxels.py`, `nk < P` padding-rank cliffs in `refine_sketch.py`, unbucketed `memory.room` compile keys, and CrI₃ host-RAM pressure (`u_grid` headroom pinning + balanced exact-row in-place `drop_sketch_rows` + no-double-subtraction unified host cap restoring PCG `L_host` caching).
- [x] **Systemic multi-rank collective, KV-abort & mesh spin-up hardening:** Added `file:lineno` call-site tagging + instant `GATE host-gather-site-mismatch` on `_host_gather`, cross-rank KV abort propagation (`lorrax/abort/v1`) in `_failfast` / `ordered_exit` / `barrier` / `wait_for_key` (≤15 s peer wakeup even under bare `srun`), non-root missing-rank heartbeats, eager `warm_mesh_hardware_limits(mesh)` in `prepare_mesh()`, `NCCL_ASYNC_ERROR_HANDLING=1` GPU default, idempotent `nccl_warmup()`, and permanent **AST Rule D** banning rank-predicated collectives repo-wide.
- [x] **Top-level HL-PPM documentation & G-space theory expressions:** Promoted `"hl_ppm"` to top-level across `keywords.md`, `gw/index.md`, `berkeleygw-users.md`, `gw/theory.md`, `time-frequency.md`, and `frequency-treatments.md` (highlighting it as BerkeleyGW's default `frequency_dependence 1`, with exact Rydberg-unit $f$-sum-rule & shared-pole expressions and one-shot $G_0W_0$ rationale).

## Completed in `v1.0.2`

- [x] **True $\mathbf{G}$-space $f$-sum-rule HL-PPM projected into ISDF (`src/gw/hl_ppm.py`):** Replaced the 200 Ry real-frequency probe with exact bounded-$B_G \times B_G$ plane-wave HL-GPP projected onto $K = 24$ shared real poles plus exact static remainder $W_{\mathrm{st}}$, streaming 1 IBZ $q$ at a time from live `ZetaG` (no `write_zeta = true` required). Verified on Perlmutter GPUs against live BerkeleyGW 4.0 `frequency_dependence 1` (`4–10 meV` $\Sigma_c$ parity on 4×4×4 Si SOC vs `58–116 meV` in v1.0.1; `< 0.8 meV` on exact Si/GaAs benchmarks).
- [x] **BerkeleyGW `epsmat` import (`mode = "project"`) → LORRAX BSE head/wing/`W0_lr` pathways:** Upgraded `src/gw/epsmat_export.py` and `src/file_io/bgw_epsmat.py` across 3D bulk (`bulk_3d`, verified `+0.67 meV` vs BGW 4.0 on Si coarse + `6×6×6` fine `srlr`), 2D slab (`slab_2d` & NNS `slab_2d_nns`, exact $v_\Gamma$ rescaling eliminating $K=-43$ even-$G_z$ leakage, $\pm\mathbf{q}_0$ real-symmetrization at $\Gamma$ for non-centrosymmetric BSE Hermiticity, verified `+1.9 meV` / `0.04 meV` splittings on 2D MoS₂), 3D metal (`head_mode = auto | insulator | metal`), and static $\omega=0$ extraction from `freq_dep = 1, 2`. Tightened `passivity_gate` to enforce $-1 \preceq K \preceq 0$.
- [x] **`w_bse` inner progress bars, RK anchor locking & CrI₃ unfolded `refine` host-RAM/band-cap fixes:** Added per-block / line-panel `LoopProgress` inside `compute_wc_qwedge`, locked Rational-Krylov `max_anchors` to prevent 16-GPU compile drift, routed unfolded `WfnLoader` `face_bands` through collective GPU `mix_band_chunks(..., sharded=True)` (fixing the 145 s rank 12–15 stall and cutting 600-band CrI₃ host RSS by 18–58 GB/rank), capped `_resolve_sigma_window` at `[gw] number_bands`, and separated `"inline preprocessing"` in `GWProductionReport`.
- [x] **Live-verified `v1.0.2` UX & bug fixes:** Fixed `resolved.do_preprocessing` auto-promotion of `sc_head_update = "parallel_transport"` for cold `QSGW` / `QSGW-hat` runs, added square-dipole fallback / clear `GATE` for `sc_head_update = "interband_commutator"`, fixed `BAND WINDOWS` `semicore` band slice display, suppressed `band_extrapolation_sc_tolerance` warnings on one-shot `G0W0`, and fixed `band_offset` alignment in `restart_bundle` for BerkeleyGW `eqp1.dat` files starting at `band_index_min > 1`.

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
   - Remaining: add GPU E2E stages for `onebody --with-hall`, `downfold`, `rotate-wfn`, `w_bse`, `cd`, `hl_ppm`, `exciton-bands --vq-mode refit`, and `interp-points --density-mode current`.

2. **Lower Tangential Stage-4 HBM ceiling (`20× M`), QSGW compile count & Wave 32 deferrals**
   - Compress/stream `spole.gram_reduction` and `passivity_held` (`src/gw/screening.py:331-343`, currently ~20× $16 N_\mu^2/P$, capping 1-node tangential band capacity at ~60% of GN-PPM) toward GN-PPM's ~5× $M$ envelope.
   - Stream tangential `model.h5:factor` per `(b, c)` slab inside Seam D `SubTile2DGrid` `"axis"` $\Sigma^c$ (`docs/architecture/execution_taxonomy.md:173-176`).
   - Fuse static + probe $\chi^0(0, i\omega_p)$ into a single sweep (halving GN-PPM $\chi^0$ GEMMs/gathers) and add async `SlabIO.open_prefetch` for WFN band chunks.
   - Trim remaining cold QSGW compile overhead (`531` XLA programs / `51 s` on 16-GPU CrI₃) and `Sigma_c head, at-DFT & I/O` (`5 s/iter`), and investigate GPU-parallel `w_bse` scaling on large 16-GPU systems.

3. **Matched code-to-code BerkeleyGW metal parity benchmark**
   - Complete a matched code-to-code BerkeleyGW metal parity benchmark (3D bulk Si and 2D slab MoS₂ GW/HL-PPM/BSE parity verified in `v1.0.2`).

## Medium Priority (Physics, Features & Clusters)

5. **Metals completeness (ISDF refinement, 2D slabs, Fermi-surface interpolation, dynamic Lindhard, BSE/QSGW)**
   - **Off-grid Coulomb refinement for metals:** Generalize `J_x` in `src/centroid/refine_stage.py:165-176` beyond $\mathbf{k}$-independent occupied band-index projectors so metals no longer fall back to unrefined FFT-grid points ($1.65\times$ larger $N_\mu$, $\sim 2.7\times$ memory, $\sim 4.5\times$ dense LA).
   - **2D metallic slabs (graphene, metallic TMDs):** Implement 2D metallic/Thomas–Fermi screening and 2D $\sqrt{q}$ plasmon head quadrature in `Slab2D.q0_average_screened` to lift `GATE slab_2d_scalar_metal_unsupported` (`src/gw/gw_config.py:4490-4505`).
   - **Dense / H-transform Fermi-surface interpolation:** Lift `GATE head_dense_metal` (`src/gw/qsgw_head.py:6989`) so sharp Fermi pockets do not rely strictly on coarse GW $\mathbf{k}$-grid tetrahedra (eliminating $N_k^{-1/3}$ coarse-grid Padé plasmon bias and $T=0$/finite-$T$ weight mismatch).
   - **Scalar dynamic anisotropic Lindhard head:** Extend per-sample $\mathbf{q}$-resolved anisotropic Lindhard Landau-continuum quadrature (currently 4c `photon_direct_head` only) to the bulk scalar metallic head (currently generalized Drude $D\,r(z)/z^2$).
   - **Metallic/doped BSE & QSGW checks:** Evaluate fractional-occupation Pauli-blocked metallic/doped BSE (`GATE bse_metal_unsupported`) & `bse_ladder`, and QSGW metallic Luttinger-volume / Fermi-surface drift checks. (Collinear spin-polarized `nspin = 2` is permanently out of scope; magnetic runs always use noncollinear `noncolin = .true.` spinors.)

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
