Hands-on Session: Spin-Orbit Coupling (SOC) - GW - LORRAX Fully Rel
===================================================================

Runs two-component SOC G₀W₀ and band interpolation in parallel with `../2-fully_rel` using the same QE mean field.

Steps
-----

1. Finish `../../1-mf/2-fully_rel` (including `2c-Wfn_full` and `2d-Wfn_guarded`; see [perlmutter/README.md](../../perlmutter/README.md)). In a GPU allocation with `LORRAX` set to your built checkout and its Python environment active (or a ≥64-core CPU allocation with `export JAX_PLATFORMS=cpu`), link inputs:

   ```bash
   bash 01-link_files.sh
   ```

   Compare `1-epsilon/lorrax.toml` and `2-sigma/lorrax.toml` against `../2-fully_rel/1-epsilon/epsilon.inp` and `../2-fully_rel/2-sigma/sigma.inp`.

2. **ISDF basis and mean-field operators (`1-epsilon`)**:

   ```bash
   cd 1-epsilon && bash 01-run_epsilon.run
   ```

   Requests 1,000 symmetry-closed ISDF points (`seed = 42`, `fit_window = "0:48,0:200"`; 996 written), then computes `kin_ion.h5` and `dipole.h5`. Check `centroids.out`, `kin_ion.out`, and `dipole.out`.

3. **Screening, self-energy, and `epsmat` export (`2-sigma`)**:

   ```bash
   cd ../2-sigma && bash 01-run_sigma.run
   ```

   `gw.gw_jax` evaluates screening and Σ together from `lorrax.toml`, then `gw.epsmat_cli -i lorrax.toml` reads `[epsmat]` in the same deck to write `eps0mat.h5` and `epsmat.h5` into `../1-epsilon` at `epsmat_ecut = 25.0`. Check `gwjax.out` for completion and zero `sigma_grid_incomplete` / `INCOMPLETE` coverage warnings (verbose runs also print `coverage COMPLETE`; `validate_tutorial.py` verifies `sigma_mnk.h5` directly).

4. **Band structure (`3-bs`)**:

   ```bash
   cd ../3-bs && bash 01-run_inteqp.run
   source ../lorrax_env.sh
   lorrax_python 02-plot_bandstructure.py
   ```

   Interpolates 40 bands across the 106-point Γ–M–K–Γ path (dots mark the 3 × 3 × 1 coarse k-points). The comparison plot requires the adjacent `../2-fully_rel` run. Continue in `../../3-bse/3-lorrax_fully_rel`.

Key settings
------------

- **Band windows**: `2d-Wfn_guarded` supplies 204 bands so the 200-band fit edge is checked; GW sums stop at `number_bands = 200`. `nval = 26, ncond = 22` matches the workshop's `band_index_min = 1` (including 8 guards above the 40 plotted bands) and requires `[gw] sigma_omega_range = [-65.0, 14.0]` to cover Mo 4s semicore states. In production GW, pick a frontier `nval` subset (e.g., `nval = 14`) to skip semicore states, and note that for real-axis GW (`frequency_dependence = "tangential"`), `(ω_max − ω_min) / η` with `broadening = 0.25` directly controls minimax Σ runtime.
- **HL-PPM and screening basis**: `[expert] ppm_invalid_mode = "static_limit"` matches BerkeleyGW 4's default `invalid_gpp_mode 3` (recorded in `perlmutter/bgw_sigma_policy.json`), though LORRAX fits the high-frequency moment from finite-band χ₀ rather than the density sum rule. LORRAX screens in the 996-point ISDF basis (45 Ry bare-Coulomb/ζ spheres), while BerkeleyGW truncates ε⁻¹ at 9 Ry; `[epsmat] epsmat_ecut = 25.0` slices the exported matrix without re-running GW.
- **Coulomb & velocity route**: `[expert] mc_average_vcoul_body = false` matches the workshop's point Coulomb body while keeping 2D Wigner–Seitz averaging at Γ. The 48-band coarse manifold has a 49.79 meV global upper DFT gap, selecting the unweighted BSE velocity route. See [saved results](https://github.com/jackmcarthur/lorrax/blob/main/examples/MoS2_SOC_2026/results/README.md) for numerical comparisons.
