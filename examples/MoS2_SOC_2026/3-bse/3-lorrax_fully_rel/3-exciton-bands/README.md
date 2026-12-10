Hands-on Session: MoS2 Exciton Bands
====================================

Computes the lowest 128 finite-momentum exciton bands along Γ–K from the 3 × 3 × 1 GW restart tensors (electron at k + Q, hole at k; no extra shifted DFT run needed).

Run and plot
------------

1. Finish GW and `../01-link_files.sh`. Review `lorrax.toml`: 6 valence × 8 conduction bands on a Γ-centered 18 × 18 × 1 integration grid, 48-band H-transform manifold, 128 roots with a 0.25 meV Davidson residual tolerance, and 37 Q points (`[bse.qpath]`: 8 steps from Γ to `(0.003, 0.003, 0)`, then 28 steps to `K = (1/3, 1/3, 0)` in the cell's 60° reciprocal basis where `(1/2, 0, 0)` is M).

2. Run on four GPUs:

   ```bash
   bash 01-run_exciton_bands.run
   ```

   Check `exciton_bands.out` and `exciton_bands.log`. On four Perlmutter A100 80 GB GPUs the complete scan takes 24 min 11 s with 9.23 GB device peak and 2.56 GB host peak per rank.

3. Plot `MoS2_exciton_bands.png` and `.pdf`:

   ```bash
   source ../../../2-gw/3-lorrax_fully_rel/lorrax_env.sh
   lorrax_python 02-plot_exciton_bands.py
   ```

   The top panel plots the 128 levels along Γ–K up to 3.0 eV alongside the matched independent-particle threshold from `exciton_bands_continuum.dat` (the 128th root reaches the continuum at 27 of 37 Q points). The bottom panel shows E_j(Q) − E_j(Γ) in meV for ordered levels 3 and 4 across 11 momenta through |Q| = 0.1056 Å⁻¹. Reference tables and execution metadata are in [results/lorrax/exciton/](../../../results/lorrax/exciton/).

Exchange certification
----------------------

`01-run_exciton_bands.run` runs with `--vq-mode refit --refit-window bse`, evaluating H-transform and exchange directly at each arbitrary Q so the Q path can be refined independently of the 18 × 18 integration grid. It requests the 1 meV `visualization` exchange certificate (measured 0.03911 meV at on-grid Q points, with all 128 roots converged within 0.25 meV at every Q).

Optional positional arguments are `deck`, `prefix`, and `grade`—for example, `bash 01-run_exciton_bands.run lorrax.toml reference reference` selects the stricter default `reference` grade and stops with an error if the tighter gate is missed.

Physics notes and grid sensitivity
----------------------------------

- **Near-Γ dispersion**: In 2D, long-range exchange splits bright exciton doublets into a linear-in-|Q| longitudinal branch and a quadratic transverse branch. Over the 11-point near-Γ window, level 3 fits a quadratic with 0.407 meV RMS (vs 1.95 meV linear), while level 4 already shifts by 1.267 meV at the first nonzero Q (vs 0.008 meV for level 3). Shifts below 0.5 meV fall within twice the 0.25 meV solver tolerance, and eigenvalues alone do not label longitudinal/transverse or bright/dark character.
- **Integration-grid convergence**: The 18 × 18 grid retains the exact K valleys (unlike 16 × 16, 14 min 34 s), but is not converged: relative to the saved [24 × 24 reference](../../../results/lorrax/exciton/reference_k24/) (34 min 43 s), the lowest eight levels shift by up to 30.3 meV and the continuum threshold by −12.4 to +44.3 meV.
