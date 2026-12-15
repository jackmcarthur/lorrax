Hands-on Session: Spin-Orbit Coupling (SOC) - BSE - LORRAX Fully Rel
====================================================================

Computes the BSE kernel export, optical absorption, and finite-momentum exciton bands from `../../2-gw/3-lorrax_fully_rel`, in parallel with `../2-fully_rel`.

Steps
-----

1. Finish the LORRAX GW track, then link its restart tensors and wavefunctions:

   ```bash
   bash 01-link_files.sh
   ```

   Compare `1-kernel/lorrax.toml` (symlinked from `2-sigma/lorrax.toml`) and `2-absorption/lorrax.toml` with `../2-fully_rel/1-kernel/kernel.inp` and `../2-fully_rel/2-absorption/absorption.inp`.

2. **BSE kernel export (`1-kernel`)**:

   ```bash
   cd 1-kernel && bash 01-run_kernel.run
   ```

   Exports `bsemat.h5` (12 valence × 12 conduction bands on 3 × 3 × 1) in the coefficient gauge and k-ordering of `2c-Wfn_full/WFN.h5`. Check `kernel.out`.

3. **Optical absorption (`2-absorption`)**:

   ```bash
   cd ../2-absorption && bash 01-run_absorption.run
   ```

   Solves the matrix-free TDA BSE directly from the GW restart tensors for 6 valence × 8 conduction bands on the shifted 8 × 8 × 1 grid `(0.47, 0.37, 0)`, writing `eigenvalues.dat`, `eigenvectors.h5`, `absorption_eh.dat`, and `absorption_noeh.dat`. Check `absorption.out` that all 3,072 roots converged within the 0.01 meV tolerance.

   After the plane-wave reference finishes, plot the comparison:

   ```bash
   source ../../../2-gw/3-lorrax_fully_rel/lorrax_env.sh
   lorrax_python 02-plot_absorption.py
   ```

4. **Exciton bands (`3-exciton-bands`)**:

   Follow [3-exciton-bands/README.md](3-exciton-bands/README.md) to run `bash 01-run_exciton_bands.run` and `lorrax_python 02-plot_exciton_bands.py` (128 roots at 37 Q points along Γ–K on an 18 × 18 × 1 grid).

Settings and notes
------------------

- **Bands & optics**: `number_cond_bands_coarse = 22` provides the 48-band coarse H-transform manifold (49.79 meV global upper DFT gap, enabling the unweighted velocity route); the fine BSE space is 6v × 8c. Polarization is `(1, 1, 0)` with LORRAX's analytic velocity operator (`use_velocity = true`), 0.15 eV Gaussian broadening, and 0–17 eV in 0.01 eV steps.
- **Optional downfolding on larger cells**: For larger production cells where BSE is ISDF-rank limited, you can insert `gw.downfold_cli` (via a `[downfold]` table in `lorrax.toml`) between GW and BSE to compress the ISDF basis to the active BSE band window.
- **Comparison**: The saved fine-grid onset is 2.511 eV in LORRAX vs 1.592 eV in BerkeleyGW because both interpolate from the sparse 3 × 3 × 1 grid using different coarse-to-fine kernel schemes. See [results/README.md](https://github.com/jackmcarthur/lorrax/blob/main/examples/MoS2_SOC_2026/results/README.md) for coarse-grid parity and the [manual tutorial](https://jackmcarthur.github.io/lorrax/tutorials/mos2-soc/#interpolation-validation) for the converged 9 × 9 → 12 × 12 benchmark.
