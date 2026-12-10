Hands-on Session: MoS2 Spin-Orbit GW and BSE with LORRAX
========================================================

Run fully relativistic LORRAX GW, BSE, and finite-Q exciton bands beside the `2-fully_rel` tracks of the [2026 BerkeleyGW workshop](https://workshop.berkeleygw.org/home). Both share the workshop's two-component SOC mean field; the scalar-relativistic track is unused.

Because the workshop interpolates from a 3 × 3 × 1 coarse grid to a shifted 8 × 8 × 1 fine grid, the saved spectra are teaching outputs, not converged MoS₂ predictions. For direct fine-grid validation on converged grids (9 × 9 → 12 × 12), see the [MoS₂ SOC tutorial](https://jackmcarthur.github.io/lorrax/tutorials/mos2-soc/#interpolation-validation).

Workflow
--------

1. **Initialize a fresh working tree** using a built LORRAX checkout (Perlmutter or Frontier; source `config/frontier/gpu_env.sh` on Frontier):

   ```bash
   export LORRAX=/path/to/lorrax
   python3 "$LORRAX/examples/MoS2_SOC_2026/perlmutter/prepare_meanfield.py" \
     --tutorial "$SCRATCH/MoS2_SOC_2026/6a-SOC" init
   cd "$SCRATCH/MoS2_SOC_2026/6a-SOC"
   ```

   This verifies the workshop archive SHA256, extracts the upstream tree (preserving its README and LICENSE), and adds the LORRAX directories.

2. **Prepare the mean field** on an allocated 128-core CPU node (see [perlmutter/README.md](perlmutter/README.md) for modules):

   ```bash
   CPU_JOB_ID=<active-allocation> CPU_NODE=<allocated-node> \
     bash perlmutter/01-run-meanfield.sh all
   ```

   This runs SCF, the five workshop NSCF stages, `2c-Wfn_full` (40 bands on all 9 coarse k-points for `bsemat.h5` export), and `2d-Wfn_guarded` (204 bands so the 200-band fit edge is verified).

3. **Run the BerkeleyGW CPU reference** (needed by the comparison plots):

   ```bash
   CPU_JOB_ID=<active-allocation> CPU_NODE=<allocated-node> \
     bash perlmutter/03-run-reference-cpu.sh
   ```

4. **Run LORRAX GW, BSE, exciton bands, and plots** in a four-GPU allocation (or a ≥64-core CPU allocation with `export JAX_PLATFORMS=cpu`):

   ```bash
   bash 00-run-lorrax.sh
   ```

   `lorrax_env.sh` automatically selects four CUDA GPUs (`--gpus-per-node=4`) on Perlmutter or four ROCm GCDs on Frontier. See the installation guides for [Perlmutter](https://jackmcarthur.github.io/lorrax/using/installation/#perlmutter) and [Frontier](https://jackmcarthur.github.io/lorrax/using/installation/#frontier). On Frontier, prepare the same QE/BerkeleyGW mean field with the site's QE/BGW build.

   To run step by step instead, follow [2-gw/3-lorrax_fully_rel/README.md](2-gw/3-lorrax_fully_rel/README.md) and [3-bse/3-lorrax_fully_rel/README.md](3-bse/3-lorrax_fully_rel/README.md).

5. **Validate outputs** after both tracks finish:

   ```bash
   source 2-gw/3-lorrax_fully_rel/lorrax_env.sh
   lorrax_python validate_tutorial.py --tutorial-root . > validation.json
   ```

   Check `status` in `validation.json` (`PENDING` = missing files, `FAIL` = structural/convergence error, `PASS` = format, q-coverage, on-shell Σ coverage, and BSE residual checks passed).

Key `lorrax.toml` settings
--------------------------

- **GW (`2-gw/3-lorrax_fully_rel/2-sigma/lorrax.toml`)**: `[system]` `coulomb_truncation = "slab"`, `kgrid = [3, 3, 1]` (ionic/Hartree terms still follow QE's periodic XML); `[gw]` `calculation = "g0w0"`, `frequency_dependence = "hl_ppm"`, `number_bands = 200`, `nval = 26`, `ncond = 22`, `sigma_omega_range = [-65.0, 14.0]`, `broadening = 0.25`, `band_extrapolation = false`; `[epsmat]` exports `eps0mat.h5`/`epsmat.h5` at `epsmat_ecut = 25.0`; `[expert]` sets `mc_average_vcoul_body = false` and `ppm_invalid_mode = "static_limit"`.
- **Bands (`3-bs/lorrax.toml`)**: 106-point Γ–M–K–Γ path (`[bands.kpath]`), 40 plotted bands + 4 guards, exported to eight-column `bandstructure.dat`.
- **BSE (`3-bse/3-lorrax_fully_rel/2-absorption/lorrax.toml`)**: 6v × 8c on shifted 8 × 8 × 1 `(0.47, 0.37, 0)`, polarization `(1, 1, 0)`, 0.15 eV Gaussian broadening, all 3,072 TDA roots. On larger cells, optional downfolding (`gw.downfold_cli` with `[downfold]`) can compress the ISDF basis before BSE.
- **Exciton bands (`3-exciton-bands/lorrax.toml`)**: 6v × 8c on Γ-centered 18 × 18 × 1, 128 roots at 37 Q points along Γ–K (0.25 meV Davidson tol, 1 meV `visualization` exchange check). See [3-exciton-bands/README.md](3-bse/3-lorrax_fully_rel/3-exciton-bands/README.md).

Saved outputs and code comparisons (2.511 eV vs 1.592 eV fine-grid BSE onset; coarse binding parity and grid-refinement checks) are documented in [results/README.md](https://github.com/jackmcarthur/lorrax/blob/main/examples/MoS2_SOC_2026/results/README.md).
