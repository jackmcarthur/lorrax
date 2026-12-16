# Quickstart

`WFN.h5` End-to-end workflow from Quantum ESPRESSO to quasiparticle energies, bands, and an optical absorption spectrum.
{: .page-summary }

Start by setting up the code as described in [Installation](installation.md). The example below walks through a complete calculation on bulk Si with spin–orbit coupling on a 4 × 4 × 4 $\bk$-grid, driven from one `lorrax.toml` file via the unified `lorrax <subcommand>` CLI. For the smaller magnetic H₂⁻ smoke workflow used in LORRAX's own test suite, see `tests/hsuite/fixture/`.

## Workflow and launch {: #workflow }

Each step reads outputs from the steps before it:

<div class="stages" markdown>

1. **[Mean field](#mean-field)**
   Quantum ESPRESSO `scf` and `nscf` calculations converted straight to `WFN.h5` and `data-file-schema.xml` with [`lorrax qe2wfn`](../utilities/qe2wfn.md), with the `*.upf` pseudopotentials staged in the run directory.
2. **[Preprocessing](#preprocessing)**
   Either run automatically inside `lorrax gw` via `[gw] restart = "do_preprocessing"`, or run explicitly with [`lorrax interp-points`](../utilities/centroids.md) (orbit-closed ISDF interpolation points → `interp_points.dat`) and [`lorrax onebody`](../utilities/kin-ion.md) (single-pass $T + V^{\mathrm{ion}}$, velocity dipoles, and Berry curvature links → `onebody.h5`).
3. **[GW](#gw)**
   [`lorrax gw`](../drivers/gw/index.md) computes the quasiparticle energies, writes `eqp0.dat`, `eqp1.dat`, `sigma_mnk.h5` (embedding `/qp_rotations`), and `gw.out`, and saves the ISDF interactions in `tmp/interactions.h5`.
4. **[Bands and excitons](#bse)**
   [`lorrax bands`](../utilities/htransform.md) plots quasiparticle band structures (caching `interp_basis_<N>.h5`), [`lorrax bse`](../drivers/bse/index.md) interpolates bands, dipoles, and range-split $W(0)$ onto `kgrid_fine` in memory to compute excitons and optical absorption, and [`lorrax exciton-bands`](../drivers/exciton-bands/index.md) traces finite-$\bQ$ exciton dispersion. On large supercells, [`lorrax downfold`](../utilities/downfold.md) can compress $V$ and $W(0)$ before BSE.

</div>

### The launch prefix {: #launch }

Run every LORRAX step on a compute node, never on a login node, with one MPI rank per device on a square processor mesh ($P = 1, 4, 9, 16, \dots$), and define `$RUN` once per shell:

=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    RUN="srun -N 1 -n 4 --gpus-per-node=4 lorrax-run lorrax"
    ```
=== "Local"
    ```bash
    RUN="uv run lorrax"                              # CPU or configured venv
    # RUN="bash config/local/launch.sh -n 1 lorrax"  # single-node NVIDIA GPU
    ```
=== "Frontera"
    ```bash
    LORRAX_ROOT=$LORRAX LORRAX_RUN_DIR=$PWD LORRAX_INPUT=lorrax.toml \
      sbatch $LORRAX/config/frontera/templates/gw_dev.sbatch
    ```

For Frontier AMD ROCm launch flags and Frontera batch module substitution, see [Installation](installation.md#routes) and [Frontera](installation.md#frontera). Every `lorrax <subcommand>` (`qe2wfn`, `interp-points`, `onebody`, `gw`, `bands`, `bse`, `exciton-bands`, `downfold`, `epsmat`, `bsemat`, `rotate-wfn`, `nscf`) defaults to `-i lorrax.toml` when run in a directory containing `lorrax.toml`. Legacy `lorrax-<cmd>` scripts and `python -u -m <module>` commands remain supported.

## 1. Mean field {: #mean-field }

Run a Quantum ESPRESSO `scf` calculation on a converged $\bk$-grid using a fully relativistic, norm-conserving ONCV pseudopotential, saving the input below as `scf.in`:

```fortran
&control
   calculation = 'scf', prefix = 'Si', pseudo_dir = './', outdir = './'
/
&system
   ibrav = 2, celldm(1) = 10.26, nat = 2, ntyp = 1, ecutwfc = 60.0
   noncolin = .true., lspinorb = .true.
/
&electrons
   conv_thr = 1.0d-10
/
ATOMIC_SPECIES
 Si 28.086 Si.upf
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 8 8 8 0 0 0
```

Create `nscf.in` from `scf.in` by changing `calculation` to `'nscf'`, adding `nbnd = 80` to `&system`, and setting `K_POINTS automatic` to the unshifted `4 4 4 0 0 0` GW grid. LORRAX unfolds Quantum ESPRESSO's reduced mesh directly, so no `kgrid.x` step is needed ([k-points](inputs-from-dft.md#kgrid)). Because each `pw.x` call overwrites `Si.save/`, convert the wavefunctions right after NSCF finishes with [`lorrax qe2wfn`](../utilities/qe2wfn.md):

```bash
pw.x -in scf.in > scf.out                                      # SCF charge density
pw.x -in nscf.in > nscf.out                                    # empty bands on the GW grid
lorrax qe2wfn --save-dir Si.save --out WFN.h5 --workers 32     # WFN.h5 + data-file-schema.xml
```

`lorrax qe2wfn` needs no GPU, JAX, or MPI, reads both QE HDF5 and legacy `.dat` saves, and atomically copies `data-file-schema.xml` beside `WFN.h5`. With the `[qe2wfn]` table in `lorrax.toml` below, `lorrax qe2wfn` reads its settings straight from the deck. Full Quantum ESPRESSO requirements—including the `pw2bgw.x` + `wfn2hdf.x` fallback—are covered on [Required DFT inputs](inputs-from-dft.md).

!!! note "LORRAX `nscf` shortcut"
    For nonmagnetic, norm-conserving PBE insulators, [`lorrax nscf`](../drivers/nscf/index.md) (`psp.run_nscf`) can replace QE `nscf` and `lorrax qe2wfn` through an `[nscf]` table setting `save_dir` and `number_bands = 80` while inheriting `[system] kgrid`. Because it writes no XML schema, spin–orbit runs still require the SCF to share the GW $\bk$-grid; stick with QE `nscf` here, where the 8 × 8 × 8 SCF and 4 × 4 × 4 spin–orbit NSCF grids differ.

## 2. Input file (`lorrax.toml`) {: #deck }

Place `WFN.h5`, `Si.upf`, `data-file-schema.xml`, and this single `lorrax.toml` in the run directory:

```toml
[system]
coulomb_truncation = "none"         # "none" (3D bulk), "slab" (2D), "box" (0D)
kgrid              = [4, 4, 4]      # checked against WFN.h5 at startup

[qe2wfn]
save_dir = "Si.save"                # inherits [system] wfn_file ("WFN.h5") and kgrid
workers  = 32                       # single-node parallel O_DIRECT (no MPI/GPU needed)

[gw]
calculation          = "g0w0"             # "g0w0" or "qsgw"
frequency_dependence = "tangential"       # full-frequency real-axis minimax
restart              = "do_preprocessing" # auto-builds missing interp_points.dat and onebody.h5
number_bands         = 52                 # total bands in chi0 and Sigma sums (multiplet-clean; >= 1 spare in WFN.h5)
nval                 = 4                  # frontier valence subset near VBM (skip deep semicore)
ncond                = 8                  # conduction bands above CBM
sigma_omega_range    = [-8.0, 8.0]        # eV rel. to E_F/VBM (default: QP span +/- 2 eV)
broadening           = 0.25               # eV (eta); (w_max - w_min)/eta sets minimax nodes & Sigma runtime

[bands]
kpath = { coords = [[0.5, 0.5, 0.5], [0, 0, 0], [0.5, 0, 0.5]], labels = ["L", "G", "X"], n_per_segment = 20 }
eqp_corrections = "auto"

[bse]
nval               = 4
ncond              = 4
number_eigenvalues = 20
kgrid_fine         = [12, 12, 12]   # in-process H-transform + srlr W
eqp_corrections    = "auto"         # discovers eqp1.dat (G0W0) or sigma_mnk.h5 /qp_rotations (QSGW)
energy_resolution  = 0.1            # optical broadening (eV)
write_eigenvectors = -1             # write all computed states

# Optional for large supercells: compress static V, W(0), and W0_lr before BSE
# [downfold]
# output_restart = "bse_small"      # inherits [bse] nval/ncond and source_restart = "."
# n_centroids    = "auto"
```

One `lorrax.toml` drives every step, and `lorrax onebody` inherits its settings from `[system]` and `[gw]` with no extra table. Legacy `[cohsex]` INI decks still parse directly and convert to TOML with `lorrax migrate gw.in -o lorrax.toml`.

Choose a targeted frontier subset with `nval` and `ncond` near the band edges instead of including all valence bands, so deep semicore levels do not waste compute. Leave at least one spare band in `WFN.h5` above `number_bands` on a clean multiplet boundary ([Band counts](inputs-from-dft.md#bands)). On dynamic runs, the minimax real-time node count scales as $(\omega_{\max} - \omega_{\min}) / \eta$, which directly sets $\Sigma$ runtime; keeping `sigma_omega_range` focused on the states you care about and leaving `broadening = 0.25` eV keeps that cost modest unless you need finer spectral resolution.

## 3. Preprocessing {: #preprocessing }

With `restart = "do_preprocessing"` in `[gw]`, you can skip directly to `$RUN gw` below: `lorrax gw` automatically checks the run directory and generates any missing `interp_points.dat` and `onebody.h5` in process before Stage 1. To run preprocessing explicitly—for instance to inspect `interp_points.out` or tune `--tolerance`—invoke the two utilities yourself:

```bash
$RUN interp-points -i lorrax.toml     # writes interp_points.dat and interp_points.out
$RUN onebody -i lorrax.toml           # writes onebody.h5 and onebody.out
```

[`lorrax interp-points`](../utilities/centroids.md) defaults to `n_centroids = "auto"` and `refine = "auto"`, choosing the point count from the wavefunction densities and refining whole symmetry orbits off the FFT grid into `interp_points.dat` (downstream drivers auto-discover it, and legacy `centroids_frac_*.txt` files still work).

[`lorrax onebody`](../utilities/kin-ion.md) reads `WFN.h5` and the `*.upf` pseudopotentials once and packs all one-body operators into `onebody.h5` (with report `onebody.out`): `/kin_ion` ($\langle m\bk|T + V^{\mathrm{ion}}|n\bk\rangle$, replacing BerkeleyGW's `vxc.dat`), `/dipole` ($\langle m\bk|\hat{\mathbf v}|n\bk\rangle$ for the GW $\bq \to 0$ head and BSE optical transitions, replacing `WFNq` and `vmtxel`), `/parallel_transport` (Berry curvature links for the QSGW commutator $[\mathbf{A}_\bk, \Sigma_\bk]$), and optional `/hall` on four-component runs. Standalone `lorrax kin-ion` and `lorrax dipole` wrappers remain available when you only want one group.

## 4. GW {: #gw }

```bash
$RUN gw -i lorrax.toml                # or simply: $RUN gw
```

[`lorrax gw`](../drivers/gw/index.md) runs any missing preprocessing (when `restart = "do_preprocessing"`), fits the ISDF basis, evaluates $W_\bq$ and $\Sigma^{xc}$, and writes the main outputs ([GW files](../drivers/gw/files.md)):

| File | Content |
|---|---|
| `eqp0.dat`, `eqp1.dat` | QP energies on the irreducible wedge (BerkeleyGW format, eV) |
| `sigma_diag.dat` | Diagonal $\Sigma$ matrix elements per $\bk$-point and band |
| `sigma_mnk.h5` | Band-matrix $\Sigma$ plus embedded `/qp_rotations` ($U_{mn\bk}$ and $E^{\mathrm{QP}}_{n\bk}$; no standalone `qp_wfn_rotations.h5` is written) |
| `tmp/interactions.h5` | ISDF $V_\bq$, $W_\bq(0)$, `W0_lr`, compact low-$\bG$ slab shells `zeta_vq_lr`, and head tensors for BSE, `exciton-bands`, and downfolding |
| `gw.out` | Structured run report |

By default `[gw] write_zeta = false`, so `tmp/zeta.h5` is not written—GW restarts, BSE (including `kgrid_fine`), `exciton-bands`, downfolding, and TD-aGW all run directly from `tmp/interactions.h5`. Only BerkeleyGW plane-wave exports (`lorrax epsmat`, `lorrax bsemat`) need `tmp/zeta.h5`, and you can backfill it cheaply afterward without recomputing $W$ ([BerkeleyGW export](../drivers/berkeleygw-export.md)).

Every finished step ends its report with `LORRAX <driver> COMPLETED <clock> · <wall>`. When validation or a runtime check fails, LORRAX prints an `ERROR` block showing `found`, `this run needs`, and `fix:`, followed by `LORRAX <driver> ERROR`.

## 5. Bands, excitons, and next steps {: #bse }

```bash
$RUN bands -i lorrax.toml             # QP band structure -> bandstructure.dat, htransform.out, interp_basis_<N>.h5
$RUN bse -i lorrax.toml               # optical BSE -> bse.out, eigenvalues*.dat, absorption*.dat, eigenvectors.h5
```

[`lorrax bands`](../utilities/htransform.md) interpolates the quasiparticle band structure along `[bands] kpath` onto `bandstructure.dat` and caches the IBZ nodal basis (with embedded `/nodes`) in `interp_basis_<N>.h5`.

[`lorrax bse`](../drivers/bse/index.md) reads `tmp/interactions.h5`, auto-discovers `onebody.h5` (`/dipole`) and `eqp1.dat` (or `sigma_mnk.h5` `/qp_rotations` on QSGW runs), interpolates bands, quasiparticle energies, dipoles, and range-split $W(0)$ onto `kgrid_fine` in memory, and solves the Tamm–Dancoff BSE for the lowest 20 excitons. It writes `eigenvectors.h5`, `eigenvalues_b{1,2,3}.dat`, and both interacting (`_eh.dat`) and independent-particle (`_noeh.dat`) broadened absorption spectra in BerkeleyGW format, one file per Cartesian polarization. Per-transition non-interacting text dumps (`eigenvalues_b{1,2,3}_noeh.dat`) are off by default so dense fine grids do not write gigabytes of ASCII; opt in with `[expert] write_noeh_transitions = true` or `--write-noeh-transitions`. The sum-over-states spectrum is complete up to the highest computed exciton.

Spinor bands count singly, so bulk Si with spin–orbit coupling has 8 occupied bands rather than 4. If a band window cuts a degenerate multiplet, add `[expert] band_degeneracy = "snap"` to widen it cleanly. On large supercells, uncomment `[downfold]` in `lorrax.toml` to compress $V$, $W(0)$, and `W0_lr` onto a compact BSE-window basis before running BSE ([downfold](../utilities/downfold.md)):

```bash
$RUN downfold -i lorrax.toml && cd bse_small && $RUN bse -i lorrax.toml
```

### Where to go next {: #next }

For self-consistent GW, set `calculation = "qsgw"` and `sc = { max_iter = 6, tol_ev = 0.005 }` in `[gw]` ([QSGW](../theory/qsgw.md)); for metals, use `frequency_dependence = "tangential"` with `smearing = 0.1` eV ([Metals](../theory/metals.md)). To compute finite-momentum exciton dispersion $\Omega_S(\bQ)$, add `[bse] qpath` to the same `lorrax.toml` and run `$RUN exciton-bands -i lorrax.toml` ([Exciton bands](../drivers/exciton-bands/index.md))—it reads `tmp/interactions.h5` directly without `tmp/zeta.h5`.
