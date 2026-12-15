# Quickstart

`WFN.h5` End-to-end workflow from Quantum ESPRESSO to quasiparticle energies, bands, and an optical absorption spectrum.
{: .page-summary }

Start by setting up the code as described in [Installation](installation.md). The example input files below walk through a complete calculation on bulk Si with spin–orbit coupling on a 4 × 4 × 4 $\bk$-grid, all driven by a single `lorrax.toml` file. For the smaller magnetic H₂⁻ smoke workflow used in LORRAX's own test suite, see `tests/hsuite/fixture/`.

## Workflow and launch {: #workflow }

Each step reads files that the steps before it wrote, so they run in this order:

<div class="stages" markdown>

1. **[Mean field](#mean-field)**
   Quantum ESPRESSO `scf` and `nscf` calculations, converted directly to `WFN.h5` and `data-file-schema.xml` with [`lorrax-qe2wfn`](../utilities/qe2wfn.md), with the pseudopotentials staged in the run directory.
2. **[Preprocessing](#preprocessing)**
   From the same `lorrax.toml` file, [`centroids`](../utilities/centroids.md) selects orbit-closed ISDF interpolation points, [`dipole`](../utilities/dipole.md) writes the velocity matrix elements and Berry curvature, and [`kin-ion`](../utilities/kin-ion.md) writes the kinetic-plus-ionic Hamiltonian $T + V^{\mathrm{ion}}$.
3. **[GW](#gw)**
   [`gw`](../drivers/gw/index.md) computes the quasiparticle energies, writes `eqp0.dat`, `eqp1.dat`, and `qp_wfn_rotations.h5`, and saves the ISDF tensors in `tmp/isdf_tensors_<N_mu>.h5` for BSE.
4. **[Excitons and bands](#bse)**
   [`bse`](../drivers/bse/index.md) interpolates bands, dipoles, and range-split $W(0)$ onto a fine grid in memory, solves the Bethe–Salpeter equation, and writes the optical absorption spectra. On large supercells, [`downfold`](../utilities/downfold.md) can optionally compress $V$ and $W(0)$ first.

</div>

### The launch prefix {: #launch }

Run every LORRAX step on a compute node, never on a login node, with one MPI process per device on a square processor mesh ($P = 1, 4, 9, 16, \dots$), and define the launch prefix `$RUN` once per shell:

=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    RUN="srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m"
    ```
=== "Local"
    ```bash
    RUN="uv run python -u -m"                              # CPU or configured venv
    # RUN="bash config/local/launch.sh -n 1 python -u -m"  # single-node NVIDIA GPU
    ```
=== "Frontera"
    ```bash
    LORRAX_ROOT=$LORRAX LORRAX_RUN_DIR=$PWD LORRAX_INPUT=lorrax.toml \
      sbatch $LORRAX/config/frontera/templates/gw_dev.sbatch
    ```

For Frontier AMD ROCm launch flags and Frontera batch module substitution, see [Installation](installation.md#routes) and [Frontera](installation.md#frontera). Every `python -u -m <module>` step below also has an installed console command (`lorrax-qe2wfn`, `lorrax-centroids`, `lorrax-dipole`, `lorrax-kin-ion`, `lorrax-gw`, `lorrax-downfold`, `lorrax-bse`, `lorrax-htransform`, `lorrax-exciton-bands`), so you can drop `python -u -m` and invoke the `lorrax-*` command directly.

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

Create `nscf.in` from `scf.in` by changing `calculation` to `'nscf'`, adding `nbnd = 80` to `&system`, and setting `K_POINTS automatic` to the unshifted `4 4 4 0 0 0` GW grid. LORRAX unfolds Quantum ESPRESSO's reduced mesh directly, so no `kgrid.x` step is needed ([k-points](inputs-from-dft.md#kgrid)). Because each `pw.x` run overwrites `Si.save/`, convert the wavefunctions right after the NSCF finishes using [`lorrax-qe2wfn`](../utilities/qe2wfn.md) (`python -m file_io.qe2wfn`):

```bash
pw.x -in scf.in > scf.out                                      # SCF charge density
pw.x -in nscf.in > nscf.out                                    # empty bands on the GW grid
lorrax-qe2wfn --save-dir Si.save --out WFN.h5 --workers 32     # WFN.h5 + data-file-schema.xml
```

`lorrax-qe2wfn` needs no GPU, JAX, or MPI, reads both QE HDF5 and legacy `.dat` saves, and atomically copies `data-file-schema.xml` next to `WFN.h5`. With the `[qe2wfn]` table in `lorrax.toml` below, you can run `lorrax-qe2wfn -i lorrax.toml` instead. Full Quantum ESPRESSO requirements—including the `pw2bgw.x` + `wfn2hdf.x` fallback—are covered on [Required DFT inputs](inputs-from-dft.md).

!!! note "LORRAX `nscf` shortcut"
    For nonmagnetic, norm-conserving PBE insulators, [`psp.run_nscf`](../drivers/nscf/index.md) can replace QE `nscf` and `lorrax-qe2wfn` through an `[nscf]` table setting `save_dir` and `number_bands = 80` while inheriting `[system] kgrid`. Because it writes no XML schema, spin–orbit runs still require the SCF to share the GW $\bk$-grid; stick with QE `nscf` here, where the 8 × 8 × 8 SCF and 4 × 4 × 4 spin–orbit NSCF grids differ.

## 2. Input file (`lorrax.toml`) {: #deck }

Place `WFN.h5`, `Si.upf`, `data-file-schema.xml`, and this single `lorrax.toml` file in the run directory:

```toml
[system]
coulomb_truncation = "none"         # "none" (3D bulk), "slab" (2D), "box" (0D)
kgrid              = [4, 4, 4]      # checked against WFN.h5 at startup

[qe2wfn]
save_dir = "Si.save"                # inherits [system] wfn_file ("WFN.h5") and kgrid
workers  = 32                       # single-node parallel O_DIRECT (no MPI/GPU needed)

[gw]
calculation          = "g0w0"       # "g0w0" or "qsgw"
frequency_dependence = "tangential" # full-frequency real-axis minimax
number_bands         = 52           # total bands in chi0 and Sigma sums (multiplet-clean; leave >= 1 spare in WFN.h5)
nval                 = 4            # valence subset near VBM (skip deep semicore)
ncond                = 8            # conduction bands above CBM
sigma_omega_range    = [-8.0, 8.0]  # eV rel. to E_F/VBM (default: QP span +/- 2 eV)
broadening           = 0.25         # eV (eta); (w_max - w_min)/eta sets minimax nodes & Sigma runtime

[bands]
kpath = { coords = [[0.5, 0.5, 0.5], [0, 0, 0], [0.5, 0, 0.5]], labels = ["L", "G", "X"], n_per_segment = 20 }
eqp_corrections = "auto"

[bse]
nval               = 4
ncond              = 4
number_eigenvalues = 20
kgrid_fine         = [12, 12, 12]   # in-process H-transform + srlr W
eqp_corrections    = "auto"         # discovers eqp1.dat (G0W0) or qp_wfn_rotations.h5 (QSGW)
energy_resolution  = 0.1            # optical broadening (eV)
write_eigenvectors = -1             # write all computed states

# Optional for large supercells: compress static V, W(0), and W0_lr before BSE
# [downfold]
# output_restart = "bse_small"      # inherits [bse] nval/ncond and source_restart = "."
# n_centroids    = "auto"
```

The same `lorrax.toml` drives every step below. Both `kin-ion` and `dipole` inherit their settings directly from `[system]` and `[gw]`, so they do not need separate tables. Legacy `[cohsex]` INI decks still parse directly, and you can convert an existing file to TOML with `python -m common.deck_toml gw.in -o lorrax.toml`.

Choose a targeted frontier window with `nval` and `ncond` near the band edges instead of including all valence states, so deep semicore levels do not waste compute. Make sure `number_bands` leaves at least one spare band below the 80 bands in `WFN.h5` and lands cleanly between degenerate multiplets ([Band counts](inputs-from-dft.md#bands)). On dynamic frequency runs, the minimax real-time node count scales as $(\omega_{\max} - \omega_{\min}) / \eta$, which directly sets the runtime of the $\Sigma$ stage. Keeping `sigma_omega_range` focused on the states you care about and leaving `broadening = 0.25` eV keeps that cost modest unless you specifically need finer spectral resolution.

## 3. Preprocessing {: #preprocessing }

```bash
$RUN centroid.kmeans_cli -i lorrax.toml          # or: lorrax-centroids -i lorrax.toml
$RUN psp.get_dipole_mtxels -i lorrax.toml        # or: lorrax-dipole -i lorrax.toml
$RUN gw.kin_ion_io -i lorrax.toml                # or: lorrax-kin-ion -i lorrax.toml
```

[`centroids`](../utilities/centroids.md) defaults to `n_centroids = "auto"` and `refine = "auto"`, estimating the point count from the wavefunction densities and refining whole symmetry orbits off the FFT grid. It writes `centroids_frac_<N>.txt`, and downstream drivers automatically discover a unique `centroids_frac_*.txt` file in the run directory.

[`dipole`](../utilities/dipole.md) writes `dipole.h5`, the velocity matrix $\langle m\bk|\hat{\mathbf v}|n\bk\rangle$ used for the $\bq \to 0$ head in GW and for the optical transitions in BSE. Whenever neighboring $\bk$-points are available, it also writes `parallel_transport.h5`, which holds the Berry curvature used for the velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$ in QSGW.

[`kin-ion`](../utilities/kin-ion.md) writes `kin_ion.h5`, the kinetic-plus-ionic matrix $\langle m\bk|T + V^{\mathrm{ion}}|n\bk\rangle$ that replaces BerkeleyGW's `vxc.dat`.

## 4. GW {: #gw }

```bash
$RUN gw.gw_jax -i lorrax.toml                    # or: lorrax-gw -i lorrax.toml
```

[`gw`](../drivers/gw/index.md) fits the ISDF basis, evaluates $W_\bq$ and $\Sigma^{xc}$, and writes the following main outputs ([gw files](../drivers/gw/files.md)):

| File | Content |
|---|---|
| `eqp0.dat`, `eqp1.dat` | QP energies on the irreducible wedge (BerkeleyGW format, eV) |
| `sigma_diag.dat` | Diagonal $\Sigma$ matrix elements per $\bk$-point and band |
| `qp_wfn_rotations.h5` | QP eigenbasis $U$ and energies $E^{\mathrm{QP}}_{n\bk}$ |
| `tmp/isdf_tensors_<N_mu>.h5` | ISDF $V_\bq$, $W_\bq(0)$, `W0_lr`, and head tensors for BSE and downfolding |
| `gwjax.out` | Structured run report |

A completed step ends its report with `LORRAX <driver> COMPLETED <clock> · <wall>`. When validation or a runtime check fails, LORRAX prints an `ERROR` block showing `found`, `this run needs`, and `fix:`, followed by `LORRAX <driver> ERROR`.

## 5. Excitons and next steps {: #bse }

```bash
$RUN bse.bse_jax -i lorrax.toml                  # or: lorrax-bse -i lorrax.toml
```

[`bse`](../drivers/bse/index.md) reads `tmp/isdf_tensors_<N_mu>.h5` and automatically discovers `dipole.h5` and `eqp1.dat`. It interpolates the wavefunctions, quasiparticle energies, dipoles, and range-split $W(0)$ onto `kgrid_fine` in memory via the H-transform and solves the Tamm–Dancoff BSE for the lowest 20 excitons. It saves their eigenvectors to `eigenvectors.h5`, writes the interacting exciton energies to `eigenvalues_b{1,2,3}.dat`, and writes both interacting and independent-particle broadened absorption spectra to `absorption_b{1,2,3}_{eh,noeh}.dat`, one file per Cartesian polarization in BerkeleyGW format. Per-transition non-interacting ASCII files (`eigenvalues_b{1,2,3}_noeh.dat`) are off by default so dense fine grids do not write gigabytes of text; enable them with `[expert] write_noeh_transitions = true` or `--write-noeh-transitions`. The spectrum is complete up to the energy of the highest computed exciton.

Spinor bands count singly, so bulk Si with spin–orbit coupling has 8 occupied bands rather than 4. If a requested band window cuts through a degenerate multiplet, add `[expert] band_degeneracy = "snap"` to widen it cleanly. On large supercells, uncomment the `[downfold]` table in `lorrax.toml` to compress $V$, $W(0)$, and `W0_lr` onto a compact BSE-window basis before running BSE ([downfold](../utilities/downfold.md)):

```bash
$RUN gw.downfold_cli -i lorrax.toml && cd bse_small && $RUN bse.bse_jax -i lorrax.toml
```

### Where to go next {: #next }

- Self-consistent GW: set `calculation = "qsgw"` and `sc = { max_iter = 6, tol_ev = 0.005 }` in `[gw]` ([QSGW](../theory/qsgw.md)).
- Metals: set `frequency_dependence = "tangential"` and `smearing = 0.1` eV in `[gw]` ([Metals](../theory/metals.md)).
- Quasiparticle band structures: run `$RUN bandstructure.htransform -i lorrax.toml` (or `lorrax-htransform`) using `[bands] kpath` ([htransform](../utilities/htransform.md)).
- Exciton dispersion: add `[bse] qpath` and run `$RUN bse.exciton_bands -i lorrax.toml` (or `lorrax-exciton-bands`) ([exciton-bands](../drivers/exciton-bands/index.md)).
