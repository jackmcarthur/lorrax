# Quickstart

`WFN.h5` End-to-end workflow from Quantum ESPRESSO to quasiparticle energies, bands, and an optical absorption spectrum.
{: .page-summary }

This walkthrough runs bulk Si with spin–orbit coupling on a 4×4×4 $\bk$-grid using one `lorrax.toml` file. (For the bundled CI smoke fixture — a smaller magnetic H₂⁻ cell — see `tests/hsuite/fixture/`.) Install LORRAX first ([Installation](installation.md)).

## The workflow {: #workflow }

<div class="stages" markdown>

1. **Mean field ([§1](#mean-field))** — QE `scf` + `nscf`, exported to `WFN.h5`, with `*.upf` and `data-file-schema.xml` staged in the run directory.
2. **Preprocessing ([§3](#preprocessing))** — From the same `lorrax.toml`: [`centroids`](../utilities/centroids.md) selects orbit-closed ISDF points, [`dipole`](../utilities/dipole.md) writes velocity matrix elements and Berry curvature, and [`kin-ion`](../utilities/kin-ion.md) writes $T + V^{\mathrm{ion}}$.
3. **GW ([§4](#gw))** — [`gw`](../drivers/gw/index.md) writes `eqp0/1.dat`, `qp_wfn_rotations.h5`, and `tmp/isdf_tensors_<N_mu>.h5`.
4. **Excitons and bands ([§5](#bse))** — [`bse`](../drivers/bse/index.md) runs fine-grid H-transform + `srlr` BSE and writes absorption spectra (optional [`downfold`](../utilities/downfold.md) compresses $V$ and $W(0)$ first for large cells).

</div>

## The launch prefix {: #launch }

Run every step on a compute node with one MPI process per device on a square mesh ($P = 1, 4, 9, 16, \dots$). Set `$RUN` once per shell:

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

See [Installation](installation.md#routes) for Frontier (AMD ROCm) launch flags and Frontera batch module substitution.

## 1. Mean field {: #mean-field }

Run QE `scf` on a converged mesh with a fully relativistic norm-conserving (ONCV) UPF (`scf.in`):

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

Create `nscf.in` from `scf.in` with `calculation = 'nscf'`, `nbnd = 80`, and `K_POINTS automatic` = `4 4 4 0 0 0` (no `kgrid.x` needed — LORRAX unfolds QE's irreducible mesh directly). Export immediately afterward with `pw2bgw.in` (`real_or_complex = 2`, `wfng_flag = .true.`, `wfng_file = 'WFN'`, `wfng_kgrid = .true.`, `wfng_nk1..3 = 4`, `vxc_flag = .false.`, `kih_flag = .false.`):

```bash
pw.x -in scf.in > scf.out && pw.x -in nscf.in > nscf.out
pw2bgw.x -in pw2bgw.in > pw2bgw.out && wfn2hdf.x BIN WFN WFN.h5
cp Si.save/data-file-schema.xml .
```

Full QE requirements and `pw2bgw.in` template: [Required DFT inputs](inputs-from-dft.md).

!!! note "LORRAX `nscf` shortcut"
    For nonmagnetic, norm-conserving PBE insulators whose SCF uses the GW $\bk$-grid (or scalar runs), [`psp.run_nscf`](../drivers/nscf/index.md) replaces QE `nscf`, `pw2bgw.x`, and `wfn2hdf.x` via an `[nscf]` table (`save_dir`, `number_bands = 80`; inherits `[system] kgrid`). It validates the `.save` upfront and writes no XML schema, so use QE `nscf` here where the 8×8×8 SCF and 4×4×4 SOC NSCF grids differ.

## 2. Unified `lorrax.toml` {: #deck }

Place `WFN.h5`, `Si.upf`, `data-file-schema.xml`, and this single `lorrax.toml` in the run directory:

```toml
[system]
coulomb_truncation = "none"         # "none" (3D bulk), "slab" (2D), "box" (0D)
kgrid              = [4, 4, 4]      # checked against WFN.h5 at startup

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

- **Shared input:** `kin-ion` and `dipole` have no dedicated tables — they inherit `[system]` and `[gw]` directly. Legacy `[cohsex]` INI decks still parse; migrate with `python -m common.deck_toml gw.in -o lorrax.toml`.
- **Band subsets & multiplet closure:** Always choose a targeted `nval`/`ncond` window instead of all valence bands so deep semicore states do not waste compute. `number_bands` must leave at least one spare band in `WFN.h5` (here 80) and avoid splitting a degenerate multiplet ([Band counts](inputs-from-dft.md#bands)).
- **Cost of `sigma_omega_range` and `broadening`:** On crossing product windows, the minimax real-time node count scales as $(\omega_{\max} - \omega_{\min}) / \eta$, directly setting $\Sigma$ runtime. Keep `sigma_omega_range` focused on the states you care about and `broadening = 0.25` eV unless higher spectral resolution is needed.

## 3. Preprocessing {: #preprocessing }

```bash
$RUN centroid.kmeans_cli -i lorrax.toml          # ISDF interpolation points
$RUN psp.get_dipole_mtxels -i lorrax.toml        # velocity matrix elements + Berry curvature
$RUN gw.kin_ion_io -i lorrax.toml                # T + V_ion
```

- [`centroids`](../utilities/centroids.md) defaults to `n_centroids = "auto"` and `refine = "auto"` (phase-space count rule + off-grid Coulomb refinement) and writes `centroids_frac_<N>.txt`. Downstream drivers auto-discover a unique `centroids_frac_*.txt` in the run directory.
- [`dipole`](../utilities/dipole.md) writes `dipole.h5` ($\langle m\bk|\hat{\mathbf v}|n\bk\rangle$ for the GW $\bq \to 0$ head and BSE dipoles) and `parallel_transport.h5` (Berry curvature used for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$).
- [`kin-ion`](../utilities/kin-ion.md) writes `kin_ion.h5` ($\langle m\bk|T + V^{\mathrm{ion}}|n\bk\rangle$), replacing BerkeleyGW's `vxc.dat`.

## 4. GW {: #gw }

```bash
$RUN gw.gw_jax -i lorrax.toml
```

Key outputs ([gw files](../drivers/gw/files.md)):

| File | Content |
|---|---|
| `eqp0.dat`, `eqp1.dat` | QP energies on the irreducible wedge (BerkeleyGW format, eV) |
| `sigma_diag.dat` | Diagonal $\Sigma$ matrix elements per $\bk$-point and band |
| `qp_wfn_rotations.h5` | QP eigenbasis $U$ and energies $E^{\mathrm{QP}}_{n\bk}$ |
| `tmp/isdf_tensors_<N_mu>.h5` | ISDF $V_\bq$, $W_\bq(0)$, `W0_lr`, and head tensors for BSE / downfolding |
| `gwjax.out` | Structured run report |

A completed step ends its report with `LORRAX <driver> COMPLETED <clock> · <wall>`. Any validation or runtime failure prints an `ERROR` block showing `found`, `this run needs`, and `fix:` followed by `LORRAX <driver> ERROR ...`.

## 5. Excitons and absorption {: #bse }

```bash
$RUN bse.bse_jax -i lorrax.toml
```

[`bse`](../drivers/bse/index.md) reads `tmp/isdf_tensors_<N_mu>.h5`, auto-discovers `dipole.h5` and `eqp1.dat`, interpolates bands, dipoles, and $W(0)$ onto `kgrid_fine` in memory via H-transform and `srlr`, and solves the Tamm–Dancoff BSE for the lowest 20 excitons. It writes `eigenvectors.h5`, `eigenvalues_b{1,2,3}[_noeh].dat`, and `absorption_b{1,2,3}_{eh,noeh}.dat` in BerkeleyGW format (one file per Cartesian polarization). Spinor bands count singly (Si SOC has 8 occupied bands); if a band window cuts a multiplet, add `[expert] band_degeneracy = "snap"`.

For large supercells, uncomment `[downfold]` in `lorrax.toml` to compress $V$, $W(0)$, and `W0_lr` onto a compact BSE-window basis first ([downfold](../utilities/downfold.md)):

```bash
$RUN gw.downfold_cli -i lorrax.toml && cd bse_small && $RUN bse.bse_jax -i bse.in
```

## Next {: #next }

- **Self-consistent GW:** set `calculation = "qsgw"` and `sc = { max_iter = 6, tol_ev = 0.005 }` in `[gw]` ([QSGW](../theory/qsgw.md)).
- **Metals:** set `frequency_dependence = "tangential"` and `smearing = 0.1` (eV) in `[gw]` ([Metals](../theory/metals.md)).
- **QP band structure:** run `$RUN bandstructure.htransform -i lorrax.toml` using `[bands] kpath` ([htransform](../utilities/htransform.md)).
- **Exciton dispersion:** add `[bse] qpath` and run `$RUN bse.exciton_bands -i lorrax.toml` ([exciton-bands](../drivers/exciton-bands/index.md)).
