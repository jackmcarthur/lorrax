# One-body Hamiltonian (`onebody` / `kin-ion`)

`lorrax onebody` (`psp.get_onebody_mtxels`) Single-pass builder for `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`), and the `lorrax kin-ion` (`gw.kin_ion_io`) single-group wrapper for $\langle m\bk|T + V^{\mathrm{loc}} + V^{\mathrm{NL}}|n\bk\rangle$.
{: .page-summary }

<div class="workflow-map" data-driver="kin-ion" data-page="files"></div>

The fixed one-body part of the mean-field Hamiltonian, $\langle m\bk|T + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk|n\bk\rangle$, is shared by the DFT and quasiparticle Hamiltonians over the active QP bands $[1, n_{\mathrm{occ}} + n_{\mathrm{cond}}]$:
{: .lead }

$$
H^{\mathrm{DFT}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + V^{xc}, \qquad H^{\mathrm{QP}}(\omega) = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(\omega).
$$

LORRAX recomputes $V^{\mathrm H}$ live because it changes whenever orbitals update self-consistently, storing only the fixed $T + V^{\mathrm{ion}}$ matrix. In LORRAX 1.0, `lorrax onebody` computes `/kin_ion`, `/dipole`, and `/parallel_transport` (plus optional `/hall`) in a **single shared `WFN.h5` and UPF pass** into one `onebody.h5` file—and in standard GW runs, setting `restart = "do_preprocessing"` in `[gw]` builds any missing `onebody.h5` groups automatically before Stage 1. The single-group wrapper `lorrax kin-ion` (`gw.kin_ion_io`) remains available whenever you want standalone `kin_ion.h5`.

<div class="glance" markdown>

Invoke
:   `lorrax onebody -i lorrax.toml` (`lorrax-onebody` / `python -m psp.get_onebody_mtxels`; single-group wrapper: `lorrax kin-ion -i lorrax.toml`)

Reads
:   `lorrax.toml` (`[system]` and `[gw]`; defaults to `./lorrax.toml`), `WFN.h5`, `*.upf` pseudopotentials

Writes
:   `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`, optional `/hall`), `onebody.out` (wrapper: `kin_ion.h5`, `kin_ion.out`)

Hartree
:   excluded; GW computes $V^{\mathrm H}$ at run time

</div>

## What it computes {: #what }

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The one-body operators built from the lattice, atomic positions, and pseudopotentials. `lorrax onebody` computes all three stages ($T + V^{\mathrm{ion}}$, analytic velocity $\hat{\mathbf v}$, and Berry curvature links) in one shared pass into `onebody.h5`; see [Dipole utility](dipole.md) for stages 2 and 3.</figcaption>
</figure>

On each $\bk$-point's plane-wave sphere, $T = |\bk+\bG|^2$ in Ry, $V^{\mathrm{loc}}$ applies the ionic local potentials on the real-space FFT grid, and $V^{\mathrm{NL}}_\bk$ applies the separable UPF projectors, $j$-resolved whenever Quantum ESPRESSO's `<spinorbit>` record is true. With `coulomb_truncation = "slab"`, the long-range tail of $V^{\mathrm{loc}}$ incorporates the slab Coulomb cutoff, fixing the truncation geometry for the GW run. Because no electron density enters, $T + V^{\mathrm{ion}}$ commutes with the space group and time reversal, so LORRAX evaluates it on the symmetry-star wedge and unfolds it on read ([Velocity operator](../theory/velocity-operator.md)).

When run through `lorrax onebody`, the star-wedge wavefunctions and UPF projectors are loaded once and reused across `/kin_ion` (sliced to the active QP bands $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$ so $V^{\mathrm{loc}}$ FFTs never run on higher empty states), `/dipole`, and `/parallel_transport`.

## Running {: #run }

=== "Local"
    ```bash
    lorrax onebody -i lorrax.toml
    # or single-group wrapper:
    lorrax kin-ion -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run lorrax onebody -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m psp.get_onebody_mtxels -i lorrax.toml
    ```

When `lorrax.toml` sits in the current directory, `-i lorrax.toml` may be omitted (`lorrax onebody` or `lorrax kin-ion`). Both commands inherit `[system]` and `[gw]` directly from your GW deck without a separate section:

```toml
[system]
coulomb_truncation = "none"      # "none" (3D), "slab" (2D), or "box" (0D)
kgrid              = [4, 4, 4]   # verified against WFN.h5
pseudo_dir         = "../pseudo" # optional; overridden by --pseudo-dir

[gw]
calculation          = "qsgw"
frequency_dependence = "tangential"
number_bands         = 200
nval                 = 8         # explicit valence subset (skip deep semicore!)
ncond                = 24        # active conduction bands
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25
```

## Flags and inherited keys {: #keywords }

| Flag | Default | Purpose |
|---|---|---|
| `-i`, `--input` | `./lorrax.toml` via `lorrax` | Path to `lorrax.toml` or a legacy `[cohsex]` INI deck. |
| `-o`, `--output`, `--out` | `<input_dir>/onebody.h5` (wrapper: `kin_ion.h5`) | Output HDF5 path. |
| `--components` | `kin_ion,dipole,parallel_transport` | `lorrax onebody` only: comma-separated subset of `{kin_ion,dipole,parallel_transport,hall}`. Pass `--components kin_ion` to write only `/kin_ion` into `onebody.h5`. |
| `--report-file` | `<out_dir>/onebody.out` (wrapper: `kin_ion.out`) | Production report path. |
| `--pseudo-dir`, `--pseudo_dir` | inherited | Directory containing `*.upf` files. Precedence: CLI flag, then `[system] pseudo_dir`, then `<input_dir>`, `../qe/scf`, and `../qe/nscf`. |
| `--sys-dim`, `--sys_dim` | inherited | Optional consistency check (`0`, `2`, or `3`) against the QE XML boundary condition and `[system] coulomb_truncation`; contradictions stop with an error. |
| `--verbose` | off | Adds detailed kernel, routing, and memory-model sections to the report (same as `[system] verbose = true`). |

All physical parameters come from `[system]` and `[gw]` in `lorrax.toml`. The active QP band window $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$ is taken from `nval` and `ncond`, or from the legacy single count <span id="number_bands_protected"></span>`number_bands_protected`. Setting `ncond` without `nval` includes every occupied band in `WFN.h5`. Under `lorrax kin-ion`, `number_bands` is optional and recorded only as metadata (default `100`); `lorrax onebody` uses `number_bands` whenever `/dipole` is included. `kgrid` and `kshift` are verified against `WFN.h5`, while `coulomb_truncation`, `wfn_file`, and `relativity` are stored as provenance and validated by `lorrax gw`.

## Outputs {: #output }

`onebody.h5` (written through collective parallel HDF5) stores the kinetic-plus-ionic matrix under `/kin_ion/kin_ion` of shape `complex128[n_rk, nb, nb]` in Ry on the symmetry-star wedge, alongside the unfold tables `irr_idx_k` and `sym_idx_k`, the stored and full-BZ crystal $\bk$-coordinates `kpoints_stored_crys` and `kpoints_full_crys`, and provenance for dimensionality, spinors, band window, FFT grid, and wavefunction. Standalone `kin_ion.h5` written by `lorrax kin-ion` holds the same datasets at root, and downstream drivers read `onebody.h5` (`/kin_ion`) and legacy `kin_ion.h5` transparently. After writing, LORRAX checks that every degenerate DFT manifold block is a multiple of the identity and logs any splitting.

`onebody.out` (or `kin_ion.out` from the wrapper) is a compact 92-column report summarizing resources, input files and UPF properties, the memory plan, stage timings, degenerate-manifold and Hermiticity checks under `RESULTS`, warnings, and written files.

!!! warning "Star-wedge k-ordering and GW validation"
    Stored rows follow symmetry-star order, which on a reduced mesh can permute `WFN.h5`'s $\bk$-list, so pair rows via `kpoints_stored_crys` modulo a reciprocal lattice vector rather than by row index. Before reading `/kin_ion`, `lorrax gw` verifies that Hartree is absent (`has_hartree` not `True`) and checks `sys_dim`, `nspinor`, `bispinor`, band count, and the full-BZ $\bk$-list. The WFN SHA-256 fingerprint is stored as provenance.

## Common startup checks {: #refusals }

Startup stops if `coulomb_truncation` or `sys_dim` is omitted, if no band window (`nval`/`ncond` or `number_bands_protected`) is set, or if `kgrid` or `kshift` disagrees with `WFN.h5`. When `WFN.h5` binds a Quantum ESPRESSO XML schema, any contradiction between the XML boundary condition, `lorrax.toml`, and `--sys-dim` halts the run. Startup also refuses if `WFN.h5` has fewer than $n_{\mathrm{occ}} + n_{\mathrm{cond}}$ bands, if its density `grid_rho` differs from the wavefunction FFT box, if any atomic species is missing a `*.upf` file, or if a UPF `<spinorbit>` record disagrees with `nspinor`.
