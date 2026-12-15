# Kin-ion utility

`gw.kin_ion_io` One-body kinetic and ionic matrix $\langle m\bk|T + V^{\mathrm{loc}} + V^{\mathrm{NL}}|n\bk\rangle$ in the DFT band basis.
{: .page-summary }

<div class="workflow-map" data-driver="kin-ion" data-page="files"></div>

Computes the fixed one-body part of the mean-field Hamiltonian, $\langle m\bk|T + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk|n\bk\rangle$, and writes it to `kin_ion.h5` over the active QP bands $[1, n_{\mathrm{occ}} + n_{\mathrm{cond}}]$. It has no separate input section: pass your GW `lorrax.toml` directly via `-i` and it inherits `[system]` and `[gw]`.
{: .lead }

The DFT and quasiparticle Hamiltonians share this one-body operator and differ only in what is added to it:

$$
H^{\mathrm{DFT}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + V^{xc}, \qquad H^{\mathrm{QP}}(\omega) = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(\omega).
$$

LORRAX recomputes $V^{\mathrm H}$ at run time because it changes whenever the orbitals are updated self-consistently, so `kin_ion.h5` stores only $T + V^{\mathrm{ion}}$, which stays fixed.

<div class="glance" markdown>

Invoke
:   `python -m gw.kin_ion_io -i lorrax.toml` (or `lorrax-kin-ion -i lorrax.toml`)

Reads
:   `lorrax.toml` (`[system]` and `[gw]`), `WFN.h5`, `*.upf` pseudopotentials

Writes
:   `kin_ion.h5`, `kin_ion.out`

Hartree
:   excluded; GW computes $V^{\mathrm H}$ at run time

</div>

## What it computes {: #what }

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The one-body operators built from the lattice, atomic positions, and pseudopotentials. This utility runs stage 1 ($T + V^{\mathrm{ion}}$); stages 2 and 3 belong to the [dipole utility](dipole.md).</figcaption>
</figure>

On each $\bk$-point's plane-wave sphere, $T = |\bk+\bG|^2$ in Ry, $V^{\mathrm{loc}}$ is the sum of ionic local potentials applied on the real-space FFT grid, and $V^{\mathrm{NL}}_\bk$ applies the separable UPF projectors, $j$-resolved whenever Quantum ESPRESSO's `<spinorbit>` record is true. With `coulomb_truncation = "slab"`, the long-range tail of $V^{\mathrm{loc}}$ incorporates the slab Coulomb cutoff, so `kin_ion.h5` fixes the truncation geometry for the entire GW run. Because no electron density enters, $T + V^{\mathrm{ion}}$ commutes with the space group and time reversal, so the utility evaluates it on the symmetry-star wedge and unfolds it on read ([Velocity operator](../theory/velocity-operator.md)).

## Running {: #run }

=== "Local"
    ```bash
    uv run python -m gw.kin_ion_io -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m gw.kin_ion_io -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m gw.kin_ion_io -i lorrax.toml
    ```

Pass your GW `lorrax.toml` directly, since `gw.kin_ion_io` inherits `[system]` and `[gw]` without needing a separate section:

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
| `-i`, `--input` | required | Path to `lorrax.toml` or a legacy `[cohsex]` INI deck. |
| `-o`, `--output`, `--out` | `<input_dir>/kin_ion.h5` | Output HDF5 path. |
| `--report-file` | `<out_dir>/kin_ion.out` | Production report path. |
| `--pseudo-dir`, `--pseudo_dir` | inherited | Directory containing `*.upf` files. Precedence: CLI flag, then `[system] pseudo_dir`, then fallback search in `<input_dir>`, `../qe/scf`, and `../qe/nscf`. |
| `--sys-dim`, `--sys_dim` | inherited | Optional consistency check (`0`, `2`, or `3`) against the QE XML boundary condition and `[system] coulomb_truncation`; any contradiction stops with an error. |
| `--verbose` | off | Adds detailed kernel, routing, and memory-model sections to `kin_ion.out` (same as `[system] verbose = true`). |

All physical parameters are inherited directly from `[system]` and `[gw]` in `lorrax.toml`. The active QP band window $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$ comes from `nval` and `ncond`, or from the legacy single count <span id="number_bands_protected"></span>`number_bands_protected`. If you set `ncond` and omit `nval`, every occupied band in `WFN.h5` is included. Unlike [dipole](dipole.md), `number_bands` is optional here and is recorded only as metadata (defaulting to `100` if omitted). `kgrid` and `kshift` are verified against `WFN.h5`, while `coulomb_truncation`, `wfn_file`, and `relativity` are stored as provenance and validated by `gw.gw_jax`.

## Outputs {: #output }

`kin_ion.h5` is written through collective parallel HDF5 and stores the `kin_ion` matrix of shape `complex128[n_rk, nb, nb]` in Ry on the symmetry-star wedge. Alongside the matrix it stores the unfold tables `irr_idx_k` and `sym_idx_k`, the stored and full-BZ crystal $\bk$-coordinates `kpoints_stored_crys` and `kpoints_full_crys`, and provenance for the dimensionality, spinor structure, band window, FFT grid, and wavefunction. After writing, the utility verifies that on every degenerate DFT manifold the written block is a multiple of the identity and reports any splitting.

`kin_ion.out` is a compact 92-column run report (in decimal GB) summarizing resources, input files and UPF properties, the memory plan, stage timings, the degenerate-manifold and Hermiticity checks under `RESULTS`, warnings, and the written file inventory.

!!! warning "Star-wedge k-ordering and GW validation"
    Stored rows follow symmetry-star order, which on a reduced mesh can permute `WFN.h5`'s $\bk$-list, so pair rows via `kpoints_stored_crys` modulo a reciprocal lattice vector rather than by row index. Before reading `kin_ion.h5`, `gw.gw_jax` checks that Hartree is absent (`has_hartree` not `True`) and verifies `sys_dim`, `nspinor`, `bispinor`, band count, and the full-BZ $\bk$-list. The WFN SHA-256 fingerprint is recorded as provenance but not compared.

## Common startup checks {: #refusals }

- Startup stops if `coulomb_truncation` or `sys_dim` is omitted, if no band window (`nval`/`ncond` or `number_bands_protected`) is specified, or if `kgrid` or `kshift` disagrees with `WFN.h5`.
- When `WFN.h5` binds a Quantum ESPRESSO XML schema, any conflict between the XML boundary condition, `lorrax.toml`, and `--sys-dim` (`--sys_dim`) halts the run.
- The utility stops if `WFN.h5` contains fewer than $n_{\mathrm{occ}} + n_{\mathrm{cond}}$ bands or if its density `grid_rho` differs from the wavefunction FFT box.
- Missing `*.upf` pseudopotentials for any atomic species, or a `<spinorbit>` record that disagrees with `nspinor`, stop startup before operators are built.
