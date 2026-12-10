# Kin-ion utility

`gw.kin_ion_io` One-body kinetic and ionic matrix $\langle m\bk|T + V^{\mathrm{loc}} + V^{\mathrm{NL}}|n\bk\rangle$ in the DFT band basis.
{: .page-summary }

<div class="workflow-map" data-driver="kin-ion" data-page="files"></div>

Computes the fixed one-body part of the mean-field Hamiltonian, $\langle m\bk|T + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk|n\bk\rangle$, and writes it to `kin_ion.h5` over the active QP bands $[1, n_{\mathrm{occ}} + n_{\mathrm{cond}}]$. It has no separate input section—pass your GW `lorrax.toml` directly via `-i` and it inherits `[system]` and `[gw]`.
{: .lead }

$$
H^{\mathrm{DFT}} = T + V^{\mathrm{ion}} + V^{\mathrm H} + V^{xc}, \qquad H^{\mathrm{QP}}(\omega) = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(\omega).
$$

GW rebuilds $V^{\mathrm H}$ at run time because the density updates during QSGW, so `kin_ion.h5` stores only $T + V^{\mathrm{ion}}$ (`has_hartree = false`).

<div class="glance" markdown>

Invoke
:   `python -m gw.kin_ion_io -i lorrax.toml`

Reads
:   `lorrax.toml` (`[system]` + `[gw]`), `WFN.h5`, `*.upf` pseudopotentials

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

On each $\bk$-point's plane-wave sphere, $T = |\bk+\bG|^2$ (Ry), $V^{\mathrm{loc}}$ is applied on the real-space FFT grid, and $V^{\mathrm{NL}}_\bk$ applies the separable UPF projectors ($j$-resolved when Quantum ESPRESSO's `<spinorbit>` record is true). For 2D slabs (`coulomb_truncation = "slab"` / `sys_dim = 2`), the long-range tail of $V^{\mathrm{loc}}$ applies the slab Coulomb cutoff. Because $T + V^{\mathrm{ion}}$ commutes with space-group and time-reversal symmetries, it is evaluated on the symmetry-star wedge and unfolded on read ([Velocity operator](../theory/velocity-operator.md)).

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

`gw.kin_ion_io` reads your GW `lorrax.toml` directly—no dedicated TOML table is needed. It inherits `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`, `pseudo_dir`, `verbose`) and `[gw]` (`nval`, `ncond`, `relativity`, `kin_ion_file`):

```toml
[system]
coulomb_truncation = "none"      # "none" (3D), "slab" (2D), or "box" (0D)
kgrid              = [4, 4, 4]   # verified against WFN.h5
pseudo_dir         = "../pseudo" # optional; overridden by --pseudo_dir

[gw]
calculation          = "qsgw"
frequency_dependence = "tangential"
number_bands         = 200
nval                 = 8         # explicit valence subset (skip deep semicore!)
ncond                = 24        # active conduction bands
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25
```

## CLI flags & inherited keys {: #keywords }

Command line
{: .kw-group }

### `-i`, `--input` {: .kw data-type="path" data-default="required" }
Path to `lorrax.toml` (or legacy `[cohsex]` INI).

### `-o`, `--output` {: .kw data-type="path" data-default="kin_ion.h5" }
Output HDF5 path (defaults to `<input_dir>/kin_ion.h5`).

### `--report-file` {: .kw data-type="path" data-default="kin_ion.out" }
Production report path (defaults to `kin_ion.out` in the output directory).

### `--pseudo_dir` {: .kw data-type="path" data-default="inherited" }
Directory containing `*.upf` files. Precedence: `--pseudo_dir` > `[system] pseudo_dir` > fallback search `<input_dir>`, `../qe/scf`, `../qe/nscf`.

### `--sys_dim` {: .kw data-type="int" data-default="inherited" }
Optional consistency confirmation (`0`, `2`, or `3`). When `WFN.h5` binds a QE XML schema, the XML determines the DFT boundary condition with `[system] coulomb_truncation` (`sys_dim`) as fallback; any contradiction stops with an error.

### `--verbose` {: .kw data-type="flag" data-default="off" }
Adds detailed kernel, routing, and memory-model tables to `kin_ion.out` (same as `[system] verbose = true`).

Inherited from `lorrax.toml`
{: .kw-group }

### `nval`, `ncond` {: #number_bands_protected .kw data-type="int" data-default="required" }
Defines the active QP band window $[0, n_{\mathrm{occ}} + n_{\mathrm{cond}})$ (or legacy single-count `number_bands_protected`). Omitting `nval` when `ncond` is given inherits all occupied bands from `WFN.h5`. Unlike [dipole](dipole.md), `number_bands` is optional here (fallback `100`, recorded only as metadata).

### `coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`, `relativity` {: .kw data-type="inherited" data-default="from [system] & [gw]" }
`kgrid` and `kshift` are verified against `WFN.h5`; `coulomb_truncation` (`sys_dim`) and `relativity` (`bispinor`) are stored as provenance and validated by `gw.gw_jax`.

## Outputs {: #output }

- **`kin_ion.h5`**: Collective parallel HDF5 storing `kin_ion` (`complex128[n_rk, nb, nb]` in Ry on the symmetry-star wedge), `irr_idx_k`, `sym_idx_k`, `kpoints_stored_crys`, `kpoints_full_crys`, and provenance metadata (pristine $T + V^{\mathrm{loc}} + V^{\mathrm{NL}}$ without Hartree, `sys_dim`, `truncation_2d`, `bispinor`, `nspinor`, `soc`, `nb`, `nval`, `ncond`, `fft_grid`, `wfn_fingerprint`).
- **`kin_ion.out`**: Compact 92-column report (decimal GB) with `RESOURCES`, `METHOD` (`T + V_loc + V_NL`, `bands`), `INPUT FILES` (UPF `Z_val`, `SOC = True/False`, `NLCC`), `WAVEFUNCTIONS`, `MEMORY PLAN`, stages `[1/3] Ionic potentials`, `[2/3] T + V_loc + V_NL matrix`, `[3/3] Artifact write and operator check`, `RESULTS` (degenerate-manifold splitting check, Hermiticity, diagonal span), `TIMING`, `WARNINGS`, and `OUTPUT FILES AND INPUTS`.

!!! warning "Star-wedge k-ordering and GW validation"
    Stored rows follow symmetry-star order, which on a reduced mesh can permute `WFN.h5`'s $\bk$-list; pair rows via `kpoints_stored_crys` (mod $\bG$), never by row index. Before reading, `gw.gw_jax` checks that `has_hartree` is not `True`, plus `sys_dim`, `nspinor`, `bispinor`, `nk`, band count, and the full-BZ $\bk$-list (not the WFN SHA-256 fingerprint).

## Common startup checks {: #refusals }

- Missing `coulomb_truncation`/`sys_dim`, missing band request (`nval`/`ncond`), or `kgrid`/`kshift` disagreeing with `WFN.h5`.
- Conflicting boundary dimension between bound QE XML, `lorrax.toml`, and `--sys_dim`.
- `WFN.h5` with fewer than $n_{\mathrm{occ}} + n_{\mathrm{cond}}$ bands or mismatched `grid_rho` vs FFT box.
- Missing `*.upf` pseudopotentials for any atomic species, or `<spinorbit>` disagreeing with `nspinor`.
