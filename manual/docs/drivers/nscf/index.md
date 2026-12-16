---
driver: nscf
page: overview
---

# NSCF driver

`psp.run_nscf` Kohn–Sham bands on a $\bk$-grid from a Quantum ESPRESSO SCF, written as `WFN.h5`.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="overview"></div>

Rebuilds the plane-wave Kohn–Sham Hamiltonian $H_\bk = T_\bk + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk + V^{\mathrm H} + V^{xc}$ from a converged Quantum ESPRESSO SCF valence density and solves for $N_b$ bands at every irreducible $\bk$-point, writing `WFN.h5` directly without QE `nscf`, [`lorrax qe2wfn`](../../utilities/qe2wfn.md), or `pw2bgw.x`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `lorrax nscf` (auto-discovers `-i lorrax.in`; or `python -u -m psp.run_nscf -i lorrax.in`)

Reads
:   `lorrax.in` (TOML; `lorrax.toml` or INI also accepted), `<prefix>.save/{data-file-schema.xml,charge-density.hdf5}`, `*.upf`

Writes
:   `WFN.h5`, `nscf.out` (and `<stem>_pseudobands.h5` if `pseudobands = true`)

High bands
:   Davidson only · `pseudobands` (v2)

</div>

## What it computes {: #what }

<div class="stages" markdown>

1. **Fixed potentials**
   Rebuilds $V^{\mathrm{loc}}$ and the core charge $\rho_{\mathrm{core}}$ from the UPF files, $V^{\mathrm H}$ from the QE valence density, and PBE $V^{xc}$ from $\rho_{\mathrm{val}} + \rho_{\mathrm{core}}$ once at startup; the density is never updated.
2. **$\bk$-grid and $\bG$-spheres**
   Reduces an unshifted $\Gamma$-centered Monkhorst–Pack grid to the irreducible Brillouin zone using the `.save` space-group operations, forming one plane-wave sphere $|\bk+\bG|^2 \le E_{\mathrm{cut}}$ per $\bk$-point.
3. **Block Davidson eigensolve**
   Finds the lowest $N_b$ eigenpairs of $H_\bk$ matrix-free with QE's diagonal preconditioner, reusing one compiled solver at every $\bk$-point.
4. **Write wavefunctions**
   Permutes the eigenvectors into QE's master $\bG$-order and writes `WFN.h5` in BerkeleyGW format, optionally writing a second file with stochastic high bands when `pseudobands = true`.

</div>

<figure class="flowchart" markdown>
[![Plane-wave NSCF Hamiltonian](../../assets/figures/m1.png)](../../assets/figures/m1.png)
<figcaption><strong>Fig. M1.</strong> Stage 1 builds the terms of <i>H</i><sub><b>k</b></sub> from UPF files and the QE valence density; stage 2 runs preconditioned block Davidson at each IBZ <b>k</b>-point until every residual converges, then writes ψ<sub><i>n</i><b>k</b></sub>(<b>G</b>), <i>E</i><sub><i>n</i><b>k</b></sub>, and <i>f</i><sub><i>n</i><b>k</b></sub> to <code>WFN.h5</code>.</figcaption>
</figure>

!!! note "Scope"
    `psp.run_nscf` validates the QE `.save` directory before starting and supports **nonmagnetic, norm-conserving PBE insulators** (scalar or nonmagnetic spin–orbit coupling, in 3D or with `assume_isolated = '2D'`). For metallic or noncollinear magnetic PBE systems, use [`psp.run_dense_h`](#dense-h) or QE `nscf` + [`lorrax qe2wfn`](../../utilities/qe2wfn.md); for collinear `nspin = 2`, hybrids, vdW, DFT+U, or USPP/PAW pseudopotentials, use QE `nscf` + `lorrax qe2wfn` (or `pw2bgw.x`; [Required DFT inputs](../../using/inputs-from-dft.md)).

## Running {: #run }

=== "Local"
    ```bash
    uv run lorrax nscf
    ```
=== "Perlmutter"
    ```bash
    module load lorrax    # or: source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax nscf
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m psp.run_nscf -i lorrax.in
    ```

Irreducible $\bk$-points are distributed round-robin across MPI ranks, and rank 0 writes `WFN.h5`. A minimal `lorrax.in` inherits `kgrid` from `[system]` (legacy `[nscf]` INI decks also work):

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[nscf]
save_dir     = "../scf/mos2.save"
number_bands = 200
```

Your QE SCF build must have HDF5 enabled so that the `.save` directory contains `charge-density.hdf5`. By default, QE copies the UPF files into `.save`, where `run_nscf` finds them automatically.

## Choosing the high-band treatment {: #treatment }

???+ treatment supported "Davidson only · exact bands · default"
    Converges all `number_bands` bands to `tol` (default `1e-8` Ry) with no unconverged buffer bands, so the top band of a dense manifold sets the iteration count. Set `number_bands` above your GW band count and off a degenerate multiplet.

??? treatment in-progress "Pseudobands v2 · stochastic high bands"
    Setting `pseudobands = true` runs an optional post-Davidson stage that applies Chebyshev–Jackson filters on DOS-weighted windows above `pb_n_prot` exact bands and writes `<stem>_pseudobands.h5` without modifying `WFN.h5`. See [Theory](theory.md#pseudobands) for the filter details. Always set `pb_n_prot` explicitly because the automatic crossover assumes $E_F = 0\text{ Ry}$, and note that no downstream LORRAX driver reads `<stem>_pseudobands.h5` yet.

??? treatment not-in-lorrax "QE nscf + lorrax qe2wfn · external"
    Required for non-PBE functionals, hybrids, vdW, DFT+U, USPP/PAW pseudopotentials, collinear `nspin = 2`, or metals. It is also needed for spin–orbit runs with fully relativistic UPFs whenever the SCF ran on a different $\bk$-grid, because `run_nscf` writes no XML schema ([Dependencies](dependencies.md#chain)).

## Complete-basis WFN: `psp.run_dense_h` {: #dense-h }

A sibling utility, `psp.run_dense_h`, assembles the dense Kohn–Sham Hamiltonian on each $\bk$-point's full plane-wave sphere and diagonalizes it completely, writing up to $\min_\bk n_{\mathrm{spinor}} N_G(\bk)$ bands while preserving the source `WFN.h5` $\bk$-grid, symmetry, $\bG$-lists, and occupations. Unlike `psp.run_nscf`, it also supports metals and noncollinear magnetic PBE runs with $\mathbf{B}^{xc}\cdot\boldsymbol\sigma$:

```bash
uv run python -u -m psp.run_dense_h --save Si.save --wfn WFN.h5 -o WFN_complete.h5 --sys-dim 3
```

| Flag | Default | Meaning |
|---|---|---|
| `--save`, `--wfn`, `-o` | required | QE `.save` with `charge-density.hdf5`, source `WFN.h5`, and output path |
| `--sys-dim` | required | Dimensionality `0`, `2`, or `3` (`2` must match QE `assume_isolated = '2D'`) |
| `--nbands` | complete basis | Bands written; exceeding $\min_\bk n_{\mathrm{spinor}} N_G(\bk)$ stops with an error |
| `--pseudo-dir` | `.save` | Directory holding the UPF pseudopotentials |
| `--nc-gga-branch` | unset | `general` or `fixed_axis`; `general` is required for noncollinear magnetic GGA runs |
| `--eigh-backend`, `--memory-per-device-gb` | `auto`, device budget | Eigensolver backend (`auto`, `off`, `distributed`, `cusolvermp`, `elpa`, `scalapack`, `one_device`) and device memory budget override |

Under `--eigh-backend auto`, ranks solve whole $\bk$-points in parallel and switch to distributed diagonalization across the device mesh when $N_k = 1$ or a single $\bk$-point exceeds device memory (over-budget estimates log a warning without stopping). When running [`lorrax interp-points`](../../utilities/centroids.md) with `--refine none` on a band window exceeding half the plane-wave basis, pass `--oversample 1.0` to skip pool pruning; this is unnecessary with the default `--refine auto` Coulomb refinement.

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - **Missing or invalid inputs:** The driver stops if neither `-i` nor `--save` is given, if `save_dir`, `number_bands`/`nbnd`, or `kgrid` is omitted, if `lorrax.in` lacks an `[nscf]` section or sets `[nscf] kshift`, or if `data-file-schema.xml` or `charge-density.hdf5` is missing.
    - **Unsupported QE runs:** Validated upfront before any heavy work begins, stopping on missing UPFs, non-PBE or mismatched UPF functionals, hybrid, vdW, or DFT+U terms, USPP/PAW pseudopotentials, collinear `nspin = 2`, magnetic `do_magnetization` runs, metals with fractional occupations, or `assume_isolated` values other than `none` or `2D`.
    - **Solver and pseudobands:** The run stops if Davidson reaches 100 iterations, stalls for 20 iterations, or produces non-finite values. It also stops if `pb_version != 2` (v1 is retired), or if `--no-davidson` is passed without `pseudobands` or with a mismatched deterministic `WFN.h5`. If one folder holds two UPF files for the same element, the last file in sorted order silently wins.
