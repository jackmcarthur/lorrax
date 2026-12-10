---
driver: nscf
page: overview
---

# NSCF driver

`psp.run_nscf` Kohn–Sham bands on a $\bk$-grid from a Quantum ESPRESSO SCF, written as `WFN.h5`.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="overview"></div>

Rebuilds the plane-wave Kohn–Sham Hamiltonian $H_\bk = T_\bk + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk + V^{\mathrm H} + V^{xc}$ from a converged QE SCF density and writes `WFN.h5` directly without QE `nscf` or `pw2bgw.x`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -u -m psp.run_nscf -i lorrax.toml`

Reads
:   `lorrax.toml` (or INI), `<prefix>.save/{data-file-schema.xml,charge-density.hdf5}`, `*.upf`

Writes
:   `WFN.h5` (and `<stem>_pseudobands.h5` if `pseudobands = true`)

High bands
:   Davidson only · `pseudobands` (v2)

</div>

## What it computes {: #what }

<div class="stages" markdown>

1. **Fixed potentials** — Builds $V^{\mathrm{loc}}$, $\rho_{\mathrm{core}}$ (UPF), $V^{\mathrm H}$ ($\rho_{\mathrm{val}}$), and PBE $V^{xc}$ ($\rho_{\mathrm{val}} + \rho_{\mathrm{core}}$) once.
2. **$\bk$-grid** — Reduces an unshifted $\Gamma$-centered grid to the IBZ with `.save` symmetry and forms one $|\bk+\bG|^2 \le E_{\mathrm{cut}}$ sphere per $\bk$-point.
3. **Block Davidson** — Solves for the lowest $N_b$ eigenpairs of $H_\bk$ matrix-free with the QE diagonal preconditioner using one compiled solver.
4. **Write** — Permutes coefficients to QE $\bG$-order and writes `WFN.h5` (plus stochastic high bands if `pseudobands = true`).

</div>

<figure class="flowchart" markdown>
[![Plane-wave NSCF Hamiltonian](../../assets/figures/m1.png)](../../assets/figures/m1.png)
<figcaption><strong>Fig. M1.</strong> Stage 1 builds the terms of <i>H</i><sub><b>k</b></sub> from UPF files and the QE valence density; stage 2 runs preconditioned block Davidson at each IBZ <b>k</b>-point until every residual converges, then writes ψ<sub><i>n</i><b>k</b></sub>(<b>G</b>), <i>E</i><sub><i>n</i><b>k</b></sub>, and <i>f</i><sub><i>n</i><b>k</b></sub> to <code>WFN.h5</code>.</figcaption>
</figure>

!!! note "Scope"
    `psp.run_nscf` validates the QE `.save` before running and supports **nonmagnetic, norm-conserving PBE insulators** (scalar or nonmagnetic SOC, 3D or `assume_isolated = '2D'`). For metals, magnetic systems, hybrids/vdW/+U, or USPP/PAW, use [`psp.run_dense_h`](#dense-h) (magnetic/metal PBE) or QE `nscf` + `pw2bgw.x` ([Required DFT inputs](../../using/inputs-from-dft.md)).

## Running {: #run }

=== "Local"
    ```bash
    uv run python -u -m psp.run_nscf -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source config/perlmutter/gpu_env.sh
    srun -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 \
      --gpus-per-node=4 src/ffi/cpp/select_gpu.sh \
      .venv/bin/python -u -m psp.run_nscf -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    "$LORRAX_PY" -u -m psp.run_nscf -i lorrax.toml  # in a copy of config/frontera/templates/gw_dev.sbatch
    ```

$\bk$-points run round-robin over MPI ranks and rank 0 writes `WFN.h5`. Minimal `lorrax.toml` (`kgrid` is inherited from `[system]`, unshifted $\Gamma$-centered; QE SCF must be built with HDF5 for `charge-density.hdf5`; legacy `[nscf]` INI also works):

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[nscf]
save_dir     = "../scf/mos2.save"
number_bands = 200
```

## Choosing the high-band treatment {: #treatment }

???+ treatment supported "Davidson only · exact bands · default"
    Converges all `number_bands` bands to `tol` (default `1e-8` Ry) with no unconverged buffer bands. Set `number_bands` above the GW band count and off a degenerate multiplet.

??? treatment in-progress "Pseudobands v2 · stochastic high bands"
    Set `pseudobands = true` and an explicit `pb_n_prot` (the automatic count assumes $E_F = 0$ Ry). Applies Chebyshev–Jackson filters on DOS-weighted windows above `pb_n_prot` exact Davidson bands and writes `<stem>_pseudobands.h5` without modifying `WFN.h5` ([Theory](theory.md#pseudobands)). Currently no downstream LORRAX driver reads `<stem>_pseudobands.h5`.

??? treatment not-in-lorrax "QE nscf + pw2bgw.x · external"
    Required for non-PBE functionals, hybrid/vdW/+U, USPP/PAW, collinear `nspin = 2`, metals, or SOC runs whose SCF used a different $\bk$-grid (`run_nscf` writes no XML schema; see [Dependencies](dependencies.md#chain)).

## Complete-basis WFN: `psp.run_dense_h` {: #dense-h }

`psp.run_dense_h` assembles dense $H_\bk$ on each $\bk$-point's full plane-wave sphere, diagonalizes it completely, and writes up to $\min_\bk n_{\mathrm{spinor}} N_G(\bk)$ bands while preserving the source `WFN.h5` $\bk$-set, symmetry, $\bG$-lists, and occupations (supporting metals and noncollinear magnetic PBE with $\mathbf{B}^{xc}\cdot\boldsymbol\sigma$):

```bash
uv run python -u -m psp.run_dense_h --save Si.save --wfn WFN.h5 -o WFN_complete.h5 --sys-dim 3
```

| Flag | Default | Meaning |
|---|---|---|
| `--save`, `--wfn`, `-o`, `--sys-dim` | required | QE `.save`, source `WFN.h5`, output path, and dimensionality `0`/`2`/`3` (`2` must match `assume_isolated = '2D'`) |
| `--nbands`, `--pseudo-dir` | complete basis, `.save` | Bands written (exceeding complete basis stops with an error); UPF directory |
| `--nc-gga-branch` | unset | `general` or `fixed_axis`; `general` is required for magnetic GGA runs |
| `--eigh-backend`, `--memory-per-device-gb` | `auto`, device budget | `auto`/`off`/`distributed`/`cusolvermp`/`elpa`/`scalapack`/`one_device`; memory budget override |

Under `--eigh-backend auto`, ranks solve whole $\bk$-points in parallel and switch to distributed whole-mesh diagonalization when $N_k = 1$ or a single $\bk$-point exceeds device memory (over-budget estimates warn without stopping). When running [`centroid.kmeans_cli`](../../utilities/centroids.md) with `--refine none` on a window above half the plane-wave basis, pass `--oversample 1.0` (unnecessary when `--refine auto` runs Coulomb refinement).

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - **Missing inputs:** Neither `-i` nor `--save`; missing `save_dir`, `number_bands`/`nbnd`, or `kgrid`; `lorrax.toml` lacking `[nscf]`; missing `data-file-schema.xml` or `charge-density.hdf5`.
    - **Unsupported QE runs (checked upfront):** Missing UPF, non-PBE or mismatched UPF functional, hybrid/vdW/+U, USPP/PAW, collinear `nspin = 2`, magnetization (`do_magnetization`), metals (fractional occupations), or `assume_isolated` outside `none`/`2D`.
    - **Solver & pseudobands:** Davidson hits 100 iterations, stalls 20 iterations, or goes non-finite; `pb_version != 2` (v1 retired); `--no-davidson` without `pseudobands` or mismatched deterministic `WFN.h5`. Duplicate UPF files for the same element in one folder silently take the last file in sorted order.
