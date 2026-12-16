---
driver: nscf
page: overview
---

# NSCF driver

Optional experimental GPU plane-wave Kohn–Sham solver (`lorrax nscf`) writing `WFN.h5` from a Quantum ESPRESSO SCF.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="overview"></div>

`lorrax nscf` is an **optional experimental** GPU plane-wave NSCF solver. It rebuilds the Kohn–Sham Hamiltonian from a converged Quantum ESPRESSO SCF density and writes `WFN.h5` directly. For production DFT today, run Quantum ESPRESSO `nscf` and convert with [`lorrax qe2wfn`](../../utilities/qe2wfn.md).
{: .lead }

<div class="glance" markdown>

Invoke
:   `lorrax nscf` (reads `lorrax.in`)

Reads
:   `lorrax.in`, `<prefix>.save/{data-file-schema.xml,charge-density.hdf5}`, `*.upf`

Writes
:   `WFN.h5`, `nscf.out`

</div>

## What it computes {: #what }

1. **Potentials:** Builds $V^{\mathrm{loc}}$ and $\rho_{\mathrm{core}}$ from UPFs, $V^{\mathrm H}$ from the SCF density, and PBE $V^{xc}[\rho_{\mathrm{val}}+\rho_{\mathrm{core}}]$ once.
2. **Grid:** Reduces an unshifted $\Gamma$-centered grid to the IBZ and constructs plane-wave spheres $|\bk+\bG|^2 \le E_{\mathrm{cut}}$.
3. **Davidson:** Converges all $N_b$ bands matrix-free to `tol` (`1e-8` Ry) with QE's diagonal preconditioner and no buffer bands.
4. **Output:** Reorders eigenvectors into QE's master $\bG$-order and writes complex `WFN.h5`.

<figure class="flowchart" markdown>
[![Plane-wave NSCF Hamiltonian](../../assets/figures/m1.png)](../../assets/figures/m1.png)
<figcaption><strong>Fig. M1.</strong> Potentials are built from UPF files and the QE SCF density; block Davidson solves each IBZ <b>k</b>-point and writes <code>WFN.h5</code>.</figcaption>
</figure>

## Running {: #run }

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[nscf]
save_dir     = "../scf/mos2.save"
number_bands = 200
```

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax nscf
```

QE SCF must be HDF5-enabled (`charge-density.hdf5`). Set `number_bands` above your GW count and off a degenerate multiplet. Setting `pseudobands = true` runs an experimental Chebyshev–Jackson stage writing `<stem>_pseudobands.h5`, which no downstream LORRAX driver reads yet ([Theory](theory.md#pseudobands)).

## Complete-basis solver {: #dense-h }

The sibling tool `psp.run_dense_h` densely diagonalizes $H_\bk$ on each full plane-wave sphere (supporting metals and noncollinear magnetic PBE via `--nc-gga-branch general`):

```bash
python -u -m psp.run_dense_h --save Si.save --wfn WFN.h5 -o WFN_complete.h5 --sys-dim 3
```

## Scope and refusals {: #refusals }

!!! warning "Supported scope"
    `lorrax nscf` supports only **nonmagnetic, norm-conserving PBE insulators** (scalar or nonmagnetic SOC; 3D or 2D slab). It refuses non-PBE, hybrids, vdW, DFT+U, USPP/PAW, `nspin = 2`, magnetism, metals, `[nscf] kshift`, or Davidson non-convergence (100 iterations or 20-iteration stall). Because it writes no XML schema, spin–orbit runs on a new $\bk$-grid need QE `nscf` + `lorrax qe2wfn` ([Dependencies](dependencies.md#chain)).
