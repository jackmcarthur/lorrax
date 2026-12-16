---
driver: nscf
page: files
---

# Files

Inputs and outputs of the optional experimental `lorrax nscf` solver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="files"></div>

## Inputs {: #inputs }

`lorrax nscf` auto-discovers `-i lorrax.in` and resolves relative paths from the deck directory.

| File | Key / flag | Contents & role |
|---|---|---|
| `lorrax.in` | `-i` | `[system]` and `[nscf]` deck tables. |
| `<prefix>.save/data-file-schema.xml` | `save_dir` | Cell, symmetry, cutoffs, FFT grid, `nelec`, and SOC metadata from QE SCF. |
| `<prefix>.save/charge-density.hdf5` | `save_dir` | QE SCF valence charge density `rhotot_g` defining the fixed Kohn–Sham potential. |
| `*.upf` / `*.UPF` | `--pseudo_dir` | Norm-conserving UPF pseudopotentials (default `save_dir`). |
| Reference `WFN.h5` | `--ref_wfn` | Optional `rk` and `w` $\bk$-grid to match an existing calculation. |
| Deterministic `WFN.h5` | `--pb-wfn`, `wfn_file` | Optional precomputed bands when running `--no-davidson` pseudobands only. |

## Outputs {: #outputs }

### User and downstream outputs

<div class="file-list" markdown>

`WFN.h5`
:   BerkeleyGW complex (`flavor = 2`) HDF5 wavefunction ($N_b$ bands per $\bk$, eigenvalues in Ry, insulator occupations; [layout below](#wfn)). Consumed by scalar `lorrax gw` and downstream drivers; note the XML caveat below for SOC runs.

`<stem>_pseudobands.h5`
:   Optional experimental compressed drop-in `WFN.h5` (`pseudobands = true`) combining exact low-lying protected bands with Galerkin–Ritz high-energy pseudobands to test reduced band counts in downstream `lorrax gw`.

`nscf.out`
:   Run report logging grids, Davidson convergence, timings, and lowest eigenvalue.

</div>

No internal cache files are written by `lorrax nscf`. `lorrax nscf` writes no `data-file-schema.xml`; production and SOC runs should use QE `nscf` + [`lorrax qe2wfn`](../../utilities/qe2wfn.md).

## `WFN.h5` layout {: #wfn }

Written on rank 0 in BerkeleyGW complex (`flavor = 2`) HDF5 format:

| HDF5 group | Key datasets | Units & notes |
|---|---|---|
| `mf_header/` | `versionnumber`, `flavor` (`2`) | Complex wavefunctions. |
| `mf_header/kpoints/` | `nspin`, `nspinor`, `nrk`, `mnband`, `ngk`, `kgrid`, `rk`, `el`, `occ` | Unshifted IBZ grid, `rk` crystal, `el` in Ry, `ngk` `(nrk,)` per-$\bk$ plane-wave counts, insulator occupations ([Overview](index.md#refusals)). |
| `mf_header/gspace/` | `ng`, `ecutrho`, `FFTgrid`, `components` | Master $\bG$-list in QE order (`ecutrho` in Ry). |
| `mf_header/symmetry/` | `ntran`, `cell_symmetry`, `mtrx`, `tnp` | Space-group operations (`ntran = 1` if `nosym`). |
| `mf_header/crystal/` | `celvol`, `alat`, `blat`, `avec`, `bvec`, `atyp`, `apos` | `alat` in bohr, `blat` $= 2\pi/\mathrm{alat}$ in bohr⁻¹, `celvol` in bohr³, `avec` and `apos` in units of `alat`, `bvec` in units of `blat`. |
| `wfns/` | `gvecs` `(ngktot, 3)` `int32`, `coeffs` `(nbnd, nspinor, ngktot, 2)` `float64` | Concatenated per-$\bk$ plane-wave spheres at offsets `cumsum(ngk)`. |
