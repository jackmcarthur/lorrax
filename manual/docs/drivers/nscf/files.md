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

| File | Key / flag | Contents |
|---|---|---|
| `lorrax.in` | `-i` | `[system]` and `[nscf]` tables |
| `<prefix>.save/data-file-schema.xml` | `save_dir` | Cell, symmetry, cutoffs, FFT grid, `nelec`, SOC |
| `<prefix>.save/charge-density.hdf5` | `save_dir` | QE SCF valence density `rhotot_g` |
| `*.upf` / `*.UPF` | `--pseudo_dir` | Norm-conserving UPFs (default `save_dir`) |
| Reference `WFN.h5` | `--ref_wfn` | Optional `rk` and `w` grid |
| Deterministic `WFN.h5` | `--pb-wfn`, `wfn_file` | Optional bands for `--no-davidson` |

## Outputs {: #outputs }

<div class="file-list" markdown>

`WFN.h5`
:   BerkeleyGW complex wavefunctions ($N_b$ bands/$\bk$, Ry eigenvalues, insulator occupations).

`<stem>_pseudobands.h5`
:   Optional experimental output (`pseudobands = true`) with protected and Galerkin–Ritz bands.

`nscf.out`
:   Log of grids, Davidson convergence, timings, and lowest eigenvalue.

</div>

`lorrax nscf` writes no XML schema; downstream SOC runs require QE `nscf` + `lorrax qe2wfn` ([Dependencies](dependencies.md#chain)).

## `WFN.h5` layout {: #wfn }

Written on rank 0 in BerkeleyGW complex (`flavor = 2`) HDF5 format:

| HDF5 group | Key datasets | Notes |
|---|---|---|
| `mf_header/` | `versionnumber`, `flavor` (`2`) | Complex wavefunctions |
| `mf_header/kpoints/` | `nspin`, `nspinor`, `nrk`, `mnband`, `kgrid`, `rk`, `el`, `occ` | Unshifted IBZ grid, insulator occupations ([Overview](index.md#refusals)) |
| `mf_header/gspace/` | `ng`, `ecutrho`, `FFTgrid`, `components` | Master $\bG$-list (QE order) |
| `mf_header/symmetry/` | `ntran`, `cell_symmetry`, `mtrx`, `tnp` | Space-group operations (`ntran = 1` if `nosym`) |
| `mf_header/crystal/` | `celvol`, `alat`, `avec`, `bvec`, `atyp`, `apos` | Lattice geometry (bohr) and atoms |
| `wfns/` | `gvecs`, `coeffs` (`[nbnd, nspinor, ngktot, 2]`) | Concatenated per-$\bk$ spheres |
