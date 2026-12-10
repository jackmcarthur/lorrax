---
driver: nscf
page: files
---

# Files

`psp.run_nscf` Inputs read and outputs written by the NSCF driver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="files"></div>

## Inputs {: #inputs }

| File | Key / flag | Produced by | Contents |
|---|---|---|---|
| `lorrax.toml` (or INI) | `-i` | User | `[system]` + `[nscf]` (or `[nscf]` INI); relative paths resolve from the file's directory |
| `<prefix>.save/data-file-schema.xml` | `save_dir` | QE `pw.x` SCF | Cell, atoms, symmetry, cutoffs, FFT grid, `nelec`, spin/SOC flags, `assume_isolated`, functional |
| `<prefix>.save/charge-density.hdf5` | `save_dir` | QE `pw.x` SCF (HDF5) | Valence charge density `rhotot_g` on `MillerIndices` |
| `*.upf` (else `*.UPF`) | `--pseudo_dir` | Pseudopotential library | Norm-conserving UPFs (read from `save_dir` by default), keyed by element |
| Reference `WFN.h5` | `--ref_wfn` | Any BGW writer | Optional; supplies `mf_header/kpoints/{rk, w}` only |
| Deterministic `WFN.h5` | `--pb-wfn`, `wfn_file` | Prior NSCF or `pw2bgw.x` | Pseudobands-only (`--no-davidson`); must match spinor count and $\bG$-spheres |

## Outputs {: #outputs }

<div class="file-list" markdown>

`WFN.h5`
:   BerkeleyGW-format Kohn–Sham wavefunctions: $N_b$ bands per IBZ $\bk$-point, energies in Ry, insulator occupations. Path set by `output`.

`<output stem>_pseudobands.h5`
:   Written when `pseudobands = true`: protected Davidson bands followed by Galerkin–Ritz v2 pseudobands in the same HDF5 layout.

stdout
:   Mode header, $\bk$-grid/FFT summary, Davidson progress bar (per-$\bk$ or single-$\bk$ iterations), periodic timings and lowest eigenvalue, and optional pseudobands timing (no separate `.out` report file is written).

</div>

`psp.run_nscf` does not write a `data-file-schema.xml`; see [Dependencies](dependencies.md#chain) for how downstream utilities handle QE schema provenance.

## `WFN.h5` layout {: #wfn }

Written sequentially on rank 0 in standard BerkeleyGW complex (`flavor = 2`) HDF5 format (`nk` IBZ $\bk$-points, `ngktot` $= \sum_\bk$ `ngk`):

| HDF5 group | Key datasets | Notes |
|---|---|---|
| `mf_header/` | `versionnumber` (`1`), `flavor` (`2`) | Complex wavefunctions |
| `mf_header/kpoints/` | `nspin` (`1`), `nspinor`, `nrk`, `mnband`, `ngkmax`, `ecutwfc`, `kgrid`, `shift` (`0 0 0`), `ngk`, `w`, `rk`, `el` (Ry), `occ`, `ifmin`, `ifmax` | Unshifted IBZ grid; insulator step occupations (`ifmin = 1`, `ifmax = N_occ`); collinear `nspin = 2` is not supported ([Overview](index.md#refusals)) |
| `mf_header/gspace/` | `ng`, `ecutrho`, `FFTgrid`, `components` | Master $\bG$-list in QE `ggen` order |
| `mf_header/symmetry/` | `ntran`, `cell_symmetry`, `mtrx`, `tnp` | Space-group rotations and fractional translations (`ntran = 1` with `nosym = true`) |
| `mf_header/crystal/` | `celvol`, `recvol`, `alat`, `blat`, `nat`, `avec`, `bvec`, `adot`, `bdot`, `atyp`, `apos` | Lattice geometry (bohr) and atomic coordinates |
| `wfns/` | `gvecs` `[ngktot, 3]`, `coeffs` `[nbnd, nspinor, ngktot, 2]` | Per-$\bk$ $\bG$-spheres concatenated at offsets $\sum_{\bk'<\bk}\text{ngk}$ in QE order; real and imaginary parts |
