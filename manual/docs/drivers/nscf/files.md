---
driver: nscf
page: files
---

# Files

`lorrax nscf` (`psp.run_nscf`) Inputs read and outputs written by the NSCF driver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="files"></div>

## Inputs {: #inputs }

`lorrax nscf` auto-discovers `-i lorrax.in` in the current directory (`lorrax-nscf` and `python -m psp.run_nscf` aliases remain supported).

| File | Key / flag | Produced by | Contents |
|---|---|---|---|
| `lorrax.in` (or INI) | `-i` | User | `[system]` + `[nscf]` (TOML syntax; `lorrax.toml` and `[nscf]` INI also accepted); relative paths resolve from the deck directory |
| `<prefix>.save/data-file-schema.xml` | `save_dir` | QE `pw.x` SCF | Cell, atoms, symmetry, cutoffs, FFT grid, `nelec`, spin and SOC flags, `assume_isolated`, functional |
| `<prefix>.save/charge-density.hdf5` | `save_dir` | QE `pw.x` SCF (HDF5) | Valence charge density `rhotot_g` on `MillerIndices` |
| `*.upf` (else `*.UPF`) | `--pseudo_dir` | Pseudopotential library | Norm-conserving UPFs copied into `.save` by QE by default, keyed by element |
| Reference `WFN.h5` | `--ref_wfn` | Any BGW writer | Optional; supplies `mf_header/kpoints/{rk, w}` only |
| Deterministic `WFN.h5` | `--pb-wfn`, `wfn_file` | Prior NSCF, `lorrax qe2wfn`, or `pw2bgw.x` | Pseudobands-only mode (`--no-davidson`); must match spinor count and $\bG$-spheres |

## Outputs {: #outputs }

<div class="file-list" markdown>

`WFN.h5`
:   BerkeleyGW-format Kohn–Sham wavefunctions containing $N_b$ bands per IBZ $\bk$-point, eigenvalues in Ry, and insulator occupations, written to the path set by `output`.

`<output stem>_pseudobands.h5`
:   Written when `pseudobands = true`: the protected Davidson bands followed by Galerkin–Ritz v2 pseudobands in the same HDF5 layout.

`nscf.out`
:   Run report mirrored to rank-0 stdout, recording the mode, $\bk$-grid, FFT grid, Davidson progress, per-$\bk$ timings, lowest eigenvalue, and optional pseudobands timing.

</div>

`lorrax nscf` does not write a `data-file-schema.xml` file. Downstream utilities look for an authenticating QE schema in the same directory as `WFN.h5` or up to two parent levels above it to verify the spin–orbit flag and the time-reversal character of each symmetry operation; see [Dependencies](dependencies.md#chain).

## `WFN.h5` layout {: #wfn }

Written sequentially on rank 0 in standard BerkeleyGW complex (`flavor = 2`) HDF5 format, with `nk` IBZ $\bk$-points and `ngktot` $= \sum_\bk$ `ngk`:

| HDF5 group | Key datasets | Notes |
|---|---|---|
| `mf_header/` | `versionnumber` (`1`), `flavor` (`2`) | Complex wavefunctions |
| `mf_header/kpoints/` | `nspin` (`1`), `nspinor`, `nrk`, `mnband`, `ngkmax`, `ecutwfc`, `kgrid`, `shift` (`0 0 0`), `ngk`, `w`, `rk`, `el` (Ry), `occ`, `ifmin`, `ifmax` | Unshifted IBZ grid with insulator step occupations (`ifmin = 1`, `ifmax = N_occ`); collinear `nspin = 2` is unsupported ([Overview](index.md#refusals)) |
| `mf_header/gspace/` | `ng`, `ecutrho`, `FFTgrid`, `components` | Master $\bG$-list in QE `ggen` order |
| `mf_header/symmetry/` | `ntran`, `cell_symmetry`, `mtrx`, `tnp` | Space-group rotations and fractional translations (`ntran = 1` when `nosym = true`) |
| `mf_header/crystal/` | `celvol`, `recvol`, `alat`, `blat`, `nat`, `avec`, `bvec`, `adot`, `bdot`, `atyp`, `apos` | Lattice geometry (bohr) and atomic coordinates |
| `wfns/` | `gvecs` `[ngktot, 3]`, `coeffs` `[nbnd, nspinor, ngktot, 2]` | Per-$\bk$ $\bG$-spheres concatenated at offsets $\sum_{\bk'<\bk}\text{ngk}$ in QE order, storing real and imaginary parts |
