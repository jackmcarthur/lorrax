# `qe2wfn` utility

`lorrax qe2wfn` Converts a Quantum ESPRESSO `prefix.save/` directory directly to BerkeleyGW `WFN.h5`.
{: .page-summary }

<div class="workflow-map" data-driver="qe2wfn" data-page="files"></div>

`lorrax qe2wfn` replaces both `pw2bgw.x` and `wfn2hdf.x` in a single parallel streaming pass, without JAX, GPUs, or parallel HDF5. Invoke `lorrax qe2wfn` bare inside a QE run directory on either a login or compute node: it locates the sole `*.save/` directory, writes complex BerkeleyGW `WFN.h5`, and atomically copies `data-file-schema.xml` beside it.
{: .lead }

## How it works {: #what }

A single parallel streaming writer handles both single-node and MPI runs using only `numpy` and `h5py` (plus optional `mpi4py`). Rank 0 validates `data-file-schema.xml`, `charge-density.{hdf5,dat}`, and every `wfc*.{hdf5,dat}` (either HDF5 or Fortran `.dat`), prestripes Lustre, and allocates `wfns/coeffs`. Workers then stream disjoint band slabs directly to disk, sustaining 5–14 GB/s on a single Perlmutter node. Once every wavefunction passes finiteness and optional unit-norm checks, rank 0 publishes `WFN.h5` atomically.

Scalar, noncollinear spinor (`nspinor = 2`), `gamma_only`, DFT+$U$, and hybrid-functional (e.g. HSE06) saves convert natively. Collinear spin-polarized (`nspin = 2`) saves also convert for BerkeleyGW interoperability, though LORRAX itself requires `nspin = 1` (use `nspinor = 2` for magnetic systems). One-body operators come from [`lorrax onebody`](onebody.md) rather than `pw2bgw.x`.

## Running {: #run }

```bash
lorrax qe2wfn                              # sole *.save/ -> WFN.h5
lorrax qe2wfn -i lorrax.in                 # read [qe2wfn] table
srun -N 2 -n 64 lorrax qe2wfn --workers 1  # multi-node MPI
```

Single-node invocations auto-scale to `min(16, cpus)` workers—never mix `--workers > 1` with MPI—and large wavefunctions belong on `$PSCRATCH`. When `lorrax.in` in the working directory contains a `[qe2wfn]` table, `lorrax qe2wfn` picks it up automatically; omitted `out`, `kgrid`, and `kshift` keys inherit from `[system]`:

```toml
[qe2wfn]
save_dir     = "Si.save"
out          = "WFN.h5"
number_bands = 200
workers      = 16
```

## Options {: #keywords }

CLI flags override `[qe2wfn]`, which in turn overrides `[system]`.

### `save_dir` / `--save-dir` {: .kw data-type="path" data-default="sole *.save/" #qe_save_dir }
Path to the Quantum ESPRESSO `prefix.save/` directory.

### `out` / `--out`, `-o` {: .kw data-type="path" data-default='"WFN.h5"' #qe_out }
Output wavefunction path (inherits `[system] wfn_file`).

### `number_bands` / `--nbnd` {: .kw data-type="int" data-default="all" #qe_nbnd }
Truncate output to $N \le N_b^{\mathrm{xml}}$ bands.

### `workers` / `--workers` {: .kw data-type="int" data-default="min(16, cpus)" #qe_workers }
Local worker processes on a single node (set `1` under MPI).

### `kgrid`, `kshift` / `--kgrid`, `--kshift` {: .kw data-type="int[3], float[3]" data-default="from XML" #qe_kgrid }
Override the mesh or shift when QE used `K_POINTS crystal`.

### `verify_norm`, `copy_schema` / `--verify-norm`, `--no-copy-schema` {: .kw data-type="bool, bool" data-default="false, true" #qe_checks }
Verify unit wavefunction norm; copy `data-file-schema.xml` beside `WFN.h5`.

Additional flags: `--real-or-complex` (`2`, required by LORRAX), `--symm-type` (`cubic` or `hexagonal` when `ibrav = 0`), `--chunk-mb`, `--log-file`, and `--quiet`.

## Outputs and checks {: #output }

### User and downstream outputs

`lorrax qe2wfn` writes `WFN.h5` (BerkeleyGW complex `flavor = 2` HDF5 wavefunction) alongside an atomic copy of `data-file-schema.xml` preserving symmetry, time-reversal, pseudopotential, DFT+$U$, and `<spinorbit>` metadata. Both files are consumed automatically by [`lorrax interp-points`](centroids.md), [`lorrax onebody`](onebody.md), [`lorrax gw`](../drivers/gw/index.md), [`lorrax bands`](bands.md), [`lorrax bse`](../drivers/bse/index.md), [`lorrax exciton-bands`](../drivers/exciton-bands/index.md), and BerkeleyGW. No internal cache files are written.

#### `WFN.h5` layout

| HDF5 group | Key datasets | Units & notes |
|---|---|---|
| `mf_header/` | `versionnumber`, `flavor` (`2`) | Complex BerkeleyGW wavefunction header. |
| `mf_header/kpoints/` | `nspin`, `nspinor`, `nrk`, `mnband`, `ngkmax`, `ecutwfc`, `kgrid`, `shift`, `ngk`, `w`, `rk`, `el`, `occ`, `ifmin`, `ifmax` | `rk` in crystal coordinates, `el` and `ecutwfc` in Ry, `ngk` `(nrk,)` plane-wave counts per $\bk$-point. |
| `mf_header/gspace/` | `ng`, `ecutrho`, `FFTgrid`, `components` | Master density $\bG$-sphere (`ecutrho` in Ry, `components` `(ng, 3)` Miller indices). |
| `mf_header/symmetry/` | `ntran`, `cell_symmetry`, `mtrx`, `tnp` | Space-group rotations (`mtrx`) and fractional translations (`tnp`). |
| `mf_header/crystal/` | `celvol`, `recvol`, `alat`, `blat`, `nat`, `avec`, `bvec`, `adot`, `bdot`, `atyp`, `apos` | `alat` in bohr, `blat` $= 2\pi/\mathrm{alat}$ in bohr⁻¹, `celvol` in bohr³, `avec` and `apos` in units of `alat`, `bvec` in units of `blat`. |
| `wfns/` | `gvecs` `(ngktot, 3)` `int32`, `coeffs` `(mnband, nspin*nspinor, ngktot, 2)` `float64` | Per-$\bk$ plane-wave Miller indices and `(Re, Im)` coefficients concatenated along the $\bG$ axis at offsets `cumsum(ngk)`. |

<span id="refusals"></span>Preflight halts immediately on missing or truncated XML, density, or `wfc*` files, mixed `.hdf5`/`.dat` saves, USPP/PAW pseudopotentials, Berry-phase fields, or `wf_collected = false`. It likewise refuses `--workers > 1` under MPI or `--real-or-complex 1` without inversion symmetry at the origin, and any `NaN`/`Inf` or norm failure aborts before commit.
