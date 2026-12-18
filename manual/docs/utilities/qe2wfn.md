# `qe2wfn` utility

`lorrax qe2wfn` Converts a Quantum ESPRESSO `prefix.save/` directory directly to BerkeleyGW `WFN.h5`.
{: .page-summary }

<div class="workflow-map" data-driver="qe2wfn" data-page="files"></div>

`lorrax qe2wfn` is an **optional**, faster, simpler alternative to `pw2bgw.x` + `wfn2hdf.x`—standard BerkeleyGW `WFN.h5` files produced by `pw2bgw.x` + `wfn2hdf.x` work identically (just copy or symlink `data-file-schema.xml` beside `WFN.h5`). It converts a QE `prefix.save/` directly to complex BerkeleyGW `WFN.h5` in a single parallel streaming pass—without JAX, GPUs, or parallel HDF5. Invoke `lorrax qe2wfn` bare inside a QE run directory on either a login or compute node: it locates the sole `*.save/` directory, writes `WFN.h5`, and atomically copies `data-file-schema.xml` beside it.
{: .lead }

## How it works {: #what }

A single parallel streaming writer handles both single-node and MPI runs using only `numpy` and `h5py` (plus optional `mpi4py`). Rank 0 validates `data-file-schema.xml`, `charge-density.{hdf5,dat}`, and every `wfc*.{hdf5,dat}` (either HDF5 or Fortran `.dat`), prestripes Lustre automatically, and allocates `wfns/coeffs`. Workers then stream disjoint band slabs directly to disk, sustaining 5–14 GB/s on a single Perlmutter node. Every band is checked for finiteness and unit norm before rank 0 publishes `WFN.h5` atomically.

Scalar, noncollinear spinor (`nspinor = 2`), `gamma_only`, DFT+$U$, and hybrid-functional (e.g. HSE06) saves convert natively. Collinear spin-polarized (`nspin = 2`) saves also convert for BerkeleyGW interoperability, though LORRAX itself requires `nspin = 1` (use `nspinor = 2` for magnetic systems). One-body operators come from [`lorrax onebody`](onebody.md) rather than `pw2bgw.x`.

## Quantum ESPRESSO requirements {: #dft-requirements }

- <span id="schema"></span>**Use QE `K_POINTS automatic` and keep full symmetries + `data-file-schema.xml`:** Unlike BerkeleyGW—which does not use time-reversal symmetry for $\bk$-grid reduction and therefore requires `kgrid.x`—LORRAX exploits full spatial and time-reversal symmetry natively. Run NSCF on a standard unshifted `K_POINTS automatic` grid and **never** set `nosym`, `noinv`, or `no_t_rev`. Keep `data-file-schema.xml` beside `WFN.h5` (`lorrax qe2wfn` copies it automatically)—it carries time-reversal (`t_rev`) and `<spinorbit>` metadata absent from `WFN.h5`.
- <span id="pseudopotentials"></span>**Norm-conserving UPFs:** Use norm-conserving UPF v2 pseudopotentials only (ONCV, SG15, or PseudoDojo; fully relativistic ONCV with `noncolin = .true., lspinorb = .true.` for SOC; USPP/PAW are unsupported). Place or symlink the exact `*.upf` files in your run directory (or point `[system] pseudo_dir` at them)—LORRAX needs them for kinetic, ionic, and dipole matrix elements (`onebody.h5`).
- <span id="magnets"></span>**Magnets and metals:** Collinear `nspin = 2` is unsupported—run magnetic crystals noncollinear (`nspinor = 2`) with full symmetries and keep the SCF `*.save/` accessible so LORRAX can check time-reversal symmetry (TRS holds below $10^{-4}\,\mu_B$/cell). Metals require Fermi–Dirac smearing (`smearing = 'fd'`) in QE and `[gw] smearing` (eV) with `frequency_dependence = "tangential"`.
- <span id="bands"></span>**Spare bands and 2D slabs:** Request spare bands in NSCF (`nbnd >= number_bands + 4`) so band cutoffs never bisect a degenerate set of bands. For 2D slabs, match QE's `assume_isolated = '2D'` with `[system] coulomb_truncation = "slab"`. For hybrid-functional (HSE06) starting points, see [HSE06 references](../using/hse06-reference.md).

On NERSC Perlmutter (`m4598`), `module load louiegroup_qe7.6_env` provides a GPU Quantum ESPRESSO 7.6 build with accelerated exact exchange, large-band `ParO` + `cuSOLVERMp` NSCF, and the noncollinear SOC GGA fix (see the [Perlmutter QE 7.6 GPU guide](../using/qe-76-perlmutter.md) and templates under `/global/cfs/cdirs/m4598/jackm/software/qe-7.6-gpu/examples/`).

## Running {: #run }

```bash
lorrax qe2wfn                    # sole *.save/ -> WFN.h5
lorrax qe2wfn -i lorrax.in       # read [qe2wfn] table
srun -N 2 -n 64 lorrax qe2wfn    # multi-node MPI (auto-sets 1 worker/rank)
```

Single-node runs auto-scale to `min(16, cpus)` workers, multi-rank `srun` runs automatically use one worker per MPI rank, and large wavefunctions belong on `$PSCRATCH`. Both the command and the `[qe2wfn]` table are optional—if you prefer `pw2bgw.x` + `wfn2hdf.x`, simply omit `[qe2wfn]` and point `[system] wfn_file` at your existing `WFN.h5`. When `lorrax.in` contains a `[qe2wfn]` table, `lorrax qe2wfn` picks it up automatically; omitted `out`, `kgrid`, and `kshift` keys inherit from `[system]`:

```toml
[qe2wfn]              # optional: omit if converting with standard pw2bgw.x + wfn2hdf.x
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

### `workers` / `--workers` {: .kw data-type="int" data-default="auto" #qe_workers }
Local worker processes on a single node (`min(16, cpus)` locally; automatically `1` under MPI).

<details class="expert-keywords" markdown="1">
<summary>Optional &amp; BerkeleyGW-interop flags</summary>

- `kgrid`, `kshift` / `--kgrid`, `--kshift` *(from XML)* — Override the mesh or shift only when QE used an explicit `K_POINTS crystal` list.
- `verify_norm` / `--no-verify-norm` *(`true`)* — Unit-norm check on every band and $\bk$-point (always on by default at zero extra cost).
- `copy_schema` / `--no-copy-schema` *(`true`)* — Atomically copy `data-file-schema.xml` beside `WFN.h5`.
- `real_or_complex` / `--real-or-complex` *(`2`)* — `2` = complex (required by LORRAX); `1` = real-flavor BerkeleyGW export (requires origin inversion).
- `symm_type` / `--symm-type` *(`"cubic"`)* — BerkeleyGW `cell_symmetry` class (`cubic` or `hexagonal`) when `ibrav = 0`.
- `chunk_mb` / `--chunk-mb` *(auto, $\le 256$ MiB)* — Per-rank streaming buffer budget in MiB.
- `log_file` / `--log-file`, `quiet` / `--quiet` — Tee progress to a log file or suppress rank-0 output.

</details>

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
