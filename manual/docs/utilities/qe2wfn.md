# `qe2wfn` utility

`lorrax qe2wfn` (`file_io.qe2wfn`) Converts a Quantum ESPRESSO `prefix.save/` directory directly to BerkeleyGW `WFN.h5`.
{: .page-summary }

<div class="workflow-map" data-driver="qe2wfn" data-page="files"></div>

`lorrax qe2wfn` replaces both `pw2bgw.x` and `wfn2hdf.x` in a single parallel streaming pass, without JAX, GPUs, or parallel HDF5. Invoke `lorrax qe2wfn` bare inside a QE run directory on either a login or compute node: it locates the sole `*.save/` directory, writes complex BerkeleyGW `WFN.h5`, and atomically copies `data-file-schema.xml` beside it.
{: .lead }

## How it works {: #what }

One `posix-direct` engine handles both single-node and MPI runs using only `numpy` and `h5py` (plus optional `mpi4py`). Rank 0 validates `data-file-schema.xml`, `charge-density.{hdf5,dat}`, and every `wfc*.{hdf5,dat}` (either HDF5 or Fortran `.dat`), prestripes Lustre, and allocates a 4 MiB-aligned `wfns/coeffs` dataset. Workers then stream disjoint band slabs directly via 4 KiB-aligned `O_DIRECT` `os.pwrite`, sustaining 5–14 GB/s on a single Perlmutter node. Once every wavefunction passes finiteness and optional unit-norm checks, rank 0 commits `WFN.h5` atomically with `os.replace`.

Scalar, noncollinear spinor (`nspinor = 2`), `gamma_only`, DFT+$U$, and hybrid-functional (e.g. HSE06) saves convert natively. Collinear spin-polarized (`nspin = 2`) saves also convert for BerkeleyGW interoperability, though LORRAX itself requires `nspin = 1` (use `nspinor = 2` for magnetic systems). One-body operators come from [`lorrax onebody`](kin-ion.md) rather than `pw2bgw.x`.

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

| Flag / `[qe2wfn]` key | Default | Purpose |
|---|---|---|
| `--save-dir` / `save_dir` | sole `*.save/` | Path to QE `prefix.save/`. |
| `--out`, `-o` / `out` | `WFN.h5` | Output path (inherits `[system] wfn_file`). |
| `--nbnd` / `number_bands` | all | Truncate to $N \le N_b^{\mathrm{xml}}$ bands. |
| `--workers` / `workers` | `min(16, cpus)` | Local worker processes (`1` under MPI). |
| `--kgrid`, `--kshift` / `kgrid`, `kshift` | XML | Override mesh or shift (for `K_POINTS crystal`). |
| `--verify-norm`, `--no-copy-schema` / `verify_norm`, `copy_schema` | `false`, `true` | Enforce unit norm; skip copying the QE XML. |

Additional options: `--real-or-complex` (`2`, required by LORRAX), `--symm-type` (`cubic` or `hexagonal` when `ibrav = 0`), `--chunk-mb`, `--log-file`, and `--quiet`.

## Outputs and checks {: #output }

`lorrax qe2wfn` writes a 4 MiB-aligned `WFN.h5` alongside an atomic copy of `data-file-schema.xml`, preserving symmetry, time-reversal, and `<spinorbit>` metadata for downstream drivers. <span id="refusals"></span>Preflight halts immediately on missing or truncated XML, density, or `wfc*` files, mixed `.hdf5`/`.dat` saves, USPP/PAW pseudopotentials, Berry-phase fields, or `wf_collected = false`. It likewise refuses `--workers > 1` under MPI or `--real-or-complex 1` without inversion symmetry at the origin, and any `NaN`/`Inf` or norm failure aborts before commit.
