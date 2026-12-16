# qe2wfn utility

`file_io.qe2wfn` Converts a Quantum ESPRESSO `prefix.save` directory directly to BerkeleyGW's `WFN.h5`.
{: .page-summary }

<div class="workflow-map" data-driver="qe2wfn" data-page="files"></div>

This utility replaces the serial `pw2bgw.x` → binary `WFN` → `wfn2hdf.x` chain with a single parallel streaming pass straight from Quantum ESPRESSO's `prefix.save` directory to BerkeleyGW 4.0 `WFN.h5`. It has zero JAX, GPU, or parallel-HDF5 dependencies, reads both modern QE HDF5 saves (`wfc*.hdf5`) and legacy Fortran binary saves (`wfc*.dat`), and copies `data-file-schema.xml` beside `WFN.h5` automatically.
{: .lead }

<div class="glance" markdown>

Invoke
:   `lorrax qe2wfn` (zero flags when one `*.save/` is in CWD; or `lorrax qe2wfn --save-dir Si.save`, `lorrax qe2wfn -i lorrax.in`, `python -m file_io.qe2wfn`)

Reads
:   `prefix.save/` (`data-file-schema.xml`, `charge-density.{hdf5,dat}`, `wfc*.{hdf5,dat}`), optional `lorrax.in` (`-i`, TOML; `lorrax.toml` also accepted)

Writes
:   `WFN.h5` (BerkeleyGW HDF5 v1), `data-file-schema.xml` (copied by default)

Engine
:   Unified `posix-direct` (4 MiB-aligned contiguous HDF5 + `O_DIRECT` `os.pwrite`, 5–14 GB/s on 1 Perlmutter node)

</div>

## How it works {: #what }

`lorrax-qe2wfn` uses one unified `posix-direct` engine across single-process, single-node parallel, and multi-node MPI runs, requiring only `numpy`, `h5py`, and the Python standard library (plus optional `mpi4py` for multi-node jobs):

1. **Preflight and HDF5 skeleton.** Rank 0 parses `data-file-schema.xml`, validates `charge-density.{hdf5,dat}` and every wavefunction file upfront, applies Lustre striping when writing to scratch, and creates a temporary HDF5 file holding `mf_header/*`, `wfns/gvecs`, and a 4 MiB-aligned contiguous `wfns/coeffs` dataset with fill disabled.
2. **Parallel `O_DIRECT` streaming.** Workers or MPI ranks stream disjoint band slabs from `wfc*.hdf5` or `wfc*.dat` directly into the raw byte range of `wfns/coeffs` via 4 KiB-aligned `O_DIRECT` `os.pwrite`. Bypassing Linux VFS single-inode `i_rwsem` locking sustains multi-GB/s throughput automatically (`min(16, cpus)` workers by default; 5–14 GB/s on one Perlmutter node with `--workers 32`).
3. **Health checks and atomic commit.** Every state is checked for non-finite values on the fly (and unit normalization when `--verify-norm` is set). Once all workers agree, rank 0 flushes any sub-4 KiB slab edges, commits `WFN.h5` atomically via `os.replace`, and atomically copies `data-file-schema.xml` into the output directory unless `--no-copy-schema` is passed.

Scalar (`nspin = 1`), collinear spin-polarized (`nspin = 2`, for BerkeleyGW interoperability; LORRAX itself requires `nspin = 1`), noncollinear spinor (`nspinor = 2`), `gamma_only`, DFT+U, and hybrid/HSE06 saves are all handled directly. Because `lorrax-qe2wfn` writes `WFN.h5` only (not `vxc.dat` or `kih.dat`), LORRAX's [`kin-ion`](kin-ion.md) and [`dipole`](dipole.md) utilities supply the one-body operators as usual.

## Running {: #run }

=== "Single node (zero flags)"
    ```bash
    lorrax qe2wfn                              # auto-detects single *.save/ -> WFN.h5, auto workers
    # if multiple *.save/ directories exist:
    lorrax qe2wfn --save-dir Si.save
    # equivalent module form:
    python -m file_io.qe2wfn
    ```

=== "With `lorrax.in`"
    ```bash
    lorrax qe2wfn -i lorrax.in
    ```

    Add an optional `[qe2wfn]` table to your `lorrax.in`. If omitted in `[qe2wfn]`, `save_dir` auto-detects a single `*.save/` directory, `out` inherits `[system] wfn_file` (defaulting to `WFN.h5`), `workers` defaults to `min(16, cpus)`, and `kgrid` / `kshift` inherit `[system] kgrid` / `kshift`:

    ```toml
    [system]
    coulomb_truncation = "none"
    kgrid              = [4, 4, 4]
    wfn_file           = "WFN.h5"

    [qe2wfn]
    save_dir    = "Si.save"
    verify_norm = true
    ```

=== "Multi-node MPI"
    ```bash
    # Requires mpi4py in the environment; leave --workers at 1 under MPI
    srun -N 2 -n 64 lorrax qe2wfn --save-dir Si.save --workers 1
    ```

On one node, `lorrax qe2wfn` automatically spawns `min(16, cpus)` local `multiprocessing` workers straight from LORRAX's `.venv` with no MPI or JAX startup cost (override with `--workers N`, e.g. `--workers 32` to saturate Lustre on a 128-core node). Do not combine `--workers > 1` with a multi-rank MPI launch; use either one process with auto/`--workers N` or multi-rank MPI with `--workers 1`. For large wavefunctions on clusters, write to Lustre scratch (`$PSCRATCH`) rather than home or project filesystems.

## Options and `[qe2wfn]` keys {: #keywords }

When `-i lorrax.in` is passed, CLI flags override `[qe2wfn]`, which overrides inherited `[system]` values and built-in defaults. Relative paths in `[qe2wfn]` (`save_dir`, `out`, `log_file`) resolve against the directory of `lorrax.in`.

| CLI flag | `[qe2wfn]` key | Default | Purpose |
|---|---|---|---|
| `-i`, `--input` | — | unset | Optional unified `lorrax.in` containing a `[qe2wfn]` table. |
| `--save-dir` | `save_dir` | auto (unique `*.save/` in CWD) | Path to Quantum ESPRESSO `prefix.save/` directory; required if 0 or >1 `*.save/` directories exist in CWD. |
| `--out`, `-o`, `--output` | `out` (`output`) | `[system] wfn_file` or `WFN.h5` | Destination BerkeleyGW `WFN.h5` path. |
| `--workers` | `workers` | `min(16, cpus)` (`1` under MPI) | Local worker count for single-node parallel `O_DIRECT` (pass `--workers 1` under multi-rank MPI). |
| `--kgrid NK1 NK2 NK3` | `kgrid` | from XML (or `[system] kgrid`) | Override `mf_header/kpoints/kgrid` (needed if QE ran an explicit `K_POINTS crystal` list). |
| `--kshift DK1 DK2 DK3` | `kshift` | from XML (`0 0 0` with `--kgrid`) | Override `mf_header/kpoints/shift`. |
| `--nbnd N` | `nbnd` (`number_bands`) | all QE bands | Optional band truncation (`1 <= nbnd <= nbnd_xml`). |
| `--real-or-complex` | `real_or_complex` | `2` | `2` = complex (required by LORRAX); `1` = real (requires `nspin = nspinor = 1` and unitary origin inversion). |
| `--symm-type` | `symm_type` | `cubic` | `cubic` or `hexagonal` cell symmetry class when QE `ibrav == 0` (matching `pw2bgw.x`). |
| `--chunk-mb` | `chunk_mb` | auto (`256` MiB) | Per-worker streaming buffer in MiB, adaptively clamped to `MemAvailable / (6 * local_ranks)` (min 16 MiB, max 1024 MiB). |
| `--verify-norm` | `verify_norm` | `false` | Check $\sum_\bG |c_{n\bk}(\bG)|^2 = 1$ (within $10^{-4}$) and non-zero norms on every band, $\bk$-point, and spin before commit. |
| `--copy-schema` / `--no-copy-schema` | `copy_schema` | `true` | Atomically copy `data-file-schema.xml` next to `WFN.h5` so LORRAX reads time-reversal and `<spinorbit>` metadata. |
| `--log-file` | `log_file` | unset | Append clean timestamped progress lines (no `\r`) to a log file. |
| `--quiet` | `quiet` | `false` | Suppress rank-0 progress output. |
| `--backend` | `backend` | `auto` | `auto` or `posix-direct` (single unified engine). |

## Outputs {: #output }

<div class="file-list" markdown>

`WFN.h5`
:   Contiguous, 4 MiB-aligned BerkeleyGW 4.0 HDF5 wavefunction file (`mf_header/*`, `wfns/gvecs`, `wfns/coeffs`), committed atomically only after every rank passes finiteness and optional norm checks.

`data-file-schema.xml`
:   Atomic copy of Quantum ESPRESSO's XML schema written next to `WFN.h5` whenever `--copy-schema` is active (the default), keeping crystal symmetry, time-reversal, and spin–orbit metadata paired with the wavefunctions.

</div>

## Common checks {: #refusals }

Preflight stops before writing `WFN.h5` if `data-file-schema.xml`, `charge-density.{hdf5,dat}`, or any `wfc*` file is missing, empty, or truncated; if `.hdf5` and `.dat` wavefunction files are mixed inside the same `prefix.save/`; if the QE run used ultrasoft/PAW pseudopotentials, Berry-phase finite electric fields, or `wf_collected = false`; or if `--workers > 1` is combined with a multi-rank MPI launch. Passing `--real-or-complex 1` stops unless `nspin = 1`, `nspinor = 1`, and unitary inversion about the origin is present, and any `NaN`/`Inf` coefficient (or bad norm under `--verify-norm`) aborts and removes the temporary file before commit.
