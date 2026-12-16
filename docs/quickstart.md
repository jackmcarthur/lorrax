# Quickstart

This page runs LORRAX 1.0 on the bundled test fixture, `tests/hsuite/fixture`:
a tiny magnetic H2⁻ crystal (three electrons, noncollinear with spin–orbit, 9
bands, 5×5×1 k). §2 is a first GW calculation from one `lorrax.in` deck. §3
runs every driver in one command and checks the answers. §4 adapts the same
workflow to your own crystal. LORRAX must be installed first
([Installation](installation/index.md)).

## 1. The launch line {#launch}

Login-node utilities (`lorrax qe2wfn`, `lorrax doctor`, `lorrax migrate`,
`lorrax --help`) run directly on a login node without an allocation. Every
compute step runs on a compute node with one MPI rank per device on a square
mesh ($P = 1, 4, 9, 16, \dots$).

On **Perlmutter**, get an interactive GPU node and define `RUN` once per shell:

```bash
salloc -N 1 -C gpu -G 4 -q interactive -t 1:00:00 -A <account>
module load lorrax                              # or: source $SCRATCH/lorrax/lorrax-env.sh
RUN="srun -N 1 -n 4 --gpus-per-node=4 lorrax"
```

`lorrax` restores the node-local runtime image automatically (once per node),
enables line-buffered output, binds one GPU and one hardware thread per
physical core per rank, and sets `MPICH_GPU_SUPPORT_ENABLED=0` and
`CUDA_CACHE_PATH`. `module load lorrax` (or `lorrax-env.sh`) sets
`SLURM_NETWORK=no_vni` before multi-node `srun`. See
[Perlmutter installation](installation/perlmutter.md#image) for self-install
and [using the module](installation/perlmutter.md#using-the-module) for shared
group modules.

On **Frontier**:

```bash
source config/frontier/gpu_env.sh
RUN="srun -N 1 -n 4 -c 7 --threads-per-core=1 --gpus-per-task=1 lorrax"
```

On a **local workstation**:

```bash
RUN="lorrax"                                    # single GPU or CPU
# RUN="bash config/local/launch.sh -n 4 lorrax" # four-GPU workstation
```

On **Frontera**, build the host leg with `config/frontera/build_ffi_host.sh`
and launch as [Frontera](environment/machines/frontera.md) describes.

## 2. A first GW calculation {#first-calculation}

Start in an empty directory on `$SCRATCH` and copy the three input files from a
checkout (`LORRAX=/path/to/lorrax`):

```bash
mkdir -p $SCRATCH/lorrax_first && cd $SCRATCH/lorrax_first
cp $LORRAX/tests/hsuite/fixture/{WFN.h5,H.upf,data-file-schema.xml} .
```

| file | what it is |
|---|---|
| `WFN.h5` | DFT wavefunctions in BerkeleyGW format |
| `H.upf` | pseudopotentials of the DFT run, one `*.upf` per species |
| `data-file-schema.xml` | Quantum ESPRESSO's run record from its `.save` directory (required for magnetic WFNs to record time-reversal symmetry) |

Write one `lorrax.in` deck (parsed as TOML; `lorrax.toml` is also accepted as
an alias). This runs a quick static COHSEX one-shot and automatically generates
any missing preprocessing files:

```toml
[system]
coulomb_truncation = "none"         # "none" (3D bulk), "slab" (2D), "box" (0D)
kgrid              = [5, 5, 1]      # checked against WFN.h5 at startup

[gw]
calculation          = "g0w0"             # "g0w0" or "qsgw"
frequency_dependence = "cohsex"           # defaults to "gn_ppm" on insulators; use "tangential" for full-frequency / metals / QSGW
restart              = "do_preprocessing" # auto-builds interp_points.dat and onebody.h5
number_bands         = 7                  # top of chi0 and Sigma band sums
nval                 = 1                  # valence bands in the output window
ncond                = 2                  # conduction bands in the output window
```

`number_bands` must leave at least one spare band in `WFN.h5` above it and must
not cut a degenerate multiplet; a deck that does either refuses and names the
fix. Check a deck on the login node before submitting with `lorrax doctor -i lorrax.in`.

Run GW (every `lorrax <subcommand>` auto-discovers `-i lorrax.in` in the
current directory):

```bash
$RUN gw
```

With `restart = "do_preprocessing"`, `lorrax gw` builds missing
`interp_points.dat` and `onebody.h5` in process before Stage 1. To run
preprocessing explicitly—for instance to inspect `interp_points.out` or set an
explicit point count—invoke the utilities separately:

```bash
$RUN interp-points                  # writes interp_points.dat, interp_points.out
$RUN onebody                        # writes onebody.h5, onebody.out
$RUN gw                             # writes eqp*.dat, sigma_mnk.h5, gw.out, tmp/interactions.h5
```

| output | content |
|---|---|
| `interp_points.dat` | orbit-closed, Coulomb-refined ISDF interpolation points |
| `onebody.h5` | packed `/kin_ion`, `/dipole`, and `/parallel_transport` matrix elements |
| `eqp0.dat`, `eqp1.dat` | QP energies on the irreducible wedge (BerkeleyGW format, eV) |
| `sigma_diag.dat`, `sigma_mnk.h5` | diagonal and band-matrix $\Sigma$ plus embedded `/qp_rotations` |
| `tmp/interactions.h5` | ISDF $V_q$, $W_q(0)$, `W0_lr`, and head tensors for BSE and downfolding |
| `gw.out` | structured run report |

Every finished step ends its report with `LORRAX <driver> COMPLETED …`; a
failed step prints an `ERROR` block with `found`, `this run needs`, and `fix:`.
The first k-point block of `eqp0.dat` has the standard BerkeleyGW layout
(crystal k-point and band count, then spin, band, DFT energy, QP energy in eV):

```text
  0.000000000  0.000000000  0.000000000       5
       1       1   -6.677240544   -6.946319626
       1       2   -5.778933971   -6.297506608
       1       3   -4.885122491   -4.519243420
       1       4   -3.479877316   -1.320867637
       1       5    0.663657572    2.662949929
```

Every output file is listed in [drivers](drivers.md#gw-gwgw_jax). Because the
fixture is magnetic, each report notes `TIME-REVERSAL SYMMETRY IS BROKEN` under
`WARNINGS`.

## 3. Every driver, checked {#chain}

From a developer clone ([Perlmutter §3](installation/perlmutter.md#clone)),
`tests.hsuite.chain` copies the fixture into a new directory and runs every
driver in sequence (GW one-shot and 2-map QSGW, BSE, band interpolation,
exciton bands; stages are listed in
[Contributing](contributing.md#the-test-suite)):

```bash
cd /path/to/lorrax
source config/perlmutter/gpu_env.sh
srun -N 1 -n 4 --gpus-per-node=4 .venv/bin/python -m tests.hsuite.chain \
  --out "$SCRATCH/lorrax_quickstart_$(date +%s)"
```

Each stage is compared against `tests/hsuite/reference/`. The run ends with
`hsuite PASS` (or `hsuite FAIL` naming the stage and deviation); all decks,
reports, and outputs land in `<out>/run/`. The pytest test suite runs the same
chain ([Contributing](contributing.md#the-test-suite)).

## 4. Your own crystal {#your-first-real-calculation}

1. Convert your Quantum ESPRESSO `.save` directory to `WFN.h5` directly on a
   login node ([Preparing inputs from DFT](preprocessing.md)):

   ```bash
   lorrax qe2wfn                        # auto-detects *.save/ -> WFN.h5, auto workers
   # or, if multiple .save/ directories exist:
   lorrax qe2wfn --save-dir <prefix>.save
   ```

   `lorrax qe2wfn` auto-detects a single `*.save/` directory in the current
   directory, defaults `--out` to `WFN.h5`, auto-selects parallel workers
   (`min(16, cpus)`), reads both QE HDF5 and legacy `.dat` saves, and copies
   `data-file-schema.xml` beside `WFN.h5`.
2. In your run directory, stage `WFN.h5`, the DFT `*.upf` pseudopotentials,
   `data-file-schema.xml`, and `lorrax.in` (setting `coulomb_truncation`,
   `kgrid`, `nval`, `ncond`, and `number_bands`; `frequency_dependence` defaults
   to `"gn_ppm"` on insulators, and band extrapolation is on by default). Older
   INI decks convert on the login node with `lorrax migrate <old.in> -o lorrax.in`.
3. Validate on the login node with `lorrax doctor -i lorrax.in`, then run on a compute node
   with `$RUN gw`. By default, `lorrax interp-points` chooses the point count
   automatically (`n_centroids = "auto"`, calibrated to `[interp_points]` /
   `[gw]` `eqp_tolerance = 5.0` meV bare-exchange RMS, valid in `1.0`–`10.0` meV;
   [how many](theory/isdf-exchange-accuracy.md)).

Any `onebody.h5` or `tmp/interactions.h5` that does not match the deck or WFN
refuses by name; rerun the step that wrote it.

From here, add tables to the same `lorrax.in`:

- **Production QSGW.** Set `calculation = "qsgw"`,
  `frequency_dependence = "tangential"`, and
  `sc = { max_iter = 6, tol_ev = 0.005 }` in `[gw]`
  ([production QSGW](how-to/production-qsgw.md)); a metal also requires
  `smearing = 0.1` in eV (Fermi–Dirac $k_B T \approx 1160\ \mathrm{K}$; typical
  range `0.05`–`0.1` eV ≈ 580–1160 K; [metals](how-to/metals.md)).
- **Bands.** Add a `[bands]` table with `kpath` and `eqp_corrections = "auto"`,
  then run `$RUN bands` ([drivers](drivers.md#htransform-bandstructurehtransform)).
- **Excitons.** Add a `[bse]` table (`nval`, `ncond`, `number_eigenvalues`,
  `kgrid_fine`, `eqp_corrections = "auto"`), then run `$RUN bse` in the GW run
  directory ([drivers](drivers.md#bse-bsebse_jax), [BSE](architecture/bse.md)).
  Add `qpath` to `[bse]` and run `$RUN exciton-bands` for finite-Q exciton
  dispersion.

Take key defaults from the [input reference](input_reference.md#system) and do
not copy routing or layout keys from older decks. For bispinor decks, see
[four-current heads](theory/four-current-head-corrections.md) and
[four-current wiring](architecture/four_current_wiring.md).

## Where to next

- [Preparing inputs from DFT](preprocessing.md): QE → `lorrax qe2wfn` → `WFN.h5`
- [Installation](installation/index.md) and
  [Building the FFI libraries](installation/ffi-build.md)
- [Theory overview](theory/overview.md) and [physics](theory/physics.md)
- [Codebase](codebase.md) and [memory model](architecture/memory-model.md)
