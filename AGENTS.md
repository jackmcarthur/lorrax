# LORRAX Agent Guide

**LORRAX** (**Lo**w-scaling **R**eal-space **R**eal-**A**xis e**X**cited state package) is
a JAX GW and BSE code with ISDF compression. The GW driver is **GWJAX** (`gw.gw_jax`).

This file is the entry point for an agent or developer about to read or change
the source. It says where the code and its owner pages are, how to run the
drivers and the test suite, and the coding conventions a change must follow.
Read it before editing code.

## Read first (where things are)

1. **[`docs/master_index.md`](docs/master_index.md)** — the single-page Master
   "Index of Indexes" (six top-level maps, 20-row "I need to…" jump table,
   services × capabilities matrix, and known-gaps / invariants pointers).
2. **[`docs/architecture/support_modules_index.md`](docs/architecture/support_modules_index.md)**
   — canonical 2-D square-mesh routines & copy-ready recipes ("Copy, Don't
   Re-Implement") plus the implemented-vs-not-yet-implemented boundary.
3. **[`docs/index.md`](docs/index.md#register)** — the documentation register
   mapping every fact to its single authoritative page.
4. **[`docs/codebase.md`](docs/codebase.md)** — full source tree and module map
   across `src/` and all 7 standalone services ([`docs/architecture/services.md`](docs/architecture/services.md)).
5. **[`docs/drivers.md`](docs/drivers.md)** — all drivers in chain order, their
   flags, outputs, and refusals.

## Key documentation

The register at the top of [`docs/index.md`](docs/index.md#register) lists
every documentation page with the facts it owns, grouped for users, theory,
architecture, services and developers; [`docs/master_index.md`](docs/master_index.md)
is the fast cross-index jump table into all of them.

## How to run

Each driver's invocation, flags and outputs are in
[`docs/drivers.md`](docs/drivers.md); a complete first run from the bundled
fixture is the [Quickstart](docs/quickstart.md). Every driver is a module run
with `python -m` (`centroid.kmeans_cli`, `psp.get_dipole_mtxels`,
`gw.kin_ion_io`, `gw.gw_jax`, `bse.bse_jax`, …) under `srun` on a compute node,
one rank per GPU. The launch contract and the per-machine settings are on the
machine pages: [Perlmutter](docs/environment/machines/perlmutter.md),
[Frontier](docs/installation/frontier.md),
[Frontera](docs/environment/machines/frontera.md). Installation:
[`docs/installation/index.md`](docs/installation/index.md).

## How to test

[`docs/contributing.md`](docs/contributing.md#the-test-suite) owns the test
suite and the pre-push checklist. In short, the checks are the hsuite, lint
and a small unit layer:

- `tests/hsuite`: the production drivers run end to end on two small fixtures
  (a magnetic H2⁻ cell and bcc Na 3³) at P4 on one node, each stage compared
  with stored references and every rank's log scanned for failure signatures.
  It is the verdict for a driver or physics change, and only a compute-node run
  counts.
- Lint, `tools/lint/`: **15 auto-discovered static AST lint suites**
  (`test_layering.py`, `test_startup_hygiene_lint.py`,
  `test_compile_hygiene_lint.py`, `test_reduction_lint.py`,
  `test_no_raw_device_put.py`, `test_no_replicated_nb2.py`,
  `test_eigh_owner.py`, `test_fft_shardmap_context.py`,
  `test_runtime_first.py`, `test_runtime_cli_imports.py`,
  `test_env_grammar.py`, `test_env_registry.py`,
  `test_nested_call_arity.py`, `test_crossfile_requests.py`,
  `test_docs_register.py`), run on any login node or CPU host via
  `bash tools/release_check.sh` (which also runs `pyflakes` F821/F823,
  `input_reference.md` drift, `> 1 MB` blob, secrets, and `git status` checks).
  They are not part of the default pytest set.
- A small unit layer, `tests/test_*.py`: only important checks the hsuite
  cannot reach (an exact identity against an independent reference, a refusal
  that must fire, two routes that must agree, an output format). Several
  related checks share one test; do not add one that re-checks an hsuite stage
  or pins incidental implementation behaviour.

`tools/release_check.sh` runs the login-node pre-push set. Service benchmarks
live in `services/<svc>/bench/` and are not collected by pytest.

## Coding standards

- Use NumPy-style docstrings. Document shapes, units, and shardings for array parameters.
- Match existing formatting. Do not reformat unrelated lines.
- A function implementing a physics equation names the equation it computes, so a
  reader can check it against the theory page.
- Renaming a public identifier, a deck key or value, a CLI flag, or an HDF5
  group, dataset or attribute goes through the table
  `src/runtime/renames.py` and the sweep in
  [`docs/dev/renaming.md`](docs/dev/renaming.md), never through an ad-hoc `sed`.
  An old deck key, deck value or flag is not aliased: it refuses with one line,
  "`old` is now `new`". Old HDF5 names inside existing files stay readable.

## Conventions (read before editing GW code)

These norms keep the code legible to physicists and changeable by models. Review
and the static gates enforce them. When a convention forces a bigger change than
the task, flag it; do not silently violate it.

### Structure and style
- **Procedural on plain arrays, not new API layers.** Do not introduce
  classes, dataclasses or wrappers for what a function on NumPy/JAX arrays
  does; augment the existing bundle or table with an accessor instead. Each
  new abstraction costs every later reader time, so justify it or skip it.
- **`main()` reads as a physics outline.** A driver is a sequence of named stage calls
  (ζ fit → V_q → χ₀/W → Σ → eqp), not inlined machinery. Machinery lives in the stage helper.
- **Minimal signatures: pass bundles, not 15 arrays.** Thread `(wfns, meta, config/opts)`
  bundles through stages. A function taking more than about six positional arrays wants a bundle.
- **Single source of truth; no parallel old/new paths.** Never add `fetch_X_dyn` beside
  `fetch_X`, and never leave a deprecated facade on the import path. A changed
  routine replaces the old one in the same change, because two copies of one
  computation drift apart. Duplicated logic is a defect to collapse.

### Arrays, FFTs and sharding
- **FFTs go through their owners.** Never call `jnp.fft.*` directly in a stage kernel.
  The k-axis transforms and convolutions go through the `ffi.fft` router, and sphere↔box
  and plane transforms through `LocalFourierPlan`
  ([k-convolution](docs/architecture/kconv.md#router)).
- **k and q are flat axes, never folded into the FFT grid.** Store and shard k
  (and q) as an explicit leading axis and transform over the grid axes only, so
  the k axis stays independent of the spatial transform.
- **Large read-only host caches go through `io_callback`, never jit arguments.**
  ψ(G) lives on the host (`common/psi_G_store.py`) and is pulled per slice
  inside the jit; a jit argument is replicated on every device.
- **Loops inside jit are `lax.scan` inside `shard_map`.** A Python-unrolled loop
  keeps one unsharded slot per trip alive.
- **Sharding.** Mesh axes are named (`'x'`, `'y'`), layouts are
  `NamedSharding`/`PartitionSpec`, and no large array is ever held on fewer
  than all ranks. The rules and their reasons are in
  [contributing](docs/contributing.md#the-two-rules-that-bite); the import
  direction is in [layers](docs/architecture/layers.md).

### Memory
- **A stage is priced by the program that runs it**, compiled at its operands, and by the
  provider's size query; a closed form only proposes, and the run then admits its own
  executable before it executes (route (c): twice the rounds when over). Admission is `lxkit.memory.admit`
  (no refusal on a price; a banner with the minimum P when over the limit), and no whole
  N_μ-scale matrix is held on a rank without a mesh route
  ([memory model](docs/architecture/memory-model.md#measured)).

### Symmetry
- **One IBZ table and one symmetry-action helper.** ψ, ζ, V_q and W transform as
  the same kind of object under the space group and time reversal. Route every
  unfold through the `symmetry_maps` service (`SymMaps`); do not add a
  per-object "rotate X at q" variant. Handle time-reversal indices explicitly
  and never clip or nearest-map an unmapped k: a silently wrong partner passes
  norm checks while giving wrong physics.

### Physics reporting
- **Do not blame residuals on ISDF rank without evidence.** A LORRAX-vs-BerkeleyGW
  difference that plateaus as the centroid count grows is not basis error;
  look for an algorithm or convention difference instead.

## Before committing

- Run the checks [contributing](docs/contributing.md#before-committing) lists:
  the P4 `tests/hsuite` run for a driver or physics change, and
  `tools/release_check.sh` for the static set.
- Name your evidence directory, as a path, in the commit or report.
- Do not commit `__pycache__/`, `.venv/` or cache directories.
