# Contributing

The scaling doctrine, invariants, and coding standards live in
**`AGENTS.md`** in the repository root and
[quality patterns](dev/QUALITY_PATTERNS.md) — those files are the authority
and this page does not restate them. The full module map is in the
[codebase map](codebase.md). What follows is the short version plus the
two rules that are easiest to break without noticing.

## Before you write

Read the [register on the front page](index.md#register) and find the page
that owns the thing you are changing. If your change makes a documented fact
false, the fix goes on the owner page — not in a new paragraph beside it.

## Coding standards (summary)

- NumPy-style docstrings. For array parameters, document shapes, units **and
  shardings**.
- Match existing formatting; do not reformat unrelated lines.
- A function implementing a physics equation says which equation.

## The two rules that bite

**Never hard-code a mesh shape.** Refer to mesh axes by name (`'x'`, `'y'`);
use `NamedSharding` / `PartitionSpec` for every layout and keep layout moves
explicit inside `shard_map` (`all_to_all`, `to_transpose_partner`,
`transpose_xy`) — see
[Shardy invariants](architecture/dense_linear_algebra.md#shardy-invariants).
No `np.concatenate`, no host-side gathers.

**Never require a whole array on one rank.** LORRAX's design envelope is
arrays that need hundreds of GPUs to hold. An operation that rematerialises a
global array on a subset of processes is not a slow path, it is a path that
cannot run the workload — see
[Design decisions](architecture/decisions.md).

Both rules have machine enforcement: `tools/lint/test_layering.py` for the import
direction and the driver plumbing budgets ([Layers](architecture/layers.md)),
`tools/lint/test_env_registry.py` for the environment surface.

## Renaming

Renaming a public identifier, a deck key or value, a CLI flag, or an HDF5
group, dataset or attribute goes through the table
`src/runtime/renames.py` and the sweep in [Renaming](dev/renaming.md), never
through an ad-hoc `sed`. An old deck key, deck value or flag is not aliased:
it refuses with one line, "`old` is now `new`". Old HDF5 names inside
existing files stay readable, with one NOTE.

## The test suite

> **THE FOUR-GPU RULE — every GPU verification leg runs at P=4.** A P=1-only
> verification is never sufficient for landing. The owner's rationale,
> verbatim: *"use four gpus for 100% of all testing so that never ever do we
> run something on one GPU and then learn it doesn't generalize later"*.

The suite is `tests/hsuite`: the production drivers run end to end on two tiny
fixtures, at P4 on one node, all in one process per rank. On a magnetic H2⁻
cell (two H atoms, three electrons, noncollinear with spin-orbit, time reversal
broken) the chain is `kmeans` → unified `onebody` → `gwjax` GN-PPM one-shot → BSE
(Tamm–Dancoff, then the full BSE with the Davidson and the dense solver) →
`htransform` → exciton bands (Tamm–Dancoff, then the full BSE at every Q), then
restarted COHSEX, a tangential one-shot with its W and pole exports, the
four-component chain (`onebody_bisp`, `bt_twin`, `bisp_bt`, `bisp_bt_null`,
2-map `full_tangential` QSGW `bisp_sc`, `bse_bisp`), and the self-verified
`kmeans_auto_refine` check. On bcc Na 3³ it reads the fixed pristine
kinetic/ionic fixture, then runs `na_onebody` (dipole + parallel transport) and
a 2-map metal tangential QSGW (`na_sc`) at the production defaults: 20 default
stages, 80 rank records at P4. Each stage
is checked on its outputs (eqp columns, the numeric members of the h5 files it
writes, eigenvalue tables) against the stored
references in `tests/hsuite/reference/`, and every rank log is scanned for
failure signatures. `tests/hsuite/README.md` owns
the fixture, the coverage table and the tolerances.

```bash
source config/perlmutter/gpu_env.sh   # Perlmutter machine settings
# the verdict: four pytest ranks, each running the drivers in its own process
srun --jobid=$JOBID -N 1 -n 4 --gpus-per-node=4 src/ffi/cpp/select_gpu.sh \
  .venv/bin/python -m pytest tests/hsuite -q -p no:cacheprovider
# regenerate the stored outputs after an intended change; review the diff
srun --jobid=$JOBID -N 1 -n 4 --gpus-per-node=4 src/ffi/cpp/select_gpu.sh \
  .venv/bin/python -m tests.hsuite.chain --out DIR --regenerate
```

pytest captures the per-stage walls; add `-s` to see them. The suite writes
nothing in the source tree, so it also runs from a read-only install. Its run
directories (about 25 MB each, kept) are under `$SCRATCH/.cache/lorrax/hsuite`,
or `~/.cache/lorrax/hsuite` where the site defines no `SCRATCH`. Its compile
cache is the runtime's own, and `HSUITE_CACHE_DIR` moves it. The suite's
`tests/hsuite/README.md` (§Wall time and caches) says what a warm run
needs and how `summary.json` splits each stage's wall; where that wall goes is
[compilation §4](architecture/compilation.md#4-where-the-time-goes).

The P4 verdict is the four-rank `srun` line above. A one-rank launch
(`srun -n 1 --gpus-per-node=1`) runs the same cell at P1, which is a smoke
run, not the verdict.

There are four kinds of checks, and only the first decides a driver or physics
change:

- **`tests/hsuite`** (above): the production drivers end to end.
- **Lint**, `tools/lint/`: all auto-discovered `tools/lint/test_*.py` static AST
  suites. They read source, run no physics, and run as scripts on a login node
  (`tools/release_check.sh`). They are not in the pytest set
  (`testpaths = ["tests"]`), though each also collects under pytest if named.
- **Periodic stress & creep monitor (`tests/stress/`, opt-in)**: excluded from
  default `pytest` (`norecursedirs`). Run periodically after LA, `SlabIO`/spill,
  tiling, planner, or memory changes — not on every commit — to catch numerical
  edge cases and HBM/latency/compile creep (`WARN` / `FAIL` against locked
  baselines). Owner page: `tests/stress/README.md`.
- **A small unit layer**, `tests/{unit,subsys,gates}/`: only checks the hsuite cannot
  reach, each one protecting a physical or contractual invariant: an exact
  identity against an independent reference, a refusal that must fire, two
  routes that must agree, or an output format another tool parses. A check
  the hsuite already compares against its reference, or that only pins one
  implementation's incidental behaviour (a program count, a message, a byte
  price), does not belong. Several related checks share one test.

Benchmarks and backend checks for a standalone service live in that service's
`services/<svc>/bench/`. They are not tests, and pytest does not collect them.

## Before committing

- The P4 suite run above is the pre-push verdict for a driver or physics
  change.
- `tools/release_check.sh` is the one command that runs the pre-push set: all
  auto-discovered `tools/lint/test_*.py` suites
  ([codebase map](codebase.md#static-ast-lint-gates-toolslint)), the
  input-reference drift check, and the origin-delta blob and
  secrets scan. Add `--with-allocation` (requires
  `RC_FASTLOOP_SBATCH=/path/to/run_fastloop.sbatch`) to submit a separate
  `sbatch` fastloop verification job and wait for its verdict rather than
  running `pytest tests/hsuite` directly.
- On Perlmutter, a test result counts only if it was produced on a **compute
  node**. A login-node pytest has no GPU, no container and a different device
  count, so it is green for reasons unrelated to your change.
- Do not commit `__pycache__/`, `.venv/`, or cache directories.

The certified platforms and process counts are on the machine page
([Perlmutter](environment/machines/perlmutter.md)).
