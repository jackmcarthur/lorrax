# Quality patterns

Eleven failure classes, each extracted from a root-caused production failure,
and the rubrics they imply. They are the checklist for new code and new
claims, and other pages cite them by number (`#8`). Binding rulings live in
[decisions](../architecture/decisions.md) and module placement in
[layers](../architecture/layers.md); this page is how to judge work against
them.

> **Four-GPU rule.** Every GPU verification leg runs at P = 4; a P = 1-only
> verification never suffices for landing (unit and CPU cells are exempt).
> It is #2 and #9 as an operating rule. Procedure:
> [the test suite](../contributing.md#the-test-suite).

## 1. Silent symmetry: bugs invisible to every invariant you check

A corruption of ψ*(−r) preserved norms, overlaps, ⟨T⟩ and ⟨V_H⟩ exactly, by
symmetry, while destroying every τ-dependent term. **A check that passes under
the bug is worse than none. For every symmetry assumption there must be an
observable that fails if it is wrong**, and where possible the assumption is
measured rather than inferred from flags. An exoneration against a reference
produced by the same code path is circular.

## 2. Scale thresholds: correctness depends on configuration

Remainder chunks at P > 1, the first nosym deck, a planner that picked one
chunk, window divisibility, a collective collapse at 144 ranks: none was
visible at fixture scale. **Gates sample the configuration lattice, not a
point**: P ∈ {1, small, production} on square meshes (nonsquare P refuses),
sym and nosym decks, remainder-inducing sizes, every compute mode. A suite that
always resolves to one path certifies nothing about the others.

## 3. Shadow accounting: parallel bookkeeping drifts

A memory planner with three independent coefficient errors, a capability probe
that checked symbols the build did not export, a dead duplicate of the band
slices that misled a live analysis. **One source of truth wherever possible;
where a model must exist (the planner), calibrate it against measurement and
treat model-versus-measured divergence as a bug.** Every unexplained GB has a
closed form.

- **Single 2D Sub-Tile Grid Owner (`SubTile2DGrid` / `select_subtile_2d_grid` in `src/gw/subtile_stream.py`):**
  never maintain duplicate `(N_μ, N_ν)` tile-selection heuristics or orbit-cut
  partitioners in individual stages (`chi0`, `Sigma_c`, `Sigma_x`,
  `sigma.invalid_static`, `stage_inventory`). Every Class I stage and memory
  planner must delegate to `select_subtile_2d_grid` (searching
  `1 <= N_ν <= N_μ` minimizing `(N_μ * N_ν, N_ν, N_μ)` on intersection orbit
  cuts) so printed `MEMORY PLAN` routes and live execution cannot drift.
- **No-Monolithic-`Q·M` Invariant:** under host-staged or 1-$q$ routes, **never**
  materialize a whole `(Q, μ, μ)` tensor (`Q·M` bytes/rank) on GPU — not even
  transiently for `C_q` assembly, `V_q` restore/validation, `chi0`
  accumulation, `Sigma_x`, or `sigma.invalid_static`. Keep every staged stage
  at strict `O(1)` GPU HBM: either 1-$q$ faces (`QHostSpill` via
  `ZetaG._contract_v_face_1q_host(..., return_host_spill=True)` + 1-$q$
  `open_restart_bundle_v3_session` streaming, or `DirectW0SlabWriter`, Class II)
  or 2D $(\mu_b, \nu_c)$ sub-tiles
  (`stream_q_host_subtile_4d` / `write_q_host_subtile`, Class I; see
  [Execution & memory taxonomy](../architecture/execution_taxonomy.md)).

## 4. The optimizer defeats intent: Python intent is not HLO behaviour

A traced-index slice hoisted by XLA into a full-stack all-gather larger than
the gather it replaced; donation inert under fused jits; a zero-copy
`device_put` of a dying host buffer that aborted. **For communication and
memory, the optimized HLO is the only ground truth**: a claim that a kernel
gathers or keeps only X is unverified until a trace shows it, and every new
distributed kernel lands with its collective table. Make a constraint
structural (slice inside `shard_map`, where the partitioner cannot hoist)
rather than fighting the optimizer.

**Transpose a 2-D-tiled matrix with `common.collectives.transpose_xy`, never
`swapaxes`.** A `swapaxes` of a `P(..., 'x', 'y')` operand is a collective
permute only while a jit pins its result back to `P(..., 'x', 'y')`. Eagerly
the result is relabelled `P(..., 'y', 'x')` and the next binary op with the
original all-gathers both into a replicated output; inside an unconstrained
expression (`max|v - v^T|`) GSPMD all-gathers too. The SC eigh's eager
hermitisation held four whole `(n_k, n_b, n_b)` stacks per device that way.
`transpose_xy` sends each transposed tile to its transpose partner, one
collective permute whose bytes fall as 1/P, whatever surrounds it; it moves
values, so the result is bitwise the same.

## 5. Hidden framework cost: the stack below has unpriced O(P) costs

`device_put` onto a multi-process sharding all-gathers to assert equality
([the page](device_put_hidden_allgather.md)); `tools/lint/test_no_raw_device_put.py`
enforces that no raw `jax.device_put` lands outside the sanctioned wrappers
(`common.collectives` / `lxkit`), and `tools/lint/test_runtime_cli_imports.py`
enforces runtime-first CLI imports. Glibc arena retention grows RSS with FLOPs
executed (reclaimed via `malloc_trim(0)` with RSS/free-heap hysteresis after
real cold compiles on both CPU and GPU); an AOT cache compiled for another
machine. **Below-the-API costs are found only by byte-exact reconciliation of
observed against modelled resources.** "Overhead" is not a resolution: the
delta has a closed form and a line number.

### Compiled-object lifetime in services

A repeated service operation owns a persistent transformed callable. Build
`jit`, `shard_map`, `vmap`, `pmap` or autodiff wrappers at module scope or in
a cached builder keyed by the complete static signature; numerical inputs stay
traced operands, and output arrays or donated buffers are never cached. A
local transformation inside an already retained outer trace is fine.

Keys separate device placement and mesh axes, layouts, static shapes, dtypes,
operation flags and native context handles whenever the builder captures them.
Hashable `Mesh`/`NamedSharding` values compare by value, so an equivalent
reconstructed layout must hit the same builder; caches that do not retain a
mesh use the service's `mesh_key`. Test equivalent reconstructions, different
placements and changed input values before claiming reuse is correct.
Repeated equivalent plans reuse compiled kernels and provider warm-up; a
solver session may own its kernels for a fixed mathematical target, with that
lifetime documented.

### PJRT `<= 512 MiB` pinned-pool strip rule & writable-shard rule

PJRT's `host_memory_allocator_` uses a power-of-2 BFC pinned-memory pool that
**never returns pinned pages to Linux until process exit** (a single monolithic
`10.2 GB` H2D permanently locks `~21.5 GB/rank`, `86 GB/node`). Every multi-GB
host↔device transfer in `src/` must satisfy three structural rules:

1. **Strip-stream `<= 512 MiB` (`_H2D_CHUNK_BYTES` in `src/common/collectives.py`):**
   never pass a multi-GB NumPy array directly to `device_put` or unchunked
   `.copy_to_host_async()`, and never concatenate all `Q` host shards on CPU
   before H2D. Route every `HostSpill`/`QHostSpill` transfer through
   `src/common/collectives.py` (`AsyncQHostWriter`, `write_q_host_slice`,
   `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`,
   `stream_q_host_subtile_4d`, `write_q_host_subtile`, or `slice_host_spill`),
   which centrally enforces `<= 512 MiB` strips (`_double_buf_strip_cap`),
   advises `MADV_HUGEPAGE` on `>= 64 MiB` buffers (`LORRAX_HOST_HUGEPAGE=0`
   kill-switch), and uses the shared threaded host-copy pool (`_get_host_copy_pool`).
   For parallel HDF5 face writes/reads, use `write_1q_face_sharded` /
   `read_1q_face_sharded` (`<= 256 MiB` pinned `"as-is"` Lustre strips).
2. **Respect `PINNED_BURST_FLUSH_BYTES = 512 MiB` (`collectives.py:667`):**
   in 1-$q$ D2H+H2D loops (`eigh`, `V_q` finalize, 1-$q$ Dyson, 1-$q$ GN-PPM probe
   writes counting `anti_q` when `ordered=True`), flush step `q - 1` async D2H
   **strictly before** initiating step `q` H2D whenever
   `slice_bytes >= PINNED_BURST_FLUSH_BYTES` (or `disk_backed_v` is active) so
   multi-GB D2H and H2D bursts never coexist in the pinned BFC pool.
3. **`preallocate=True` writable-shard rule & final-tile `consume=True`:**
   when writing 2D sub-tiles into a `QHostSpill` (`write_q_host_subtile`),
   create the spill with `allocate_q_host_spill(..., preallocate=True)` so every
   slot owns a writable `np.empty` buffer — never mutate read-only NumPy views
   backed by PJRT host memory (`flags.writeable == False`). When reading 2D
   sub-tiles (`stream_q_host_subtile_4d`), pass `consume=True` **strictly on the
   final `(c, b)` tile** so earlier tiles never destroy `q_shards` needed by
   remaining tiles.
4. **Permanent `tools/lint/` AST CI seals (Wave 27F):**
   regressions in host-transfer chunking, collective determinism, NumPy/JAX
   mixed indexing, and HDF5/SlabIO hygiene are blocked statically on login nodes
   by `tools/lint/test_host_transfer_chunking_lint.py`,
   `tools/lint/test_collective_determinism_lint.py`,
   `tools/lint/test_numpy_mixed_indexing_lint.py`, and
   `tools/lint/test_hdf5_slab_io_hygiene.py` (alongside
   `test_no_raw_device_put.py`, `test_compile_hygiene_lint.py`, and
   `test_no_device_array_global_caches.py`).

### R82 + `HloEvaluator` `cuda_lhs_jit` `optimization_barrier` contract

Under `cuda_lhs_jit` (JAX 0.12 CUDA LatencyHidingScheduler and small-loop
specialization), XLA GPU's `HloEvaluator` does **not** implement `opt-barrier`
and aborts with `UNIMPLEMENTED` if it encounters a barrier on a constant
schedule or integer loop index (`hg`, `beta`, `index`):

1. **Barrier the outer constant schedule table before `lax.scan` (MF-A pattern):**
   wrap small constant index/window schedules once outside the loop (e.g.,
   `hg_sched` / `beta_sched` in `src/isdf/core.py` and `_window_table(windows)`
   in `src/gw/subtile_stream.py:344`) so they stay opaque runtime operands rather
   than compile-time constants evaluated by `HloEvaluator`.
2. **Never wrap integer indices fed directly from an unbarriered constant schedule
   or `lax.fori_loop` in `optimization_barrier`:** do not write bare
   `idx = jax.lax.optimization_barrier(idx)` on a raw `fori_loop` counter or an
   unbarriered constant schedule under `cuda_lhs_jit`.
3. **Couple `(carry, idx, ...)` in a single inner R82 barrier:** once the outer
   schedule is behind `optimization_barrier` before `lax.scan`, use a single
   inner R82 barrier coupling the loop carry with the runtime scan index or
   sliced operand — e.g., `c, beta = jax.lax.optimization_barrier((c, beta))`
   and `total, h, g = jax.lax.optimization_barrier((total, hg[0], hg[1]))` in
   `src/isdf/core.py` (and `src/gw/w_isdf.py:801,2220`) — preserving R82
   ordering against counter-indexed rematerialization without triggering
   `HloEvaluator`.

## 6. Broken promise: approval at resolve, failure at call

A resolver approved a (since removed) SLATE Cholesky on a mesh the call rejected; a tier
approved `distributed` while its body hard-coded ScaLAPACK; `pzheevd` returned
`INFO = 0` with garbage eigenvectors on short workspace. **A capability or
geometry check tests exactly what will execute: a returned backend name is a
promise its handler runs.** Numerical contracts need strict tests: eigenpair
residuals, not eigenvalue agreement.

**No process-local deadline inside a collective region: heartbeats name the
missing party or active rank and phase; the step supervisor owns whole-step
walltime.**

## 7. rc = 0: success codes are not evidence

A −136 eV gap ran to completion; a NaN-producing solver exited 0; a
half-written ζ was indistinguishable from a complete one; P ranks overwrote
one file cleanly. **Every stage boundary carries a cheap physical-invariant
gate** (finiteness, Hermiticity, sign and magnitude identities such as the
implied V_xc, written-versus-expected counts, completion markers that are
read) **and every CLI propagates failure.**

## 8. Environment is capability, not policy

A writer router that flipped when a package appeared in the venv; a
conditioning knob that lived only in an env var; a banner at import that
pinned every CLI to one process. **Physics- and routing-relevant choices change
only through declared inputs (the deck); the environment may grant capability
but never silently selects policy.** A capability whose appearance would change
behaviour announces that flip.
[Env-var registry](../reference/env_vars.md) · [gate contract](ffi_gate_contract.md).

## 9. Claim decay: every performance claim has scope conditions

"Distributed wins everywhere" held at P ≤ 64 and inverted at P = 144; "144×
smaller gather" was true of the design and false of the compiled artifact
until a structural fix. **Record each claim with its measured domain,
re-verify at every scale jump, and correct the record in place.**

## 10. Artifact provenance: data outlives the config that made it

Restart tensors reused across a changed band window produced −135 eV silently;
a `kin_ion.h5` from a corrupted-loader era poisoned every downstream QP
energy. **Every artifact carries its generating configuration as attributes,
and every consumer asserts compatibility at load.**

**Addendum: the observable must discriminate.** A healthy run was killed after
its `zeta_q.h5` size was read as "wedged", but file size looks the same in the
healthy and failed states under either writer. The discriminating liveness
signal was the progress cadence. Before acting on a health signal, ask what it
looks like in both states; if the answer is "the same", it is not a signal.

## 11. GPU data movement: the pass you did not write is still a pass

GPU heavy loops are bound by memory traffic: a CrI3 8×8 P = 4 ζ fit spent
40 % of device time in XLA data movement against 13 % in GEMM. Each rule below
compiled to a separate HBM round trip or to uncoalesced loads. Judge by the
optimized HLO (`--xla_dump_hlo_as_text`) and the per-kernel trace, before and
after.

- **Select between gathered candidates.** `where(p, x[i], y[j])` loads both
  candidates for every element. Concatenate the candidates and gather one row
  (`i` or `n + j`).
- **Einsums with a contraction of 2 or 4.** A spin sandwich
  `einsum('ac,bd,cxmdj->axmbj', U, conj(U), d)` lowers to many tiny cuBLAS
  GEMMs plus transposes. Written as `ns²` elementwise terms it fuses with the
  surrounding gathers (GEMM time 269 → 112 ms per batch). Not bitwise: the
  term order changes by an ulp, which the ζ solve amplifies to ~1e-7 in Σ.
- **A transpose between two opaque calls.** XLA cannot fuse into cuFFT or an
  FFI kernel, so a `moveaxis` between them is a full-size copy. Move the axis
  on the producer's input only when nothing else sits between the calls; the
  lasting cure is a consumer whose load takes the layout and phase.
- **Pad with zeros, then gather.** `take(concatenate([x, 0]), idx)` (or
  `take`'s default NaN fill) is a pass over every destination cell;
  `take(mode='fill', fill_value=0)` drops the pad (287 → 213 ms per batch,
  bitwise). A scatter into zeros is not the cure: XLA materialised a 47 GiB
  temporary.
- **Conjugation as its own pass.** `jnp.conj` of an opaque call's output is a
  copy; fold it into the producer (`conj(U X U†) = conj(U) conj(X) conj(U)†`).
  Inside an XLA fusion it is free.
- **Element gathers where rows would do.** A one-element gather over a
  permuted minor axis reads uncoalesced; keep the permuted axis major or make
  the permutation block-structured.
- **Chained takes.** `take(take(x, i), j)` is already one fused gather; a
  host-precomposed full-size int32 index adds its own bytes. Precompose only
  when it removes a materialised intermediate.

## Assessment rubric

For any new distributed-physics code, in order:

1. Which invariants would a wrong implementation still satisfy? Add a check
   that it would not. (#1)
2. Which configuration axes change its code path? Gate on the lattice. (#2)
3. What bookkeeping mirrors it? Delete the mirror or calibrate it. (#3)
4. What does its optimized HLO actually move? Trace before claiming. (#4, #5, #11)
5. What does its resolve-time check not test about its call? Close the gap. (#6)
6. What does it print or return when it silently produces garbage? Add the
   invariant gate. (#7)
7. What environmental accident would change its behaviour? Make that an
   input. (#8)
8. Under what conditions were its performance claims measured? Write them
   down. (#9)
9. What artifacts does it read that could postdate their config? Stamp and
   assert. (#10)

## Refusal-gate rubric

Classify a refusal by why the rejected value cannot run: **physics** (the
requested quantity or model does not exist), **implementation limit** (it
exists but this tree cannot compute it), **stale** (no reachable input can
satisfy the predicate), **duplicate** (another owner checks the same fact), or
**over-broad** (a valid input is rejected with the invalid ones). Keep physics
and live implementation gates; delete stale gates; route duplicates through one
owner; relax an over-broad predicate only with a positive result check plus a
negative control.

Every refusal names `GATE <id>`, the deck key or API argument and observed
value (`got:`), the accepted condition (`want:`), the consequence of continuing
(`why:`), and the caller's fix. A test that only sees the accepted case is not
gate coverage: each live gate needs a control that makes its real predicate
fire.
