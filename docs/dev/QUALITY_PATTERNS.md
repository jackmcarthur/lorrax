# Quality patterns

Eleven failure classes (`#1`–`#11`), each extracted from a root-caused
production failure, plus the **10 Wave 26–28 systemic bug classes**
([`§12`](#systemic-bug-classes), cataloging 27 concrete anti-patterns across
GWJAX, ISDF, Centroid Refinement, TDGW, BSE, Bandstructure, PSP, and Mixing,
with bad-vs-good code, measured `80 Ry` / `60k` / `200k` / TDGW / BSE failure
costs, and static CI lint seals). They are the checklist for new code and new
claims, and other pages cite them by number (`#8`, `#12.1`–`#12.10`). Binding
rulings live in [decisions](../architecture/decisions.md) and module placement
in [layers](../architecture/layers.md); this page is how to judge work against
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

## 12. Wave 26–28 Systemic Bug Classes (The 10 Anti-Pattern Families) {#systemic-bug-classes}

Auditing production `80 Ry` 8×8 MoS₂ (`N_μ = 86,910`, `N_b = 20,032`, `N_G = 724,500`,
`Q = 5`, `P = 16` A100-80GB where `1·M = 7.55 GB/rank`, `Q·M = 37.77 GB/rank`),
`60k` Coulomb refinement (`N_μ = 60,032`), extrapolated `200k` (`P = 64`),
small-system Tier-1/TDGW (`Si`, `MoS₂ 4×4`), and all 58 BSE/Bandstructure/PSP/Mixing
modules surfaced **27 concrete recurring anti-patterns** across **10 systemic
bug classes**. Every new PR must clear all ten; `AGENTS.md` summarizes the gate
at startup, and `tools/lint/` enforces them statically on login nodes.

| Class | Systemic Bug Family | Anti-Patterns | Headline Measured `80 Ry` / `200k` / TDGW / BSE Cost | Enforcing CI Guard (`tools/lint/`) |
|---|---|---:|---|---|
| **12.1** | [Single-Threaded Host NumPy Scans on Large Spills](#bug-class-1) | 3 | `~93 s` Block A (`5m 22s` post-`V_q`), `25–55 s` Tier-3 WFN, `150–270 s` `60k` refine (`6–24%` GPU), `3.95 TB` `DiskPoleStore` scans | `test_hdf5_slab_io_hygiene.py` (Rule B), `test_host_transfer_chunking_lint.py` |
| **12.2** | [Bespoke I/O, Serialized Slabs & Un-Prestriped TB Files](#bug-class-2) | 3 | `25.4 min` dead GPU in `V_q` (`ZStore.read_tile`), `229 s` Block B (`5m 22s` post-`V_q`), `396–455 s` (`4.9%` GPU) downfold, `68 min` un-prestriped `5.05 TB` `zeta` | `test_hdf5_slab_io_hygiene.py` (Rules 1–3 + Rule A) |
| **12.3** | [Off-Main-Thread JAX/NCCL/MPI Dispatch & Un-Drained Futures](#bug-class-3) | 2 | P0 multi-rank NCCL/`barrier()` deadlocks on worker `OSError`; concurrent `shard_map`/PJRT/BFC races (`StreamedBank`, `RouteGHostPipeline`) | `test_thread_collective_safety_lint.py` *(Wave 28E/F)* |
| **12.4** | [Rank-Divergent RAM/FS Decisions, Premature Collectives & `MemAvailable` Double-Subtraction](#bug-class-4) | 3 | P0 deadlocks on Lustre negative dentry & un-agreed HBM probes; `@lru_cache` `memory.room()`; `HOST_BASE` / `MAP_POPULATE` double-subtraction; unnecessary `host_bytes_per_process()` collectives on small runs | `test_collective_determinism_lint.py` (Rule C), `test_ram_fs_agreement_lint.py` *(Wave 28E/F)* |
| **12.5** | [GPU Memory Ownership, Hidden Collective Temps, Headroom & Silent Drops](#bug-class-5) | 4 | Guaranteed UAD on `unfold_isdf_operator` `.delete()`; `+11.64 GB` (up to `+62.7 GB`) XLA `%all_gather` temp; `92.5%` headroom bypass; silent provenance drops | `test_no_replicated_nb2.py`, `test_no_device_array_global_caches.py`, `test_delete_aliasing_lint.py`, `test_collective_temp_and_slice_lint.py`, `test_hardcoded_cap_and_headroom_lint.py`, `test_hdf5_slab_io_hygiene.py` *(Wave 28E/F)* |
| **12.6** | [Scale-Breaking Chunk & Block Sizing (`80 Ry` & `200k`)](#bug-class-6) | 3 | `79.9 TB` NCCL (`row_step=1`), `23.7 min` `mb=224` (`5.31` vs `12.98 TF/s`), `~700 GB/rank` `vq_interp` OOM, `52.5M` rough-divisor subtiles | `test_mesh_divisibility_lint.py`, `test_chunk_scaling_lint.py`, `tests/test_chunk_scaling_regression.py` *(Wave 28E/F)* |
| **12.7** | [Silent Solver Failures, `NaN`-Swallowing Exits & Unchecked Physics Substitutions](#bug-class-7) | 2 | Unchecked ROCm LU `_info`; `NaN`-swallowing `rel > tol` (`bse_gmres`/`w_ladder`); Haydock `0/0` NaN spectrum (`rc=0`); silent `w_r_static_real=True` / `sys_dim=0,1` / FR `j`-shell / `alpha_Z` corruption | `test_eigh_owner.py`, `test_linalg_flag_forwarding.py`, `test_solver_and_error_hygiene_lint.py` *(Wave 28E/F)* |
| **12.8** | [Cold-Start Bloat, Micro-Compile Storms & NVRTC Lock-Wait Misattribution](#bug-class-8) | 2 | `220` JAX compiles (`11.25 s`, `220..222` rank skew) in `kmeans_cli`; `8×` Magnus / `nk×` Chebyshev recompiles; raw-`room` & recycled-`id()` cache leaks; `15.3 s` / `6.5 s × 2` NVRTC lock-wait mislogged as `"disk-cache hit"` | `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py`, `test_no_device_array_global_caches.py` |
| **12.9** | [Tier-1/Tier-2 Fast-Path Taxes, Missing Crossover Guards & Iterative Hot-Loop Ping-Pong](#bug-class-9) | 3 | `16.3 GB/rank` wasted PCIe in resident `MoS₂ 4×4`; `ZStore` async killing batch lookahead; 2-GEMM `V_q` FLOP inversion (`N_G < 2 N_μ`) + 4 compiles; `32×` GPU↔CPU ping-pong & per-refresh `nmu_to_mun_face` in TDGW | `test_host_transfer_chunking_lint.py`, `test_compile_hygiene_lint.py` + Tier-1/TDGW regression tests |
| **12.10** | [Rank-0 Side-Effect Deadlocks, `P()` Replica Divergence & Scale-Only Untested Branches](#bug-class-10) | 2 | 6 rank-0 I/O deadlocks + unclosed `WfnLoader` GC hangs; 1-ulp `eigh` `P()` replica corruption (`w_omega_chain`/`exciton_bands`/`bse_gmres`); scale-only `nm > 1` VMA crash & `320 GB` default `gaussian` twin | `test_collective_determinism_lint.py`, `test_ram_fs_agreement_lint.py`, `test_no_raw_device_put.py` |

---

### 12.1 Single-Threaded NumPy Scans on Large Host Spills {#bug-class-1}

At `80 Ry` (`1·M = 7.55 GB/rank`, `Q·M = 37.77 GB/rank`, GN-PPM poles
`56.7–94.4 GB/rank`, `psi_parent = 72.8 GB/rank`), a single CPU core scans DRAM
at `3–10 GB/s`. Any unchunked `np.max(np.abs(...))`, `np.conjugate`,
`np.flatnonzero`, or `buf.imag = 0.0` stalls every GPU on the node for `15–120 s`
and adds multi-GB temporary host RSS spikes.

1. **Full-spill host reductions/projections after GPU compute.**
   - *Receipts:* `v_q_g_flat.py` ran `np.max(np.abs(buf))` twice across all
     `Q = 5` slices of `V_host` (`+3.78 GB` temp) plus strided `buf.imag = 0.0`
     (`75.5–113 GB/rank`), followed by `gw_init.py` scanning `37.77 GB/rank`
     again for finiteness — together burning **`~93 s` (Block A)** inside the
     **`5m 22s` (`322 s`) post-`V_q` GPU-idle gap**. Whole-zone reciprocity
     (`gw_init.py`) spiked `+18.9 GB/rank` temp RAM; `MemoryPoleSource._apply_host_mask`
     (`mpa/sigma.py`) scanned/strided-wrote `56.6–94.4 GB/rank` whenever
     `mu_logical != mu_pad` (`86,910 != 86,912`).
   - *Fix:* Compute `(n_bad, max_abs, max_imag)`, fixed-`q` imaginary zeroing,
     and padding masks **on GPU before D2H** (`< 5 ms`, `0 B` host scan, `0 B`
     temp), attaching receipts to the spill (`v_q_g_flat._valid_vq_gpu_stats`).
2. **Single-core host conjugation, zero-fill, strided copy, and 4D transpose.**
   - *Receipts:* Tier-3 `isdf_fitting.py` ran 1-core `arr.fill(0.0)` +
     `np.conjugate` + `dst[xy][:, d_sl] = arr[:, s_sl]` across `~218 GB/rank`
     (`25–55 s`); `refine_face.py` `_stage_L_to_host`/`_stage_L_from_host` ran
     1-core slice copies and redundant `np.ascontiguousarray` across
     `1.02 TB/rank` over 27 `60k` evals (`150–270 s`, collapsing GPU util to
     `6–24%`); `restart_bundle.py` ran 1-core `mu_pad > mu_logical` packing on
     the main thread (`75.5 GB/rank`, `6–15 s`); host `ZStore` ran 1-core 4D
     transposes (`2.51 s` idle even on `4×4`).
   - *Fix:* Conjugate/transpose on GPU (`_conj_donate_program`, `_tile_rows`)
     before D2H; allocate `np.empty` (zeroing only the pad tail); copy host
     slabs exclusively via `common.collectives._parallel_copy_2d` and zero-copy
     contiguous views.
3. **Single-threaded multi-pass host/disk pole scans.**
   - *Receipts:* `DiskPoleStore` (`mpa/poles.py`) ignored `workers=` in
     `_disk_radix_tail_boundaries` and ran 6–8 synchronous 64 MiB disk passes
     with 1-core `np.flatnonzero` (`~3.95 TB` nominal global I/O across
     `3.5–4.5 TB` total + 890 barriers, costing `50–120 s` CPU + `300–900 s`
     Lustre); `minimax_screening.py` ran 1-core `np.flatnonzero` on `472M`-elem
     masks (`53 s` GN-PPM finalize).
   - *Fix:* Compute the 16-bit top-word radix histogram **on GPU** inside
     `_gn_ppm_fit_1q_from_w(..., return_hist16=True)` (`_omega_top16_hist_1q`),
     eliminating Passes 1–4 completely; fold remaining tail logic into
     `_map_host_chunks` / threaded `SlabIO` async contig streams.

```python
# BAD: 1-core host scan + strided mutation + multi-GB temp after D2H
for q in range(n_q):
    buf = v_host.q_shards[q][dev]          # 7.55 GB/rank on 80 Ry!
    vmax = max(vmax, float(np.max(np.abs(buf))))
    if is_fixed_q[q]:
        buf.imag = 0.0                     # 1-core strided write across 37.8 GB

# GOOD: compute stats & project on GPU (<5 ms) before bounded D2H; host copies threaded
stats_q = _vq_gpu_stats_and_project(v_1q_dev, project_real=is_fixed_q[q])
_parallel_copy_2d(dst_buf, host_strip)     # never 1-core slice copy on host spills
```

*Enforced by:* `tools/lint/test_hdf5_slab_io_hygiene.py` (Rule B: bans unchunked
`np.{max,min,abs,sum,isfinite,conj,where,flatnonzero,copy,concatenate,...}` and
`.real/.imag = ...` inside functions touching `QHostSpill`/`HostSpill` outside
`_parallel_copy_2d` / `_map_host_chunks`) and
`tools/lint/test_host_transfer_chunking_lint.py`.

---

### 12.2 Bespoke I/O, Serialized Slabs & Un-Prestriped TB Files {#bug-class-2}

Bypassing `SlabIO` with ad-hoc POSIX `pread`/`pwrite` or serializing collective
reads inside compute loops created four competing I/O stacks and the single
largest GPU-idle holes in production `80 Ry` telemetry.

4. **Bespoke POSIX / low-level HDF5 & private `_slab_io_*` leaks outside `src/file_io/`.**
   - *Receipts:* Wave 28C leaked `os.pread`/`os.pwrite`, `H5Dget_offset`, and
     `H5P_ALLOC_TIME_EARLY` into `restart_bundle.py`, imported directly by
     `screening.py` and `gw_output.py` (with fragile dual-path `if _v_pf ... else SlabIO`
     ladders and manual "never mix POSIX pwrite and `SlabIO('r')` on the same
     file" comments), while `ZStore` (`zeta_mubatch.py`) imported private
     `file_io._slab_io_ffi._FfiBackend`.
   - *Fix:* Seal all `os.pread`/`os.pwrite`/`H5Dget_offset`/`ALLOC_TIME_EARLY`
     inside `SlabIO`'s private internal engine (`src/file_io/_slab_io_contig.py`,
     alongside `_slab_io_rank.py` and sanctioned `qe2wfn.py`). Expose **one**
     public `SlabIO` surface: `create_dataset(..., early_alloc=True)`,
     `open_prefetch(...)`, and `write_slab(..., async_contig=True)`, with
     transparent fallback to collective PHDF5 on chunked/compressed datasets and
     structural same-file mode locking inside `SlabIO`.
5. **Serialized synchronous `read_slab` / `write_slab` in outer compute loops.**
   - *Receipts:*
     - `ZStore.read_tile` (`zeta_mubatch.py`) called synchronous
       `sync_writes(); read_slab()` inside the `V_q` tile loop + thrashed
       `430.2 MiB > 256 MiB` pinned host buffers across ~700 tiles — burning
       **`~25.4 min` of dead GPU idle time** (`61.7%` util) in Stage 1 `V_q`.
     - `open_restart_bundle_v3_session` (`restart_bundle.py`) wrote `604 GB` of
       `V_qmunu` synchronously (`sync=True`, `2.7 GB/s`) — burning **`229 s`
       (Block B)**, completing the **`5m 22s` (`93 s + 229 s`) post-`V_q` stall**.
     - `downfold_run.py` ran synchronous `read_1q_face_sharded` over `1.21 TB`
       (`V_qmunu` + `W0_qmunu`) at `3.4 GB/s` — burning **`396–455 s` at `4.9%`
       GPU util** (`~85%` of Stage 3).
   - *Fix:* Use `SlabIO.open_prefetch(name, max_inflight=2, io_threads=4, strip_bytes=64<<20)`
     and `SlabIO.write_slab(name, arr, async_contig=True)` with `<= 256 MiB`
     GPU transfer strips.
6. **Omitting `expected_bytes=` on TB-scale `SlabIO(..., mode="w")`.**
   - *Receipts:* `restart_bundle.py:1325` (`1.25 TB` `isdf_tensors_86910.h5`)
     and `isdf_fitting.py:1494` (`2.5–5.05 TB` `zeta_chunk_*.h5`, contributing
     to `68 min` idle in Tier-3) omitted `expected_bytes=`, falling back to
     under-striped Lustre OST layouts whenever `LORRAX_PHDF5_STRIPE_COUNT` was
     unset.
   - *Fix:* Always pass `expected_bytes=` on `SlabIO(..., mode="w")` so Lustre
     prestriping (`64 × 4 MiB` OST layout) activates deterministically.

```python
# BAD: bespoke POSIX + serialized read + missing expected_bytes
fd = os.open(path, os.O_RDONLY)
off = ds.id.get_offset()                        # raw HDF5 offset leak
os.pread(fd, nbytes, off)
with SlabIO(out_path, mode="w", mesh=mesh_xy) as io:   # under-striped on Lustre!
    for q in range(n_q):
        io.write_slab("V_qmunu", v_q, offset=(q, 0, 0))  # sync barrier per q

# GOOD: single SlabIO owner with prestriping, early_alloc, prefetch & async_contig
with SlabIO(in_path, mode="r", mesh=mesh_xy) as rio, \
     rio.open_prefetch("V_qmunu", max_inflight=2, io_threads=4) as pf, \
     SlabIO(out_path, mode="w", mesh=mesh_xy, expected_bytes=total_bytes) as wio:
    wio.create_dataset("W0_qmunu", shape, dtype, early_alloc=True)
    tok = pf.submit((0, 0, 0), slab_shape)
    for q in range(n_q):
        nxt = pf.submit((q + 1, 0, 0), slab_shape) if q + 1 < n_q else None
        v_q = pf.get(tok); tok = nxt
        wio.write_slab("W0_qmunu", solve(v_q), offset=(q, 0, 0), async_contig=True)
```

*Enforced by:* `tools/lint/test_hdf5_slab_io_hygiene.py` (Rules 1–3: no
`probe_availability().ok`, no raw `h5py.File`, no monolithic huge-dataset `[:]`;
Rule A: bans `pread`/`pwrite`/`get_offset`/`set_alloc_time`/`ALLOC_TIME_EARLY`
outside `_slab_io_contig.py`/`_slab_io_rank.py`/`qe2wfn.py` and bans private
`_slab_io_*` imports outside `src/file_io/`).

---

### 12.3 Off-Main-Thread JAX / NCCL / MPI / HDF5 Dispatch & Un-Drained Futures {#bug-class-3}

Background threads may **only** run pure NumPy memory copies or pure POSIX
`os.pread`/`os.pwrite` on private file descriptors. Calling JAX, PJRT, NCCL,
MPI, or non-thread-safe `h5py` from a worker thread — or propagating a rank-local
worker exception before a collective — causes AB-BA deadlocks and BFC races.

7. **Executing JAX/PJRT/NCCL/MPI/`h5py` inside thread workers.**
   - *Receipts:* `StreamedBank` (`_slab_io_rank.py`) ran compiled `shard_map`
     executables on `bank-drain` and read `shard.data` PJRT D2H on 4 `bank-io`
     threads concurrently with main-thread NCCL/BFC; `RouteGHostPipeline`
     (`zeta_mubatch.py`) called `jax.device_put` on `route_g_h2d` concurrently
     with main-thread `ordered_psum`/`all_to_all` (BFC OOM on one rank while
     peers enter NCCL); `ZStore` called `h5py` off-thread on the serial backend.
   - *Fix:* Keep all JAX/PJRT/NCCL/MPI/HDF5 calls on the main thread (the sole
     sanctioned exception is `_slab_io_ffi._CollectiveLane`, which compiles on
     the calling thread and dispatches non-blocking C++ D2H on one FIFO lane);
     workers receive plain `np.ndarray` views and private POSIX fds only.
8. **Raising local worker exceptions before collectives & leaking un-drained futures/buffers.**
   - *Receipts:* `ContiguousH5RowAsyncWriter` (`restart_bundle.py`) raised a
     rank-local `OSError` (`ENOSPC`/`EIO`) inside `submit()` before `'y'`-axis
     `all_gather` and inside `_cleanup()` before `barrier()`, stranding healthy
     ranks forever; `AsyncContiguousH5RowPrefetcher` raised before `'y'`-axis
     `all_to_all`; `StreamedBank._drain_segment` and `uniform_rule._map_rows`
     left sibling threads mutating buffers during exception unwind;
     `response_bank.py` leaked pools without `try/finally`; `_get_reusable_stage_buf`
     released a leased buffer on return.
   - *Fix:* Store worker exceptions as sticky state (`self._worker_err`), never
     raise mid-loop, and agree them across ranks via
     `common.collectives.agree_io_error` **before** any collective or raise;
     drain all futures unconditionally in `try/finally` (`concurrent.futures.wait`)
     or `with ThreadPoolExecutor(...)` / `ExitStack`; lease staging buffers only
     via `with _checkout_reusable_stage_buf(...):`.

```python
# BAD: off-thread JAX + local raise before collective + un-drained futures
fut = pool.submit(lambda arr: jax.device_put(arr, dev), host_buf)  # JAX off-thread!
if worker_err is not None:
    raise worker_err                   # rank k raises; peers hang in barrier()!
barrier("commit")

# GOOD: pure NumPy/POSIX worker + try/finally drain + sticky agree_io_error
futs = []
try:
    futs.append(pool.submit(_posix_pwrite_chunk, fd, np_view, file_off))
    ...
finally:
    concurrent.futures.wait(futs)      # unconditional drain before unwind
    for f in futs:
        if f.exception() is not None and worker_err is None:
            worker_err = f.exception()
agree_io_error(worker_err, path=path, stage="commit")  # all ranks agree first
barrier("commit")
```

*Enforced by:* `tools/lint/test_thread_collective_safety_lint.py` *(Wave 28E/F)*
— Rule 3A (no JAX/NCCL/MPI/SlabIO/h5py in thread targets), Rule 3B (no
un-drained `submit()` collections or persistent `.map()` without draining),
Rule 3C (ban `_get_reusable_stage_buf` and `weakref.finalize(..., wait=False)`).

---

### 12.4 Rank-Divergent RAM/FS Decisions & `MemAvailable` Double-Subtraction {#bug-class-4}

Every control-flow decision that changes collective participation, chunk counts,
or XLA executable shapes MUST be agreed across all ranks. On multi-node Lustre,
neither `/proc/meminfo`, `memory_stats()`, nor `os.path.exists()` is guaranteed
identical across ranks.

9. **Un-agreed memory probes & raw `/proc/meminfo` / `SC_PHYS_PAGES` / cgroup bypasses.**
   - *Receipts:* `_rank_hbm_budget_bytes` (`refine_objective.py`) returned
     un-agreed `memory_stats()["bytes_limit"]` / `os.sysconf("SC_PHYS_PAGES")`
     to 6 callers controlling `shard_map` routes (`hoist_x`, `mode="q"` vs `"k"`,
     `chunk_bytes`), bypassing `test_collective_determinism_lint.py` Rule C
     across a function return boundary; bespoke `/proc/meminfo` +
     `/sys/fs/cgroup` readers in `refine_face.py` and `qe2wfn.py` ignored
     reclaimable `inactive_file` page cache and `SLURM_MEM_PER_NODE`.
   - *Fix:* `src/common/gpu_utils.py` is the **sole owner** of `/proc/meminfo`,
     `/sys/fs/cgroup`, `SC_PHYS_PAGES`, and SLURM caps. Always call agreed
     `device_budget_bytes()` / `host_bytes_per_process()`.
10. **Un-agreed filesystem checks gating collectives & dynamic `memory.room()` inside `@lru_cache`.**
    - *Receipts:* 11+ P0 sites (`gw_init.py`, `screening.py`, `gw_output.py`,
      `lr_channels.py`, `downfold_run.py`, `fh_interp.py`, `tangential_store.py`,
      `orbital_magnetization.py`) branched on rank-local `os.path.exists` /
      `isfile` / `lexists` / `getsize` right before `barrier()`, `SlabIO`, or
      `shard_map` — a stale Lustre negative dentry on one rank causes a silent
      hang. Meanwhile `_coulomb_algebra_cached` (`response_bank.py`) called
      collective `shared_device_room` → `lxkit.memory.room()` directly inside
      `@lru_cache(maxsize=8)`, permanently caching stale live HBM occupancy and
      risking an `all_gather_processes` deadlock on divergent LRU evictions.
    - *Fix:* Gate every multi-rank path check through `agreed_path_exists()` /
      `rank0_read_payload` (`file_io.commit_state`); resolve and quantize `room`
      in the uncached wrapper **before** invoking any `@lru_cache` helper; and
      **short-circuit cheap deterministic/local budget checks** (e.g.,
      `estimated_peak_with_f <= 0.85 * budget`, `resident_peak <= budget`)
      **before** invoking collective `host_bytes_per_process()`
      (`all_gather_processes` + `/proc/meminfo` in `vacate_psi_faces_for_class2`
      and duplicate `screening_host_staging_plan_for_run` calls).
11. **Double-subtracting already-committed host buffers from live `MemAvailable`.**
    - *Receipts:*
      - `response_bank.py` subtracted `host_reserved` from
        `host_bytes_per_process() // 2` even though `StreamedBank` allocated
        `host_reserved` via `mmap(..., MAP_POPULATE)` (already faulted out of
        live `MemAvailable`!). Result: `0.45 M_0 - 1.45 H`, kicking the `chi`
        bank to disk whenever the W bank exceeded `31%` of node RAM.
      - `memory_plan.py` `vacate_host_cap` double-subtracted `HOST_BASE = 9.0 GB`
        on live `251 GiB` Perlmutter nodes (`eval_host_budget = 44.90 GB`),
        blocking `fac_vacate_f` at `86,910` fresh and inflating Stage 2 GPU peak
        from `49.97 GB` to `54.03 GB` (`85.2%` warning).
    - *Fix:* Never subtract already-resident/pre-faulted allocations a second
      time from live `MemAvailable` (add back `0.9 * committed_bytes` if
      enforcing a fraction of total RAM, or compare new allocations directly
      against live headroom).

```python
# BAD: rank-local FS gate before collective + memory.room() inside @lru_cache
if os.path.exists(tensors_path):               # stale Lustre dentry -> DEADLOCK!
    with SlabIO(tensors_path, mode="r", mesh=mesh_xy) as io: ...

@lru_cache(maxsize=8)
def _plan_cached(shape, room=None):
    if room is None:
        room = lxkit.memory.room()             # collective & dynamic inside LRU!

# GOOD: agreed path check + resolve room outside cache
if agreed_path_exists(tensors_path, mesh=mesh_xy):
    with SlabIO(tensors_path, mode="r", mesh=mesh_xy) as io: ...

def plan(shape, room=None):
    room = _quantize_room(lxkit.memory.room() if room is None else room)
    return _plan_cached(shape, room)
```

*Enforced by:* `tools/lint/test_collective_determinism_lint.py` (Rule C) and
`tools/lint/test_ram_fs_agreement_lint.py` *(Wave 28E/F)* — Rules 4A (single
`gpu_utils.py` owner), 4B (no branching on rank-local memory helpers or
un-agreed `memory_stats` wrappers), 4C (no dynamic memory probes in `@lru_cache`),
4D (no un-agreed FS checks in collective functions).

---

### 12.5 GPU Memory Ownership, Hidden Collective Temps, Headroom & Silent HDF5 Drops {#bug-class-5}

12. **Aliased `.delete()` use-after-delete & undocumented caller-argument deletion.**
    - *Receipts:* `unfold_isdf_operator` (`symmetry_maps/maps.py`) short-circuited
      `return V_q_ibz` without verifying identity `left_perm[0]`/`left_L[0]`,
      while three callers (`screening.py` ×2 and `gw_init.py` `try: return _unfold_op(vp) finally: vp.delete()`)
      unconditionally deleted the input — guaranteed UAD! `orbital.py:grid_moments(fH_R)`
      deleted a caller's argument without a `consume: bool = False` contract;
      `cohsex_sigma.py` omitted `is not _carrier.psi_*` guards; CPU `HostSpill`
      returned aliased shard views when `consume=False`.
    - *Fix:* Always guard potentially aliasing deletes with
      `if out is not inp and not inp.is_deleted(): inp.delete()`; pass explicit
      `consume=True` on `pack_operator` / `pack_axis` / donated APIs (never
      delete a parameter without `consume=True`); copy shards on CPU
      `restore_from_host(..., consume=False)`.
13. **Un-chunked non-leading `all_gather`s, trailing slices after collectives & `psum(where(rx==ry))`.**
    - *Receipts:* Non-leading-axis `lax.all_gather(..., axis=k > 0)` forces XLA
      to materialize a `+1.00×..+1.25×` `%all_gather` layout-conversion temp
      (**`+11.64 GB`** measured in Wave 28B; up to **`+62.7 GB`** at `80 Ry`
      in remaining un-chunked `subtile_stream.py` sites); `cohsex_sigma.py`
      materialized a `px`×-inflated 5D tensor (`50–144 GB` OOM) before raw
      `lax.psum_scatter`; `gw_init.py` Hartree `all_to_all` lacked
      `donate_argnums=(0,)` and sliced/masked *after* the collective (`3×` WFN
      = `16.3–65 GB`); `refine_face.py` used `lax.psum(jnp.where(rx == ry, x, 0))`
      instead of point-to-point `to_transpose_partner` (`px`× NCCL + `+4×` HBM).
    - *Fix:* Chunk multi-GB non-leading gathers over `axis=0` strips inside
      `lax.scan` (`<= 256–512 MiB` temp cap); mask before `all_to_all` and donate
      dead inputs; replace `psum(where(rx == ry, ...))` with
      `common.collectives.to_transpose_partner` (`ppermute`); use
      `lxkit.ordered_psum_scatter`.
14. **Headroom parity bypass on `1×1 axis` gates & hardcoded byte caps silently disabling fast paths.**
    - *Receipts:* Four `1×1 axis` pre-gates (`w_isdf.py`, `mpa/sigma.py`,
      `stage_inventory.py`, `memory_plan.py`) checked `<= room` / `<= budget`
      (`100%`, zero safety/headroom), short-circuiting decks in `[84%, 100%]`
      (the `92.5%` `60k` spike!) before `select_subtile_2d_grid`'s `0.84 * budget`
      target. Separately, hardcoded caps silently disabled fast paths at `80 Ry`
      / `200k` with **zero log**: `PINNED_BURST_FLUSH_BYTES = 512 MiB` disabled
      async D2H at 6 sites (`7.55 GB` shard = `15×` over cap!), `2 GiB`
      `_GRAM_PANEL_CAP_BYTES` disabled all-`q` Gram hoisting (`4.17–8.00 GB`),
      `512 MiB` `_SLAB_LOCAL_ACC_MAX_BYTES` disabled amortized `finish()`
      (`852 MB–3.32 GB`), `12/16 GiB` `KEEP_*_BYTES`, and unsharded global
      `<= 2 GiB` `use_tmp_cache` (`127–324 GB` global).
    - *Fix:* Enforce `min(0.90 * room, max(0.0, 0.84 * budget - base))` uniformly
      on **both** `1×1 axis` early gates and `select_subtile_2d_grid`; scale
      optimization caps to live room/card/host budget and emit a `log.info` on
      every fallback.
15. **Silent `return None` on corrupt/present HDF5 groups & `OSError`.**
    - *Receipts:* `restart_bundle.py` caught `except (OSError, KeyError): return None`
      in `read_downfold_provenance` (silently misclassifying downfolded bundles
      as native!) and `read_coulomb_policy_from_h5`, and returned `None` when a
      present `W0_lr_bare` group was malformed; `lr_channels.py` and
      `downfold_run.py` silently dropped `W0_lr`, sibling `zeta_q.h5`, and BSE
      head/wing groups (`G0_mu_nu`, `vhead`, `whead`) with zero warning.
    - *Fix:* Return `None` **only** when an optional HDF5 group is cleanly
      absent (`name not in f`); let `OSError` propagate; raise `GATE *_corrupt`
      when a present group is malformed; emit `log.warning` on every skip.

```python
# BAD: aliased delete + headroom bypass + silent corrupt-group drop
try:
    return unfold_isdf_operator(v_1q, ...)
finally:
    v_1q.delete()                              # UAD when unfold returns v_1q!

if axis_bytes <= room:                         # 100% bypasses 0.84*budget!
    return None

try:
    return _parse_group(f["W0_lr_bare"])
except (OSError, KeyError):
    return None                                # hides Lustre EIO / corruption!

# GOOD: identity-guarded delete + uniform 0.84 headroom + strict group check
out = unfold_isdf_operator(v_1q, ...)
if out is not v_1q and not v_1q.is_deleted():
    v_1q.delete()

headroom = min(0.90 * room, max(0.0, 0.84 * budget - base))
if axis_bytes <= headroom:
    return None

if "W0_lr_bare" not in f:
    return None
return _parse_group_strict(f["W0_lr_bare"])    # raises GATE on malformed group
```

*Enforced by:* `tools/lint/test_no_replicated_nb2.py`,
`tools/lint/test_no_device_array_global_caches.py`, and Wave 28E/F
`test_delete_aliasing_lint.py`, `test_collective_temp_and_slice_lint.py`,
`test_hardcoded_cap_and_headroom_lint.py`, and `test_hdf5_slab_io_hygiene.py`
(silent-drop rules).

---

### 12.6 Scale-Proof Chunk & Block Sizing (`80 Ry` & `200k` Safe) {#bug-class-6}

Chunk and block formulas tested only at `N_μ ~ 2k–10k` catastrophically collapse
at `80 Ry` (`N_μ = 86,912`, `N_G = 724,500`, `P = 16`) and `200k`
(`N_μ = 200,000`, `N_G = 1,500,000`, `P = 64`).

16. **`max(1, tiny_cap // big_dim)` collective collapse & `max(ndev, ...)` overflow floor.**
    - *Receipts:*
      - `row_step = 1` collective collapse drove **`79.9 TB` of NCCL traffic**
        in Wave 26/27.
      - `vq_interp.py:1246` wrote
        `max(ndev, ndev * (5e9 // (n_mu * ngkmax * 16 * ndev)))`: double-multiplying
        `ndev` made the divisor `16.12 TB` (`80 Ry`) / `307 TB` (`200k`),
        evaluating to `max(ndev, 0) = 16 / 64` and forcing **`~700 GB/rank` OOM**
        (`80 Ry`) / **`~850 GB/rank` OOM** (`200k`) on GPU!
      - Stale `48 * ng` phase budgets (`refine_face.py`, 4 sites) collapsed
        `pc` to `15` (`80 Ry`: `52,155` launches) / `7` (`200k`: `257,143`
        launches); `refine_probes.py` collapsed `lb_loc → 1` and `pb → 1–2`
        inside `all_to_all` loops; `refine_sketch.py` `spread_mixed` forgot
        `nk_pad >= P` (`step → 1`); `fh_interp.py` hardcoded `16 MiB` SUMMA
        panels (`width → 1–2`); `bse_stack_matvec.py` `128 MiB` collapsed
        `bn/bm → 1` (`21,728` iters/matvec); `qsgw_head.py` capped
        `min(256, TILE_BYTES // per_band)`.
    - *Fix:* Size caps from live room/card bytes (not tiny constants), compute
      exact per-rank bytes (never `* ndev` on a sharded tensor), floor at
      `max(1, ...)`, and tile along an outer axis if `1` unit exceeds room.
17. **Upward exact-divisor loops on rough/prime `local_dim`.**
    - *Receipts:* `refine_face.py` `_subtile_count` searched
      `for d in range(min_sub, local_dim + 1): if local_dim % d == 0: return d`.
      For `local_dim = 10,002 = 2 × 3 × 1667` (`N_μ = 60,012`, `6×6`), `d`
      jumped from `7` to `1,667` (`2.78M` `6×6` subtiles!). For
      `local_dim = 21,729 = 3 × 7243` (1 row off `80 Ry`!), `d = 7,243` →
      **`52.5 MILLION` `3×3` subtiles**!
    - *Fix:* Use balanced fixed-width tail-padded tiles (`n_sub = min_sub`,
      `sub = ceil(local_dim / n_sub)`, matching `runtime.tiles.tile_plan`) —
      never require exact divisibility `local_dim % d == 0`.
18. **Coupling `cuSOLVERMp` `LU`/`potrf` blocks to `syevd`'s `256` cap (or crossing `1024`).**
    - *Receipts:* Sharing `syevd`'s `256` cap forced `mb = 224` on `80 Ry`
      (`21,728 = 2^5 × 7 × 97`), costing **`23.7 min`** at `5.31 TF/s/GPU` in
      Dyson `getrs`! Wave 28C decoupled `_LU_BLOCK_MAX = 1020`, picking
      **`mb = 988`** (`< 1024`, avoiding cuSOLVERMp 0.9.1's `2.15 → 12.94 GB`
      workspace cliff at `mb = 1024`), jumping throughput **`2.44×` to
      `12.98 TF/s/GPU`** (within `0.8%` of `mb = 1552`). Meanwhile `potrf`/`potrs`
      still carried `kPotrfBlockMax = 256` and collapsed unpadded rough `B` to
      `nb_b = 1..3`.
    - *Fix:* Decouple `LU` and `potrf`/`potrs` block caps (`<= 1020`, strictly
      `< 1024`) from `syevd`'s `256`; pad rough local dimensions so `mb, nb >= 128`
      and never force `relabel_block < 32`.

```python
# BAD: overflow floor at ndev + upward exact-divisor loop
q_chunk = max(ndev, ndev * (5e9 // (n_mu * ng * 16 * ndev)))  # -> 16 (700 GB OOM!)
for d in range(min_sub, local_dim + 1):
    if local_dim % d == 0:                                    # -> 52.5M subtiles!
        return d

# GOOD: exact per-rank denominator + tail-padded tiles + decoupled LU block
per_q_rank = max(1, (2 * n_mu * gpad * 16) // ndev)
q_chunk = max(1, min(nq_work, int(0.5 * room_bytes) // per_q_rank))
n_sub = max(1, -(-local_dim // target))                       # tail-padded, O(1)
```

*Enforced by:* `tools/lint/test_mesh_divisibility_lint.py` plus Wave 28E/F
`tools/lint/test_chunk_scaling_lint.py` (Rules 6A–6D) and parametric
`tests/test_chunk_scaling_regression.py` evaluating every planner at both
`80 Ry` (`P = 16`) and `200k` (`P = 64`) plus rough `local_dim = 10,002 / 21,729`.

---

### 12.7 Silent Solver Failures, `NaN`-Swallowing Exits & Unchecked Physics Substitutions {#bug-class-7}

19. **Unchecked `info != 0`, asymmetric NaN poisoning, `NaN`-swallowing `rel > tol` exits & bypassed `distrib_la` wrappers.**
    - *Receipts:* ROCm local LU (`distrib_la/local_lu.py` + `rocsolver/lu_solve_ffi.cc`)
      discarded `_info` even though `rocsolver_*getrf` returns
      `rocblas_status_success` on singular pivots; `batched_distributed_eigh`
      (`_cusolvermp.py`) poisoned only eigenvalues `W` (leaving eigenvectors `Q`
      unpoisoned) and used `jnp.abs(INT32_MIN) < 0` inside `pmax`; ScaLAPACK FFI
      returned early on rank-local `info != 0` without `MPI_Allreduce` (hang);
      raw `jnp.linalg.{cholesky,svd,solve}` / `solve_triangular` bypassed
      `distrib_la` (including `refine_face`/`refine_objective` exceeding
      `N = 11,776` where `rocblas_ztrsm` silently corrupts outputs past `2^31` B,
      and `bse_densify.py` passing zero-padded complex matrices to raw
      `jnp.linalg.svd`, triggering ROCm Jacobi SVD hangs).
    - *Iterative-loop & zero-divide `NaN` bombs:* `bse_gmres.py:527,786` and
      `w_ladder.py:564` wrote `while_loop` conditions as `rel > tol` — which
      evaluates to `False` on **`NaN`**, terminating immediately and reporting
      **converged**! Conversely, `mixing/acceleration.py:635` tested `res <= tol`,
      spinning all `maxit` GW iterations on `NaN`. In `absorption_haydock.py:103,114,291`,
      zero-dipole polarizations (`z`/`b3` in 2D monolayers) or Krylov breakdown
      (`b_next == 0`) produced `0/0 = NaN` whose backward continued fraction
      poisoned **every** `ω` and exited `rc = 0`. Unfloored `1/sqrt(lam)` in
      `orbital.py:130` and `hubbard_ops.py:471` injected `NaN`/`Inf` on singular
      overlap matrices.
    - *Fix:* Reduce `bad = lax.pmax((infos != 0).astype(jnp.int32), axes) != 0`
      and NaN-poison **both** `W` and `Q` (and LU solution `xt`) on **both**
      CUDA and ROCm; `MPI_Allreduce` `info` in ScaLAPACK before returning; route
      every dense `eigh`, `svd`, `solve`, `cholesky`, and `solve_triangular`
      through `distrib_la`; assert `jnp.isfinite(rel)` on every iterative exit
      and post-solve artifact writer; floor/mask zero norms and overlap
      eigenvalues cleanly.
20. **Silent `except Exception: pass` on physics/budget/prewarm, unchecked `scipy.optimize` & unchecked physics substitutions.**
    - *Receipts:*
      - Swallowed errors: `build_projectors_qe.py` wrapped the 3D `alpha_Z`
        `G=0` shift in `except Exception: pass` (silently shifting every
        eigenvalue!); `load_upf.py` swallowed relativistic `(lll, jjj)` SOC
        metadata on UPFs; 4 drivers (`bse_jax.py`, `exciton_bands.py`,
        `kin_ion_io.py`, `production_report.py`) wrapped collective
        `resolve_device_budget_gb` in `except Exception: pass`;
        `minimax/solver.py` suppressed warnings and never checked `res.success`;
        `gw_jax.py` / `ffi/fft.py` silently swallowed NVRTC prewarm errors.
      - Unchecked silent physics substitutions: `bse_loading.py:764` hardcoded
        `w_r_static_real = True` without checking `max|Im(W_R)|` (silently
        discarding `Im(W_R)` on non-reciprocal/broken-TRS magnets);
        `vq_interp.py:445` routed `sys_dim = 0` (0D) and `sys_dim = 1` (1D)
        silently into 2D Ismail-Beigi slab truncation; `hubbard_ops.py:275`
        matched `j = l+1/2` shells against the *first* `j = l-1/2` entry of
        that `l` (pairing `4P_{3/2}` with semicore `3P_{1/2}` on FR UPFs!);
        `dft_operators.py:128` / `build_projectors_qe.py:513` silently fell back
        to 3D Coulomb when `truncation_2d=True` lacked `bvec`/`blat`;
        `run_nscf.py` `--no-davidson --pseudobands` fed QE G-order `psi` into
        `|k+G|²`-sorted `apply_H` with no inverse permutation.
    - *Fix:* Never swallow physics, provenance, or collective-budget errors;
      always check `if not res.success or not np.all(np.isfinite(res.x)): raise ...`;
      validate every physics simplification's precondition (reciprocity,
      `sys_dim`, `(label, l)` shell pairing, `truncation_2d` vectors, G-order)
      or fail closed with a named `GATE`.

```python
# BAD: discarded _info + NaN-swallowing exit + unchecked physics substitution
_lu, xt, _info, _ws = rocsolver_lu_ffi(a, b)   # singular pivot -> silent garbage!
while rel > tol:                               # rel == NaN -> False -> "converged"!
    ...
if sys_dim != "3":                             # 0D/1D silently get 2D slab kernel!
    return v_slab_on_set

# GOOD: full NaN poison + explicit finiteness & precondition gates
bad = lax.pmax((infos != 0).astype(jnp.int32), ("x", "y")) != 0
W = jnp.where(bad, jnp.nan, W)
Q = jnp.where(bad, jnp.nan, Q)
while jnp.isfinite(rel) and (rel > tol):
    ...
if not jnp.isfinite(rel):
    raise RuntimeError("GATE solver_nonfinite_residual: ...")
if sys_dim not in ("2", "3"):
    raise ValueError(f"GATE vq_refit_sys_dim: unsupported sys_dim={sys_dim!r}")
```

*Enforced by:* `tools/lint/test_eigh_owner.py`,
`tools/lint/test_linalg_flag_forwarding.py`, and Wave 28E/F
`tools/lint/test_solver_and_error_hygiene_lint.py` (bans discarded `_info`, raw
`jnp.linalg.{eigh,svd,solve}` / `solve_triangular` outside `distrib_la`, silent
`except Exception: pass`, and unchecked `scipy.optimize` / blanket warning
suppression).

---

### 12.8 Cold-Start `< 20 s`, Compile-Count Hygiene & NVRTC Misattribution {#bug-class-8}

21. **Import-time `jax.jit`, inline uncached `jax.jit(...)(...)`, unjitted `default_device` loops, loop-local `shard_map`, & raw-`room`/recycled-`id()` cache keys.**
    - *Receipts:* 6 module-level `jax.jit`s (`distrib_la/_result_check.py`,
      `gw/head_correction.py`); in `kmeans_cli` (`Job 63126697`), unjitted
      `es_nufft.prepare_sparse` called inside `with jax.default_device(dev):`
      (`~10–18` eager XLA micro-compiles per chunk + tail shape), 20+ inline
      `jax.jit(lambda ...)(...)` calls in `refine_probes.py`, and 67 micro-JITs
      in `refine_face.py` produced **`220` JAX compiles (`11.25 s`)** and
      `min=220 max=222` cross-rank skew from unsynchronized single-device cache
      races; loop-local `shard_map`/`jit` persisted in
      `tangential_directions.py`, `mpa/sigma.py`, `tdagw/propagate.py:956`
      (`step_growth` recompiling the entire 48-step Magnus propagator on every
      backtrack probe, up to `8×`!), and `psp/kpm_dos.py:243` (recompiling the
      300-step Chebyshev loop per `ik`); raw unbucketed `room` and recycled
      `id()` keys (`vq_interp.py:2885`, `fh_interp.py:3827`, `bse_setup.py:845`,
      `orbital.py:137`, `acceleration.py:114`) leaked XLA executables and risked
      stale symmetry-table reuse after GC.
    - *Fix:* Construct `jax.jit` / `shard_map` in lazy cached builders keyed by
      complete static content fingerprints (bucketed `room`, never raw `id()`)
      — never at module import, inline `jax.jit(...)(...)`, or inside loops;
      JIT entire `default_device` helpers (`prepare_sparse`) as one static-shape
      executable.
22. **Missing `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` & NVRTC lock-wait misattributed as disk-cache hit.**
    - *Receipts:* `kconv_outer_cuda_ffi.cc` omitted
      `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` (forcing NVRTC to parse CUTLASS
      headers) and `src/bse/` had zero `prewarm_*` calls, causing `6.5 s × 2`
      cold NVRTC compiles in Stage 4 BSE. Worse, `src/ffi/cpp/common/rtc_build.cc`
      recorded `t0` *before* polling `<cache_path>.lock` while another rank or
      `PrewarmPool` compiled, then set `from_disk = true` — misreporting
      **`15.3 s` (Step 3A) and `6.5 s × 2` (Stage 4 BSE)** cold compile
      lock-waits as `"disk-cache hit"` (true warm `cuModuleLoadData` is
      `50–318 ms`).
    - *Fix:* Pass `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` to every `cuFFTDx`
      NVRTC invocation, trigger `prewarm_*` in BSE startup, and track
      `lock_wait_ms` separately from `disk_load_ms` in `rtc::build`.

```python
# BAD: module-level jit, inline uncached jit, unjitted eager default_device loop
_FN = jax.jit(_body)                           # import-time overhead!
for w in windows:
    out = jax.jit(lambda x: x * w)(arr)        # compiles every trip!
    with jax.default_device(dev):
        y = prepare_sparse_unjitted(arr)       # 18 eager micro-compiles!

# GOOD: lazy cached builder + single fused JIT
@lru_cache(maxsize=32)
def _fused_program(shape, dtype):
    return jax.jit(_fused_body)
```

*Enforced by:* `tools/lint/test_startup_hygiene_lint.py`,
`tools/lint/test_compile_hygiene_lint.py`, and
`tools/lint/test_no_device_array_global_caches.py` (extended in Wave 28E/F to
ban module-level `jax.jit`, inline `jax.jit(...)(...)`, unjitted `jnp.*` inside
`with jax.default_device(...)`, loop-local `shard_map`, raw-`id()` cache keys,
and missing `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` / conflated `rtc::build`
`lock_wait_ms`).

---

### 12.9 Tier-1 / Tier-2 Fast-Path Preservation, Analytic Crossover Guards & Iterative Hot-Loop Hygiene {#bug-class-9}

Optimizations engineered for `80 Ry` / `140k`-centroid runs MUST NEVER penalize
small/moderate GPU-resident (`Tier 1`) or Host-resident (`Tier 2`) systems or
iterative/time-stepping workflows (`TDGW`, `QSGW`, Anderson).

23. **Unconditional async staging / host spilling on Tier-1 GPU-resident & Tier-2 Host-resident fast paths.**
    - *Receipts:*
      - `ZStore(async_write=True)` (`zeta_mubatch.py:2780`, `isdf_fitting.py:688-727`)
        unconditionally spawned a `ThreadPoolExecutor` + `_stage_buf` even on
        small `placement='host'` stores and ran synchronous `np.asarray(shard.data)`
        **before** `launch(beta + 1)`, destroying GPU/D2H batch lookahead overlap.
      - Resident `compute_screening` (`screening.py:1354-1370, 1457-1462`)
        unconditionally D2H-spilled `W_static`, tore down cuSOLVERMp's cached
        workspace, and immediately H2D-restored `W_static` even in
        `mode="resident"` — wasting **`16.3 GB/rank` of PCIe** on `MoS₂ 4×4`
        with `> 35 GB` of spare HBM!
    - *Fix:* Preserve **Tier-1 GPU-resident** (and **Tier-2 Host-resident**)
      as first-class zero-tax paths: gate async worker pools, staging buffers,
      and host/disk spills strictly on real HBM/Host headroom (`> 0.85 * budget`
      or `placement == "disk"`), never trade GPU/D2H batch overlap for a
      synchronous `np.asarray` + async host transpose, and honor explicit Tier-1
      / Tier-2 pins (`LORRAX_DISK_POLES=0`, resident guards).
24. **Missing analytic crossover guards on "turbo" algorithmic substitutions.**
    - *Receipts:* Wave 28D enabled 2-GEMM `V_q = conj(B_q M_q B_q^H)`
      (`zeta_mubatch.py:3696-3706`) unconditionally whenever `write_zeta_file=False`
      — which includes **every TDGW GW parent run** (`tdagw/dynsig.py:825` sets
      `write_restart_tensors = false`). Because 3-GEMM costs `3 Q N_μ² N_G`
      while 2-GEMM costs `2 Q N_μ² N_G + 2 Q N_μ³`, 2-GEMM performs **MORE
      FLOPs** whenever `N_G < 2 N_μ` and adds **2–4 extra XLA compiles** plus
      **3 explicit `jax.block_until_ready` syncs** unamortized on `n_batch = 1–2`.
    - *Fix:* Every algebraic or schedule rewrite that changes asymptotic FLOPs
      or adds XLA executables MUST carry an explicit analytic crossover guard
      (e.g., `N_G > 2.2 * mu_pad` plus a compile-amortization floor such as
      `mu_pad >= 8192` or `n_Gt > 1` for `Q == 1`).
25. **Uncached invariant projections & GPU↔CPU ping-pong inside iterative / time-stepping hot loops.**
    - *Receipts:*
      - `tdagw/snapshot_runtime.py:367-427`: inside `evaluate()` (called up to
        32 Anderson iterates × hundreds of refreshes × `nk`), recomputed
        time-independent bare Coulomb `V/psi` projections on GPU → D2H → 1-core
        CPU `np.einsum` → H2D → 3× separate `gather_to_host` per `q` (with 3–4
        distinct `len(sites)` recompiles)!
      - `gw/ppm_sigma.py:3918-3996`: Wave 28's unconditional `1× psi_parent`
        (`psi_mun=None`) triggered a full-band `nmu_to_mun_face` transpose +
        `ppermute` plus `device_get(enk, occ)` → `device_put` on **every** TDGW
        `window_sigma_c` refresh whenever `rho_w is not None` (mandatory for
        `in_scattering="full"`).
      - `tdagw/dynsig.py:1512, 2497` & `snapshot_runtime.py:710` bounced host
        NumPy arrays onto GPU through `jnp` helpers for 3 elementwise ops and
        pulled them right back; `snapshot_runtime.py:686` & `dynsig.py:2414`
        called `gather_to_host(pops(rho))` on every chunk **before** checking
        whether `policy.every` or `policy.df > 0.0` was active!
    - *Fix:* In loops executing `100–10,000×`: (a) hoist all time-independent
      projections (`T_base[iq]`, TDGW `psi_mun`, host `enk`/`occ`) once at
      setup; (b) keep hot-loop tensors on one side (zero GPU↔CPU ping-pong,
      never wrap host NumPy arrays in `jnp`); (c) pack multi-grid samples into
      one fixed-shape GPU kernel call (`1` compile, `1` gather); (d) check
      refresh/output predicates **before** `gather_to_host`.

```python
# BAD: unconditional 2-GEMM without crossover + unconditional per-chunk D2H sync
use_2gemm = with_v and (not need_zt)               # FLOP inversion for N_G < 2*N_mu!
pops_host = np.asarray(gather_to_host(pops(rho)))  # syncs even when policy.df == 0!
if policy.every > 0 and step % policy.every == 0: ...

# GOOD: explicit FLOP + compile crossover + predicate-gated D2H
use_2gemm = (with_v and (not need_zt) and (ng_zeta > 2.2 * mu_pad)
             and (n_q > 1 or mu_pad >= 8192 or n_Gt > 1))
due_every = (policy.every > 0 and chunks_since >= policy.every)
if due_every or policy.df > 0.0:
    pops_host = np.asarray(gather_to_host(pops(rho)))
```

*Enforced by:* `tools/lint/test_host_transfer_chunking_lint.py`,
`tools/lint/test_compile_hygiene_lint.py`, and Tier-1/TDGW regression tests.

---

### 12.10 Rank-0 Transactions, `P()` Replica Consensus & Scale-Only Branch Verification {#bug-class-10}

26. **Bare `if rank == 0:` side effects before barriers, unclosed collective `WfnLoader` & unordered Gram → per-rank `eigh` `P()` replica divergence.**
    - *Receipts (rank-0 deadlocks & unclosed handles):* Six independent sites
      (`bse_io.py:340`, `bsemat_export.py:1768`, `exciton_bands.py:3687`,
      `htransform.py:411`, `run_nscf.py:376,414`, `run_dense_h.py:398`) ran bare
      rank-0 I/O or per-rank convergence raises right before collective
      `barrier()` / `gather_to_host()` / `psum_replicate()` without
      `rank0_transaction` or collective status reduction; `exciton_bands.py`,
      `htransform.py`, and `orbital_magnetization.py` left `WfnLoader` outside
      `with`/`try...finally`, risking GC `__del__` two-collective-domain hangs.
    - *Receipts (`P()` replica divergence):* `w_omega_chain.py:109,428,444`,
      `exciton_bands.py:907-969`, and `bse_gmres.py:376-388` accumulated
      distributed Gram matrices with bare unordered `jnp.einsum`/`tensordot`,
      ran local `eigh`/`eig` independently on every rank without
      `broadcast_from_rank0`, and placed each rank's eigenvectors into
      `NamedSharding(mesh, P())` — allowing 1-ulp reduction differences on
      degenerate subspaces to flip signs/rotations differently per rank and
      silently break replica consistency!
    - *Fix:* Wrap every rank-0 block preceding a collective in
      `rank0_transaction`; reduce per-rank failure flags collectively before
      raising; open every `WfnLoader`/`SlabIO` in `with` / `try...finally`;
      accumulate distributed Grams via `lxkit.ordered_psum` AND
      `broadcast_from_rank0` any local `eigh`/`eig`/`solve` factor placed into
      replicated `P()`.
27. **Scale-only & optional-flag branches unverified at fixture scale.**
    - *Receipts:*
      - `bse_ring_comm.py:561-578`: non-TDA `_apply_W_physical_unified` omitted
        `mark_varying(..., ("x", "y"))` on `fori_loop` accumulators inside the
        `whole == False` (`nm > 1` or `nn > 1`) multi-tile branch — completely
        unreachable on fixture sizes, guaranteed VMA trace crash at production
        scale!
      - `absorption_common.py:1187`: after blocking `lorentzian_broaden` to fix
        a `320 GB` host OOM, its **default** twin `broaden(..., kind="gaussian")`
        was left unblocked (`(n_omega, n_centers)` host OOM).
      - `bse_window.py:455`: optional `--eqp` overwrote `NamedSharding(mesh, P())`
        `eps_v`/`eps_c` with single-device `jnp.asarray(...)`, crashing every
        multi-process (`P > 1`) native-grid BSE / `exciton_bands` `--eqp` run!
      - `get_dipole_mtxels.py:783,824`: `--with-finite-q` replicated `4 × n_wedge`
        on every GPU, defeating its own `finite_q_k_tile`; `exciton_bands.py`
        never called `fh_interp.clear_node_tables()`, pinning `0.63–6+ GB/rank`.
    - *Fix:* Every scale-triggered or optional-flag branch (`nm > 1`,
      multi-chunk `SlabIO`, `--eqp`, default `gaussian`, `--with-finite-q`)
      MUST have a unit test forcing that exact branch on a small multi-rank
      fixture (e.g., overriding `TILE_BYTES` or `max_block`).

```python
# BAD: bare rank-0 write before barrier + unordered Gram -> local eigh into P()
if jax.process_index() == 0:
    write_outputs(path)                        # raises on rank 0 -> peers hang!
barrier("outputs_written")
G = jnp.einsum("ij,ik->jk", V, V)              # unordered across ('x','y')!
_, Z = np.linalg.eigh(G)                       # ranks pick different signs!
Z_rep = device_put_process_local(Z, NamedSharding(mesh, P()))

# GOOD: rank0_transaction + ordered_psum + broadcast_from_rank0
rank0_transaction(lambda: write_outputs(path), stage="outputs_written")
G = ordered_psum(G_local, ("x", "y"))
Z = broadcast_from_rank0(np.linalg.eigh(G)[1] if jax.process_index() == 0 else None)
Z_rep = device_put_process_local(Z, NamedSharding(mesh, P()))
```

*Enforced by:* `tools/lint/test_collective_determinism_lint.py`,
`tools/lint/test_ram_fs_agreement_lint.py`,
`tools/lint/test_no_raw_device_put.py`, and forced-branch multi-rank unit tests.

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
10. Does it clear all 10 Wave 26–28 systemic bug classes (host-spill NumPy,
    `SlabIO` single-owner, thread/collective safety, agreed RAM/FS, safe
    `.delete()`/headroom, `80 Ry`/`200k` chunking, `info != 0`/`isfinite`/
    physics preconditions, compile/NVRTC hygiene, Tier-1/Tier-2 & TDGW hot-loop
    preservation, rank-0 transactions / `P()` consensus / scale-branch tests)?
    Verify with `bash tools/release_check.sh`. ([#12](#systemic-bug-classes))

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
