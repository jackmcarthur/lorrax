# Quality patterns

Eleven failure classes (`#1`–`#11`), each extracted from a root-caused
production failure, plus the **10 Wave 26–34 systemic bug classes**
([`§12`](#systemic-bug-classes), covering 27 recurring anti-patterns across
GWJAX, ISDF, Screening, Sigma, Downfold, BSE, Centroid Refinement, TDGW, and
`SlabIO`, with bad-vs-good code and static CI lint seals). Together with
`AGENTS.md` and [GW/BSE pipeline Gantt & optimality](../architecture/gw_pipeline_gantt.md),
they form the mandatory pre-code checklist, cited by number (`#8`, `#12.1`–`#12.10`).
Binding rulings live in [decisions](../architecture/decisions.md) and module
placement in [layers](../architecture/layers.md).

> **Four-GPU rule.** Every GPU verification leg runs at P = 4; a P = 1-only
> verification never suffices for landing (unit and CPU cells are exempt).
> Procedure: [the test suite](../contributing.md#the-test-suite).

## 1. Silent symmetry: bugs invisible to every invariant you check

A corruption of ψ*(−r) preserved norms, overlaps, ⟨T⟩ and ⟨V_H⟩ exactly while
destroying every τ-dependent term. **A check that passes under the bug is worse
than none. For every symmetry assumption there must be an observable that fails
if it is wrong**, measured rather than inferred from flags.

## 2. Scale thresholds: correctness depends on configuration

Remainder chunks at P > 1, nosym decks, single-chunk planners, window
divisibility, and collective collapses at P = 144 are invisible at fixture scale.
**Gates sample the configuration lattice**: P ∈ {1, small, production} on square
meshes (nonsquare P refuses), sym and nosym decks, remainder-inducing sizes, and
every compute mode.

## 3. Shadow accounting: parallel bookkeeping drifts

**One source of truth wherever possible; where a model must exist (the planner),
calibrate it against measurement and treat model-versus-measured divergence as a
bug.** Every unexplained GB has a closed form.

- **Single 2D Sub-Tile Grid Owner (`SubTile2DGrid` / `select_subtile_2d_grid` in `src/gw/subtile_stream.py`):**
  every Class I stage (`chi0`, `Sigma_c`, `Sigma_x`, `sigma.invalid_static`,
  tangential `Σ_c`) and `stage_inventory` must delegate to
  `select_subtile_2d_grid` (`1 <= N_ν <= N_μ`, minimizing `(N_μ*N_ν, N_ν, N_μ)`
  on intersection orbit cuts) so printed plans and execution cannot drift.
- **No-Monolithic-`Q·M` Invariant:** under host/disk-staged or 1-$q$ routes,
  never materialize a whole `(Q, μ, μ)` tensor (`Q·M` bytes/rank) on GPU — keep
  Class II at 1-$q$ faces (`QSpillBase`, `DiskVStaticSource`, `DirectW0SlabWriter`)
  and Class I at 2D $(\mu_b, \nu_c)$ sub-tiles
  ([Execution & memory taxonomy](../architecture/execution_taxonomy.md)).

## 4. The optimizer defeats intent: Python intent is not HLO behaviour

**For communication and memory, optimized HLO is the only ground truth**: trace
before claiming what a kernel gathers or retains, and make layout constraints
structural (slice inside `shard_map`, where the partitioner cannot hoist).

**Transpose a 2-D-tiled matrix with `common.collectives.transpose_xy`, never
`swapaxes`.** Eager `swapaxes` relabels `P(..., 'x', 'y')` to `P(..., 'y', 'x')`,
so the next binary op with the original all-gathers both into a replicated
output. `transpose_xy` executes one `1/P` collective permute bitwise-identically.

## 5. Hidden framework cost: the stack below has unpriced O(P) costs

`device_put` onto a multi-process sharding all-gathers to assert equality
([device_put all-gather](device_put_hidden_allgather.md); banned outside
`common.collectives` / `lxkit` by `tools/lint/test_no_raw_device_put.py`), and
`tools/lint/test_runtime_cli_imports.py` enforces runtime-first CLI imports.
Glibc arena retention is reclaimed after real cold compiles via `malloc_trim(0)`
hysteresis. **Reconcile observed against modelled resources byte-for-byte.**

### Compiled-object lifetime in services

Build `jit`, `shard_map`, `vmap`, `pmap`, or autodiff wrappers at module scope
or in a lazy cached builder keyed by complete static signature (mesh/sharding,
shapes, dtypes, flags, native handles); keep numerical inputs traced and never
cache output arrays or donated buffers. Equivalent reconstructed meshes must hit
the same builder (use `mesh_key` when not retaining a mesh).

### PJRT `<= 512 MiB` pinned-pool strip rule & writable-shard rule

PJRT's power-of-2 BFC `host_memory_allocator_` **never returns pinned pages to
Linux until exit** (`10.2 GB` monolithic H2D permanently locks `~21.5 GB/rank`).
Every multi-GB transfer must obey:

1. **Strip-stream `<= 512 MiB` (`_H2D_CHUNK_BYTES` in `src/common/collectives.py`):**
   route all `HostSpill`/`QHostSpill`/`QDiskSpill` transfers through
   `common.collectives` (`AsyncQHostWriter`, `write_q_host_slice`,
   `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`,
   `stream_q_host_subtile_4d`, `write_q_host_subtile`, `slice_host_spill`), which
   enforces `<= 512 MiB` strips, `MADV_HUGEPAGE` on `>= 64 MiB` buffers
   (`LORRAX_HOST_HUGEPAGE=0`), and `_parallel_copy_2d`. Parallel HDF5 uses
   `SlabIO.open_prefetch` / `write_slab(..., async_contig=True)` (`<= 256 MiB` strips).
2. **Respect `PINNED_BURST_FLUSH_BYTES = 512 MiB`:** in 1-$q$ D2H+H2D loops
   (`eigh`, `V_q`, Dyson, GN-PPM probe counting `anti_q` when `ordered=True`),
   flush `q-1` D2H strictly **before** `q` H2D when `slice_bytes >= 512 MiB`
   (or `disk_backed_v` is active).
3. **`preallocate=True` & final-tile `consume=True`:** create writable sub-tile
   spills with `allocate_q_host_spill(..., preallocate=True)` (never mutate
   read-only PJRT views) and pass `consume=True` strictly on the final `(c, b)` tile.
4. **Static CI seals:** `test_host_transfer_chunking_lint.py`,
   `test_collective_determinism_lint.py`, `test_numpy_mixed_indexing_lint.py`,
   `test_hdf5_slab_io_hygiene.py`, `test_spill_and_backend_hygiene_lint.py`, and
   `test_wfn_fft_centralization_lint.py`.

### R82 + `HloEvaluator` `cuda_lhs_jit` `optimization_barrier` contract

Under JAX 0.12 `cuda_lhs_jit`, XLA GPU's `HloEvaluator` aborts with
`UNIMPLEMENTED` on `opt-barrier` applied to a constant schedule or integer index:
1. Barrier small constant index/window schedules **once outside `lax.scan`**
   (e.g. `_window_table(windows)` in `subtile_stream.py`, `hg_sched`/`beta_sched`
   in `isdf/core.py`).
2. Never wrap raw `fori_loop` counters or unbarriered constant schedules in
   `optimization_barrier`.
3. Couple `(carry, idx, ...)` in one inner R82 barrier inside the scan body.

## 6. Broken promise: approval at resolve, failure at call

**A capability or geometry check tests exactly what will execute: a returned
backend name is a promise its handler runs.** Test eigenpair residuals, not
eigenvalues alone. **No process-local deadline inside a collective region**:
heartbeats name the active rank/phase; the step supervisor owns whole-step walltime.

## 7. rc = 0: success codes are not evidence

**Every stage boundary carries a cheap physical-invariant gate** (finiteness,
Hermiticity, sign/magnitude checks, written-vs-expected counts, completion
markers that are verified on read) **and every CLI propagates failure.**

## 8. Environment is capability, not policy

**Physics- and routing-relevant choices change only through declared inputs (the
deck); the environment grants capability, never silently selects policy.**
[Env-var registry](../reference/env_vars.md) · [gate contract](ffi_gate_contract.md).

## 9. Claim decay: every performance claim has scope conditions

**Record each claim with its measured domain, re-verify at every scale jump, and
correct the record in place.**

## 10. Artifact provenance: data outlives the config that made it

**Every artifact carries its generating configuration as attributes (`ArtifactIdentity`),
and every consumer asserts compatibility at load.**
*Addendum:* an operational health signal must discriminate healthy from wedged
states (progress cadence, not static file size).

## 11. GPU data movement: the pass you did not write is still a pass

GPU loops are bandwidth-bound; judge by optimized HLO (`--xla_dump_hlo_as_text`)
and kernel traces:
- **Select between gathered candidates:** concatenate and gather one row instead
  of `where(p, x[i], y[j])` (which loads both).
- **Tiny contractions (`n_s = 2` or `4`):** write spin sandwiches explicitly as
  `n_s²` elementwise terms so they fuse with gathers instead of lowering to many
  tiny cuBLAS GEMMs + transposes.
- **Transposes between opaque calls:** XLA cannot fuse `moveaxis` into cuFFT/FFI;
  change the consumer's load layout instead.
- **Zero-padded gather:** use `take(mode='fill', fill_value=0)` rather than
  `take(concatenate([x, 0]), idx)` or complex `.at[...].add` scatter.
- **Conjugation:** fold `conj` into the producer or `conj_b=True` register load
  so it is not a separate HBM pass.
- **Row vs element gathers & chained takes:** keep permuted axes major; let XLA
  fuse `take(take(x, i), j)` unless precomposing removes a materialized tensor.

## 12. Wave 26–34 Systemic Bug Classes (The 10 Anti-Pattern Families) {#systemic-bug-classes}

Auditing production `80 Ry` 8×8 MoS₂ (`N_μ = 86,910`, `N_b = 20,032`,
`N_G = 724,500`, `P = 16`), `60k` Coulomb refinement, extrapolated `200k`
(`P = 64`), Tier-1/TDGW, and BSE/Downfold/`SlabIO` surfaced **27 recurring
anti-patterns** across **10 systemic bug classes**, statically enforced across
**31 auto-discovered AST lint suites** in `tools/lint/test_*.py` (including
Wave 29–35's `test_wfn_fft_centralization_lint.py`,
`test_spill_and_backend_hygiene_lint.py` Rules 9A–9E / 10C.3,
`test_wave32_canonical_guards_lint.py` Rules 10A–10L, and
`test_internal_imports_and_callbacks_lint.py` Rule 10M).

| Class | Systemic Bug Family | Anti-Patterns | Headline Failure Cost | Enforcing CI Guard (`tools/lint/`) |
|---|---|---:|---|---|
| **12.1** | [Single-Threaded Host NumPy Scans on Large Spills](#bug-class-1) | 3 | `93 s` post-`V_q` Block A, `25–55 s` Tier-3 WFN, `150–270 s` refine, `3.95 TB` pole scans | `test_host_transfer_chunking_lint.py`, `test_hdf5_slab_io_hygiene.py` (Rule B) |
| **12.2** | [Bespoke I/O, Serialized Slabs & Un-Prestriped TB Files](#bug-class-2) | 3 | `25.4 m` dead GPU in `V_q`, `229 s` Block B, `396–455 s` downfold, un-prestriped TB files | `test_hdf5_slab_io_hygiene.py` (Rules 1–3, A), `test_spill_and_backend_hygiene_lint.py` (Rules 9A–9E, 10C.3), `test_wave32_canonical_guards_lint.py` (Rules 10C.1, 10E.2) |
| **12.3** | [Off-Main-Thread JAX/NCCL/MPI Dispatch & Un-Drained Futures](#bug-class-3) | 2 | P0 multi-rank NCCL/`barrier()` deadlocks on worker `OSError`; concurrent PJRT/BFC races | `test_thread_collective_safety_lint.py`, `test_wave32_canonical_guards_lint.py` (Rules 10L-a..10L-d) |
| **12.4** | [Rank-Divergent RAM/FS Decisions & `MemAvailable` Double-Subtraction](#bug-class-4) | 3 | Lustre negative-dentry hangs; `@lru_cache`/traced `memory.room()`; `HOST_BASE` double-sub | `test_collective_determinism_lint.py` (Rule C), `test_ram_fs_agreement_lint.py`, `test_wave32_canonical_guards_lint.py` (Rules 10A, 10C.2) |
| **12.5** | [GPU Memory Ownership, Hidden Collective Temps, Headroom & Silent Drops](#bug-class-5) | 4 | Aliased `.delete()` UAD; `+11.6–62.7 GB` `%all_gather` temp; `92.5%` headroom bypass; silent HDF5 drops | `test_no_replicated_nb2.py`, `test_delete_aliasing_lint.py`, `test_collective_temp_and_slice_lint.py`, `test_hardcoded_cap_and_headroom_lint.py`, `test_hdf5_slab_io_hygiene.py`, `test_wfn_fft_centralization_lint.py` |
| **12.6** | [Scale-Breaking Chunk & Block Sizing (`80 Ry` & `200k`)](#bug-class-6) | 3 | `79.9 TB` NCCL (`row_step=1`), `mb=224` (`2.44×` slow), `700 GB` `vq_interp` OOM, `52.5M` rough subtiles | `test_mesh_divisibility_lint.py`, `test_chunk_scaling_lint.py`, `test_wave32_canonical_guards_lint.py` (Rules 10E.2, 10F/10H, 10K) |
| **12.7** | [Silent Solver Failures, `NaN`-Swallowing Exits & Unchecked Substitutions](#bug-class-7) | 2 | Unchecked ROCm `_info`; `NaN`-swallowing `rel > tol`; Haydock `0/0` NaN; silent `sys_dim`/`w_r_static_real` | `test_eigh_owner.py`, `test_solver_and_error_hygiene_lint.py` (7A–7C), `test_spill_and_backend_hygiene_lint.py` (9C), `test_wave32_canonical_guards_lint.py` (Rule 10I) |
| **12.8** | [Cold-Start Bloat, Micro-Compile Storms & NVRTC Misattribution](#bug-class-8) | 2 | `220` compiles (`kmeans_cli`), `8×` TDGW Magnus recompiles, unbucketed `room` keys, node-local KV hangs | `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py` (10B.1), `test_no_device_array_global_caches.py`, `test_solver_and_error_hygiene_lint.py` (8A–8B), `test_wave32_canonical_guards_lint.py` (10B.2, 10E.3, 10G, 10I) |
| **12.9** | [Tier-1/Tier-2 Fast-Path Taxes, Missing Crossovers & Hot-Loop Ping-Pong](#bug-class-9) | 3 | `16.3 GB/rank` wasted resident PCIe; 2-GEMM `V_q` FLOP inversion (`N_G < 2 N_μ`); TDGW ping-pong | `test_host_transfer_chunking_lint.py`, `test_compile_hygiene_lint.py` + Tier-1/TDGW tests |
| **12.10** | [Rank-0 Side-Effect Deadlocks, `P()` Replica Divergence & Untested Scale Branches](#bug-class-10) | 2 | Bare rank-0 I/O deadlocks; 1-ulp `eigh` `P()` corruption; padded `b4` provenance; Fe 20³ `real_rows` crash | `test_collective_determinism_lint.py`, `test_no_raw_device_put.py`, `test_ram_fs_agreement_lint.py`, `test_wave32_canonical_guards_lint.py` (Rules 10D, 10E.1), `test_internal_imports_and_callbacks_lint.py` (Rule 10M) |

---

### 12.1 Single-Threaded NumPy Scans on Large Host Spills {#bug-class-1}

At `80 Ry` (`1·M = 7.55 GB/rank`, poles `57–94 GB/rank`), single-core NumPy
scans DRAM at `3–10 GB/s`, stalling every GPU for `15–120 s` and spiking host RSS:
1. **Post-D2H reductions/projections/padding masks:** compute `(n_bad, max_abs, max_imag)`,
   fixed-`q` imaginary zeroing (`_valid_vq_gpu_stats`), and pad masks **on GPU
   before D2H** (`< 5 ms`, `0 B` host scan).
2. **1-core conjugation, zero-fill, strided copies, and 4D transposes:** conjugate/
   transpose on GPU (`_conj_donate_program`) before D2H; allocate `np.empty`
   (zeroing only pad tails); copy host slabs solely via `_parallel_copy_2d`.
3. **Multi-pass host/disk pole scans:** compute the 16-bit top-word radix
   histogram on GPU (`_omega_top16_hist_1q`), eliminating 4 full-disk passes;
   fold remaining tail work into threaded chunked streams.

```python
# BAD: 1-core host scan + strided mutation after D2H
for q in range(n_q):
    buf = v_host.q_shards[q][dev]          # 7.55 GB/rank on 80 Ry!
    vmax = max(vmax, float(np.max(np.abs(buf))))
    if is_fixed_q[q]:
        buf.imag = 0.0

# GOOD: compute stats & project on GPU (<5 ms) before bounded D2H; threaded copies
stats_q = _vq_gpu_stats_and_project(v_1q_dev, project_real=is_fixed_q[q])
_parallel_copy_2d(dst_buf, host_strip)
```

*Enforced by:* `test_host_transfer_chunking_lint.py`, `test_hdf5_slab_io_hygiene.py` (Rule B).

### 12.2 Bespoke I/O, Serialized Slabs & Un-Prestriped TB Files {#bug-class-2}

4. **Single I/O & ephemeral-scratch owners:** seal all `os.pread`/`os.pwrite`/
   `H5Dget_offset`/`H5P_ALLOC_TIME_EARLY` inside `SlabIO`'s private engine
   (`src/file_io/_slab_io_contig.py`, plus `qe2wfn.py`) and all ephemeral
   rank-local spills (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`) inside
   `src/file_io/_rank_local_scratch.py` (`RankLocalScratchFile`, `unlink_on_open=True`,
   `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap). Never check
   `isinstance(..., QHostSpill)` or `.q_shards` directly outside `collectives.py`
   (use `is_q_spill` / `is_host_spill` / `view_q_spill_rows`, **Rules 9A–9B**).
5. **Async prefetch/write, PHDF5 side-effects & commit guards:** overlap reads/
   writes via `SlabIO.open_prefetch` and `write_slab(..., async_contig=True)`;
   mark every PHDF5 `ffi_call` with `has_side_effect=True` (**Rule 9D**); guard
   all slab-writer exits (`DirectW0SlabWriter`, `ZStore`, `FitWriter`,
   `downfold_run`) with `COMMIT_STATE=1` abort semantics and wrap cross-slab
   accumulation in `amortized_slab_accumulation` (**Rule 9E**).
6. **Mandatory `expected_bytes=` on `SlabIO(..., mode="w")`:** activates
   deterministic Lustre prestriping (`64 × 4 MiB`) on TB artifacts.
- **Wave 32 single-owner spill/scratch & prefetch seal:** resolve scratch paths
  via `common.collectives.resolve_scratch_dir` / `QSpillBase.scratch_dir` (never
  `getattr(..., "_scratch_dir")` or `isinstance(..., QDiskSpill)` outside owners,
  **Rules 10C.1, 10C.3**), and overlap every `QDiskSpill` loop via
  `staged_q_sweep` / `iter_q_spill_slots` / `.prefetch()` (**Rule 10E.2**).

```python
# BAD: bespoke POSIX, private _scratch_dir probe, & unprefetched QDiskSpill loop
fd = os.open(path, os.O_RDONLY); os.pread(fd, nbytes, ds.id.get_offset())
sdir = getattr(spill, "_scratch_dir", None)
for q in range(n_q):
    slab = spill.read_q(q)                     # synchronous stall on QDiskSpill!

# GOOD: SlabIO prefetch/async_contig + canonical scratch_dir + overlapped q-sweep
sdir = resolve_scratch_dir(spill, fallback=meta.tmp_dir)
with SlabIO(in_path, mode="r", mesh=mesh_xy) as rio, \
     rio.open_prefetch("V_qmunu", max_inflight=2, io_threads=4) as pf, \
     SlabIO(out_path, mode="w", mesh=mesh_xy, expected_bytes=total_bytes) as wio:
    wio.create_dataset("W0_qmunu", shape, dtype, early_alloc=True)
    for q, (slot,) in iter_q_spill_slots(spill, flush_in=True):
        wio.write_slab("W0_qmunu", solve(slot), offset=(q, 0, 0), async_contig=True)
```

*Enforced by:* `test_hdf5_slab_io_hygiene.py` (Rules 1–3, A),
`test_spill_and_backend_hygiene_lint.py` (Rules 9A–9E, 10C.3), and
`test_wave32_canonical_guards_lint.py` (Rules 10C.1, 10E.2).

### 12.3 Off-Main-Thread JAX / NCCL / MPI / HDF5 Dispatch & Un-Drained Futures {#bug-class-3}

7. **Pure-NumPy / pure-POSIX workers only:** background threads may never call
   JAX, PJRT, NCCL, MPI, or `h5py` (sole sanctioned exception:
   `_slab_io_ffi._CollectiveLane` FIFO lane).
8. **Sticky worker errors & unconditional drain:** store worker exceptions as
   sticky state, drain all futures in `try/finally` (`concurrent.futures.wait`),
   agree errors across ranks via `agree_io_error` **before** any collective or
   raise, and lease reusable stage buffers only via context managers.

```python
# BAD: off-thread JAX + local raise before collective
fut = pool.submit(lambda arr: jax.device_put(arr, dev), host_buf)
if worker_err is not None:
    raise worker_err                   # rank k raises; peers hang in barrier()!
barrier("commit")

# GOOD: pure POSIX worker + try/finally drain + sticky agree_io_error
futs = []
try:
    futs.append(pool.submit(_posix_pwrite_chunk, fd, np_view, file_off))
finally:
    concurrent.futures.wait(futs)
    for f in futs:
        if f.exception() is not None and worker_err is None:
            worker_err = f.exception()
agree_io_error(worker_err, path=path, stage="commit")
barrier("commit")
```

*Enforced by:* `test_thread_collective_safety_lint.py` (Rules 3A–3C) and
`test_wave32_canonical_guards_lint.py` (Rules 10L-a..10L-d: `CollectiveIOGuard`
symmetric `__exit__` agreement, no rank-local `agree_io_error` guards, approved
shared pools only, explicit `scratch_dir=` on every `RankLocalScratchFile`).

### 12.4 Rank-Divergent RAM/FS Decisions & `MemAvailable` Double-Subtraction {#bug-class-4}

9. **Single host-memory owner (`src/common/gpu_utils.py`):** no bespoke
   `/proc/meminfo`, `/sys/fs/cgroup`, or `SC_PHYS_PAGES` readers; all decisions
   that alter collective participation or shapes use agreed
   `device_budget_bytes()` / `host_bytes_per_process()`.
10. **Agreed FS checks & room outside `@lru_cache`:** gate multi-rank file
    existence through `agreed_path_exists()` / `rank0_read_payload` (never raw
    `os.path.exists` before a collective); resolve and quantize `memory.room()`
    outside `@lru_cache`; short-circuit cheap deterministic fits before calling
    collective host-RAM checks.
11. **Never double-subtract committed host buffers:** pre-faulted (`MAP_POPULATE`)
    or already-resident allocations (`HOST_BASE`, live banks) are already absent
    from live `MemAvailable` — do not subtract them a second time.
- **Wave 32 traced-body & canonical room-helper seal:** never call blocking
  memory/collective/FS probes (`memory.room`, `room_cap_bytes`, `barrier`,
  `agreed_path_exists`, `rank0_*`) inside traced `jit`/`shard_map`/`lax`/`vmap`
  bodies (**Rule 10A**), and never re-implement `_agreed_room_bytes` /
  `_remaining_room_bytes` outside `lxkit.memory` & `runtime.tiles` (**Rule 10C.2**).

```python
# BAD: rank-local FS gate + memory.room() inside @lru_cache or @jax.jit
if os.path.exists(tensors_path):               # stale Lustre dentry -> DEADLOCK!
    with SlabIO(tensors_path, mode="r", mesh=mesh_xy) as io: ...

@jax.jit
def _bad_traced(x):
    cap = lxkit.memory.room_cap_bytes(0.10)    # blocking collective inside trace!
    return x

# GOOD: agreed path check + resolve/bucket outside cache & JIT (or static_cap_bytes)
if agreed_path_exists(tensors_path, mesh=mesh_xy):
    with SlabIO(tensors_path, mode="r", mesh=mesh_xy) as io: ...

cap = lxkit.memory.room_cap_bytes(0.10)        # eager, power-of-2 bucketed
static_cap = runtime.tiles.static_cap_bytes(0.03)  # zero collectives
```

*Enforced by:* `test_collective_determinism_lint.py` (Rule C),
`test_ram_fs_agreement_lint.py` (Rules 4A–4D), and
`test_wave32_canonical_guards_lint.py` (Rules 10A, 10C.2).

### 12.5 GPU Memory Ownership, Hidden Collective Temps, Headroom & Silent Drops {#bug-class-5}

12. **Safe `.delete()` & explicit `consume`:** guard potentially aliasing deletes
    with `if out is not inp and not inp.is_deleted(): inp.delete()`; never delete
    caller arguments without an explicit `consume=True` contract; copy shards on
    CPU `restore_from_host(..., consume=False)`.
13. **Chunked non-leading gathers, `to_transpose_partner` & `SphereBoxPlan`:**
    chunk multi-GB non-leading `all_gather(..., axis=k>0)` in `lax.scan`
    (`<= 256–512 MiB` temp cap); mask before `all_to_all` and donate dead inputs;
    replace `psum(where(rx == ry, ...))` with `to_transpose_partner` (`ppermute`);
    route all wavefunction 3D FFTs / point evaluations through `SphereBoxPlan`
    (zero raw `fftn`/`ifftn`, zero complex `.at[...].add` G-scatters, zero
    direct-DFT `exp(2j*pi*(k+G).r_mu)` phase GEMMs).
14. **Uniform `0.84·B` headroom & room-scaled caps:** enforce
    `min(0.90 * room, max(0.0, 0.84 * budget - base))` uniformly on both `1×1`
    early gates and `select_subtile_2d_grid`; scale optimization caps to live
    room/card budget and log every fallback.
15. **No silent `return None` on corrupt HDF5 groups or `OSError`:** return
    `None` only when `name not in f`; let `OSError` propagate; raise
    `GATE *_corrupt` on malformed groups and `log.warning` on skips.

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
return _parse_group_strict(f["W0_lr_bare"])
```

*Enforced by:* `test_no_replicated_nb2.py`, `test_no_device_array_global_caches.py`,
`test_delete_aliasing_lint.py`, `test_collective_temp_and_slice_lint.py`,
`test_hardcoded_cap_and_headroom_lint.py`, `test_hdf5_slab_io_hygiene.py` (Rule C),
and `test_wfn_fft_centralization_lint.py` (Rules 1–3).

### 12.6 Scale-Proof Chunk & Block Sizing (`80 Ry` & `200k` Safe) {#bug-class-6}

16. **Exact per-rank denominators (no `max(ndev, ...)` overflow floor):** compute
    exact per-rank bytes (never multiply a sharded denominator by `ndev`), size
    caps from live room/card bytes, floor at `max(1, ...)`, and tile outer axes
    if 1 unit exceeds room.
17. **Tail-padded balanced subtiles (no upward exact-divisor search):** never
    loop `for d in range(min_sub, local_dim + 1): if local_dim % d == 0` (blows
    up to `52.5M` subtiles on rough/prime `local_dim`); use tail-padded
    `sub = ceil(local_dim / n_sub)`.
18. **Decoupled `cuSOLVERMp` `LU`/`potrf` blocks (`<= 1020`, `< 1024`):**
    decouple LU and Cholesky block caps from `syevd`'s `256` cap while staying
    below cuSOLVERMp 0.9.1's `mb = 1024` workspace cliff (`mb = 988`: `2.44×`
    faster, `2.15 GB` vs `12.94 GB`); pad rough local dims so `mb, nb >= 128`.
- **Wave 32–34 `B_q = k·P` wave batching, 3-axis `Σ` tiling, shard-strip detachment,
  and Tier/`P` invariance:** stream Class II dense solves in bounded `B_q = k·P`
  waves via `common.q_sweep.staged_q_sweep`, use 3-axis `Σ` tiling with
  baseline-inclusive `memory.admit` and `peak.resident_increment` (**Rule 10K**),
  never subscript single-device `addressable_shards` directly (detach via
  `iter_device_shard_strips` / `np.asarray`, **Rules 10F/10H**), and size skinny
  SUMMA panels with `K_TARGET = 512` + bucketed `room_cap_bytes`.

```python
# BAD: overflow floor at ndev + upward exact-divisor loop + serial 1-q QDiskSpill read
q_chunk = max(ndev, ndev * (5e9 // (n_mu * ng * 16 * ndev)))  # -> 16 (700 GB OOM!)
for d in range(min_sub, local_dim + 1):
    if local_dim % d == 0: return d                           # -> 52.5M subtiles!

# GOOD: exact per-rank denominator + tail-padded tiles + staged_q_sweep B_q = k*P
per_q_rank = max(1, (2 * n_mu * gpad * 16) // ndev)
q_chunk = max(1, min(nq_work, room_cap_bytes(0.50, room_bytes=room) // per_q_rank))
n_sub = max(1, -(-local_dim // target))
out = staged_q_sweep(src_spill, n_q, wave_width=b_q, step_fn=solve_wave)
```

*Enforced by:* `test_mesh_divisibility_lint.py`, `test_chunk_scaling_lint.py` (Rules 6B–6D),
and `test_wave32_canonical_guards_lint.py` (Rule 10E.2).

### 12.7 Silent Solver Failures, `NaN`-Swallowing Exits & Unchecked Substitutions {#bug-class-7}

19. **Full `info != 0` checks, symmetric NaN poisoning, `isfinite` loop guards,
    and canonical backend checks:** reduce `bad = lax.pmax((infos != 0).astype(jnp.int32), axes) != 0`
    and NaN-poison **both** `W` and `Q` (and LU `xt`) on CUDA and ROCm (`MPI_Allreduce`
    `info` in ScaLAPACK before returning); route dense LA through `distrib_la`
    (guarding `A is B` donation aliasing); guard iterative loops with
    `jnp.isfinite(rel) and (rel > tol)` and zero-norm floors; never compare
    `device.platform` to `"cuda"`/`"rocm"`/`"nvidia"` (JAX always reports `"gpu"`;
    use `device_vendor(...) in ("cuda", "rocm", "cpu")`, **Rule 9C**).
20. **No silent `except Exception: pass` or unchecked physics substitutions:**
    never swallow physics/provenance/collective-budget errors; validate
    `res.success` and finiteness; validate preconditions (`max|Im(W_R)|`,
    `sys_dim`, `truncation_2d` vectors) or fail closed with a named `GATE`.

```python
# BAD: discarded _info + NaN-swallowing exit + broken platform check
_lu, xt, _info, _ws = rocsolver_lu_ffi(a, b)
while rel > tol:                               # rel == NaN -> False -> "converged"!
    ...
if dev.platform == "cuda": ...                 # ALWAYS False on JAX (reports "gpu")!

# GOOD: full NaN poison + finiteness & vendor check
bad = lax.pmax((infos != 0).astype(jnp.int32), ("x", "y")) != 0
W = jnp.where(bad, jnp.nan, W)
Q = jnp.where(bad, jnp.nan, Q)
while jnp.isfinite(rel) and (rel > tol):
    ...
if device_vendor(dev) == "cuda": ...
```

*Enforced by:* `test_eigh_owner.py`,
`test_solver_and_error_hygiene_lint.py` (Rules 7A–7C), and
`test_spill_and_backend_hygiene_lint.py` (Rule 9C).

### 12.8 Cold-Start `< 20 s`, Compile-Count Hygiene & NVRTC Misattribution {#bug-class-8}

21. **Lazy content-keyed JIT builders:** never assign `jax.jit(...)` at module
    import, invoke inline `jax.jit(lambda ...)(...)`, run unjitted loops under
    `jax.default_device`, create `shard_map` inside loops, or key caches on raw
    unbucketed `room` or recycled `id()`.
22. **NVRTC flags, BSE prewarm & `lock_wait_ms` split:** pass
    `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` to every `cuFFTDx` NVRTC call,
    prewarm BSE NVRTC kernels at startup, and separate `lock_wait_ms` from
    `disk_load_ms` in `rtc::build` (and use pure-Python `LOCK_EX` atomic
    `stage_nvrtc_headers()`).
- **Wave 32 bucketed room keys & multi-node KV locality:** ban live room names
  (`room`, `room_bytes`, `free_bytes`, `budget_bytes`, …) in `static_argnames`
  (**Rule 10B.1**) and unbucketed `room` / `int(frac * room)` in compiled cache
  keys (**Rule 10B.2**); scope `src/ffi/fft.py` `prewarm_*` & `seed_cubin_cache`
  KV coordination by `_cubin_cache_locality` (`host_tag`, `my_rank=eff_rank`,
  **Rule 10E.3**).

```python
# BAD: unbucketed room in static_argnames / cache key + unscoped multi-node KV key
@partial(jax.jit, static_argnames=("room_bytes",))
def _bad_jit(x, room_bytes): return x
cap = int(0.25 * memory.room(bucketed=False))
_fused_program(x.shape, cap)(x)                # recompiles on every HBM fluctuation!
_register_prewarm_coordination(scope_no_host, (0,), my_rank=jax.process_index())

# GOOD: power-of-2 bucketed cap + locality-scoped KV coordination
cap = lxkit.memory.room_cap_bytes(0.25)        # {64 MiB .. 2 GiB} pow2 bucket
_fused_program(x.shape, cap)(x)
_shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
_register_prewarm_coordination(_prewarm_scope_digest(..., host_tag), leaders, my_rank=eff_rank)
```

*Enforced by:* `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py` (Rule 10B.1),
`test_no_device_array_global_caches.py`, `test_solver_and_error_hygiene_lint.py` (Rules 8A–8B),
and `test_wave32_canonical_guards_lint.py` (Rules 10B.2, 10E.3).

### 12.9 Tier-1 / Tier-2 Fast-Path Preservation, Crossover Guards & Hot-Loop Hygiene {#bug-class-9}

23. **Zero-tax Tier-1/Tier-2 fast paths:** gate async staging pools and host/disk
    spills strictly on real HBM/Host headroom (`> 0.85 * budget` or
    `placement == "disk"`), never bounce `W_static` in `mode="resident"`, and
    honor `LORRAX_TIER_PIN=auto|gpu|host`.
24. **Analytic crossover guards on algorithmic rewrites:** every rewrite altering
    FLOPs or compile count must carry an explicit crossover (e.g., 2-GEMM `V_q`
    requires `N_G > 4.0 * mu_pad`, `3.5 * M <= 0.85 * eff_room_1q`, and compile
    amortization).
25. **Iterative / time-stepping hot-loop hygiene (`TDGW`, `QSGW`):** hoist
    time-independent projections (`T_base[iq]`, TDGW `psi_mun`, host `enk`/`occ`)
    once at setup, avoid GPU↔CPU ping-pong, batch multi-grid samples into one
    kernel, and check refresh predicates **before** `gather_to_host`.

```python
# BAD: unconditional 2-GEMM + unconditional per-chunk D2H sync
use_2gemm = with_v and (not need_zt)
pops_host = np.asarray(gather_to_host(pops(rho)))
if policy.every > 0 and step % policy.every == 0: ...

# GOOD: explicit FLOP/HBM/compile crossover + predicate-gated D2H
use_2gemm = (with_v and (not need_zt) and (ng_zeta > 4.0 * mu_pad)
             and (3.5 * one_q_m <= 0.85 * eff_room_1q)
             and (n_q > 1 or mu_pad >= 8192 or n_Gt > 1))
due_every = (policy.every > 0 and chunks_since >= policy.every)
if due_every or policy.df > 0.0:
    pops_host = np.asarray(gather_to_host(pops(rho)))
```

*Enforced by:* `test_host_transfer_chunking_lint.py`, `test_compile_hygiene_lint.py`,
and Tier-1/TDGW regression tests.

### 12.10 Rank-0 Transactions, `P()` Replica Consensus & Scale-Only Branch Verification {#bug-class-10}

26. **Collective-safe rank-0 I/O & `P()` consensus:** wrap every rank-0 side
    effect preceding a collective in `rank0_transaction`; open `WfnLoader`/
    `SlabIO` inside `with`/`try...finally`; accumulate distributed Grams via
    `ordered_psum` AND `broadcast_from_rank0` any local `eigh`/`eig`/`solve`
    factor placed into replicated `P()`.
27. **Force-test scale-only & optional-flag branches:** every branch unreachable
    at fixture size (`nm > 1`, multi-chunk `SlabIO`, `--eqp`, default `gaussian`
    broadening, `--with-finite-q`) must have a multi-rank unit test that forces
    it (e.g., overriding `TILE_BYTES` or `max_block`).
- **Wave 32 logical band-edge provenance & strict `real_rows` polarity:** stamp
  logical `BandSlices.b4_logical` / `Meta.b_id_4_user` (never mesh-padded `b4`)
  into `ArtifactIdentity` and restart dicts (**Rule 10D**), and guard every
  `distrib_la` `real_rows=` with strict `None if is_face_stack(W) else real`
  polarity (never `real if (not is_face_stack(W) or ...)` — the Fe 20³ crash,
  **Rule 10E.1**).

```python
# BAD: bare rank-0 write + padded b4 provenance + leaky Or real_rows on face stack
if jax.process_index() == 0: write_outputs(path)
prov = {"b4": int(band_slices.b4)}             # drifts across process counts P!
sr = real if (not is_face_stack(W) or real < W.shape[0]) else None
leading_response_directions(W, w, real_rows=sr, ...)

# GOOD: rank0_transaction + logical b4_logical + strict face->None real_rows
rank0_transaction(lambda: write_outputs(path), stage="outputs_written")
prov = {"b4": int(band_slices.b4_logical)}     # P-invariant logical band edge
leading_response_directions(W, w, real_rows=(None if is_face_stack(W) else real), ...)
```

- **Wave 35 internal-import & `make_array_from_callback` hygiene (Rule 10M):**
  `tools/lint/test_internal_imports_and_callbacks_lint.py` enforces zero broken
  internal top-level/lazy imports (including `TYPE_CHECKING`-only runtime imports
  and `_LAZY_EXPORTS`/`_LAZY_RUNTIME_HELPERS`/`_FACADE_OWNERS`/`_DEFERRED_EXPORTS`/`__all__`
  tables), valid internal module attribute & 2-arg `getattr` accesses, zero raw
  `make_array_from_callback` dict/mapping lookups keyed by `sl` or
  `(slice(0, n), ...)` or unguarded `sl[k].start`, plus a shrinking per-file
  ratchet on raw `make_array_from_*` outside canonical placement owners.

*Enforced by:* `test_collective_determinism_lint.py`, `test_no_raw_device_put.py`,
`test_ram_fs_agreement_lint.py`, `test_wave32_canonical_guards_lint.py` (Rules 10D, 10E.1),
`test_internal_imports_and_callbacks_lint.py` (Rule 10M),
and forced-branch multi-rank unit tests.

## Assessment rubric

For any new distributed-physics code, in order:
1. Which invariants would a wrong implementation still satisfy? Add a check that fails. (#1)
2. Which configuration axes change its code path? Gate on the lattice. (#2)
3. What bookkeeping mirrors it? Delete the mirror or calibrate it. (#3)
4. What does optimized HLO actually move? Trace before claiming. (#4, #5, #11)
5. What does the resolve-time check miss about the call? Close the gap. (#6)
6. What happens if it silently produces garbage? Add an invariant gate. (#7)
7. What environmental accident would change behaviour? Make it an input. (#8)
8. Under what conditions were performance claims measured? Record them. (#9)
9. What artifacts could postdate their config? Stamp and assert. (#10)
10. Does it clear all 10 systemic bug classes and all 31 AST lint suites (`bash tools/release_check.sh`)? ([#12](#systemic-bug-classes))
11. Does any dense LA follow the [Dense-LA Meta](../architecture/dense_linear_algebra.md#dense-la-meta) (CholQR2/sCholQR3 over `eigh` orthonormalizers, Lanczos/subspace-eigh/thin-$r$ basis over full $O(N^3)$ `eigh`, Cholesky on HPD/SPD, single-pass $V^{\pm 1/2}$ caching, per-row fallback, zero pinned constants)?

## Refusal-gate rubric

Classify a refusal by cause: **physics** (quantity does not exist),
**implementation limit** (unimplemented here), **stale** (unreachable),
**duplicate** (already owned elsewhere), or **over-broad** (rejects valid inputs).
Keep physics and live implementation gates; delete stale gates; consolidate
duplicates; relax over-broad predicates only with a positive check and negative
control.

Every refusal names `GATE <id>`, the key/argument and observed value (`got:`),
the accepted condition (`want:`), the consequence (`why:`), and the fix. Every
live gate needs a negative control that fires its real predicate.
