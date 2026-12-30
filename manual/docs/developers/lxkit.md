# lxkit

`import lxkit` Shared infrastructure under every LORRAX service: platform detection, environment-variable gates, library probe vocabulary, process-local placement, collective helpers, the device-memory model, native-closure attestation, and persistent cache roots.
{: .page-summary }

`lxkit` holds the cross-cutting policies shared by all seven services and drivers: identifying CPU/CUDA/ROCm legs from live devices, resolving environment toggles, reporting library probes uniformly, placing replicated host tables without hidden all-gathers, wrapping distributed collectives, and pricing/admitting device memory per stage.
{: .lead }

<div class="glance" markdown>

Import
:   `import lxkit`; `from lxkit import memory, legs, native_provider`

Depends on
:   Python standard library only (JAX is imported lazily inside functions)

Devices
:   CPU, CUDA, ROCm (platform policy defined as data in `lxkit.LEGS`)

Used by
:   Every service and driver ([below](#consumers))

</div>

## Import contract {: #import }

`import lxkit` imports only the Python standard library and declares zero runtime dependencies; all JAX imports remain inside function bodies (enforced by a subprocess test). This guarantees `Gate.enabled()` and `platform_from_env()` can run before `jax.distributed.initialize` without prematurely initializing the JAX backend. `lxkit` holds decision procedures, never service-specific symbol tables or search paths.

## Platform key and legs {: #legs }

A *leg* is a native FFI library registered under one XLA platform key: `"cpu"`, `"CUDA"`, or `"ROCM"`. Per-platform metadata needed by multiple services is stored as fields on `PlatformLeg` rather than ad-hoc branches.

| name | signature / type | meaning |
|---|---|---|
| `device_vendor` | `(device) -> str` | `"cpu"`, `"cuda"`, `"rocm"`, or unknown platform string; reads client vendor/kind rather than `device.platform` (which is `"gpu"` for all GPUs) |
| `mesh_ffi_platform` | `(mesh, platform_map=FFI_PLATFORM_MAP) -> str` | platform key of the mesh's first device (`FFI_PLATFORM_MAP = {"cpu": "cpu", "cuda": "CUDA", "rocm": "ROCM"}`) |
| `platform_from_env` | `(default="CUDA") -> str` | platform key from `JAX_PLATFORMS` without touching JAX |
| `LEGS`, `PlatformLeg` | `Mapping[str, PlatformLeg]` | per-leg config: `so_name`, `so_env`, build dir, ABI symbol, `JAX_PLATFORMS` aliases, device nodes, allocator defaults, memory reserves, vendor workspace rows |
| `leg_for_vendor`, `leg_for_platform`, `leg_for_jax_platform`, `accelerator_legs` | lookup helpers | resolve `PlatformLeg` by vendor, platform key, or `JAX_PLATFORMS` entry |
| `leg_device_present`, `process_accelerator_leg`, `accelerator_leg_to_open_first` | pre-init device discovery | check device visibility without importing JAX; ensure device leg opens before host leg when sonames overlap |
| `detect_node_devices` | `(leg=None, *, environ=None, default=None) -> int` | detect GPUs per node from Slurm / local devices with leg fallback |
| `installed_plugin_names`, `installed_plugin_leg`, `startup_gpu_leg` | pre-init plugin inspection | inspect `jax_plugins` without importing them and select the GPU leg to configure at startup |

## Gates: environment-variable dials {: #gate }

A `Gate` governs a rank-local native capability toggle called inside a caller's `shard_map` (with no communicator). Distributed solvers with MPI/NCCL communicators are selected by argument instead ([`distrib_la` backends](distrib_la.md#backends)). LORRAX's current gate is `LORRAX_BANDS_GEMM_FFI` (CPU batched GEMM, `src/ffi/gemm.py`), using a subclass in `src/ffi/gate.py` that binds LORRAX's probe.

A frozen `Gate(env, target, platforms, modes, default, off_label, probe=None, off_policy="fallback", silent_platform_demote="", ...)` accepts `MODE_SPELLINGS` (`off`: `0 off false no`; `on`: `1 on true yes`; no `auto`; help strings in `MODE_HELP`) and exposes:

| method | tier | behavior |
|---|---|---|
| `mode()` | 0 | returns `"on"` or `"off"`; unset/empty or unrecognized values resolve to `default` (never silently to `"off"`), announcing grammar errors on the reading rank |
| `enabled()` | 1 | `bool` from environment only; safe before `jax.distributed.initialize` and as a cache key |
| `platform_ok(mesh)` | 2 | `True` when mesh platform is in `platforms` |
| `require(mesh, *, target=None, announce=True)` | 2 | mode-independent; raises `RuntimeError` quoting the probe reason if out of scope or unusable |
| `resolve(mesh, *, target=None)` | 2 | returns platform key, `None` when off/out-of-scope, or raises if in-scope probe fails |
| `enforce(mesh, *, announce=True)` | 2 | startup check: `on` calls `require`; `off` announces fallback or raises per `off_policy` |

`dial_key(*gates) -> tuple` builds `((env, enabled), ...)` for factory cache keys. Announcements use `rank_id()` (`SLURM_PROCID`/`PMI_RANK`/`OMPI_COMM_WORLD_RANK`, else `jax.process_index()`), `rank0()`, `announce_once(key, msg, *, scope="rank0", emit=True)` (`scope="local"` prints per rank with `[rank N]`; `emit=False` suppresses printing while marking `key` seen), and `reset_gate_state()` (tests only).

## Probe vocabulary {: #probe }

All library probes (`distrib_la.probe_target`, `ffi.common.ffi_loader.probe_target`) share one result/exception taxonomy so tests distinguish missing builds from broken ones:

| name | meaning |
|---|---|
| `LibraryNotBuilt(FileNotFoundError)` | no library built/present on search path (test may skip) |
| `LibraryUnusable(OSError)` | library found but broken/ABI-mismatched (test must fail) |
| `ProbeResult(ok, reason)`, `AVAILABLE` | `NamedTuple` unpacking as `(bool, str)` with non-empty `reason`; `AVAILABLE = ProbeResult(True, "available")` |
| `unknown_target(target, platform, known=())` | wrong platform or unknown target name (not a build issue) |
| `not_loadable(platform, exc, *, target="", hint="")` | `dlopen` failed (e.g., missing dependency or `LD_LIBRARY_PATH`) |
| `missing_symbol(target, symbol, path, *, build_hint="")` | library loaded without the handler symbol (rebuild needed) |

## Process-local placement {: #placement }

`jax.device_put(host_array, sharding)` across multiple processes all-gathers the array to check replica equality ($O(P)$ transient). When every process already holds bit-identical host data, place only each process's own shards:

| function | purpose |
|---|---|
| `device_put_process_local(host_array, sharding, *, check=None)` | places process-replicated host data without all-gather (`check=True` or `LORRAX_CHECK_REPLICA=1` restores JAX's check) |
| `device_put_process_tiles(shape, sharding, tile)` | places shards without materializing the full host array; `tile(index)` returns each shard slice deterministically |
| `device_put_process_local_cached(host_array, sharding)` | caches small control arrays ($\le$ 64 KiB each, 8 MiB/device cap); shared output must not be donated |
| `device_copy(arr)` | independent copy of a placed array on its own devices with no XLA compile (`arr.copy()` compiles once per shape); the source may be deleted or donated at once |
| `placement_cache_stats() -> dict` | returns `{hits, misses, bypass, bytes, peak_bytes}` |

## Collective helpers {: #collectives }

Floating-point reductions across mesh axes use native hardware collectives (`jax.lax.psum` and `jax.lax.psum_scatter`) with zero extra slab transient memory; physics verification checks against $10^{-11}$–$10^{-12}$ tolerances rather than emulating fixed rank-order summation via `all_to_all`. The `ordered_*` entry points remain as uniform wrappers across services and drivers:

| function | role |
|---|---|
| `ordered_psum(x, axis_name, *, slab_bytes=None)` | thin wrapper over native `jax.lax.psum` for any pytree inside `shard_map` (`slab_bytes` accepted for compatibility and ignored) |
| `ordered_psum_scatter(x, axis_name, *, scatter_dimension=0, tiled=False, slab_bytes=None)` | thin wrapper over native `jax.lax.psum_scatter` inside `shard_map` (`slab_bytes` ignored) |
| `ordered_reduce(local_fn, *arrays)` | global reduction over concrete sharded arrays outside `shard_map` (`local_fn` must be module-level; raises `TypeError` on tracers) |
| `ordered_sum(x, axis=None, *, keepdims=False, mesh=None, spec=None)`, `ordered_norm(...)` | cross-rank sum and 2-norm; pass `mesh` and `spec` when traced |
| `permute_rows_local(current, source_map, *, mesh_axis, parts, is_local)` | ring permutation of distributed rows `[q, row_local, ...]` inside `shard_map` holding one local bank |
| `ordered_transient_bytes() -> int` | returns `0` (native hardware collectives need no extra slab buffer) |
| `install_reduction_guard(mode="log", dump_path=None)`, `install_reduction_guard_from_env()`, `reduction_trace()` | optional runtime hook (`LORRAX_REDUCTION_GUARD`: `log` or `raise`) logging or flagging raw floating `lax.psum`/`psum_scatter`/`pmean` over $> 2$ ranks |
| `mark_varying(x, axes)`, `varying_axes(x)` | marks a zero-initialized loop state as device-varying over `axes` inside `shard_map` (`lax.pcast(..., to="varying")`, zero communication), and queries which axes `x` varies over |

```python
acc = lxkit.mark_varying(jnp.zeros(tile_shape, dtype=jnp.complex128), ("x", "y"))
out = lxkit.ordered_psum(partial, axis_name="y")
```

## The memory model: `lxkit.memory` {: #memory }

Every stage declares its per-rank memory footprint as a `Price`, selects the fastest fitting route via `admit()`, and logs allocator high-water receipts (`memory <stage>: priced P | measured M`):

| name | signature / role |
|---|---|
| `Term(fixed=0.0, spread=0.0, source="", grid=None)` | bytes/rank $= \text{fixed} + \text{spread}/P$ ($+ \text{grid}(P)$), evaluated by `.at(ranks)` |
| `Price(operands, xla, vendor, outside, ranks=1, label="", increment=False, whole=0)` | four `Term`s (arrays, XLA scratch, vendor workspace, outside-allocator memory) plus `whole` (largest matrix side held whole on one rank); additive |
| `priced(nbytes, source, *, term="xla", spread=0.0, ranks=1, increment=False)` | single-term `Price` helper |
| `admit(stage, routes, room_bytes, *, probe=None, runs_in=None, local=False, device=True, detail=False)` | evaluates `routes` entries `(name, price_or_fn[, room])` (`Price` or callable) fastest-first; selects the first fitting route, catches `ModuleDoesNotFit` / compile-time `RESOURCE_EXHAUSTED` to try remaining routes, or falls back to the cheapest with a warning/minimum-mesh banner. Any route holding a matrix of side $\ge N_\mu/2$ whole must provide a distributed fallback or `admit()` raises `GATE nmu2_no_backup` |
| `room(*, bucketed=True) -> int` | collective free planning budget per device: `limit - reserve - second_context - in_use` (`second_context` is `0` on CUDA/ROCm), capped by BFC contiguous free space (or CPU availability hook), minimum across ranks, bucketed to whole GiB above 1 GiB |
| `resolve(deck_bytes=0.0, linalg="local", *, total=None, outside=None, agree=None, available=None)` | collective startup budget setup (`linalg` accepts `"local"`, `"distributed"`, or `"auto"`) |
| `contexts(layouts=1)`, `pool_reservation(total, leg)`, `vendor(leg, lib, op, n, ranks, itemsize, unit=None)` | unreserved vendor context `Term`, pre-deck pool reservation, and measured vendor workspace lookup |
| `set_budget(budget, *, limit_bytes=None, per_node=1, platform="test", linalg="local", second_context=0.0)`, `set_nmu(n)`, `set_sink(sink=None)`, `book(price, stage=None)` | test/replay budget setup, $N_\mu$ threshold registration, report sink, and stage booking |
| `run()`, `receipts()`, `findings()`, `instrument()`, `routes()`, `record_route(site, route, reason, *, warning=None)`, `sizing(stages=None, *, limit_bytes=None, per_node=None, platform=None)`, `unpriced(what, then="priced 0")`, `bucket`, `reset` | run metadata, measured receipts, audit findings, route log, minimum square-$P$ estimator |
| `resolve_diagnostics(mode=None, *, env=None)`, `diagnostics_env(mode, *, trace_path="lorrax_memory_trace.jsonl")` | maps unified `"off"`, `"trace"`, `"strict"` diagnostic levels to canonical env vars |

```python
route = memory.admit(stage_name, (("local", local_price), ("mesh", mesh_price)),
                     memory.room(bucketed=False))
```

## Native-provider policy and caches {: #native-provider }

`lxkit.native_provider` enforces binary closure attestation for LORRAX's FFI loader and `distrib_la.loader`. Each built leg records its full shared-library dependency closure (path, size, SHA-256). `locate_library(platform, *, specs, candidates, expected_abi, environ=None, not_built_cls=LibraryNotBuilt, unusable_cls=LibraryUnusable)` selects the leg before `dlopen`; `open_and_attest(path, *, platform, expected_abi, abi_symbols, build_hint, strict_unstamped=False, unusable_cls=LibraryUnusable, mismatch_cls=NativeAbiMismatch)` verifies the closure record, opens dependencies by exact path, checks the ABI version symbol, and verifies via `/proc/self/maps` that every recorded library family is mapped once (raising `GATE native-closure` on mismatch or duplicate mapping). `native_closure_identity(platform=None)` feeds persistent cache keys; `python -m lxkit.closure verify|identity <leg.so>` runs offline checks.

### Persistent-cache root {: #cache }

- `user_cache_root() -> Path`: checks `LORRAX_CACHE_ROOT` first, then `$SCRATCH/.cache/lorrax` if `SCRATCH` is a writable directory, else `${XDG_CACHE_HOME:-~/.cache}/lorrax`.
- `user_cache_dir(name) -> Path`: `<user_cache_root()>/<name>` (`name` must be one path component).
- `atomic_write_bytes(path, data) -> Path`: writes to a host/PID/random temporary with `O_EXCL`, fsyncs, and renames atomically so concurrent parallel-filesystem readers never observe partial files.

## Other modules {: #other-modules }

Not re-exported at top level; import by path: `lxkit.testing` (`pytest11` plugin with `absent_or_broken` skip/fail helper and device markers), `lxkit.deck_doctor` (login-node GW deck preflight), `lxkit.launcher_policy` (`lx` allocation and checkout rules), `lxkit.memory_residuals` (`python -m lxkit.memory_residuals trace.json`), and `lxkit.closure`.

## Environment variables {: #env }

| variable | read by | effect |
|---|---|---|
| `JAX_PLATFORMS` | `platform_from_env`, `process_accelerator_leg` | selects platform before JAX init |
| `SLURM_PROCID`, `PMI_RANK`, `OMPI_COMM_WORLD_RANK` | `rank_id` | pre-init launcher rank |
| `LORRAX_BANDS_GEMM_FFI` | CPU GEMM `Gate` | `0` selects XLA dot fallback (announced) |
| `LORRAX_CHECK_REPLICA=1` | `device_put_process_local` | restores JAX's cross-process equality all-gather |
| `LORRAX_REDUCTION_GUARD` (`log` / `raise`) | `install_reduction_guard_from_env` | logs or rejects raw floating `lax.psum` over $> 2$ ranks |
| `LORRAX_MEMORY_RECEIPTS=calibrate` | `lxkit.memory` | synchronizes priced stages for exact allocator receipts |
| `LORRAX_MEMORY_STRICT=1` | `lxkit.memory` | raises `GATE memory_unpriced` on unpriced terms; flags missing provenance |
| `LORRAX_MEMORY_TRACE=<path>` | `lxkit.memory` | writes one JSON line per closed timing section |
| `LORRAX_NMU2_BACKUP=report` | `lxkit.memory` | reports instead of raising on missing distributed backup for $\ge N_\mu/2$ matrices |
| `LORRAX_DEBUG_PRINT`, `LORRAX_MEM_DEBUG`, `LORRAX_SANITY` | `memory.resolve_diagnostics` | unified diagnostics switches (`off` / `trace` / `strict`) |
| `LORRAX_CACHE_ROOT`, `SCRATCH`, `XDG_CACHE_HOME` | `user_cache_root` | persistent cache root (in priority order) |

## Invariants and gotchas {: #gotchas }

- **Keep `lxkit` stdlib-only at import time.** Module-scope JAX imports break pre-init gate and platform probes.
- **Read vendor via `device_vendor`, not `device.platform`.** Both NVIDIA and AMD report `device.platform == "gpu"`.
- **Distinguish `LibraryNotBuilt` from `LibraryUnusable`.** Tests skip on missing builds and fail on broken ones.
- **`memory.room()` and `memory.resolve()` are collective.** Every rank must enter them in the same order.
- **`lxkit.dial_key(*gates)` differs from `distrib_la.dial_key()`.** The first keys on explicit gates; the second takes no arguments and keys `distrib_la` factory settings.

## Where LORRAX uses it {: #consumers }

| file | purpose |
|---|---|
| `services/distrib_la/src/distrib_la/loader.py`, `src/ffi/common/ffi_loader.py` | `native_provider`, `legs`, probe vocabulary |
| `services/distrib_la/src/distrib_la/resolve.py`, `services/distrib_la/src/distrib_la/subspace.py` | `device_vendor`, `leg_for_vendor`, `FFI_PLATFORM_MAP` |
| `src/ffi/gate.py`, `src/ffi/gemm.py`, `src/ffi/fft.py` | `Gate` subclass (`LORRAX_BANDS_GEMM_FFI`), leg lookup, `user_cache_dir` |
| `src/common/gpu_utils.py`, `src/runtime/aot_memory.py` | `memory.resolve`, `memory.room`, `memory.admit` |
| `src/isdf/{core,zeta_mubatch}.py`, `src/bandstructure/fh_interp.py` | `memory.admit`, `memory.book`, `ordered_psum` |
| `src/bse/bse_stack_matvec.py`, `src/gw/v_q_g_flat.py`, `services/distrib_la/src/distrib_la/{_native2d,local_eigh}.py` | `mark_varying`, `ordered_psum` |
| `src/gw/{qsgw_density,head_correction}.py`, `src/gw/cd/sigma.py`, `src/file_io/parallel_transport.py` | `ordered_psum`, `ordered_sum` (Berry-curvature overlap link-quality norms) |
| `src/file_io/qp_wfn.py`, `src/isdf/galerkin.py`, `src/bse/bse_nontda.py`, `src/gw/lr_channels.py` | `device_put_process_local`, `device_put_process_tiles` |
| `src/runtime/vendor_kernels.py` | `user_cache_dir`, `LEGS` |
