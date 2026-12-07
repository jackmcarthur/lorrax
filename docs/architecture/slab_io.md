# SlabIO — the sharded-slab HDF5 transport

`file_io.slab_io.SlabIO` moves mesh-sharded arrays between device memory and
HDF5 files, one hyperslab per rank, through collective MPI-IO in the PHDF5 FFI
(CUDA, ROCm, and CPU legs). This page owns the tile contract, the caller-facing
API and what a call site may and may not assume of it, close-time error
agreement and the commit receipt, the one-owner-per-file rule, the launcher
requirement, the striping, DVS, and collective-I/O rules, the restart-read
path, the per-rank streamed tier (files, capacity probe, lifetime, cleanup),
the HDF5 operation journal, and SlabIO's refusals. It does not own design
rulings ([`decisions.md`](decisions.md)), the native FFI layer
([`ffi_layout.md`](ffi_layout.md) §5–§7), env-var spellings
([`../reference/env_vars.md`](../reference/env_vars.md)), padded-axis receipts
([`padding.md`](padding.md)), or restart-bundle contents
([`../drivers.md`](../drivers.md)).

`file_io.slab_io` is L3 and imports only downhill; the FFI is imported lazily
so `file_io` imports without a built library. Since Wave 19.5,
`file_io/__init__.py` uses PEP 562 lazy `__getattr__` exports (`_LAZY_EXPORTS`),
importing service re-exports (`WfnLoader`, `WFNReader`, `ZetaLoader` →
`file_io.restart_bundle.open_zeta`, `read_bgw_vcoul`, …) and submodules only on
attribute access (calling `ffi._services.ensure_on_path()` automatically for
service names) with zero cold-start import cascade.

## Reuse this for…

| need | symbol | module | mesh sharding | inputs → outputs |
|---|---|---|---|---|
| Collective sharded HDF5 write/read | `SlabIO(path, *, mode, mesh)` | `file_io.slab_io` | any `NamedSharding` on `mesh` (`('x','y')`) | `create_dataset` / `write_slab` / `read_slab` / `read_slabs` / `read_multi` / `read_small` / `write_attr` |
| Multi-window ascending union read (WFN, sparse `q`) | `SlabIO.read_slabs` | `file_io.slab_io` | `P(..., window_axis=None, ...)` | `(name, shape, offsets, valid_shapes, partition_spec, window_axis)` → async stacked `jax.Array` |
| Multi-dataset batched read (`H5Dread_multi`) | `SlabIO.read_multi` | `file_io.slab_io` | shared `partition_spec` | `[{name, shape, offset, valid_shape?, dtype?}, ...]` → `[jax.Array, ...]` |
| Mesh-divisible carrier shape for a read | `mesh_divisible_shape` | `file_io.slab_io` | `partition_spec` on `mesh` | `(shape, mesh, partition_spec)` → padded `tuple[int, ...]` |
| Drain native async I/O before direct h5py access | `quiesce_pending_io` | `file_io.slab_io` | host-local (no collective) | `()` → waits for queued lane writes & in-flight native reads |
| Pre-flight PHDF5 + MPI probe | `probe_availability`, `probe_read_availability`, `assert_available` | `file_io.slab_io` | per-process / platform | `(platform=None)` → `(ok, stage, reason)` / `(ok, reason)` / raises |
| Per-rank host/disk streamed operator bank | `StreamedBank`, `remove_stale_streamed_banks` | `file_io.slab_io` | `P(None, None, 'x', 'y')` | segment `put` / `commit` / `reader(spans)` / `release` (digest-checked, O_DIRECT/host) |
| Settled serial h5py open & rank-0 metadata broadcast | `open_h5_settled`, `rank0_read_payload`, `prestripe_new_file` | `file_io.commit_state` | serial / rank-0 + broadcast | Lustre transient-EOF retry, MDS-safe metadata broadcast, ioctl Lustre pre-striping |
| Read GW restart bundle (schema v3/v2) | `read_restart_state_from_h5`, `read_munu_tensor_from_h5` | `file_io.restart_bundle` | `P(…,'x','y')`, face `psi` | `(filename, mesh_xy, ...)` → `SimpleNamespace` / unfolded sharded tensor |

---

## The tile contract {#contract}

**Each rank reads and writes only its own hyperslab. SlabIO never materialises
more than one rank's tile.** At production scale (`V_qmunu` `(64, 20000, 20000)`
complex128 = 381 GiB), gathering a global array onto one rank OOMs a node.

- `write_slab` writes each rank's local shard in its existing sharding without
  resharding, gathering, or replicating an operand on the handle's mesh.
- `read_slab(..., partition_spec=...)` returns a `jax.Array` sharded that way;
  each rank reads only its block.
- Files store the **logical** array. Bytes on disk are independent of the mesh
  or rank count that wrote them; pad rows never reach disk.

**Host staging**, per open `_FfiBackend` handle (rounded to 2 MiB, freed at
`close`; inspect with `ffi.io.staging_totals()` → `(live_contexts, staged_bytes)`):

- **Write staging (CUDA/ROCm legs).** One pinned host buffer grows to the
  largest local tile written. `read_slabs` reuses it as at most three chunks of
  `max(one output row, 256 MiB)`.
- **Read staging.** A second buffer sized to the local tile read; freed after
  copy completion if > 32 MiB.
- **CPU host leg.** Writes read the XLA buffer in place; only reads stage.

**Device memory & zero-compile fast paths.**

- `write_slab` retains its operand until `H5Dwrite` finishes. The process-wide
  collective lane holds at most 2 queued writes plus 1 in flight
  (`retained_previous_write_inputs == 3` on `_FfiBackend`, `0` on
  `_SerialBackend`); callers price their active producer separately.
- `write_device_scratch(name, value)` quotes per-rank device scratch bytes for
  `write_slab(name, value)` without dispatch, sharing `_write_route` with
  `write_slab`: it prices collective/as-is writes, file-order piece
  redistribution (`_file_order_piece_bytes`), and returns `0` for small
  deferred replicated writes. It excludes retained inputs and host staging.
- **Small replicated writes (`<= 16 MiB` per write, `<= 32 MiB` per handle)**
  on writable handles (excluding `lorrax_io_committed` and datasets already
  written via PHDF5) are deferred to the rank-0 h5py commit at `close()` (0 XLA
  compiles, 0 collective `H5Dwrite` launches); a subsequent sharded write or
  read flushes/overlays them automatically.
- **Small replicated reads (`<= 16 MiB`)** take `phdf5_read_whole` + host
  slice/pad + `device_put_process_local` (0 XLA compiles).
- **Small GPU read destinations (`<= 16 MiB` per rank)** on CUDA/ROCm allocate
  donatable zero tiles via `device_put_process_tiles` (0 XLA compiles); CPU
  PJRT and larger slabs use a cached `jnp.zeros` jit (preserving 64-byte
  alignment for posted-control buffer-address matching).

**File-order redistribution (writes & reads).** `_write_route` /
`_file_order_plan` chooses how each `write_slab` leaves:

- **Row-block pieces, independent.** Pieces of `lead` indices of the lead axis
  × `rows` of split axis `k` × trailing axes whole (capped at
  `_FILE_ORDER_PIECE_BYTES = 64 MiB`/rank) are sliced inside a manual
  `shard_map` from a device-resident piece counter (clamping ragged tail pieces
  so one compiled shape serves all pieces), exchanged by one volume-preserving
  `all_to_all` per mesh axis so rank `r` owns contiguous rows, and written via
  `lorrax_phdf5_write_independent`. Only unsharded axes are cut/indexed.
- **As-is, independent.** Operands already laid out as contiguous row blocks
  with per-rank runs >= 1 MiB (`_FILE_ORDER_MIN_RUN`) write independently with
  no copy.
- **As-is, collective (`lorrax_phdf5_write`).** Everything else: `P = 1`, tiny
  slabs, runs < 1 MiB, sharded axes that would have to be sliced, or
  unsupported compound sharding orders.
- **Distributed reads (`_file_order_read_plan`).** `read_slab` with leading
  axes before `k` replicated and remaining mesh axes on trailing dimensions
  (e.g. face `(q, μ_X, ν_Y)` restart tensors) reads 64 MiB row-block pieces,
  inverse-exchanges on device, and donates/updates the output in place while
  overlapping exchange with the next piece's `H5Dread`. Every other layout uses
  one collective `H5Dread`.

**One collective lane per process.** All async `_FfiBackend` writes share one
queue and worker (`_slab_io_ffi._CollectiveLane`) so collective HDF5 calls
leave in identical program order on every rank and never deadlock across
handles. Before any handle's next HDF5 call (open, create, read, write, close),
every queued write and in-flight async read (`read_slab`, `read_slabs`,
`read_multi`) finishes.

**O(global array) exceptions (use only for O(1)-sized data):** `read_slab`
without `partition_spec` (reads full extent replicated) and `write_slab` of a
host/replicated operand (staged process-locally with no collective). A sharded
operand on another mesh over the same devices in the same order is relabelled
with zero movement; any other foreign mesh refuses with
`GATE slab_io_foreign_mesh`.

## One transport per geometry {#one-transport}

<a id="tiers-history"></a>
There is no backend argument, env var, or deck key (`slab_io` and `use_ffi_io`
refuse at deck parse time). Transport follows strictly from the mesh:

| mesh | backend | library and data path |
|---|---|---|
| CUDA GPU mesh (`px·py == process_count`) | `_slab_io_ffi._FfiBackend` | `liblorrax_ffi.so`: pinned staging on a private non-blocking CUDA stream |
| ROCm GPU mesh (`px·py == process_count`) | `_slab_io_ffi._FfiBackend` | `liblorrax_ffi_rocm.so`: pinned staging on a private non-blocking HIP stream |
| CPU mesh (`px·py == process_count`) | `_slab_io_ffi._FfiBackend` | `liblorrax_ffi_host.so`: same C++ handlers; `H5Dwrite` reads XLA buffer in place |
| Emulated single-process CPU mesh (`common.collectives.mesh_is_emulated`) | `_slab_io_serial._SerialBackend` | h5py, one shard at a time |

There is no fallback and no silent demotion to a gathering path.
`_SerialBackend` refuses `process_count() > 1`, non-emulated meshes, non-CPU
platforms, and modes outside `w`/`a`/`r` at construction.

---

## The API {#api}

```python
from file_io.slab_io import SlabIO
from jax.sharding import PartitionSpec as P

with SlabIO(path, mode="w", mesh=mesh_xy) as io:
    io.create_dataset("V_qmunu", shape=(n_q, n_mu, n_mu), dtype=np.complex128)
    io.write_slab("V_qmunu", V, require_finite=True)   # pad rows auto-clipped
with SlabIO(path, mode="r", mesh=mesh_xy) as io:
    V = io.read_slab("V_qmunu", partition_spec=P(None, "x", "y"))
```

| call | collective | effect |
|---|---|---|
| `SlabIO(path, *, mode, mesh)` | yes | Opens collectively (`mode` required: `'w'` unlinks/replaces inode, `'a'` appends, `'r'` reads; `mesh` required). |
| `create_dataset(name, *, shape, dtype, attrs=None)` | yes | Pre-creates contiguous logical dataset (idempotent on exact match; mismatch refuses). Enforces the DVS write gate (`GATE collective_write_on_dvs`). Drains prior writes first. `attrs` land at `close()`. |
| `write_slab(name, A, *, offset=None, global_shape=None, valid_shape=None, dtype=None, require_finite=False)` | yes, **async** | Enqueues hyperslab write (clips pad rows to dataset extent). `require_finite=True` scans local bytes natively (`kWriteFlagRequireFinite`, no reduction/D2H); non-finite ranks write `H5S_NONE` and fail at `close()`/next read (`GATE slab_io_write_finite`). |
| `read_slab(name, *, shape=None, dtype=None, offset=None, valid_shape=None, mesh=None, partition_spec=None, as_numpy=False)` | yes, **async** (sync if `as_numpy` or `<= 16 MiB` replicated) | Returns a `jax.Array` sharded `partition_spec` (zero-filled past dataset). Tracked on `_CollectiveLane`; next HDF5 entry point or `close()` waits. |
| `read_slabs(name, *, shape, offsets, valid_shapes, partition_spec, window_axis, dtype=None, mesh=None)` | yes, **async** (band-block transfer is independent MPI-IO) | Reads `n` disjoint ascending windows of `shape` stacked at `window_axis` in one union `H5Dread`. Posted controls hold only this rank's counts (`O(n_windows)` Python setup). Consumer: [`wfn_loader`](../services/wfn_loader.md). |
| `read_multi(requests, *, partition_spec, mesh=None)` | yes, **async** | Batches N same-rank, same-`partition_spec` requests (`{name, shape, offset?, valid_shape?, dtype?}`) into one `PhdfReadMulti` (`H5Dread_multi`, HDF5 >= 1.14) dispatch. Duplicate requests alias; distinct slices of one dataset split into waves; file-row-eligible requests take the file-row path. Missing handler refuses (`GATE slab_io_read_multi`). |
| `read_small(name, *, dtype=None)` | yes | Reads a whole small dataset (including scalars) as host NumPy on every rank via `lrx_phdf5_read_whole`. |
| `write_attr(name, value)` | queues (rank-0 at close) | Small replicated dataset written by rank 0 at `close()` (replaces existing). |
| `stamp_dataset_attrs(name, attrs)` | queues (rank-0 at close) | HDF5 dataset attributes stamped by rank 0 at `close()`. |
| `sync_writes()` | effectively | Drains this rank's queued writes; call on every rank or none. |
| `close()` / `__exit__` | yes | Drains, closes collectively, agrees errors, commits metadata & receipt ([Close](#commit)). |

Every collective call must run on every rank in the same order with identical
replicated arguments (including `path` — never build `path` from rank-local
PID/`tempfile` without broadcasting). Keep one `mode="w"` handle open across
datasets instead of closing and reopening in `"a"`.

### Shapes, padding and offsets

- **Types:** N-D (`N >= 1`) in `float32`, `float64`, `int32`, `int64`,
  `complex64`, `complex128` (h5py `{r, i}` compound). Scalars go via
  `write_attr` / `read_small`.
- **Write extent:** `min(A.shape, dataset - offset)` per dim; pad rows past the
  dataset drop automatically. Replica mesh axes select only coordinate 0 to
  write; other replicas enter with an empty selection.
- **Dataset extent:** taken from `create_dataset`, then `global_shape`, then
  `A.shape` (call `create_dataset` with logical shape before writing padded
  arrays; conflicting `global_shape` refuses).
- **Read extent:** `shape=None` with `partition_spec` rounds up via
  `mesh_divisible_shape` with zero fill past the dataset. Explicit `shape` must
  be mesh-divisible (e.g., `runtime.padding.padded_mu_extent` from
  [`padding.md`](padding.md)).
- **`valid_shape`:** ragged-chunk override; exceeding slab or dataset extent
  refuses on every rank.
- **On disk:** contiguous, `H5D_ALLOC_TIME_EARLY`, `H5D_FILL_TIME_NEVER`,
  `H5F_LIBVER_LATEST`. Geometry of pre-existing datasets costs one cached
  collective `lrx_phdf5_dataset_geometry` query.
- **64-bit controls:** `jax_enable_x64` must be enabled (`runtime.bootstrap()`).

### What a call site may not assume {#may-assume}

| a caller may not assume that… | because |
|---|---|
| `write_slab` bytes are on disk, or failures visible, on return | writes are async and errors are sticky until `close()` or the next read after writes (`SlabIO.read_after_write`), agreed across ranks |
| `write_attr`, `stamp_dataset_attrs`, `create_dataset(attrs=…)` or deferred small replicated writes are on disk before `close()` | all land in rank 0's settled h5py reopen after `H5Fclose` (small deferred slabs flush/overlay if read on the same handle) |
| a non-zero rank contributes deferred metadata | every rank queues; rank 0 writes |
| `close()` is local | it drains, closes collectively, agrees errors, and runs rank-0 commit |
| `mode="w"` preserves an existing inode | rank 0 unlinks `path` first so fresh Lustre stripe hints apply |
| h5py and a writable `SlabIO` can coexist on one path | refused by name ([one owner](#one-owner)) |
| two `SlabIO` handles may be open on one path in one process | refused unless both are `"r"` on matching platform & mesh (shared native ctx) |
| a handle is re-openable, thread-safe, or fork-safe | one collective handle over one mesh on one host submission thread |
| a rank may raise between collectives | peers hang; errors agree at `close()` or read-after-write |

---

## Close, error agreement and the commit receipt {#commit}

`close()` executes the same sequence on every rank:

1. Drain queued writes (recording any sticky writer error without skipping collectives).
2. Collective `H5Fclose`.
3. Release the [one-owner](#one-owner) FFI claim.
4. `common.collectives.agree_io_error(stage="SlabIO.data_close")` via the host
   control store (4096-byte receipt, no device collective). Any rank error
   raises `GATE io_global_commit: path=…; stage=…; failing rank=R; …` on every
   rank and publishes nothing.
5. `"r"` handles return here.
6. `_publish_metadata` runs `rank0_transaction(stage="SlabIO.metadata_commit")`:
   every rank materialises (and finite-checks) deferred metadata/slabs, then
   rank 0 reopens via `open_h5_settled(path, "a")`, writes deferred slabs,
   `write_attr` datasets, and dataset attributes, flushes, and sets
   `lorrax_io_committed = 1` last.

**The receipt (`file_io.commit_state.COMMIT_STATE = "lorrax_io_committed"`):**
int32 `(1,)`. Writable opens create and explicitly write `0` before caller data
(required because `H5D_FILL_TIME_NEVER`). `"a"` and `"r"` check on rank 0 that
existing files are committed (skipping the serial preflight only for read-only
opens inside `file_io._slab_io_ffi.prechecked_ro_open(path)`, e.g. `WfnLoader`
on an already-settled `WFN.h5`). Legacy/serial files lacking the dataset are
accepted. External rank-0 mutations must run inside `rank0_transaction`,
clearing the receipt before mutating and setting `1` last.

**Settled serial opens (`file_io.commit_state.open_h5_settled`):** all serial
h5py opens of existing files use `open_h5_settled` (retries transient Lustre
`"truncated file"` superblock size views up to `SETTLE_TIMEOUT_S = 60.0` s, or
`GUARD_SETTLE_S = 5.0` s for pre-fit guards; refuses `driver="mpio"` and
`swmr=True`). Replicated metadata reads use `rank0_read_payload` (rank-0
`open_h5_settled` + host broadcast) to prevent P-way Lustre MDS storms.

**Read after write.** Any read on a `"w"`/`"a"` handle after writes drains the
lane and runs `agree_io_error(stage="SlabIO.read_after_write")` before reading.

---

## One HDF5 library per file {#one-owner}

<a id="metadata-cache-condition"></a>
A LORRAX process maps two independent HDF5 libraries: h5py's bundled serial
`libhdf5` and the parallel `libhdf5` linked by `liblorrax_ffi*.so`. Each keeps
an independent metadata cache and open-file table. `file_io.hdf5_owner` is the
per-process in-memory registry enforcing safety across declared opens
(`note_open` / `open_scope` in `SlabIO`, commit preflight, `mpa_store`,
`restart_bundle`, `sigma_output`, and `close()`'s rank-0 reopen):

| condition | verdict |
|---|---|
| Cross-stack **live overlap** where either side can write | **refused always**: `LORRAX HDF5 one-owner-per-file refusal`, naming file, incoming open, live foreign handles, and fix |
| Cross-stack live overlap, all read-only | allowed, counted |
| **Sequential** cross-stack alternation after a write | counted; `hdf5_owner.probe` (at `gw_jax` startup and per SC map) prints `UNSAFE-BY-A1` when >= 2 core `libhdf5` objects are mapped |

**Caller rule:** close any writable h5py handle on `path` before opening
`SlabIO` on it. `SlabIO` routes dataset geometry (`lrx_phdf5_dataset_geometry`)
and `read_small` (`lrx_phdf5_read_whole`) strictly through the live FFI handle;
a library built without those entry points raises `RuntimeError` (rebuild the
FFI leg — there is no serial-h5py fallback).

---

## Availability {#availability}

`_FfiBackend` runs `assert_available()` before touching the inode (cached once
per process via `probe_availability(platform=None)`):

1. **Library:** probes BOTH `lorrax_phdf5_write` AND
   `lorrax_phdf5_write_independent` on the mesh's platform (`CUDA`, `ROCM`, or
   `cpu`). Failure reasons distinguish `"unknown target"` (rebuild leg),
   `"could not be loaded"` (fix library closure / `LD_LIBRARY_PATH`), and
   `"does not export"` (stale `.so` first on path).
2. **MPI bootstrap:** succeeds immediately with zero subprocess if MPI is
   already initialized in-process (`_mpi_already_initialized`) or a launcher
   env var (`PMI_*`, `PMIX_*`, `PALS_*`, `HYDI_CONTROL_FD`) is present;
   otherwise probes `lrx_phdf5_init_mpi[_host]` in a throwaway subprocess
   (protecting against Intel MPI aborting in-process without PMI).

Failure raises `SlabIO REFUSED: this stack cannot write one tile per rank`
naming stage, geometry, and fix. `probe_read_availability(platform=None)` is
the uncached probe for `lorrax_phdf5_read_kchunk_union`.

---

## Launcher requirements {#launcher}

- **One process per device:** 2-D `('x', 'y')` mesh with
  `px·py == jax.process_count()`; `ffi.io.open_file` refuses otherwise.
- **One shared directory:** writable opens at `P > 1` run a once-per-directory
  rank-0 nonce write + all-rank readback; failure refuses on every rank
  (`GATE io_global_commit`, stage `SlabIO.shared_directory`).
- **MPI world == JAX world:** on the first collective open, `_assert_mpi_world`
  queries `MPI_Comm_size(MPI_COMM_WORLD)` via ctypes (detecting Open MPI vs
  MPICH ABI by `ompi_mpi_comm_world` symbol presence). Any mismatch refuses
  unconditionally on every rank (catches PMI-mismatched singleton MPI); an
  unprobeable `libmpi` logs a warning.
- **`MPI_THREAD_MULTIPLE`:** mandatory for the collective lane's worker thread;
  a lower granted level aborts before any collective
  (`src/ffi/cpp/common/mpi_thread_guard.h`).
- **Site launch contracts:** see
  [Perlmutter](../environment/machines/perlmutter.md),
  [Frontier](../installation/frontier.md), and
  [Frontera](../environment/machines/frontera.md).

---

## Striping, DVS gate, and collective I/O {#tuning}

<a id="defaults"></a>
**Collective vs independent transfers.** Bulk writes follow `_write_route`
(independent row-block pieces >= 1 MiB, else collective `H5Dwrite`).
`read_slabs` decides per call identically across ranks: whole-trailing-dim
windows (WFN band blocks) use independent MPI-IO; short strided windows
(tangential bank rectangles) stay collective. Metadata ops are independent,
alignment is 4 MiB, and ROMIO collective-buffering hints are left to ROMIO.

**DVS collective write gate (`GATE collective_write_on_dvs`).** Cray DVS serves
collective MPI-IO at stripe width 1 (~70 MB/s). On writable `_FfiBackend`
handles, `SlabIO.create_dataset` checks `file_io.paths.dvs_reason(path)`
(`/proc/self/mounts` fstype `dvs` or site profile `[filesystems]
compute_dvs_roots`) and refuses any dataset exceeding
`DVS_COLLECTIVE_LIMIT = 1 GiB`. Fix: place the output directory (or `tmp/`
symlink) on striped scratch (`$PSCRATCH` on Perlmutter).

**Striping policy (`file_io.commit_state._stripe_policy(nranks)`):**

```
striping_factor = clamp(nranks, 4, 128)
striping_unit   = power of 2 nearest in log2 to (nranks/16) MiB, clamped to [1, 4] MiB
                  → 1 MiB (< 22.6 ranks), 2 MiB (to 45.3), 4 MiB (> 45.3)
```

ROMIO sets `cb_nodes = min(striping_factor, nranks)`. Python
(`commit_state._stripe_policy`) and C++ (`phdf5/context.cc::stripe_policy_*`)
derive the identical policy independently; `_FfiBackend` does **not** re-export
env vars (respecting `runtime.env_guard`). Explicit overrides:
`LORRAX_PHDF5_STRIPE_COUNT` (non-negative integer; `0` disables hints; negative
refuses) and `LORRAX_PHDF5_STRIPE_SIZE_FS` (`<number>[k|M|G]`). Serial h5py
writers creating large files call
`file_io.commit_state.prestripe_new_file(path, expected_bytes=...)` (uses
`size_aware_stripe_policy` + native `LL_IOC_LOV_SETSTRIPE` ioctl, falling back
to `lfs setstripe`) so later parallel reads are not pinned to 1 stripe.

**Inode layout:** `"w"` unlinks `path` on rank 0 + barriers so `H5Fcreate`
makes a fresh striped inode (unlink failure refuses; truncation would keep old
striping). After `"w"` create, rank 0 checks `lustre.lov` xattr and warns on
mismatch. On `"r"` opens >= 1 GiB, rank 0 logs the inode's actual stripe layout
and warns on 1-stripe files; large `read_slab` calls emit non-blocking `START`
/ 60 s `PROGRESS` / `COMPLETE` heartbeats on rank 0.

**Measuring:** `LORRAX_DEBUG_PRINT=1` enables both ROMIO hint dumps and
`file_io.io_timing.SlabIOTiming` (writes per-rank `slab_io_timing.rankNNN.log`
with API wall + native `lrx_phdf5_close_timed` H5D totals). Measure cold reads
on a disjoint node set from the writer.

---

## Restart bundles {#restart}

`tmp/isdf_tensors_<N_μ>.h5` is written at logical μ extent by
`file_io.tagged_arrays.write_restart_state_to_h5` (readable at any `P`) and
read by `file_io.restart_bundle.read_restart_state_from_h5` (current schema
**v3**, `RESTART_FORMAT_VERSION = 3`; legacy **v2** stays readable). Reduced-q
writes authenticate pre-unfold captures; paired centroid conversions use
`PackedCentroidBasis.{pack,unpack}_operator`. The reader never holds h5py and
SlabIO open together:

1. **One rank-0 serial pass (`rank0_read_payload` + `open_h5_settled`).**
   Validates `lorrax_io_committed`, schema v2/v3 (`_require_current`),
   band-window/Coulomb-policy/centroid stamps, dataset shapes, and q-IBZ unfold
   tables, broadcasting metadata once across ranks.
2. **One `SlabIO(mode="r")`.** Reads:
   - `V_qmunu`, `S_qmunu`, `V0_noG0_munu` at `P(…, "x", "y")` (padded μ carrier,
     unfolded if q-IBZ, or retained as `QirrOperator` if `retain_v_wedge=True`);
   - `psi_parent_y` `(nk, n, s, μ)` (and `psi_parent_y_transverse` when
     present) at face sharding `P(None, "x", None, "y")`, then derives
     `psi_mun_parent` `(nk, s, μ, n)` at `P(None, None, "x", "y")` on device
     via `_psi_nmu_to_mun_program` (one point-to-point `to_transpose_partner`
     swap of `1/P` bytes on square meshes, zero all-gather — v3 drops the
     duplicate on-disk `*_mun` dataset);
   - small replicated `G0_mu_nu` and `enk_full` via `read_small`, staged
     process-locally via `device_put_process_local`.

Refused before data reads: spinor extent outside `{1, 2, 4}`, mismatched
charge/transverse parent counts, or `n_rmu_transverse_logical` disagreeing with
the dataset's μ extent.

---

## The per-rank streamed tier {#streamed-tier}

`file_io.slab_io.StreamedBank` (`file_io/_slab_io_rank.py`) stores write-once,
read-once per-device `(μ_X, ν_Y)` operator tiles with no inter-rank data
movement (used by tangential `chi`, `moments`, and `bank_<field>` stores; tier
selection in [`memory-model.md`](memory-model.md#streamed-chi-bank) and
[`tangential_model.md`](tangential_model.md#1-one-map)). Every lifecycle call
ends in `agree_io_error` across all ranks.

| `kind` | store per device |
|---|---|
| `host` | anonymous pre-faulted `mmap` buffer |
| `file` | `<run dir>/<label>_tangential/streamed_bank/<label>.<device id>` (unlinked immediately after open; 4 × 4 MiB Lustre pre-stripe via `prestripe_new_file`, `O_DIRECT` with buffered fallback, `fallocate` where supported) |

- **Layout & integrity:** each segment's `[q, rows, cols]` tile is page-padded
  and stored contiguously per output (`output·S + segment_start`), with a
  device-computed 64-bit digest per `(output, q)` verified on read.
- **Write/Read pipeline:** `put` drains asynchronously in 64 MiB pieces (at
  most 4 staged per rank, 2 live segment carries, 4 I/O threads; piece programs
  compiled on the calling thread in program order and serialized through
  `_OFFLOAD`). `commit` syncs; `reader(spans, run=...)` prefetches and verifies
  each output or q-span.
- **Capacity probe:** one creation-time all-gather checks free space and Lustre
  user quota (`lfs quota`) minus sparse-file promises; insufficient space sets
  `fits = False` and refuses (`GATE streamed_bank_capacity`) before compute so
  callers fall back.
- **Cleanup:** files unlink on open (reclaimed even on `SIGKILL`).
  `remove_stale_streamed_banks` cleans legacy directories once at first map.

| refusal | cause |
|---|---|
| `GATE streamed_bank_capacity` | disk/quota or `fallocate` cannot hold store; caller falls back (writing to a refused store raises) |
| `GATE io_global_commit … streamed_bank.commit` | drain failed on some rank |
| `GATE streamed_bank: … unread` / `short read` / `do not match their write digests` / `were not all written` | read/integrity failure on the named outputs and rows |

---

## Control operands and handle validation {#stream-race}

**Handler ABI >= 7/8 posted-control contract:** `read`, `read_multi`,
`read_kchunk_union`, `write`, and `write_independent` take **no device control
operands**. SlabIO posts `{ctx, ds_id, …}` through `lrx_phdf5_post_control`
keyed by this rank's donated destination (reads) or operand (writes) buffer
address; a missing entry refuses (`GATE phdf5_posted_control`). One compiled
`shard_map` serves every file, dataset, and process with zero D2H copy or
`xla_stream` sync. Union reads (`read_slabs`) post only this rank's window
counts and record a device-side order fence; file-order pieces compute starts
from a device-resident counter.

- **Handle validation:** every `PhdfCtx` handle is checked against the library's
  live registry before dereference; an unknown or closed handle refuses with
  *"stale or foreign ctx handle -- stream race or double close"*.
  <a id="s1"></a>A second close logs the same diagnosis and tears nothing down.
- <a id="s3"></a>**Stale library:** *"logical slab out of bounds"* with nonzero
  `offset_base` on a zero-offset call or `[descriptor forensics]` indicates a
  stale pre-stream-sync `.so`.
- <a id="odr-host-so"></a>**3-leg ODR isolation:** each leg uses a distinct
  struct tag (`PhdfCtxHostV2`, `PhdfCtxCudaV2`, `PhdfCtxRocmV2` in
  `src/ffi/cpp/phdf5/ctx.h`), `_host` C ABI suffixes on CPU, and
  `exports_{cuda,rocm,host}.map` version scripts. Check live processes with
  `src/ffi/cpp/gate_one_odr.py`.

---

## The operation journal {#journal}

Opt-in per-rank line-buffered log written **before** every HDF5 call so a
native crash leaves the exact op, path, and `ctx` handle
(`src/file_io/h5_journal.py`):

- **Toggle:** `LORRAX_H5_JOURNAL`: `0` off (default), `1` on, `sync` fsync
  every line (segfault capture); any other token refuses.
- **Output:** working directory `h5_journal.rank<R>.log`; 256-line crash ring
  dumped to `h5_journal_crash.rank<R>.txt` on registry refusal, exception
  crossing a SlabIO method, or exit after a journaled refusal.
- **Line format:** `t=<monotonic.6f> rank=<R> stack={h5py|ffi} op={open|close|create|read|write|attr_r|attr_w} path=<abs> handle=<id-or-ctxptr> ds=<name|-> off=<t> cnt=<t> mode=<r|w|a|-> owner=<live-verdict> rc={ok|refused:<40 chars>}`.
- Journal I/O errors disable the journal with one warning and never abort a run.

---

## Refusals {#failures}

| message (abridged) | cause | fix |
|---|---|---|
| `SlabIO REFUSED: this stack cannot write one tile per rank` | [availability](#availability) failed at `loader`, `probe`, or `mpi` | follow the stage fix printed in the refusal |
| `GATE collective_write_on_dvs` | collective dataset > 1 GiB (`DVS_COLLECTIVE_LIMIT`) on a Cray DVS mount / `compute_dvs_roots` | move output or `tmp/` symlink to striped scratch (`$PSCRATCH`) |
| `GATE slab_io_write_finite` | non-finite element in `write_slab(..., require_finite=True)` | fix upstream NaN/Inf; nothing written by failing rank |
| `GATE phdf5_posted_control` | missing posted control entry or > 1 device per process on FFI tier | use one process per device; rebuild matching FFI leg |
| `GATE slab_io_read_multi` | FFI library lacks `lorrax_phdf5_read_multi` (HDF5 >= 1.14) | rebuild FFI leg |
| `MPI_Comm_size(MPI_COMM_WORLD)=… != jax.process_count()=…` | launcher PMI flavour mismatches MPI library | use the site's certified launch line ([launcher](#launcher)) |
| `mesh p×q=… != jax.process_count()` | non-emulated mesh not 1 device/process | launch 1 process per device |
| `MPI granted thread level … < MPI_THREAD_MULTIPLE` (abort) | MPI initialized below `THREAD_MULTIPLE` | use certified launch |
| `phdf5 …: control operand must be int64` | `jax_enable_x64` off | call `runtime.bootstrap()` |
| `LORRAX HDF5 one-owner-per-file refusal` | live cross-stack h5py + FFI handles, one writable | close the other handle first |
| `this path is already open with mode=…` / `already has a live context` | second `SlabIO` on open path (not both `"r"`) | close the first handle |
| `SlabIO mode='w': could not replace existing file` | rank-0 unlink failed | delete file or fix permissions |
| `phdf5 ensure_dataset: dataset '…' already exists with shape …` | shape or dtype conflict | `mode="w"`, new name, or delete file |
| `GATE slab_io_foreign_mesh` | sharded operand on foreign mesh | produce on run's `mesh_xy` (or `gather_to_host` for O(1) data) |
| `global_shape=… contradicts the dataset's extent` | conflicting `global_shape` on known dataset | omit `global_shape` |
| `slab shape must be non-empty` | `read_slab` on scalar | use `read_small` |
| `logical slab out of bounds` / `stale or foreign ctx handle` | OOB offset/`valid_shape`, double close, or stale `.so` | fix request, close once, or rebuild FFI |
| `GATE io_global_commit: … failing rank=R` / `not globally committed` | rank write/close/commit error, unshared dir, or incomplete file | inspect rank R's error; rebuild in a clean run directory |
| `SlabIO mode='r' acquired deferred write metadata` | `write_attr`/`stamp_dataset_attrs` on `"r"` handle | open with `mode="a"` |
| `LORRAX_PHDF5_STRIPE_COUNT` / `_SIZE_FS` invalid | negative count or bad size suffix (e.g. `4MiB`) | positive int / `<N>[k|M|G]`, or unset |
| `loaded FFI library lacks lrx_phdf5_dataset_geometry` / `lrx_phdf5_read_whole` | stale FFI library missing metadata entry points | rebuild FFI leg |
| `Input key 'slab_io'` / `'use_ffi_io'` `… must be removed` | retired deck key | remove line from deck |

### Direct host metadata reads

`file_io.slab_io.quiesce_pending_io()` drains already-submitted work on the
process's shared HDF5 lane (queued writes and in-flight native async reads)
without starting a worker, opening a file, or communicating when idle. Direct
h5py metadata readers call it before reading or closing on the single host
submission thread.
