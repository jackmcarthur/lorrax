# The FFI env-gate contract (`ffi.gate.Gate`)

One resolver for every env-gated, rank-local FFI capability: a handler called
inside somebody else's `shard_map`, holding no communicator. Source:
`services/lxkit/src/lxkit/gate.py` (stdlib-only at import); `src/ffi/gate.py`
re-exports the same objects with `Gate.probe` bound to `ffi_loader.probe_target`.
The one gate defaults on, and a missing library refuses at startup; XLA is the
reference path every native handler is gated against
([decisions](../architecture/decisions.md#xla-reference)).

## Available gate & startup entry points — reuse instead of re-implementing

| helper / object | module | role |
|---|---|---|
| `Gate` (`mode`, `enabled`, `platform_ok`, `require`, `resolve`, `enforce`) | `ffi.gate` / `lxkit.gate` | strict grammar, rank-disciplined announce-or-refuse for rank-local env dials |
| `device_vendor`, `mesh_ffi_platform`, `platform_from_env`, `dial_key`, `rank_id`, `rank0`, `announce_once` | `ffi.gate` / `lxkit.gate` | vendor/leg detection (never inspect `device.platform == "gpu"`), cache keys, rank-0/local logs |
| `GATE`, `gemm_ffi_enabled`, `require_gemm_ffi`, `gemm_batch` | `ffi.gemm` | `LORRAX_BANDS_GEMM_FFI` (CPU-only host CBLAS batched GEMM for `contract_bands`) |
| `require_kconv`, `kconv_backend`, `stage_nvrtc_headers`, `require_fourier_plan` | `ffi.fft` | vendor-selected startup enforcement, readiness stamps, KV-store demotion, non-blocking header staging |
| `is_lg_project_available`, `lg_project_local`, `xla_reference` | `ffi.lg_project` | dial-free probe + call for `lorrax_lg_project` (CUDA/ROCm/CPU) |
| `locate_library`, `open_and_attest`, `native_closure_identity` | `lxkit.native_provider` | ABI-15 + dependency-closure enforcement (`dl_iterate_phdr` + node-local SHA-256 cache) |

## Active `Gate` dials

| gate | declared in | platforms | default | `=0` (`off_policy`) |
|---|---|---|---|---|
| `LORRAX_BANDS_GEMM_FFI` | `ffi/gemm.py` | cpu | `on` | `fallback`: announced, uncertified XLA einsum arm, retained because `extra="minor"` cannot ride a batched GEMM ([vendor GEMM](vendor_gemm_service.md)) |

On GPU legs (`CUDA`, `ROCM`) this dial does not exist (`silent_platform_demote`):
XLA's dot already calls cuBLAS / rocBLAS.

**Non-`Gate` startup routes (`runtime._enforce_required_ffi`, step 6b):**
- **k-convolution (`ffi.fft.require_kconv(mesh)`):** vendor-selected, never an env dial.
  - `CUDA` (`mathdx`): enforces sm_80+ (`GATE cuda-sm80`), `nvidia-mathdx` headers (`GATE mathdx-headers`), all `KCONV_TARGETS`, then verifies the content-keyed readiness stamp or runs the fast (~25 ms) ctypes `lrx_kconv_probe_toolchain`. For `gw.*`/`bse.*` drivers, startup kicks off non-blocking `stage_nvrtc_headers()` into `/tmp`.
  - `ROCM` (`xla` router with `kdft` factories): requires `_ROCM_KLEAD_TARGETS` + `_ROCM_KBOX_TARGETS`, then checks `_probe_kdft`'s content-keyed readiness stamp `(device_kind, hiprtc_version, liblorrax_ffi_rocm_sha256)` before running the 2×1×1 hipRTC probe.
  - Both GPU probes use `_demote_if_any_failed` over `common.collectives.all_gather_processes` (host KV-store gather — no GPU collective program) so any per-rank failure demotes every rank uniformly to XLA and logs via `common.jax_compile_cache.record_demotion`.
  - `cpu` (`plan`): requires `lorrax_mklfft_flat_k` and `lorrax_mklfft_gw_conv` and runs `_probe_host_engines` (2-point FFT + 1×1 GEMM when `LORRAX_BANDS_GEMM_FFI` is on; refuses `GATE plan-engine`).
- **`LocalFourierPlan` (`ffi.fft.require_fourier_plan(mesh)`):** probes `FOURIER_PLAN_TARGETS[leg]` (`lorrax_fourier_plan_mathdx` on `CUDA`, `lorrax_fourier_plan_rocm` on `ROCM`).

Every operation's engines, gate and code: [kernel operations](../architecture/ffi_layout.md#kernel-operations);
every target: [kernel catalog](../architecture/ffi_layout.md#kernel-catalog).

## API

```python
GATE.mode()          -> "on" | "off"            tier 0: grammar
GATE.enabled()       -> bool                    tier 1: lexical, no backend init
GATE.platform_ok(m)  -> bool                    does this mesh's platform have a backend
GATE.require(m)      -> platform                tier 2: announce or refuse
GATE.resolve(m)      -> platform | None         tier 2, mode-aware
GATE.enforce(m)      -> platform | None         tier 2, startup
```

### Grammar

| mode | spellings |
|---|---|
| `off` | `0` `off` `false` `no` |
| `on` | `1` `on` `true` `yes` |

Unset or empty maps to the gate's `default`. The vocabulary is two-valued, so
`=auto` is a grammar error. A value outside it is announced once, on the rank
that read it, and resolves to the **default**: with `off` able to refuse, a
typo resolving to `off` would kill a run. `Gate.__post_init__` refuses a
declared mode with no resolver branch.

### The platform key

`lxkit.mesh_ffi_platform(mesh)` reads the vendor from the first device's
client (`lxkit.device_vendor`: `client.platform`, `client.platform_version`,
`device_kind`), never from `device.platform`, which is `gpu` for every GPU
vendor, and maps it to its leg's key in `lxkit.LEGS`: `cpu` -> `cpu`,
`cuda` -> `CUDA`, `rocm` -> `ROCM` ([platform legs](../architecture/ffi_layout.md#platform-legs)).
A vendor with no leg (an unrecognised GPU, a TPU) passes through unmapped, so
no gate or loader selects a native target there; a declared leg whose `.so` is
missing or fails closure/ABI attestation refuses by naming its `.so` and fix.
Before the backend exists, `lxkit.platform_from_env()` reads the same key from
`JAX_PLATFORMS`. Covered by `tests/unit/test_unit_runtime_and_closure.py`,
`tests/gates/test_kconv_xla_gate.py`, and `tests/subsys/test_subsys_kconv_rocm.py`.

### Two tiers

| | tier 1 `enabled()` | tier 2 `require` / `resolve` / `enforce` |
|---|---|---|
| reads | the env var only | the live `mesh.devices` |
| initialises the JAX backend | no | already initialised (it has a mesh) |
| callable before `jax.distributed.initialize` | yes, and must be | no |
| used for | kernel-cache keys at factory time | the lowering decision and refusals |

Consumers key kernel caches on `enabled()` (`gw.ppm_tau_kernel`'s
`pipeline_key`/`cache_key`), and those factories can run before the
distributed runtime exists, so tier 1 may not probe or read a platform.
`enforce(mesh)` runs once per gate from `runtime.initialize_communicator_stack`
right after the mesh exists, so a missing library refuses at startup, not at
the first kernel factory mid-run.

### Refusals

`require(mesh)` raises `RuntimeError` when the mesh platform is not in
`platforms` (naming the platform and why the dial is scoped that way), or when
`ffi_loader.probe_target` finds the handler unusable. The probe's reason is
quoted verbatim: *unknown target*, *library could not be loaded*, and *loaded
but does not export* have three different fixes, and only the last means
rebuild. `require()` is mode-independent: it answers whether this mesh can
serve this handler, which is also what a directly constructed wrapper asks.

Refusal is two-phase. Platform and handler are checked at resolve time;
operand dtype, rank and extent are trace-time facts and are refused in the
wrapper body (`contract_bands._ffi_dtypes_ok`).

### Who announces

One question decides: can the decision differ per rank?

| decision | per-rank? | speaks |
|---|---|---|
| platform out of scope, handler resolved | no | rank 0 (`scope="rank0"`) |
| env grammar error, failed probe | yes (env and `LD_LIBRARY_PATH` are per-process) | the rank it happened on (`scope="local"`), `[rank N]`-prefixed on ranks ≥ 1 |

Silence is allowed only when declared: `silent_platform_demote` is the recorded
reason, not a boolean.

`gate.rank_id()` reads the launcher's rank, `SLURM_PROCID` → `PMI_RANK` →
`OMPI_COMM_WORLD_RANK` (the same order as the C++ `announce_here()`), and
falls back to `jax.process_index()` only when none is set. It never calls
`jax.process_index()` first: that initialises the XLA backend and would break
tier 1.

## Adding a dial

1. Declare the `Gate` in the FFI subpackage that owns the handler, next to its
   `ffi_call`, never at a consumer.
2. Give it the narrowest honest vocabulary. `auto` only with a named
   capability test and a certified off path.
3. Write the messages: harnesses grep the announce lines, and a refusal must
   name the fix ([quality patterns](QUALITY_PATTERNS.md) #6).
4. Export `<dial>_enabled()` and add it to every consumer's kernel cache key.
5. Wire `enforce` into startup if the layer is required.
6. Gate it: grammar, announce strings, refusal texts, and that an off dial
   loads no library, each with a deliberately broken twin that must fail; a
   cell whose twin passes is void, not green. Run on both platforms.

## What stays outside `Gate`

`distrib_la.resolve` ([distrib_la backends](../services/distrib_la/backends.md)) serves
distributed solvers that hold an MPI/BLACS/NCCL communicator. Its selection
input is a function argument (`plan(op, mesh, backend=, n=)`), it resolves in
one phase because it receives `n`, and its process-coverage and mesh-geometry
guards would be permanent no-ops for a rank-local handler. The split is by
what the backend is: `plan` for communicator-holding solvers, `Gate` for
rank-local dials. The C++ handlers share no base class; the shared resolver is
Python policy only.
