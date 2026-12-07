# `LocalFourierPlan`: the local transform service

```python
from common.fourier_plan import LocalFourierPlan
y = LocalFourierPlan(N, axes, sign=-1, norm=n)(x)      # ≡ jnp.fft.fftn(x, axes=axes, norm=n)
y = LocalFourierPlan(N, axes, sign=+1, norm=n)(x)      # ≡ jnp.fft.ifftn(x, axes=axes, norm=n)
```

Source: `src/common/fourier_plan.py` (separable plans + `GEMM_CROSSOVER`),
`src/common/fft_helpers.py` (box & k-axis FFT facade), and `src/ffi/fft.py`
(`fourier_plan_ffi`, `make_plane_fft_gather`, `prewarm_fourier_pair`).

## Available local / spatial FFT entry points — reuse instead of re-implementing

| need | entry point | backend (CUDA / ROCm / CPU) | notes |
|---|---|---|---|
| Separable 1–3-D local DFT with `in_support`/`out_support`, `out_perm`, or Bloch phases (`pre_kvecs`/`post_kvecs`) | `common.fourier_plan.LocalFourierPlan` | `lorrax_fourier_plan_mathdx` / `lorrax_fourier_plan_rocm` / XLA | complex128; mixes vendor GEMM (or cuBLASDx pair) + 1 FFT group per `GEMM_CROSSOVER` |
| Route-G 2-D plane FFT scattered from compact cylinder `F (..., n_col)` | `LocalFourierPlan(..., in_gather=(plane_from_col, n_col), mesh=mesh)` or `ffi.fft.make_plane_fft_gather` | mathdx mode 10 / `kdft` mode 10 / XLA static-run concat + `local_fftn3` | slab form `plan(F, start, size)`; zero plane never written |
| Full-box 3-D FFT inside `shard_map` (ψ(G)↔ψ(r), densities, mtxels) | `common.fft_helpers.local_fftn3`, `local_ifftn3` | XLA `fft` (cuFFT / hipFFT / XLA:CPU) | never call `jnp.fft.*` directly in stage kernels; AST-gated by `tools/lint/test_fft_shardmap_context.py` |
| Auto-partitioned full-box 3-D FFT wrapper | `common.fft_helpers.make_sharded_fftn_3d`, `make_sharded_ifftn_3d` | wraps `local_{i,}fftn3` in `shard_map` | trailing 3 box axes must be replicated (`None`) |
| Background CUDA prewarm of cuBLASDx fused pair / mode 10 | `ffi.fft.prewarm_fourier_pair`, `prewarm_plane_fft` | CUDA `rtc::PrewarmPool` (urgent queue) | called automatically at `LocalFourierPlan` build & `gw_jax` WFN open |

## Contract

`N` holds the full extents aligned with `axes` (at most 3). `x` must be complex128. The plan computes

```text
y = R_out · F_{sign,norm} · E_in · x
```

- **Supports.** `in_support={ax: idx}` means `x` holds only the indices `idx mod N` on that axis, and every other index is zero. `out_support={ax: idx'}` returns only the indices `idx'`. A sphere enters through its tight bounding box, one index set per axis. An index repeated in an input support refuses. A support that lists the whole axis in order is no support: that axis is full.
- **`out_perm`** returns `jnp.transpose(y, out_perm)`.
- **Separable Bloch phases (`pre_kvecs`, `post_kvecs`).** `plan(x, pre_kvecs=..., post_kvecs=..., pre_phase_sign=1, post_phase_sign=1)` multiplies the input and/or output by $\exp(\mathrm{sign}\cdot 2\pi i \sum_a k_{\mathrm{vec}}[:,a]\cdot \mathrm{idx}_a/N_a)$ along `axes` (`kvecs` float64 `(n_k, len(axes))`, leading batch divisible by `n_k`). Both `lorrax_fourier_plan_mathdx` and `lorrax_fourier_plan_rocm` fuse these phase factors inside the custom call (on ROCm, if the plan starts with a GEMM stage, `pre_kvecs` is applied on input before the call so the static workspace query stays phase-independent). Not supported on `in_gather` plans.
- **`in_gather=(plane_from_col, n_col)`** (with `mesh`, over axes `(-2, -1)`, forward, `'backward'`) takes a cylinder `x (…, n_col)` and returns the `(n_b, n_c)` plane's transform without writing the zero plane. The slab form `plan(F, start, size)` reads `F[:, start:start+size]` in place. On CUDA this routes to `lorrax_mathdx_plane_fft_gather` (mode 10, coprime Good–Thomas or non-coprime Cooley–Tukey splits ≤ 40); on ROCm to `lorrax_kdft_plane_fft_gather` (coprime splits ≤ 40, excluding `KDFT_PLANE_FFT_SLOW_AXES = (32,)`); elsewhere to static-run concatenate + `local_fftn3`. Chosen once at build and announced; rules are in [k-convolution mode 10](../architecture/kconv.md#mode-10).

## Per-axis backend & legs

An axis of extent `N` with `n_in` input and `n_out` output indices is a GEMM with the stored matrix `A[j', j] = s·exp(sign·2πi·(idx'[j']·idx[j] mod N)/N)` (built once in float64, the phase index reduced exactly) iff

```text
full axis:       N ∈ full[kind]
supported axis:  N ∈ sup[kind]  (sup12[kind] for 1–2 axes)  and  n_in·n_out ≤ κ[kind]·N²
                 (subject to restrict_gemm=True when only out_support is present)
```

and otherwise joins the one FFT group. `GEMM_CROSSOVER` in `src/common/fourier_plan.py` holds `(full, sup, κ, sup12[, restrict_gemm, native_fft])` per `device_kind` prefix:

| `device_kind` prefix | full | sup (3-D) | κ | sup12 (1–2-D) | `restrict_gemm` | `native_fft` |
|---|---|---|---:|---|---|---|
| `"NVIDIA A100"` | `∅` | `16..128` | `0.54` | `32..128` | `True` | `False` |
| `"AMD Instinct MI250X"` | `∅` | `12..80` | `0.54` | `16..128` | `False` (restrictions stay FFT) | `True` (FFT-only plans run on device leg) |
| unknown / CPU | `∅` | `∅` | — | `∅` | — | `False` (all axes FFT, XLA leg) |

Stages run shrinking GEMMs first, then the FFT group (embed, transform, restrict), then expanding GEMMs (`plan.stages` lists `(axis, 'gemm'|'fft', n_in, n_out)`).

**Lowering legs (`self.leg` and `jax.lax.platform_dependent`).**
- `self.leg = None if gemm or native_fft else "xla"` (plans with `pre_kvecs`/`post_kvecs` also lower via `platform_dependent` whenever a device leg is present).
- On **A100**, a plan with no GEMM stage takes the XLA leg (`plan.leg == 'xla'`), because remap + cuFFT is 1.20–1.33× XLA's take-embed + cuFFT on 24²–80² and 24³–64³ sphere→box plans (claim 2786). On **MI250X**, `native_fft=True` keeps FFT-only plans on `lorrax_fourier_plan_rocm` (measured 0.56–1.00× XLA).
- **CUDA (`lorrax_fourier_plan_mathdx`):** cuBLAS ZGEMMs, the NVRTC-built fused cuBLASDx pair when the two trailing axes are back-to-back GEMMs and fit opt-in shared memory (prewarmed urgently at construction via `_prewarm_fourier_pair` → `lrx_fourier_plan_prewarm_pair`), and one cuFFT group.
- **ROCm (`lorrax_fourier_plan_rocm`):** rocBLAS ZGEMMs (no fused pair), one hipFFT group, and hipRTC remap, with its temporary intermediate/vendor arena returned as an explicit trailing `uint8` FFI result sized by `lrx_fourier_plan_workspace_bytes` (ABI ≥ 14, counted directly by XLA buffer assignment).
- **XLA / CPU:** `tensordot` for GEMM axes and one `local_fftn3`/`local_ifftn3` call.

[`ffi_layout.md`](../architecture/ffi_layout.md#local-fourier-plan-localfourierplan) owns both device legs' kernels, caches, arena queries, refusals and determinism.

## Cost & platform projection

The fused pair keeps the intermediate in shared memory: at Fe 25³ (K = 13) the whole sphere→box plan is 0.80× the cuBLAS chain and box→sphere 0.64× (0.40× and 0.48× the cuFFT arm). A supported-axis GEMM replaces three passes (zero-fill embed, transform, restrict) with one (A100: 0.45–0.87× the FFT arm at N 16–128 for `n_in·n_out/N² ≤ 0.54`, 2-D from N = 32; MI250X: embedding GEMM 0.38–0.88× 3-D N 12–80, 0.40–0.94× 2-D N 16–128). Full axes stay FFT. The `in_gather` plane form avoids writing the zero plane (1.5–2.3× faster than concat + cuFFT 2-D at 24–100; 1.32× on MI250X Fe 25² slab).

Device projection (FP64 tensor throughput / HBM bandwidth):
- **H100/H200:** 20 and 14 flop/B vs 12.5 on A100; supported-axis window should be at least A100's, pair fits up to ~64³ in 227 KiB.
- **B200/GB200:** ~5 flop/B; window may shrink.
- **B300, sm_86/89/120:** ~1 TF FP64; complex128 FFT is compute-bound (empty full-axis slot reserved for unmeasured emulated ZGEMM).

## Refusals & gates

- `GATE fourier-plan-contract`: not complex128, or not 1–3 axes, at construction, on every platform.
- Missing `lorrax_fourier_plan_mathdx` (CUDA) or `lorrax_fourier_plan_rocm` (ROCm) at construction when that leg is present (`_require_target`), or missing `lrx_fourier_plan_workspace_bytes` (`GATE fourier-plan-workspace`).
- For `in_gather`: `GATE plane-fft-dtype`, and `plane_from_col` entries outside `[0, n_col]`.
- The fused pair's `nvidia-mathdx` wheel is checked at construction (`ffi.fft.pair_build_attrs`, `PAIR_MATHDX_WHEELS = ("25.6.0",)`). An unvalidated wheel announces `fused pair off` and runs GEMM pairs via the cuBLAS chain without refusing.
- Device-leg refusals (`GATE fourier-plan-int32`, `GATE mathdx-headers`): [`ffi_layout.md`](../architecture/ffi_layout.md#local-fourier-plan-localfourierplan).
- Gates: `tests/test_fourier_plan_xla_gate.py` (CUDA & ROCm vs XLA, 1e-12), `tests/test_rocm_fourier_workspace_cpu.py`, `tests/test_w18_lane1_prewarm_hlo_vcoul.py`.

## Reference patterns (NVIDIA)

- Mode 10's structure is cuFFTDx's `05_fft_Xd/fft_3d_box_single_block`: volume in shared memory, thread FFTs per line, one sync per pass, coalesced store, plus row sparsity and multi-plane blocks.
- nvmath-python's FFT "truncation" (`examples/fft/truncation.py`) is a prefix copy followed by a full FFT — not a substitute for supports or `in_gather`.
