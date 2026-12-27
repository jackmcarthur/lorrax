# The k-convolution family

Every k-axis convolution and transform routes through `src/ffi/fft.py`
(re-exported by `common.fft_helpers`): $\chi_0(\tau)$, $\Sigma = G \star W$,
ISDF $C_q$, BSE $W$, and Route-G plane FFTs ([μ-batch fit](zeta_fit_mubatch.md),
[FFI layer](ffi_layout.md), [Symmetry §2](../theory/symmetry.md#2-the-parent-k-domain)).
Flat $k$ is C-order ($k_z$ fastest; `complex128` unless noted).

### Why one fused pass {#why-fused}

Fused CUDA/ROCm kernels keep column tiles in SMEM/LDS (or warp registers for
`m1reg`/`WarpFft3D`) from load through both transforms to store, reading and
writing each operand once and cutting split-arm scratch to $\le 1$ GiB vs
2.5–3.2 GB XLA live sets.

## The router {#router}

`ffi.fft.kconv_backend` selects strictly from `lxkit.mesh_ffi_platform(mesh)`
(never an env var; only ROCm A/B debug knobs `LORRAX_KDFT_KBOX_ARM` and
`LORRAX_KDFT_OUTER` exist):

| Leg | Backend & routing rules |
|---|---|
| `CUDA` | `mathdx` (`liblorrax_ffi.so`): NVRTC cuFFTDx/headerless kernels. Falls back to `xla` (1 warning) when `mathdx_refusal` triggers: a one-point grid, axis $> \texttt{KCONV\_AXIS\_MAX} = 40$, 16-col split plane tile $> \text{opt-in SMEM}$, 1-col k-minor tile $> \text{SMEM}$, or failed probe (`_MATHDX_DOWN`). |
| `ROCM` | `kconv_backend` returns `'xla'` while supported factories route to hipRTC $O(N\log N)$ `kdft` (`liblorrax_ffi_rocm.so`): Modes 2–5 (axis $\le 128, N_k \le 10240$), Modes 7/9/11 (axis $\le 40, N_k \le 10240$, Mode 7 single arm, Mode 11 2-D $\le 24$), plain Modes 1/6, coprime Mode 10 (excl. 32), BSE outer (8×8 in half LDS). |
| `cpu` | `plan`: XLA + FFTW3-ABI host handlers `lorrax_mklfft_{flat_k,gw_conv,kconv_klead,kconv_kminor}` ([Host FFTW3 binding](ffi_layout.md#3c-which-fft-engine-the-host-library-binds)). |
| Other | `xla`: dense flat-k DFT GEMM up to `XLA_KDFT_MAX_NK` (`144` ROCm/CPU, `0` CUDA), `jnp.fft` above. |

**Startup (`ffi.fft.require_kconv(mesh)`):** CUDA checks sm_80+ (`GATE cuda-sm80`),
`nvidia-mathdx` headers (`GATE mathdx-headers`), `KCONV_TARGETS`, readiness stamp
(keyed on `sm_arch`, `mathdx_version`, `nvrtc_version`, `.so` SHA-256) or fast
~25 ms ctypes `lrx_kconv_probe_toolchain`, then kicks off non-blocking
driver-scoped `stage_nvrtc_headers()` (`gw.*`/`bse.*` only). ROCm checks
`_ROCM_{KLEAD,KBOX}_TARGETS` + hipRTC readiness stamp (`GATE kdft-probe`). Any
rank failure demotes every rank uniformly via host KV-store `_demote_if_any_failed`
(zero GPU collectives). CPU runs `_probe_host_engines` (`GATE plan-engine`).
`ffi.fft.xla_reference()` forces XLA on any leg for `1e-12` parity gates.
Calling rules: match layout (never transpose), `make_fused_conv_*`/`make_local_*`
are rank-local inside `shard_map`, k axes stay replicated (`None`), and
`make_kconv_klead` returns `KConvStored(prep, apply)`.

## Modes 0–11 and factories {#modes}

One CUDA source (`kconv_mathdx_cuda_ffi.cc`) serves Modes 0–11 via `LRX_MODE`;
`kconv_outer_cuda_ffi.cc` serves BSE outer load/decode.

| Mode (`lorrax_{mathdx,kdft}_…`) | Factory (`common.fft_helpers` / `ffi.fft`) | Operation & operands |
|---|---|---|
| 0 `kconv_pair` | `make_fused_conv_kpair` | Full-k ISDF pair Gram $s F_k \sum_{ab}\phi_l\phi_r \overline{F^{-1} A} F^{-1} B$ |
| 1 `kconv_parent` | `make_fused_conv_kparent` | Raw-parent Mode 0 (`close_conj`, `equal_windows`, `q_sel`, `vertices`; [§ Mode 1](#mode-1)) |
| 2 `kconv_klead` | `make_[local_]kconv_klead` | Stored-kernel $s F_k(F^{-1} T \cdot V_R)$, k-leading (`c128`/`c64`) |
| 3 `kfft_klead` | `make_[local_]kfft_klead`, `make_flat_k_*` | $s F_k^\pm X$, k-leading (`c128`/`c64`) |
| 4 `kconv_kminor` | `make_[local_]kconv_kminor` | BSE ring conv, k-trailing (`out_layout=0\|1`; ROCm workspace queried) |
| 5 `kfft_kminor` | `make_[local_]kfft_kminor`, `get_donated_kfft_kminor` | $s F_k^\pm X$, k-trailing (`c128`/`c64`) |
| 6 `kconv_plane` | `make_fused_conv_kplane` | Route-G plane pair conv: Bloch phase `F`, L/R split, `close_conj`/`q_sel`/`vertices` |
| 7 `kconv_klead_unfold_{kf,xblock}` | `make_kconv_klead_unfold` | Raw-parent $\Sigma = G \star W$ (+ fused `w_tables` Mode 9→7, 6-D multi-bracket `G`; [§ Unfold](#unfold-on-load)) |
| 8 `kconv_klead_lorentz_wparent` | `make_kconv_lorentz_unfold` | Four-current $\Sigma$ unfolding both `G` and `W` ($n_A, n_B \le 4$) |
| 9 `kfft_klead_unfold` | `make_kfft_klead_unfold` | $W/V$ q-wedge → R-space IFFT $s F_k^{-1}(\mathcal L_k \hat O_k \mathcal R_k^\dagger)$ |
| 10 `plane_fft_gather` | `make_plane_fft_gather` (`LocalFourierPlan(in_gather=…)`) | Route-G 2-D plane FFT from compact cylinder ([§ Mode 10](#mode-10)) |
| 11 `kconv_chi_{unfold,unfold_q,vertex}` | `make_kconv_chi_{unfold,vertex}` | Raw-parent $\chi_0(\tau)$ (`acc=None`, `LRX_REAL_ACC` f64, CUDA universal `rows=q`) |
| 2+outer `kconv_klead_outer[_decode]` | `make_local_kconv_klead_outer[_decode]` | BSE $T=\sum_K L R$ + conv + optional fused batched decode & f64 `W_R` ([§ BSE outer](#bse-outer)) |

### k-box stage and CUDA arms {#arms}

Modes 2–5, 7–9, 11, and BSE outer share `cufft/kbox_stage.cuh` + `common/kconv_abi.h`
(odd strides $n_{kz}|1$ and $(n_{kx}n_{ky}(n_{kz}|1))|1$ avoid bank conflicts;
cuFFTDx / headerless `WarpFft3D` on CUDA, compile-time $O(N\log N)$ `kdft::line_reg`
on ROCm). Single-pass holds full groups in SMEM/LDS (zero scratch); split arms
run $(k_y, k_z)$ plane passes + register-fused x-pencil pass (bitwise equal).
Key CUDA arms (`build()`, logged as `arm=`): Mode 1 **`m1reg`** (headerless
`WarpFft3D` for `NK <= 64`, pow2 $\le 8$, `ns <= 2`, `n_vtx == 1`); Mode 7
**`m7f`** (`_kf` k-fastest tables, single arm $n_s \le 2$, supports `LRX_M7W` +
multi-bracket), **`tt`** ($n_s = 4$ tile tables), **`m7s`** / **`arm2`** / **`arm1`**
(split); Mode 9 **`w2`** / `single` / `split`; Mode 11 **`m11f`/`m11q`**
(universal `rows=q` across $n_s \in \{1,2,4\}$ single & split, `LRX_REAL_ACC`).
`gw.gw_jax` overlaps cold compiles via `prewarm_gw_kgrid`
([compilation §2](compilation.md#2-native-kernels-and-nvrtc-images)).

## Unfold on load, `live`, scratch, and placed tile tables {#unfold-on-load}

Modes 7, 8, 9, and 11 unfold full-k rows directly from raw parent tiles
($V_k[i,j] = \mathrm{mph}[k,i]\,S_{\mathrm{row}(k)}[\mathrm{lsrc},\mathrm{rsrc}]\,\mathrm{nph}[k,j]$,
$\hat G_k = U_k V_k U_k^\dagger$) via `symmetry_maps.unfold_load_tables`
(orbit-packed; source `-1` = zero; refuses cross-shard sources; supports
`pair_transpose` `Gt`, `conj_partner`, and `trs_rule="conj"`).

### Unfold consumers {#unfold-consumers}

- **Mode 7:** $\Sigma(\tau)$ (`ppm_tau_kernel`, `mpa.sigma`); accepts `W_prep`
  or raw q-wedge `W_p + w_tables` (`LRX_M7W` Mode 9→7 fusion, zero full-k `W_R`)
  and 6-D multi-bracket `G`. Accepts `store_rows` and `rows=(x0, bx, xs, xn)`.
- **Mode 8:** four-current `sector_sigma` unfolding both `G` and `W`.
- **Mode 9:** q-wedge → R-space IFFT for Modes 2/7.
- **Mode 11:** $\chi_0(\tau)$ and 4-spinor vertex streams; `acc=None` skips
  accumulator read; `complete=True` + `float64` `acc` enables `LRX_REAL_ACC=1`
  (halving HBM traffic); CUDA `rows=q` (`chi_unfold_q`, `n_out == 1`) avoids a
  full-k accumulator.

### Row passes and `live` operand {#live-rows}

Orbit-aligned windows (`gw.subtile_stream.orbit_cuts`, `window_load`) run under
one `lax.scan`. Modes 7, 8, 9, and 11 take optional trailing `live` (`int32[2]`
`[lo, hi)`): dead rows are skipped and zeroed (Mode 11 adds nothing; bitwise
equal to omitting `live` when `[0, rows)`).

### Scratch and placed tile-table args {#tiles}

**Zero HLO literals:** Production callers MUST pass unfold/CCT/LG tables as
placed `DeviceLoadTables` runtime arguments (`load=`, `symmetry_maps.device_load_tables`)
— never baked into HLO literals (eliminating 0.57–6.9 GB HLO bloat that breaks
warm caching and compile times). For CUDA single-arm $n_s = 4$ (Modes 7 & 11),
double-buffered `cp.async` tile tables stage `U_k` in SMEM.

Split arms allocate chunk intermediates via XLA `ScratchAllocator` (priced in
[memory model](memory-model.md#native-handlers)): Mode 7 $\le 1$ GiB
(`GATE mathdx-kconv-unfold-scratch`), Mode 8 $\le \min(\text{output}, 1\text{ GiB})$
(`GATE mathdx-kconv-lorentz-scratch`), Mode 11 `scratch_bytes` default
$\min(\text{parent\_tile}, 1\text{ GiB})$ (`GATE mathdx-kconv-chi-scratch`,
`GATE kdft-kbox-chi-scratch`).
ROCm Mode 4 `out_layout=1` queries its buffer via `lrx_kminor_workspace_bytes_rocm`
(`GATE kminor-workspace-query`); ROCm `LocalFourierPlan` returns an explicit
`uint8` arena ([LocalFourierPlan](ffi_layout.md#local-fourier-plan-localfourierplan)).

## Key specialized modes

### Mode 1: parent-load pair convolution {#mode-1}

Unfolds `D_l`, `D_r` `(n_parent, n_s, μ_loc, n_s, ν_loc)` (`centroid_major=True`
avoids transposing GEMM outputs) directly on load in SMEM-resident row banks
($(2 + n_{\rm vtx})\cdot 16(N_k|1)$ B/row; overflows switch to staged Mode 3).
Supports headerless `m1reg`, `close_conj` (`2*Re`), `equal_windows` (2× fewer
IFFTs), `q_sel`/`q_rows` (2-stage IBZ pruning), and 1–4 stacked `vertices`.
ROCm `kdft` serves plain calls (`close_conj=False, equal_windows=False, q_sel=None, vertices=None`).

### Mode 10: plane FFT with gather-on-load {#mode-10}

Transforms compact Route-G cylinder `F (…, n_col)` onto `(n_b, n_c)` via
`plane_from_col` without writing the zero plane (slab form `fn(F, start, size)`).
CUDA (`allow_noncoprime=True`) selects coprime Good–Thomas or non-coprime
Cooley–Tukey splits $\le 40$ when `16*nb*(nc|1) + 5*nb + 24` fits opt-in SMEM
(up to 100² on A100, 119² on H100; persistent $P_B \le 8$ blocks with `cp.async`).
ROCm (`allow_noncoprime=False`) supports coprime splits $\le 40$ within 64 KiB
LDS, excluding `KDFT_PLANE_FFT_SLOW_AXES = (32,)` (`GATE kdft-plane-slower`).

### BSE outer-product load and decode {#bse-outer}

`make_local_kconv_klead_outer[_decode]` forms $T = \sum_K \Lambda \Xi$ on
DMMA/FMA without materializing $T$ (or $U$ when fusing conduction-band decode
$A = \sum_{a,\mu} \overline{\psi_c} U$), accepting complex128 or real
**`float64` `W_R`** (`LRX_VREAL`, halving BSE $W_R$ HBM) and batched multi-trial
`bt`. CUDA uses `mma.m8n8k4.f64` (`K` padded to 4), `WarpFft3D` (`8 < NK <= 64`),
and `t_groups` wave balancing (`< 2^31` elements/operand). ROCm uses `kdft`
FMA (8×8 box in half LDS; decode stays XLA unless `LORRAX_KDFT_OUTER=all`).

## Build, NVRTC cache, and refusals {#build-and-cache}

`common/rtc_build.{h,cc}` compiles one framed image (`LRXKCONV1\n` + key +
hash + `.cubin`/`.hsaco`) per `(mode, kgrid, ns, nsr, precision, variant, live,
arch/SMEM)` — never $N_\mu$, bands, or $P$ (except Mode 10 plane size and BSE
outer `K`/`ceil(nc/8)`). CUDA NVRTC passes **`-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY`**;
header staging, `rtc::PrewarmPool`, and cross-rank lock files live in
[compilation §2](compilation.md#2-native-kernels-and-nvrtc-images).
Modes 2, 3, 5, 4 (`out_layout=0`), and 11 (`acc`) alias in place; single and
split arms agree bit-for-bit.

### Refusals {#refusals}

| Gate / refusal | Trigger & fix |
|---|---|
| `GATE cuda-sm80`, `GATE mathdx-headers`, `GATE kconv-target`, `GATE plan-engine` | Missing sm_80+, `nvidia-mathdx==25.6.0`, target in `.so`, or host FFTW3/CBLAS |
| `GATE mathdx-probe`, `GATE kdft-probe` | Startup probe failed on any rank → uniform KV-store demotion to XLA |
| `GATE kconv-kgrid`, `GATE plane-fft-dtype`, `GATE kminor-workspace-query`, `GATE kminor-workspace` | Invalid `(nkx,nky,nkz)`, non-c128 `F`, or stale/undersized ROCm Mode-4 workspace |
| `GATE mathdx-kconv-axis`, `GATE mathdx-kconv-residency`, `GATE mathdx-kconv-kbox-residency`, `GATE mathdx-kconv-chi-residency`, `GATE mathdx-kconv-unfold-scratch`, `GATE mathdx-kconv-lorentz-scratch`, `GATE mathdx-kconv-chi-scratch`, `GATE mathdx-kconv-outer-arch`, `GATE mathdx-kconv-outer-rank`, `GATE mathdx-kconv-outer-tile`, `GATE mathdx-kconv-outer-decode-tile`, `GATE mathdx-plane-residency`, `GATE mathdx-plane-split` | Direct CUDA handler past SMEM/axis/scratch/tile/arch cap (call through router or shrink `scratch_bytes`) |
| `GATE kdft-axis`, `GATE kdft-nk`, `GATE kdft-build`, `GATE kdft-kbox-build`, `GATE kdft-kbox-residency`, `GATE kdft-kbox-operands`, `GATE kdft-kbox-chi-2d`, `GATE kdft-kbox-chi-scratch`, `GATE kdft-kminor-tile`, `GATE kdft-kconv-parent-tile`, `GATE kdft-kconv-plane-tile`, `GATE kdft-plane-residency`, `GATE kdft-plane-split`, `GATE kdft-plane-slower`, `GATE kdft-kconv-outer-box`, `GATE kdft-kconv-outer-tile`, `GATE kdft-kconv-outer-decode-tile`, `GATE kdft-kconv-outer-decode-slower` | ROCm rule/residency limit → automatic XLA fallback (except `GATE kdft-kbox-build`, a build defect) |

## Adding a mode {#adding-a-mode}

1. Add kernel logic under a new `LRX_MODE` on `kbox_stage.cuh` with `static_assert`-checked POD structs in `common/kconv_abi.h`.
2. Define `XLA_FFI_DEFINE_HANDLER_SYMBOL`, register in `ffi_loader._{CUDA,ROCM_OWN}_TARGET_SYMBOLS`, and add required targets to `KCONV_TARGETS` / `_ROCM_*_TARGETS` (new contract = new target; changed required contract bumps `LORRAX_FFI_ABI_VERSION`, [FFI hard invariants](ffi_layout.md#8-hard-invariants)).
3. Add a router factory in `src/ffi/fft.py` (native + XLA), re-export in `common.fft_helpers`, add `1e-12` parity tests in `tests/gates/test_kconv_xla_gate.py` / `test_kdft_*_gate.py`, and put measurement notes in Python comments above the factory (never in RTC C++ text).
