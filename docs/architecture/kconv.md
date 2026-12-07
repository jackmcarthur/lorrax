# The k-convolution family

Every k-axis convolution and k-axis transform in LORRAX goes through one router
in `src/ffi/fft.py` (re-exported by `common.fft_helpers`): the χ₀ time node,
the Σ = G⋆W product, the ζ-fit pair Gram, the BSE W term, and the route-G
plane transform ([μ-batch fit](zeta_fit_mubatch.md)). Read
[the FFI layer](ffi_layout.md) for the native boundary and
[Symmetry §2](../theory/symmetry.md#2-the-parent-k-domain) for parent k-points.

## Available k-convolution factories & hooks — reuse instead of re-implementing

Import factories from `common.fft_helpers` (physics modules) or `ffi.fft`
(startup / prewarm):

| need | factory (`common.fft_helpers` / `ffi.fft`) | mode | CUDA / ROCm / CPU engine |
|---|---|---|---|
| Flat-k FFT (`(nk, *trail)`) | `make_flat_k_{fft,fftn,ifftn}`, `make_[local_]kfft_klead` | 3 | mathdx / `kdft` / `mklfft_flat_k` |
| k-minor FFT (`(..., nkx, nky, nkz)`) | `make_[local_]kfft_kminor`, `get_donated_kfft_kminor` | 5 | mathdx / `kdft` / transpose + `mklfft_flat_k` |
| Stored-kernel Σ / BSE conv (k-leading) | `make_kconv_klead` (`KConvStored(prep, apply)`), `make_local_kconv_klead` | 2 | mathdx / `kdft` / `mklfft_{gw_conv,kconv_klead}` |
| Stored-kernel BSE ring conv (k-minor) | `make_[local_]kconv_kminor` (`out_layout=0\|1`) | 4 | mathdx / `kdft` (queried workspace) / `mklfft_kconv_kminor` |
| Unfolded Σ = G ⋆ W (raw-parent `G`, optional `w_tables` Mode 9→7 fusion, optional 6-D multi-bracket `G`) | `make_kconv_klead_unfold` (`rows=`, `load=`, `live=`) | 7 | mathdx (`_unfold_kf` / `_unfold_xblock`) / `kdft` single-arm / XLA + host |
| Unfolded four-current Σ (raw-parent `G` & `W`) | `make_kconv_lorentz_unfold` | 8 | mathdx (`_lorentz_wparent`) / XLA + `kdft` / XLA + host |
| W / V q-wedge → R-space IFFT | `make_kfft_klead_unfold` | 9 | mathdx / `kdft` (single/split/split3) / XLA + host |
| Unfolded χ₀ τ-node (`acc=None`, `f64` acc when `complete=True`, CUDA universal `rows=q`) | `make_kconv_chi_unfold`, `make_kconv_chi_vertex` | 11 | mathdx (`m11f`/`m11q`/`tt`/split) / `kdft` (single/split/split3) / XLA + host |
| ISDF pair Gram `C_q` (full-k or raw-parent) | `make_fused_conv_kpair`, `make_fused_conv_kparent` (`close_conj`, `equal_windows`, `q_sel`, `vertices`) | 0, 1 | mathdx (incl. headerless `m1reg`) / `kdft` (plain options) / XLA + host |
| Route-G plane pair conv & 2-D plane gather FFT | `make_fused_conv_kplane`, `ffi.fft.make_plane_fft_gather` (`LocalFourierPlan(in_gather=…)`) | 6, 10 | mathdx (mode 10 GT & CT splits ≤ 40) / `kdft` (plain mode 6; coprime mode 10) / XLA |
| BSE outer-product load & fused multi-trial decode | `make_local_kconv_klead_outer[_decode]` (real `f64` `W_R` + batched trials) | 2+outer | mathdx DMMA + `WarpFft3D` / `kdft` (measured rule) / XLA + host |
| Startup check, header staging & CUDA background prewarm | `ffi.fft.require_kconv`, `stage_nvrtc_headers`, `prewarm_{gw_kgrid,plane_fft,fourier_pair}`, `xla_reference()` | — | ready stamps + KV-store demotion + `rtc::PrewarmPool` |

## 1. The operation {#operation}

| symbol | meaning |
|---|---|
| $(n_{kx}, n_{ky}, n_{kz})$, $N_k$ | k grid and size $N_k = n_{kx}n_{ky}n_{kz}$ |
| flat k | $(k_x n_{ky} + k_y)\,n_{kz} + k_z$: C order, $k_z$ fastest |
| $R$ | Born–von Kármán supercell lattice vector (Fourier partner of k) |
| $\mu$, $\nu$ | left and right ISDF centroids ($\mu$ on X, $\nu$ on Y) |
| $a$, $b$, $n_s$ | endpoint spin indices ($n_s \in \{1, 2, 4\}$) |
| column | the $N_k$ values at one fixed trailing index; transforms run along columns |
| $F_k$, $F_k^{-1}$ | unnormalized forward ($e^{-2\pi i k\cdot R}$) and inverse ($e^{+2\pi i k\cdot R}$) DFT |
| $n\vert 1$ | next odd integer (bitwise OR with 1), conflict-free shared-memory stride |
| $m_x$, $m_y$ | rank-local left and right centroid extents |
| opt-in shared memory | max dynamic shared memory per block (A100: 163 KiB / 166 912 B; H100: 227 KiB; sm_86/89/120: 99 KiB) |

Operands are complex128 (16 B) unless a mode says otherwise.

The shared operation is the pair correlation of two k-periodic operators,

$$
U_q(\mu,\nu) \;=\; \sum_k \overline{A_k(\mu,\nu)}\,B_{k+q}(\mu,\nu)
\;=\; \frac{1}{N_k}\,F_k\!\left[\,\overline{F_k^{-1}A}\cdot F_k^{-1}B\,\right](q),
$$

reducing $O(n_{\rm col}N_k^2)$ to $O(n_{\rm col}N_k\log N_k)$ (a convolution
$\sum_q G_{k-q}W_q$ is the same without the conjugate):

| use | R-space step | owner |
|---|---|---|
| χ₀ at one τ node | $\chi_0(R) \mathrel{+}= \alpha_\tau\sum_{ab}\overline{G^c_{ab}(R)}\,G^v_{ab}(R)$; one forward FFT after τ sum | `gw.w_isdf` |
| Σ at one τ | $\Sigma(R) = G(R)\cdot W(R)$ per centroid pair | `gw.ppm_tau_kernel`, `gw.mpa.sigma`, `gw.cohsex_sigma`, `gw.mpa.sector_sigma` |
| ζ-fit pair Gram $C_q$ | $\sum_{ab}\phi_l[a]\phi_r[b]\,\overline{P^L_{ab}(R)}\,P^R_{\pi_l a,\pi_r b}(R)$ of band projectors | `isdf.core`, `isdf.zeta_mubatch` |
| BSE W term | $(F^{-1}T)(R)\cdot W(R)$, $T = \sum_K \Lambda_K\,\Xi_K$ | `bse.bse_stack_matvec`, `bse.bse_ring_comm` |

### Why one fused pass {#why-fused}

Separate XLA ops read and write the full tile to HBM on every gather, FFT,
product, and transpose. The CUDA kernels hold a tile of columns in shared
memory (or warp registers for `m1reg` / `WarpFft3D`) from load through both
transforms to store, so each operand is read once and written once. Even when
a large grid spills past SMEM (Ni 20³, $N_k = 8000$, $n_s = 2$, P64), fused
modes 9 + 7 are 1.7–2.1× faster than staged XLA + batched cuFFT and hold
≤ 1 GiB scratch instead of 2.5–3.2 GB live.

## 2. The router {#router}

The factory chooses the backend solely from the mesh's device vendor
(`ffi.fft.kconv_backend` via `lxkit.mesh_ffi_platform`), never from an env var:

| device vendor | backend |
|---|---|
| `CUDA` | `mathdx`: NVRTC-compiled cuFFTDx/headerless kernels in `liblorrax_ffi.so` (`cufft/kconv_mathdx_cuda_ffi.cc`, `kconv_outer_cuda_ffi.cc`). Falls back to `xla` with one `RuntimeWarning` when `ffi.fft.mathdx_refusal` triggers |
| `cpu` | `plan`: reference composition in XLA with FFTW3-ABI host handlers in `liblorrax_ffi_host.so` (`lorrax_mklfft_{flat_k,gw_conv,kconv_klead,kconv_kminor}`, [FFI layer §3c](ffi_layout.md#3c-which-fft-engine-the-host-library-binds)); 3.8–7.4× faster than `jnp.fft` on Milan |
| `ROCM` | `kconv_backend` returns `'xla'`, and supported factories route to hipRTC `$O(N\log N)$` `kdft` targets in `liblorrax_ffi_rocm.so` (`src/ffi/cpp/kdft/`): modes 2–5 (`_ROCM_KLEAD_TARGETS`, axis ≤ 128, $N_k \le 10240$; mode 4 `out_layout=1` workspace queried by `lrx_kminor_workspace_bytes_rocm`), modes 7/9/11 (`_ROCM_KBOX_TARGETS`, axis ≤ 40, $N_k \le 10240$: mode 7 single arm via `kdft_kbox_refusal`; modes 9 & 11 on `single`/`split`/`split3` via `kdft_kbox_arm`, prebuilt at trace time by `_kbox_prebuild` → `lrx_kbox_rspace_prebuild_rocm`, mode 11 2-D cap `KDFT_KBOX_CHI_2D_AXIS_MAX = 24`), modes 1, 6, 10 (`_ROCM_PAIR_TARGETS`, axis ≤ 40, plain mode 1/6 options, mode 10 coprime excluding axis 32), and BSE outer (`_ROCM_OUTER_TARGETS`, 8×8 box in half LDS; `LORRAX_KDFT_OUTER=all` overrides). Every ROCm factory logs its resolved route once (`[kconv] k-convolution router: ROCM <factory> k-grid <grid> -> <route>`). Unrouted options/grids stay on XLA |
| any other | `xla`: dense flat-k DFT GEMM up to `XLA_KDFT_MAX_NK` (144 on `ROCM`/`cpu`; 0 on `CUDA`), `jnp.fft` above |

**Where mathdx cannot serve (`ffi.fft.mathdx_refusal`).** Decided deterministically
from `kgrid` and opt-in shared memory per block (so every rank agrees):
* an axis above `KCONV_AXIS_MAX = 40`;
* a 16-column split plane tile $16\cdot 16\cdot ((n_y(n_z|1))|1)$ B exceeding opt-in SMEM (A100 to 25³, sm_86/89/120 to 19³);
* for k-minor modes 4 and 5 (no split arm), one column $16\cdot ((n_x n_y(n_z|1))|1)$ B exceeding opt-in SMEM;
* a failed startup probe on any rank (`_MATHDX_DOWN`).

No environment variable selects the backend. Two ROCm-only debug/A-B knobs
exist: `LORRAX_KDFT_KBOX_ARM` (`single`|`split`|`split2`|`split3`) and
`LORRAX_KDFT_OUTER` (`measured`|`all`).

**The XLA reference.** `ffi.fft.xla_reference()` forces the XLA backend on any
platform for same-device parity gating (`tests/gates/test_kconv_xla_gate.py`,
`tests/gates/test_kdft_*_gate.py`, relative 1e-12) and timing comparisons.

**Startup (`ffi.fft.require_kconv(mesh)`, Wave 17–19.5):**
Called from `runtime._enforce_required_ffi` (step 6b of
`initialize_communicator_stack`):
- **CUDA (`mathdx`):** checks compute capability ≥ 8.0 (`GATE cuda-sm80`),
  `mathdx_root()` (`GATE mathdx-headers`), and every target in `KCONV_TARGETS`.
  Then `_probe_kconv_compile` checks a content-keyed readiness stamp
  (`.kconv_probe_ready_<24hex>.json` in `cubin_cache_dir()`, keyed on
  `sm_arch`, `mathdx_version` [wheel + `cufftdx_version.hpp` SHA],
  `nvrtc_version` [wheel + `nvrtcVersion`], `liblorrax_ffi_sha256`). On a miss,
  `_probe_kconv_jit` calls the **fast (~25 ms) ctypes probe
  `lrx_kconv_probe_toolchain`** (checks sm_80+, driver API, toolkit headers,
  `cufftdx.hpp`, SM token in mathdx headers, and compiles an empty `_lrx_probe`
  kernel via NVRTC — falling back to legacy mode-3 XLA probe only on older
  `.so` builds). After `require_kconv`, `runtime` starts **non-blocking
  driver-scoped `stage_nvrtc_headers()`** only for `gw.*` and `bse.*` drivers
  (other drivers like `kmeans_cli`, `kin_ion`, `dipole` skip copying 5 000+
  headers unless they lazily enter a mathdx factory).
- **ROCm (`kdft`):** checks `_require_kdft_targets` (`_ROCM_KLEAD_TARGETS` +
  `_ROCM_KBOX_TARGETS`) and runs `_probe_kdft`, which checks a content-keyed
  readiness stamp `(device_kind, hiprtc_version [hiprtcVersion + mapped
  libhiprtc/libamdhip64 SHA-256], liblorrax_ffi_rocm_sha256)` before compiling
  the 2×1×1 `_probe_kdft_jit` kernel (`GATE kdft-probe`).
- **Host KV-store demotion (`_demote_if_any_failed`):** Both CUDA and ROCm
  probes exchange their 1-int failure flag across ranks via
  `common.collectives.all_gather_processes`, which uses the distributed **host
  KV store** (zero GPU collective compilation). If any rank failed, all ranks
  demote uniformly to XLA, record the cause via
  `common.jax_compile_cache.record_demotion`, and rank 0 prints the banner.
- **CPU (`plan`):** requires `lorrax_mklfft_flat_k` and `lorrax_mklfft_gw_conv`
  and runs `_probe_host_engines` (2-point FFT + 1×1 GEMM when
  `LORRAX_BANDS_GEMM_FFI` is on; refuses `GATE plan-engine`).

**Calling a factory:**
- Pick the factory matching your k layout (never transpose into another).
- `make_fused_conv_*` and `make_local_*` are rank-local (for inside `shard_map`);
  other `make_*` wrap their own `shard_map`. k axes are always replicated (`None`).
- Handlers take one precomputed scalar `scale` (`ffi_fft_scale`, `conv_kpair_scale`).
- `make_kconv_klead` returns `KConvStored(prep, apply)`: pass `prep(W)` only to
  the paired `apply`.
- Monomial spin vertices (modes 0, 1, 6, 8, 11): `perm` in `range(n_s)`, `phase`
  in `{+1, +i, -1, -i}` encoded 0–3, $n_s \le 4$.

## 3. Factories and modes {#modes}

One CUDA source (`kconv_mathdx_cuda_ffi.cc`) serves modes 0–11 via compile-time
`LRX_MODE`; `kconv_outer_cuda_ffi.cc` serves BSE outer load/decode. Target
strings are `lorrax_mathdx_<suffix>` (CUDA) and `lorrax_kdft_<suffix>` (ROCm).

| mode, target suffix | factory (`ffi.fft`) | computes | operands → result | plan / XLA composition |
|---|---|---|---|---|
| 0 `kconv_pair` | `make_fused_conv_kpair` | $U = s\,F_k\sum_{ab}\phi_l[a]\phi_r[b]\,\overline{F^{-1}A_{a,b}}\cdot F^{-1}B_{\pi_l a,\pi_r b}$ | `A`, `B` `(nkx,nky,nkz,n_s,col,μ,n_s)` → `U` `(nkx,nky,nkz,col,μ)` | two IFFTs, spin sum, forward FFT |
| 1 `kconv_parent` | `make_fused_conv_kparent` | mode 0 unfolded from raw parents on load; supports `close_conj`, `equal_windows`, `q_sel`/`q_rows`, `vertices` (1–4) ([§9](#mode-1)) | `D_l`, `D_r` `(n_parent,n_s,μ,n_s,ν)` + 10 tables → `([n_vtx,] n_q, μ, ν)` | XLA parent load + pair tail (`_pair_tail_multi`) |
| 2 `kconv_klead` | `make_kconv_klead` (`apply`), `make_local_kconv_klead` | $U = s\,F_k(F^{-1}T\cdot V_R)$, $V_R$ in R space | `T`, `U` `(N_k,a,m_x,b,m_y)`, `V_R` `(N_k,m_x,m_y)` | cpu: `mklfft_{gw_conv,kconv_klead}`; ROCm: `kdft_kconv_klead`; else XLA |
| 3 `kfft_klead` | `make_[local_]kfft_klead`, `make_flat_k_*`; `prep` of mode 2 | $Y = s\,F^{\pm}_k X$, k leading | `(N_k, rows)` | cpu: `mklfft_flat_k`; ROCm: `kdft_kfft_klead`; else DFT GEMM / `jnp.fft` |
| 4 `kconv_kminor` | `make_[local_]kconv_kminor` | $U = s\,F_k(F^{-1}X\cdot K_R)$, k trailing | `X` `(d0..d4, N_k)`, `K_R` `(d1,d2,N_k)` → `out_layout=0` or `(d0,N_k,d3,d1,d4,d2)` (`out_layout=1`) | cpu: `mklfft_kconv_kminor`; ROCm: `kdft_kconv_kminor`; else transpose + XLA |
| 5 `kfft_kminor` | `make_[local_]kfft_kminor`, `get_donated_kfft_kminor` | $Y = s\,F^{\pm}_k X$, k trailing | `(rows, N_k)` | ROCm: `kdft_kfft_kminor`; else transpose + transform |
| 6 `kconv_plane` | `make_fused_conv_kplane` | mode 0 from route-G D-plane FFT: Bloch phase `F`, L/R split (`c` if `equal_windows` else `2c`), `close_conj`, `q_sel`, `vertices` (1–4) | `D` `(N_k,g,n_s,c\|2c,n_s,p)`, `F` `(N_k,g,p)` → `([n_vtx,] n_q, c, g·p)` | XLA phase/split/transpose + `_pair_tail_multi` |
| 7 `kconv_klead_unfold_{kf,xblock}` | `make_kconv_klead_unfold` | mode 2 on raw-parent Green (optional fused `w_tables` Mode 9→7 scalar W unfold; optional 6-D multi-bracket `G`) ([§5](#unfold-on-load)) | `G`, `Gt` `([B,] n_par,μ,n_s,ν,n_s)`, `V_R` or `W_p` → `([B,] n_out,n_s,nx,n_s,ν)` | XLA unfold + mode 2 + row/block slice |
| 8 `kconv_klead_lorentz_wparent` | `make_kconv_lorentz_unfold` | four-current Σ unfolding both `G` and `W` from parents ($n_A, n_B \le 4$) | `G`,`Gt`, `W`,`Wt` `(n_{q,par},μ,n_A,ν,n_B)` → `(n_out,n_s,μ,n_s,ν)` | both XLA unfolds, transforms, γ block sum |
| 9 `kfft_klead_unfold` | `make_kfft_klead_unfold` | $Y_k = s\,F^{-1}_k(\mathcal L_k\hat O_k\mathcal R_k^\dagger)$ from q wedge | `W`, `Wt` `(n_wedge,μ·n_l,ν·n_r)` → `(N_k,μ·n_l,ν·n_r)` | XLA unfold + mode 3 IFFT |
| 10 `plane_fft_gather` | `make_plane_fft_gather` (`LocalFourierPlan(in_gather=…)`) | route-G 2-D plane FFT gathered from cylinder ([§10](#mode-10)) | `F` `(…, n_col)` → `Y` `(…, n_b, n_c)` | static-run concat + `local_fftn3` |
| 11 `kconv_chi_{unfold,unfold_q,vertex}` | `make_kconv_chi_unfold`, `make_kconv_chi_vertex` | χ₀ τ node: `acc += α Σ conj(F⁻¹Ĝ^c) F⁻¹Ĝ^v` (+ c.c., optional `f64` acc when `complete=True`, CUDA universal `rows=q`) | `Gv`,`Gc` (+ partners), `α` → `acc` `(n_out,N_k\|n_q,μ,ν)` | XLA unfold per Green, IFFTs, trace |
| 2+outer `kconv_klead_outer[_decode]` | `make_local_kconv_klead_outer[_decode]` | mode 2 with $T=\sum_K L R$ on DMMA/FMA + optional fused batched multi-trial decode & real `f64` `W_R` ([§11](#bse-outer)) | `L`, `R`, `V_R` (`c128`\|`f64`), optional `P_c` → `U` or `A` | XLA einsum encode + mode 2 + decode |

Where each mode is used:
* **0, 1:** `isdf.core` (`C_q` pair Grams)
* **6:** `isdf.zeta_mubatch` (route G), `gw.mixed_basis_pair_convolution`
* **2, 3:** `gw.cohsex_sigma`, `gw.ppm_tau_kernel`, `bse.bse_stack_matvec`, `gw.w_isdf`, `gw.qsgw_head`, `gw.wavefunction_bundle`, `bandstructure.{fh_interp,orbital}`
* **4, 5:** `bse.{bse_ring_comm,bse_densify,bse_nontda,bse_stack_matvec,exciton_bands,bse_solve}`
* **7:** `gw.ppm_tau_kernel`, `gw.mpa.sigma` (with `w_tables` Mode 9→7 fusion & multi-bracket `G`)
* **8:** `gw.mpa.sector_sigma`
* **9:** `gw.ppm_tau_kernel`, `gw.mpa.sigma`, `gw.cohsex_sigma`, `gw.screening`
* **10:** `isdf.zeta_mubatch` via `LocalFourierPlan(in_gather=…)`
* **11:** `gw.w_isdf`

On CUDA, mode 7 actively uses two targets: `lorrax_mathdx_kconv_klead_unfold_kf`
(single arm, $n_s \le 2$, with XLA-transposed k-fastest tables) and
`lorrax_mathdx_kconv_klead_unfold_xblock` ($n_s = 4$ or split arms). Legacy
`*_rows` / `*_block` / `*_conj` mode 7/8 targets were pruned in Wave 12.

## 4. The k-box stage {#kbox}

Modes 2–5, 7–9, 11 and the BSE outer kernels share one stage header,
`src/ffi/cpp/cufft/kbox_stage.cuh` (plus `common/kconv_abi.h` pure-POD
descriptors). Each mode supplies Load, Mid, and Store; the stage owns the 3-D
transforms and launch rule. Its one vendor seam (`line_fft`, copy, lane read)
is a cuFFTDx thread FFT under NVRTC (plus headerless `WarpFft3D` /
`pow2_line_fft` for `NK ≤ 64` power-of-2 axes ≤ 8) and the compile-time
$O(N\log N)$ `kdft::line_reg` engine under hipRTC (`kdft_plan.h`, `kdft_core.h`:
mixed-radix Stockham + Winograd `{2,3,4,5,8,16,32}` + conjugate-pair `{7}` +
Rader `{11..37}` for $N \le 40$).

**Bank geometry (`lrx_kbox::Geometry`).** Odd z-line stride $n_{kz}|1$ and odd
column stride $(n_{kx}n_{ky}(n_{kz}|1))|1$ avoid SMEM/LDS bank conflicts.

**Launch rule (`lrx_kbox::kbox_plan`).** Computed from k grid and opt-in SMEM:
* *group*: columns held together ($1$; $n_s^2$ for modes 7/8; $n_s^2 + 1$ for
  mode 7 with fused scalar W; $2n_s^2$ for mode 11).
* *single pass*: $t_r$ groups per block (capped for 2 blocks/SM; 256 or 512
  threads); one HBM pass, zero scratch.
* *split arm*: $(k_y, k_z)$ plane passes + register-fused x-pencil pass.
  Bitwise equal to the single arm.

### The arms of modes 1, 7, 9 and 11 {#arms}

`build()` in `kconv_mathdx_cuda_ffi.cc` picks one arm from `(kgrid, ns, variant,
device attributes)` and logs `[kconv_mathdx] … arm=<name>` on rank 0
(`tests/gates/test_kconv_xla_gate.py` `ARM_CASES` pins arms on A100):

| mode | arm (`arm=`) | condition (`build()`) | cubic grids A100 / H100 / 99 KiB | note / gain (A100) |
|---|---|---|---|---|
| 1 | `m1reg` | `NK ≤ 64`, pow2 axes ≤ 8, `ns ≤ 2`, `n_vtx == 1` | 2³–4³, 8×8×1, 4×4×4 | **headerless** (`LRX_M1_NO_CUFFTDX=1`, `WarpFft3D`), coalesced SMEM staging; ms-scale NVRTC compile |
| 7 | `m7f` | `_kf` target, single arm, $n_s \le 2$, no tile tables, `pinfo` fits (supports `LRX_M7W` fused scalar W & multi-bracket `G`) | $n_s \in \{1,2\}$: 2³–13³ / 2³–15³ / 2³–11³ | Fe 8³ 7.84 → 4.06 ms |
| 7 | `tt` | single arm, $n_s = 4$, tile tables fit ≥ 2 blocks/SM | 2³–8³ / 2³–9³ / 2³–7³ | 1.90× |
| 7 | `chain` | single arm otherwise ($n_s = 4$ without tile tables) | — | reference |
| 7 | `m7s` | arm 2 (1 padded column fits block), $n_s = 2$, static tables fit | 14³–21³ / 16³–23³ / 12³–18³ | 1.10–1.30× |
| 7 | `arm2` | arm 2 otherwise ($n_s = 1, 4$) | $n_s=1$: 14³–21³; $n_s=4$: 9³–21³ (A100) | reference |
| 7 | `arm1` | split, 1 padded column exceeds block | ≥ 22³ / ≥ 25³ / ≥ 19³ | reference |
| 9 | `w2` / `single` / `split` | `w2`: single, $n_l = n_r = 1$, sm_80+, $N_k \ge 128$ | `w2` 6³–13³; `single` 2³–5³; `split` ≥ 14³ (A100) | Fe 8³ 1.32 → 0.95 ms |
| 11 | `m11f` / `m11q` (`tt`/`tt_q`, `single`/`single_q`, `split`/`split_q`) | universal `m11q` (`rows=`) across $n_s \in \{1, 2, 4\}$ on both single & split arms; `LRX_REAL_ACC=1` for `float64` `acc` when `complete=1` | `m11f`/`m11q` $n_s=2$: 2³–10³; `tt` $n_s=4$: 2³–6³; `split` above (A100) | Fe 8³ 9.92 → ~5.0 ms (`acc=None` 2.5×, `rows=` 2.8×) |

**k-fastest tables (`ffi.fft.klead_unfold_kf`).** Mode 7 `m7f` and mode 11
single-arm $n_s \le 2$ read `(m, N_k, n_s)` endpoint tables transposed in XLA
(`4·N_k·(μ_x + ν_y)·n_s` B, priced in `memory_analysis`, zero handler scratch).

**Background NVRTC prewarming (`rtc::PrewarmPool`, Waves 17–18.6).** Instead of
blocking the first kernel call on cold NVRTC compiles, CUDA runs a shared
pure-CPU background thread pool (`src/ffi/cpp/common/rtc_build.cc`, 2–4 worker
threads, urgent front-queue, atomic `O_CREAT|O_EXCL` `.lock` files across peer
ranks, deterministic RAII drain, never touches CUDA driver state):
* `gw.gw_jax` calls `ffi.fft.prewarm_gw_kgrid(...)` right after `WFN.h5` open,
  enqueuing the slowest zeta-critical kernels first (`prewarm_plane_fft` mode 10
  and `prewarm_fourier_pair` cuBLASDx pair as urgent tasks), immediately
  followed by `lrx_kconv_prewarm_run` (modes 1 & 6 urgent, then PID-rotated
  screening/Σ siblings: mode 11 `m11f`/`m11q`, mode 3, mode 7 `LRX_M7W`).
* `make_fused_conv_kparent`, `make_fused_conv_kplane`, `make_plane_fft_gather`,
  and `LocalFourierPlan` also enqueue their exact variant at build time.
* On ROCm, `ffi.fft._kbox_prebuild` (`lrx_kbox_rspace_prebuild_rocm`) prebuilds
  modes 9 and 11 at trace time off the execute thread.

## 5. Unfold on load {#unfold-on-load}

Modes 7, 8, 9, and 11 unfold each full-k row directly from parent tiles
(`n_parent ≪ N_k`), so no full-k Green or interaction is ever materialized:

$$
V_k[i,j] = \mathrm{mph}[k,i]\; S_{\mathrm{row}(k)}\big[\mathrm{lsrc}(k,i),\,\mathrm{rsrc}(k,j)\big]\;\mathrm{nph}[k,j],
\qquad
\hat G_k[\mu a,\nu b] = \sum_{c,d} U_k[a,c]\,V_k[\mu c,\nu d]\,\overline{U_k[b,d]},
$$

using `symmetry_maps.unfold_load_tables` (`row`, `trs`, `lsrc`, `rsrc`, `mph`,
`nph`, `spin`, optional `spin_r`; source `-1` = exact zero; refuses
cross-shard sources; orbit-packed layout). Antiunitary rows support
`pair_transpose` (`Gt`), `conj(G)` (`conj_partner=True` / partners `None`), or
`trs_rule="conj"` (mode 9). Production consumers pass device-placed tables via
`load=` (`symmetry_maps.device_load_tables`) to avoid baking table literals
into HLO.

**Stored rows & x blocks.** Modes 7 and 8 accept `store_rows` (`kout[k] = -1`
skips store). Mode 7 also accepts `rows=(x0, bx, xs, xn)` (`ffi.fft.x_block_rows`,
`fn.stores_rows_in_kernel=True` on native CUDA/ROCm kernels).

### What each unfold mode reads {#unfold-consumers}

* **Mode 7 (`make_kconv_klead_unfold`):** Σ τ kernel (`gw.ppm_tau_kernel`,
  `gw.mpa.sigma`). Accepts pre-transformed `W_prep` from mode 9 OR raw q-wedge
  `W_p` + `w_tables=` (**fused Mode 9→7 scalar W unfold**, `LRX_M7W`, zero
  full-k `W_R` buffer) and optional 6-D multi-bracket `G (B, n_parent, μ, n_s, ν, n_s)`.
* **Mode 8 (`make_kconv_lorentz_unfold`):** four-current sector Σ
  (`gw.mpa.sector_sigma`), unfolding both `G` and `W` (`n_A, n_B ≤ 4`) on load.
* **Mode 9 (`make_kfft_klead_unfold`):** q-wedge → R-space IFFT for modes 2/7.
* **Mode 11 (`make_kconv_chi_unfold`, `make_kconv_chi_vertex`):** χ₀ step,
  tangential direct/retarded/KMS streams, and four-current vertex streams
  (`sign_c`, ≤ 3 vertices/side).
  - `acc=None` writes $\alpha_o\chi_\tau$ directly without reading an input
    accumulator (`_CHI_WRITE_PLACEHOLDER`).
  - `complete=True` with `float64` `acc` / `alpha` (`rows=None`) enables
    **`LRX_REAL_ACC=1`** on CUDA, halving accumulator HBM traffic (on ROCm the
    Python wrapper currently casts through c128 and takes `jnp.real`).
  - `acc=None, rows=q` (`fn.q_store` ← `ffi.fft.chi_q_store_ok`: **CUDA,
    universal across `ns ∈ {1, 2, 4}`, `n_out == 1`, single and split arms**)
    computes only the requested `q` rows of the forward FFT via
    `lorrax_mathdx_kconv_chi_unfold_q` without allocating a full-k accumulator.

## 6. Row passes and the `live` operand {#live-rows}

Σ τ and χ₀ streams split local left rows into equal-width orbit-aligned windows
(`gw.subtile_stream.orbit_cuts`, `window_load`) run under one `lax.scan`. Modes
7, 8, 9, and 11 accept optional trailing `live` (`int32[2]` `[lo, hi)`): dead
rows are skipped and stored as zero (mode 11 adds nothing). `live = [0, rows)`
is bitwise equal to omitting `live`; XLA routes mask via `ffi.fft.live_row_mask`.

## 7. Scratch and the tile-table load {#tiles}

Split arms chunk pairs through XLA's `ScratchAllocator` (not included in
`memory_analysis()`, so callers price it in [memory model](memory-model.md#native-handlers)):

| mode | intermediate | bound | refusal |
|---|---|---|---|
| 7 | `(N_k, chunk·(d² + fused_w))` (+ `16·N_k`/pair for `m7s` pair-major `W_R`) | ≤ 1 GiB (`ffi.fft.klead_unfold_scratch_bytes`) | `GATE mathdx-kconv-unfold-scratch` |
| 8 | `(N_k, chunk·(n_s² + n_A n_B))` | ≤ min(output, 1 GiB) | `GATE mathdx-kconv-lorentz-scratch` |
| 11 | `(N_k, chunk·(2n_s² + qsel))` | `scratch_bytes` (default `min(parent_tile, 1 GiB)`, ≥ 1 pair; `chi_unfold_scratch_bytes` / `kdft_kbox_chi_scratch_bytes`) | `GATE mathdx-kconv-chi-scratch` / `GATE kdft-kbox-chi-scratch` |

On ROCm, mode 4 split `out_layout=1` requires one local input-sized work buffer
queried by `ffi.fft.kminor_workspace_bytes` → `lrx_kminor_workspace_bytes_rocm`
(`GATE kminor-workspace-query` if missing). ROCm `LocalFourierPlan` exposes its
arena directly as a `uint8` FFI result ([FFI layer §9](ffi_layout.md#local-fourier-plan-localfourierplan)).

**Tile-table load** (CUDA modes 7 & 11, single arm, $n_s = 4$, sm_80+): stages
`U_k` and double-buffered `cp.async` tile tables in SMEM to avoid the 192-reg
register-load bottleneck (bitwise equal; skipped at $n_s \le 2$ where register
loads already reach 3 blocks/SM).

## 8. Resident-row modes 0, 1 and 6 {#resident-rows}

Pair modes hold `(2 + n_vtx)` $N_k$-long complex128 banks per row (`n_vtx ∈ 1..4`
stacked vertices): $(2 + n_{\rm vtx})\cdot 16\cdot (N_k|1)$ bytes. A 256-thread
block holds $r_b = \min(16, \lfloor \min(100\ \mathrm{KiB}, \mathrm{optin})/\text{row}\rfloor)$
rows (falling back to opt-in max when 0; A100 holds 1 row at `n_vtx=1` up to
$N_k = 3477$). Above that, `ffi.fft.pair_resident_refusal` switches to staged
spatial tiles (≤ 32 × 64 columns) streamed through mode 3, with no full-spin
unfolded bank.

## 9. Mode 1: the parent-load pair convolution {#mode-1}

Unfolds both operands from raw parents on load:

$$
P_{k,ab}(\mu,\nu) = \overline{\sum_{c,e}\mathrm{coef}[k,\,a n_s+b,\,c n_s+e]\;
\mathcal T_k\!\left(e^{2\pi i q_p\cdot \mathbf w^{\rm L}_{o,\mu}}\,D_{p,c,e}(m,n)\,e^{-2\pi i q_p\cdot \mathbf w^{\rm R}_{o,\nu}}\right)}.
$$

Operands: `D_l`, `D_r` `(n_parent, n_s, μ_local, n_s, ν_local)` c128 (with
`centroid_major=True` input layout `(0, 4, 3, 2, 1)` so GEMM outputs feed
directly with no transpose), `irr`/`sym`/`trs` `(N_k,)` int32, `left`/`right`
`(n_ops, μ_local|ν_local)` int32, `L`/`R` `(n_ops, μ|ν, 3)` f64, `q` `(n_parent, 3)`
f64, `coef_l`/`coef_r` `(N_k, n_s², n_s²)` c128 → `U ([n_vtx,] n_q, μ_local, ν_local)`.
* **Headerless `m1reg` fast path (CUDA):** for `NK ≤ 64`, pow2 axes ≤ 8,
  `ns ≤ 2`, `n_vtx == 1`, `LRX_M1_REG=1` + `LRX_M1_NO_CUFFTDX=1` uses
  coalesced SMEM staging + register-resident `WarpFft3D` with zero `<cufftdx.hpp>`
  headers.
* **Options (CUDA modes 1 & 6):** `close_conj=True` (`LRX_CLOSE_CONJ=1`, exact
  `2*Re(accum)` in R-space), `equal_windows=True` (`LRX_EQ_WIN=1`, 2× fewer
  IFFTs when $L = R$), `q_sel`/`q_rows` (`LRX_QSEL=1`, 2-stage IBZ output
  pruning + compact q store), and `vertices=[...]` (1–4 stacked vertex outputs).
  On ROCm, `kdft` serves plain calls (`close_conj=False, equal_windows=False,
  q_sel=None, vertices=None`), with other combinations using XLA.

## 10. Mode 10: the plane FFT with gather-on-load {#mode-10}

Route G transforms occupied cylinder `F (…, n_col)` onto `(n_b, n_c)` via
`plane_from_col (n_b·n_c,)` (`n_col` = empty) without writing the zero plane
(`norm='backward'`, forward; slab form `fn(F, start, size)` slices axis 1 in
place). Persistent CUDA blocks hold $P_B \le 8$ planes in SMEM with optional
`cp.async` staging (`common/lrx_async_gather.h`, 1.11–1.37× on A100).

**Factor splits (`ffi.fft.plane_fft_split`).**
* **CUDA (`allow_noncoprime=True`):** prefers the most balanced coprime
  Good–Thomas split `n = n1·n2` (`2 ≤ n2 ≤ n1 ≤ 40`, zero twiddles), else
  `(n, 1)` for `2 ≤ n ≤ 40`, else the most balanced non-coprime **Cooley–Tukey**
  split (`2 ≤ n2 ≤ n1 ≤ 40`, covering prime powers 64, 81, 125, 128 and grids
  up to 40²). Serves any splittable plane whose `plane_resident_bytes(nb, nc) =
  16·n_b·(n_c|1) + 5·n_b + 8 + 16` fits opt-in SMEM (squares to 100 on sm_80/87,
  78 on sm_86/89/120, 119 on sm_90/100); else XLA static-run concat + `local_fftn3`.
* **ROCm (`kdft/plane_gather_*`, `allow_noncoprime=False`):** coprime
  Good–Thomas splits ≤ 40 using $O(N\log N)$ `kdft::line_reg` within 64 KiB LDS
  (`kdft_plane_fft_pb`), excluding `KDFT_PLANE_FFT_SLOW_AXES = (32,)`
  (`GATE kdft-plane-slower`, 0.93× on MI250X).

## 11. The BSE outer-product load {#bse-outer}

Computes $U = s\,F_k(F^{-1}T\cdot W_R)$ with $T = \sum_K \Lambda\,\Xi$ formed
in-register / SMEM without materializing $T$ (`make_local_kconv_klead_outer`,
DMMA `mma.m8n8k4.f64` on sm_80+, `K` zero-padded to 4, `conj_r` reads
$\overline{\Xi}$, 64-column bank within opt-in SMEM). Both native outer
providers require complex128 legs (`L`, `R`, `P_c`) and accept `complex128` or
real **`float64` `W_R`** (`LRX_VREAL`, halving BSE `W_R` HBM capacity/traffic).

`make_local_kconv_klead_outer_decode` fuses the conduction-band decode
$A[t, k, c, b, \nu] = \sum_{a,\mu}\overline{\psi_c}\,U$ in the store so $U$
never reaches HBM:
* **CUDA (`cufft/kconv_outer_cuda_ffi.cc`):** `prep_l`/`prep_r` pre-tile legs
  for DMMA; supports batched multi-trial decode (leading `bt` axis sharing one
  `W_R` load with `t_groups` SM wave-tail balancing), `WarpFft3D` register 3-D
  FFT when `8 < NK ≤ 64` with pow2 axes ≤ 8, two 8-warp ping-pong banks,
  deterministic phase order, ≤ 8 m8n8 decode blocks/lane, and `< 2³¹` elements
  per operand (`bse_stack_matvec.plan_w_blocks`). Python always passes
  `ksum=0` (DMMA; `lorrax_mathdx_kconv_klead_outer_ksum` FMA target remains in
  the `.so` only).
* **ROCm (`kdft/kconv_outer_rocm_ffi.cc`):** $O(N\log N)$ `line_fft` + FP64 FMA
  K-sum/decode (real `float64` `W_R` + batched trials, `prep` is identity, no K
  padding, `kdft_outer_tile` within 64 KiB LDS, ≤ 32 accumulators/thread).
  Default measured rule routes outer load only when an 8×8 box fits half LDS
  (`GATE kdft-kconv-outer-box`) and keeps decode on XLA
  (`GATE kdft-kconv-outer-decode-slower`); `LORRAX_KDFT_OUTER=all` overrides
  both for gating/benchmarking (`tests/gates/test_kdft_outer_gate.py`).

## 12. Cost {#cost}

Each transform is $O(n_{\rm col}N_k\log N_k)$ flops and one HBM read + write
per operand/result (split arms of modes 7, 8, 11 add one write + read of the
chunk intermediate). Unfold modes eliminate full-k buffers while reading one
parent element per full-k slot.

## 13. Refusals {#refusals}

| refusal | raised at | condition | fix |
|---|---|---|---|
| `GATE mathdx-headers` | startup (`mathdx_root`), build | no importable `nvidia.mathdx` with `include/cufftdx.hpp` | install `nvidia-mathdx==25.6.0` (`cuda12`/`cuda13` extra) |
| `GATE kconv-target` | startup, factory | loaded `.so` lacks selected target | rebuild leg from this tree |
| `GATE cuda-sm80` | startup | CUDA device < sm_80 | run on A100+ or CPU |
| `GATE mathdx-probe` | startup (KV-store demotion) | `lrx_kconv_probe_toolchain` (or legacy probe) fails on any rank; all ranks demote to XLA | install `nvidia-mathdx` supporting device SM |
| `GATE kdft-probe` | startup (ROCm, KV-store demotion) | `_probe_kdft` fails on any rank; all ranks demote to XLA | fix ROCm hipRTC runtime / rebuild ROCm leg |
| `GATE plan-engine` | startup (cpu) | host FFTW3-ABI FFT or CBLAS GEMM fails 2-pt / 1×1 check | put linked engine libraries on `LD_LIBRARY_PATH` |
| `GATE kconv-kgrid` | factory | k-grid not three positive axes | pass `(nkx, nky, nkz)` |
| `GATE mathdx-kconv-axis`, `-residency`, `-kbox-residency`, `-chi-residency` | direct handler / build | direct call past axis ≤ 40 or SMEM limits (factories route to XLA / staged) | call through router factories |
| `GATE mathdx-kconv-unfold-scratch`, `-lorentz-scratch`, `-chi-scratch`, `kdft-kbox-chi-scratch` | apply | XLA scratch allocator refuses split-arm intermediate | pass smaller `scratch_bytes` (mode 11) |
| `GATE mathdx-kconv-outer-{tile,decode-tile,arch,rank}` | build | BSE outer bank/accum overflow, < sm_80, or K % 4 ≠ 0 | check `klead_outer[_decode]_refusal` |
| `GATE mathdx-plane-{split,residency}`, `GATE plane-fft-dtype` | build / trace | non-splittable or oversized mode-10 plane, or non-c128 `F` | use `make_plane_fft_gather` with complex128 |
| `GATE kdft-{axis,nk,kbox-residency,kbox-chi-2d,kbox-build,plane-split,plane-residency,plane-slower,kconv-parent-tile,kconv-plane-tile,kconv-outer-box,kconv-outer-decode-slower,kconv-outer-tile,kconv-outer-decode-tile}` | ROCm factory / build | ROCm `kdft` rule or residency limit (factories fall back to XLA with one warning except `kdft-kbox-build`, which is a build defect) | automatic XLA fallback; `LORRAX_KDFT_OUTER=all` for outer A/B |
| `GATE kminor-workspace-query` | ROCm mode 4 | loaded ROCm `.so` lacks `lrx_kminor_workspace_bytes_rocm` | rebuild ROCm leg in fresh build dir |

Kernel-build failures are sticky per build key
(`kconv_mathdx (fused cuFFTDx k-convolution): <stage> failed -- …`).

## 14. Build and image key {#build-and-cache}

* **In-process & disk cache (`common/rtc_build.{h,cc}`):** NVRTC/hipRTC
  compiles one image per `(context/device, mode, grid, ns, nsr, precision,
  variant)` and stores framed images (`LRXKCONV1\n` + key + payload hash +
  ELF `.cubin` / `.hsaco`) in `cubin_cache_dir()` (seeded via atomic symlinks
  from `CUBIN_STORE`). Cold builds across peer ranks coordinate with atomic
  `O_CREAT|O_EXCL` `.lock` files (180 s / dead-PID stale detection) and
  background `rtc::PrewarmPool` (2–4 workers, urgent front-queue).
* **Shared headers & node-local staging:** Embedded headers are
  `kbox_stage.cuh`, `common/kconv_abi.h`, and `common/lrx_async_gather.h`.
  `ffi.fft.stage_nvrtc_headers()` copies the CUDA + mathdx headers to
  `/tmp/lorrax-<user>/nvrtc-include/<16hex>` in a non-blocking daemon thread
  (two-phase `flock`-locked parallel copy: `.complete_cufftdx` first, then
  `.complete` for cuBLASDx/CUTLASS); `rtc_build.cc` uses the staged copy when
  ready and caches version-file / dist-info lookups in stat-validated
  `/tmp/lorrax-<user>/rtc-meta`.
* **What decides an image:** `(mode, kgrid, ns, nsr, precision, variant, live,
  device arch & SMEM limits)` — never $N_\mu$, band counts, or $P$ (except mode
  10 on `(n_b, n_c, occupied_rows)` and BSE outer on `K` padded to 4 and
  $\lceil n_c/8\rceil$). The image key hashes kernel text including comments, so
  measurement notes live in Python comments above each factory. See
  [compilation §2](compilation.md#2-native-kernels-and-nvrtc-images).

## 15. Numerical contract {#numerical-contract}

* **Dtype:** Modes 2–5 accept all-complex128 or all-complex64 on CUDA/ROCm
  (never cast; host `plan` handlers are complex128 only); all other modes are
  complex128, except mode 11 `float64` `acc`/`alpha` (`complete=True,
  rows=None`) and BSE outer real `float64` `W_R`.
* **XLA k transforms:** For $N_k \le$ `XLA_KDFT_MAX_NK` (`ROCM`/`cpu`: 144;
  `CUDA`: 0), the XLA backend uses a dense flat-k DFT GEMM (`_kdft`) instead of
  `jnp.fft` (relative 1e-15 agreement).
* **In-place aliasing:** Modes 2, 3, 5, mode 4 (`out_layout=0`), and mode 11
  (`acc` when not `None`) alias operand 0 / `acc`.
* **Products & layout independence:** Modes 7, 8, 9, 11 use fused complex
  products (`lrx_mulf`, `lrx_cmac`: round-off parity with XLA). Mode 6 matches
  XLA unfused multiply bit for bit. Single and split arms agree bit for bit,
  and chunk size never changes values.

## 16. Adding a mode {#adding-a-mode}

1. Add the kernel entry under its `LRX_MODE` (on `kbox_stage.cuh`: Load, Mid,
   Store; shared POD structs in `common/kconv_abi.h` with `static_assert` size
   checks).
2. Add the handler and `XLA_FFI_DEFINE_HANDLER_SYMBOL`, register the target in
   `ffi_loader._{CUDA,ROCM_OWN}_TARGET_SYMBOLS`, and add required targets to
   `ffi.fft.KCONV_TARGETS` / `_ROCM_*_TARGETS`. A changed operand contract is a
   new target; changing an existing handler's required contract bumps
   `LORRAX_FFI_ABI_VERSION` ([FFI layer §8](ffi_layout.md#8-hard-invariants)).
3. Add a router factory in `src/ffi/fft.py` (native + XLA composition),
   re-export from `common.fft_helpers`, and add a same-device parity case to
   `tests/gates/test_kconv_xla_gate.py` (and `tests/gates/test_kdft_*_gate.py` for ROCm).
4. Record measured speedups and rejected ideas in the comment block above the
   Python factory, never inside the RTC C++ text.
