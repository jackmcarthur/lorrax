# Compute kernels

The k-axis convolutions, band GEMMs, little-group Reynolds projector, and local FFTs underlying GW and BSE, with their operand shapes, sharding, backends, and routing rules.
{: .page-summary }

In the ISDF basis, building $G_\bk(\mu,\nu;\tau)$ and projecting $\Sigma_\bk(\mu,\nu)$ back to bands are batched GEMMs, while equal-time k-space products ($\chi^0_\bq$, $\Sigma_\bk$, the BSE direct $W$ term, and the $\zeta$-fit Gram matrix) reduce via Born–von Kármán supercell FFTs to $\mathcal{O}(N_\mu^2 N_k \log N_k)$ convolutions ([Time–frequency transforms](../theory/time-frequency.md#conv-time)). This page documents the native FFI and JAX kernel factories that execute those stages.
{: .lead }

## Conventions {: #conventions }

| symbol / rule | meaning |
|---|---|
| $(n_{kx}, n_{ky}, n_{kz})$, $N_k$ | k grid and total count; flat k index $(k_x n_{ky} + k_y) n_{kz} + k_z$ (C order, $k_z$ fastest) |
| $\bR$, $\mu, \nu$, $n_s$ | supercell lattice vector; centroid indices sharded on `'x'` and `'y'`; spin extent `1`, `2`, or `4` |
| $F_k$, $F_k^{-1}$ | unnormalized forward ($e^{-2\pi i\bk\cdot\bR}$) and inverse ($e^{+2\pi i\bk\cdot\bR}$) DFT along k |
| $n_{\rm parent}$ | parent k (or q) count before symmetry unfolding ([Symmetry §1.4](../theory/symmetry.md#sym-parent-k)) |

All kernels run on the 2-D `('x', 'y')` mesh with k axes replicated (sharding a k axis raises in `ffi.fft.validate_flat_spec`). K-leading `PartitionSpec`s are passed in 3-D form `(None, None, None, *trail)` and flattened by the factory. Operands are `complex128` in fp64 unless noted. Python computes one total FFT scale (`ffi.fft.ffi_fft_scale`, `conv_kpair_scale`) from `jnp.fft`'s `norm` convention; physics prefactors are passed via `mult`.

## Kernel summary {: #summary }

| kernel | computes | Python entry | native source (`src/ffi/cpp/`) | backends |
|---|---|---|---|---|
| [$\chi^0$ time node](#chi0-node) | $acc_o \mathrel{+}= \alpha_o\sum_{ab}\overline{\hat G^c_{ab}(\bR)}\,\hat G^v_{ab}(\bR)$ | `ffi.fft.make_kconv_chi_unfold`, `make_kconv_chi_vertex` | `cufft/kconv_mathdx_cuda_ffi.cc`; `kdft/kbox_rspace_*` | mathdx, kdft, host FFT + XLA, XLA |
| [$W$ wedge to $\bR$](#w-wedge) | $Y_\bk=s\,F_k^{-1}(\mathcal L_\bk\hat O_\bk\mathcal R_\bk^\dagger)$ | `ffi.fft.make_kfft_klead_unfold` | as above | mathdx, kdft, host FFT + XLA, XLA |
| [$\Sigma = G \star W$](#sigma-conv) | $U=s\,F_k(F_k^{-1}\hat G\cdot W_\bR)$ at stored k rows | `ffi.fft.make_kconv_klead_unfold`, `make_kconv_klead`, `make_kconv_lorentz_unfold` | as above; `fftw/fft_flat_k_ffi.cc` | mathdx, kdft, host FFT, XLA |
| [flat-k FFT](#flat-k) | $Y=s\,F^{\pm}_kX$, k leading or trailing | `ffi.fft.make_kfft_klead`, `make_kfft_kminor`; `common.fft_helpers.make_flat_k_fft` | `cufft/`; `kdft/kdft_{klead,kminor}_*`; `fftw/fft_flat_k_ffi.cc` | mathdx, kdft, FFTW3 ABI, XLA |
| [BSE $W$ term](#bse-w) | $U=s\,F_k(F_k^{-1}T\cdot W_\bR)$, $T=\sum_K\Lambda_K\Xi_K$ | `ffi.fft.make_local_kconv_klead_outer[_decode]`, `make_local_kconv_klead`, `make_kconv_kminor` | `cufft/kconv_outer_cuda_ffi.cc`; `kdft/kconv_outer_rocm_ffi.cc` | mathdx (DMMA), kdft, XLA |
| [$\zeta$-fit pair Gram](#pair-gram) | $U_\bq=s\,F_k\sum_{ab}\phi_l\phi_r\,\overline{F_k^{-1}P^L}\cdot F_k^{-1}P^R$ | `ffi.fft.make_fused_conv_kpair`, `make_fused_conv_kparent`, `make_fused_conv_kplane` | `cufft/`; `kdft/kbox_{parent,plane}_*` | mathdx, kdft, host FFT + XLA, XLA |
| [plane FFT + gather](#plane-fft) | 2-D FFT of plane scattered from occupied cylinder | `ffi.fft.make_plane_fft_gather`, `LocalFourierPlan(in_gather=...)` | `cufft/`; `kdft/plane_gather_*` | mathdx, kdft, XLA |
| [little-group projection](#lg-project) | Reynolds average of scalar parent operators | `ffi.lg_project.lg_project_local` | `lg_project/` | CUDA, ROCm, CPU, XLA |
| [Green-build GEMM](#green-gemm) | $G_q=A_q\,\mathrm{diag}(w_q)_{lo:hi}\,B_q$ over band interval | `distrib_la.gemm_plan`, `panel_matmul` | `active_gemm/`; `cublas/local_active_gemm_ffi.cc` | CUDA/ROCm device-bounds, cuBLAS/rocBLAS, JAX |
| [band projection](#band-projection) | $O_{\bk,mn}=\sum\overline{\psi_{m\bk}(\mu)}\,O_\bk(\mu,\nu)\,\psi_{n\bk}(\nu)$ | `common.contract_bands.contract_bands_block_reshard` | `cblas/gemm_batch_ffi.cc` (CPU legacy) | XLA dots, CBLAS |
| [box FFT / Fourier plan](#local-fft) | 3-D box FFT; pruned separable $R_{\rm out} F E_{\rm in}$ | `common.fft_helpers.*`, `common.fourier_plan.LocalFourierPlan` | `cufft/fourier_plan_cuda_ffi.cc`; `hipfft/fourier_plan_rocm_ffi.cc` | cuBLAS+cuFFT+cuBLASDx, rocBLAS+hipFFT, XLA |

`mathdx` uses NVRTC-compiled cuFFTDx thread FFTs from `nvidia-mathdx` in one shared-memory pass; `kdft` is the hipRTC-compiled ROCm equivalent. Logs identify kernels by mode number (`mode 0`–`mode 11`).

## Backend routing {: #routing }

`ffi.fft.kconv_backend(mesh, kgrid)` selects the k-axis backend automatically from device vendor (no input-file key or env var overrides it; callers never branch on backend):

| platform | backend | native coverage and fallback rules |
|---|---|---|
| CUDA | `mathdx` | Modes 0–11 + direct-q $\chi^0$ (`m11q`). Falls back to XLA (with `RuntimeWarning` and router log) if `ffi.fft.mathdx_refusal(kgrid)` triggers: any k axis $> \texttt{KCONV\_AXIS\_MAX} = 40$, split-arm 16-column tile exceeding opt-in shared memory (~$25^3$ on A100), k-trailing modes 4–5 exceeding shared memory, or failed startup probe. GPUs below compute capability 8.0 raise at startup. |
| ROCm | `kdft` | Modes 1–11 (including mode 8 Lorentz `lorrax_kdft_kconv_klead_unfold_wparent`, `make_kconv_chi_vertex` via `lorrax_kdft_kconv_chi_vertex`, direct-q $\chi^0$ via `lorrax_kdft_kconv_chi_unfold_q`) and BSE outer load (`LORRAX_KDFT_OUTER`: `measured` or `all`) within `KDFT_NK_MAX = 10240`, per-mode axis caps, and 64 KiB LDS (`KDFT_KBOX_LDS = 65536`); falls back to XLA outside bounds with one-time announcement. |
| CPU | `plan` | Unfolds and spin sums in XLA using host FFTW3-ABI targets `lorrax_mklfft_flat_k`, `lorrax_mklfft_gw_conv`, `lorrax_mklfft_kconv_klead`, `lorrax_mklfft_kconv_kminor` (bound from loaded MKL/FFTW, `$LORRAX_FFTW3_SO`, or standard sonames). |
| Other / fallback | `xla` | Dense DFT GEMM along k for $N_k \le 144$ on ROCm/CPU (`XLA_KDFT_MAX_NK`), else `jnp.fft`. |

`ffi.fft.require_kconv(mesh)` runs once at startup from `runtime.initialize_communicator_stack` to verify `ffi.fft.KCONV_TARGETS` and execute a probe kernel. `with ffi.fft.xla_reference():` forces the XLA backend on any platform; `tests/gates/test_kconv_xla_gate.py` holds every vendor route within relative $10^{-12}$ of this reference. `prewarm_gw_kgrid`, `prewarm_plane_fft`, and `prewarm_fourier_pair` precompile and cache NVRTC/hipRTC images ahead of timed loops.

For GEMMs, Green builds route through [`distrib_la`](distrib_la.md#gemm). Band projection's CPU CBLAS path is controlled by `LORRAX_BANDS_GEMM_FFI` (`on` default, `off` for XLA fallback) and `LORRAX_MKLBLAS_THREADS` (`auto`, `off`, or integer).

## The k-convolution {: #kconv }

Every k-axis kernel computes a correlation or convolution of k-periodic centroid operators:

$$
U_\bq(\mu,\nu)=\frac{1}{N_k}F_k\Big[\overline{F_k^{-1}A}\cdot F_k^{-1}B\Big]\,(\bq),\qquad
(A\star B)_\bk(\mu,\nu)=\frac{1}{N_k}F_k\Big[F_k^{-1}A\cdot F_k^{-1}B\Big]\,(\bk).
$$

On CUDA and ROCm, fused kernels hold k-column tiles in shared memory/LDS across both transforms and unfold parent-k operands on load, reading each operand once and avoiding full-k intermediates.

### Shared contract {: #kconv-contract }

- **Sharding boundary.** `make_local_*` and pair/parent/plane factories return rank-local callables for use inside `shard_map`; all others wrap their own `shard_map`.
- **Unfold-on-load tables.** Parent-k factories accept `symmetry_maps.unfold_load_tables` (`UnfoldLoadTables`: `row`, `trs`, shard-local `lsrc`/`rsrc`, umklapp phases `mph`/`nph`, `spin`) and form $\hat G_\bk[\mu a,\nu b]=\sum_{cd}U_\bk[a,c]\,V_\bk[\mu c,\nu d]\,\overline{U_\bk[b,d]}$ ([symmetry_maps](symmetry_maps.md#operators-related)). Passing `load=symmetry_maps.device_load_tables(...)` keeps tables as runtime operands instead of baking them into HLO literals. Antiunitary rows read transposed partner `Gt` or form `conj(G)` on load when `Gt` is `None`.
- **Row passes, aliasing, and scratch.** Modes 7, 8, 9, and 11 accept optional replicated `live` (`int32[2]`) `[lo, hi)` so dead rows in equal-width `lax.scan` passes are skipped. Modes 2, 3, 5, 4 (`out_layout=0`) alias operand 0, and mode 11 aliases `acc` (donate these buffers). Split-arm intermediates on large grids (modes 7, 8, 11) draw up to 1 GiB from XLA's scratch allocator (`ffi.fft.klead_unfold_scratch_bytes`, `chi_unfold_scratch_bytes`), invisible to `memory_analysis()`.

### $\chi^0$ time node (mode 11) {: #chi0-node }

Accumulates one time node from parent Greens `Gv`, `Gc` (and partners `Gvt`, `Gct`) of shape `(n_parent, μ, n_s, ν, n_s)` at `P(None,'x',None,'y',None)` with replicated `alpha (n_out,)` into `acc (n_out, nk, μ, ν)` at `P(None,None,'x','y')`:

$$
acc[o] \mathrel{+}= \alpha_o\sum_{ab}\overline{\hat G^c_{ab}(\bR)}\,\hat G^v_{ab}(\bR)\quad(+\text{c.c. when }\texttt{complete}).
$$

`make_kconv_chi_unfold(mesh, kgrid, tables, *, n_out, complete, norm="ortho", scratch_bytes=None)` returns `fn(acc, Gv, Gc, alpha, Gvt=None, Gct=None, load=None, live=None, rows=None)`. Passing `acc=None` writes $\alpha\chi_\tau$ directly; when `fn.q_store` is True (tested by `chi_q_store_ok(mesh, kgrid, ns, n_out)`), passing `rows=` emits selected q rows directly via `lorrax_{mathdx,kdft}_kconv_chi_unfold_q` without a separate forward FFT. `make_kconv_chi_vertex` implements the four-current form with up to 3 monomial vertices per side on CUDA and ROCm.

```python
kconv = make_kconv_chi_unfold(mesh_xy, kgrid, tables, n_out=n_out, complete=True)
chi_fftn = make_flat_k_fftn(mesh_xy, kgrid, chi_spec, norm="ortho")
# inside lax.scan over minimax nodes:
acc = kconv(acc, Gv.G, Gc.G, alpha, *partners, load=g_load)
chi_q = chi_fftn(acc[0])
```

### $W$ wedge to $\bR$ space (mode 9) {: #w-wedge }

`make_kfft_klead_unfold(mesh, kgrid, tables, *, norm="ortho")` returns `fn(Wp, Wt=None, load=None, live=None) -> Y`: computes $Y_\bk = s\,F_k^{-1}(\mathcal L_\bk \hat O_\bk \mathcal R_\bk^\dagger)$ directly from wedge-stored `Wp (n_wedge, μ·n_l, ν·n_r)` at `P(None,'x','y')` without materializing full-zone $W$. Hermitian $W$ uses `trs_rule="conj"` (`Wt=None`).

### $\Sigma = G \star W$ (modes 7, 2, 8) {: #sigma-conv }

$$
\Sigma_\bk(\mu a,\nu b)=s\,F_k\big[\hat G_{ab}(\bR;\mu,\nu)\cdot W_\bR(\mu,\nu)\big],\qquad \bk\in\texttt{store\_rows}.
$$

- `make_kconv_klead_unfold(mesh, kgrid, tables, *, store_rows, norm="ortho", mult=1.0, w_tables=None)` (mode 7) returns `apply(G, Gt, W_prep, *, conj_partner=False, rows=None, load=None, live=None, Wt=None, w_load=None)` writing `(len(store_rows), n_s, μ, n_s, ν)` at `P(None,None,'x',None,'y')`. `rows=(x0, bx, xs, xn)` selects one x-block of left centroids. Passing `w_tables` fuses scalar $W$ parent-wedge unfolding directly into the kernel load (accepting `Wt` and `w_load`).
- `make_kconv_klead(mesh, kgrid, t_spec, w_spec, *, norm="ortho", mult=1.0)` (modes 3 then 2) returns `KConvStored(prep, apply)` for full-k `T (nk, a, mx, b, my)` in place; `W_prep = prep(W)` is backend-private and must be passed only to its own `apply`.
- `make_kconv_lorentz_unfold(mesh, kgrid, tables, *, w_tables, left_vertices, right_vertices, store_rows, norm="ortho", mult=1.0)` (mode 8) computes four-current $\Sigma$ with $W$ unfolded from its parent-q tile on load; natively accelerated on both **CUDA** (`mathdx`) and **ROCm** (`lorrax_kdft_kconv_klead_unfold_wparent`).

### Flat-k FFT (modes 3, 5) {: #flat-k }

`make_kfft_klead` transforms leading flat k `(nk, *trail)`; `make_kfft_kminor` transforms trailing `(..., nkx, nky, nkz)` (`kind='ifftn'|'fftn'`, plus `make_local_*` forms). Physics callers go through `common.fft_helpers.make_flat_k_fft` (`make_flat_k_ifftn`, `make_flat_k_fftn`), which requires `out_spec == spec`. Modes 2–5 accept `complex64` on `mathdx` and `xla` (for BSE fp32 GMRES); host FFTW handlers accept `complex128` only.

### BSE $W$ term {: #bse-w }

`bse.bse_stack_matvec.make_w_term(mesh, nkx, nky, nkz)` evaluates the screened direct term $(WX)_{cv\bk}$ inside a collective-free `lax.scan` over trial vectors `X (b, n_c, n_v, nk)` at `P(None,'x','y',None)` against `psi_c_X`, `psi_v_Y`, and R-space `W_R`, finishing with one reduce-scatter per trial block. Trace-time routing picks the first supported route (`[bse] W term:`):

| route | kernel | materialized in device memory |
|---|---|---|
| `fused` | `make_local_kconv_klead_outer_decode`: $T=\sum_K \Lambda_K \Xi_K$ on FP64 tensor cores (`mma.m8n8k4.f64`, sm_80+), mode 2 transforms, and $\overline{\psi_c} U$ decode in shared memory | neither $T$ nor $U$ |
| `outer` | `make_local_kconv_klead_outer`: same outer load, decode in XLA | $U$ |
| `xla` | XLA ZGEMM for $T$, then `make_local_kconv_klead` (mode 2) | $T$ and $U$ |

`klead_outer_refusal` / `klead_outer_decode_refusal` gate residency; $K = \min(n_c, n_v)$ is zero-padded to a multiple of 4. Because every handler operand is capped at $2^{31}$ elements, `bse_stack_matvec.plan_w_blocks` tiles $(\mu, \nu)$ below the cap. Non-TDA screening in `bse.bse_ring_comm` uses k-trailing `make_kconv_kminor` (mode 4, `out_layout=1`) and `make_kfft_kminor` (mode 5).

### $\zeta$-fit pair Gram (modes 0, 1, 6) {: #pair-gram }

Computes $U_\bq = N_k^{-1} F_k \sum_{ab}\phi_l[a]\phi_r[b]\,\overline{F_k^{-1}P^L_{ab}}\cdot F_k^{-1}P^R_{\pi_l a,\pi_r b}$ (`norm="forward"`, quarter-turn phases $\phi \in \{\pm1,\pm i\}$, $n_s \le 4$): `make_fused_conv_kpair` (mode 0, full k), `make_fused_conv_kparent` (mode 1, parent k unfolded on load via ten tables, used by `isdf.core`), and `make_fused_conv_kplane` (mode 6, reading plane-FFT output with Bloch phase and L/R split on load). On CUDA, rows exceeding shared memory (above ~$N_k = 3477$ on A100) stream in spatial tiles up to $32 \times 64$ columns.

### Plane FFT with gather (mode 10) {: #plane-fft }

`make_plane_fft_gather(mesh, plane_from_col, n_col, plane_shape)` computes the 2-D `norm='backward'` FFT directly from a compact `complex128` cylinder `F (..., n_col)` without writing the scattered plane (`fn(F, start, size)`). Runs natively when both sides factor into coprime factors $\le 40$ and fit opt-in shared memory (`ffi.fft.plane_resident_bytes`), falling back to `jnp.fft.fftn` otherwise. Exposed through `LocalFourierPlan(in_gather=...)`.

## Little-group Reynolds projector {: #lg-project }

`src/ffi/lg_project.py` wraps the native `lorrax_lg_project` kernel (`src/ffi/cpp/lg_project/`, compiled for CUDA, ROCm, and CPU) that projects scalar parent operators onto their little-group invariant subspace without materializing every symmetry image in XLA:

- `is_lg_project_available(mesh) -> bool`: reports whether `lorrax_lg_project` is usable on `mesh`.
- `lg_project_local(plus, partner, x_idx, y_idx, local_x, local_y, wraps, op_offsets, op_ids, op_anti, parent_mode, parent_scale, q_frac, q2_int, *, partner_transposed=False)`: executes on shard-local `(B, ml, nl)` tiles inside `shard_map`.
- `with ffi.lg_project.xla_reference():`: forces the exact XLA fallback for parity testing.

## GEMM kernels {: #gemm }

### Green-build GEMM {: #green-gemm }

`gw.greens_function_kernel.build_G_tau` / `build_G_parents` construct $G_\bk(\mu,\nu;\tau) = \sum_{n\in[lo,hi)} \psi_{n\bk}(\mu)\,w_n(\tau)\,\psi^*_{n\bk}(\nu)$ via [`distrib_la.gemm_plan`](distrib_la.md#gemm-plan) (`enable_active_range=True`, face or axis layout) and [`distrib_la.panel_matmul`](distrib_la.md#panel-matmul). Only exact-zero columns outside $[lo, hi)$ are skipped.

Locally inside an active-range plan:
- **CUDA and ROCm (`device` route):** runs `lorrax_active_gemm_device[_out]` (`src/ffi/cpp/active_gemm/`), a runtime-compiled kernel that reads `[lo, hi)` on the device (no host sync), applies `weights` and `conj_b` on load, and computes inner products on FP64 DMMA (CUDA sm_80+) or MFMA (ROCm gfx90a/gfx94x). Compile-time bounds from `plan.prepare_active_range(lo, hi)` use `lorrax_cublas_local_prepared_active_range_gemm` (`src/ffi/cpp/cublas/local_active_gemm_ffi.cc`).
- **CPU (`interval` route):** decomposes dynamic intervals into power-of-two widths via `lax.switch` in JAX so inactive columns never enter arithmetic.

Invalid traced bounds return all-NaN rather than clamping. See [distrib_la](distrib_la.md#gemm) for full signatures and dense solves.

### Band projection {: #band-projection }

`common.contract_bands.contract_bands_block_reshard(mesh_xy, *, channels="none", extra="none", layout="legacy", face_shape=None, right_face_shape=None, ...)` projects $O[e?,\bk,s,\mu,s',\nu]$ onto $\overline{\psi_L}[\bk,m,s,\mu]$ and $\psi_R[\bk,s',\nu,n]$, returning `P(None,'x','y')` without forming any `(m, n, k)` or `(μ, μ)` matrix on one rank:

| `layout` | mechanism | per-rank memory |
|---|---|---|
| `face` | operator stays tiled; $\psi_L$ resident 1/P slab; $\psi_R$ streams in band chunks (`prepare`/`accumulate`/`finish` for x-blocked operators) | $16N_k[n_b n_s(\mu_l+\mu_r)/p+n_b^2+3n_bn_s\mu/P]$ B |
| `axis` | local bands; local contraction + one `(n_b, n_b)` reduce-scatter | $16N_k n_b^2$ per channel |
| `legacy` | right GEMM, `psum_scatter('y')`, left GEMM, `psum_scatter('x')` | two partials |

The mesh's minor axis must be `'y'`. `channels="split_reim"` projects real and imaginary parts separately. On CPU, the `legacy` right GEMM invokes `ffi.gemm.gemm_batch` (`lorrax_mklblas_gemm_batch`, `src/ffi/cpp/cblas/gemm_batch_ffi.cc`, supporting f64/f32/c128/c64); GPU layouts lower directly to XLA/cuBLAS/rocBLAS dots.

## Local transforms {: #local-fft }

### Box FFT {: #box-fft }

`common.fft_helpers.local_fftn3` / `local_ifftn3` run 3-D `jnp.fft` over the trailing three box axes of a device-local shard; `make_sharded_fftn_3d` / `make_sharded_ifftn_3d` wrap them in `shard_map`. Call `local_*` only inside `shard_map` (an eager call gathers the array to every rank).

### Local Fourier plan {: #fourier-plan }

```python
plan = LocalFourierPlan(extents, axes, *, sign, norm="backward", dtype=jnp.complex128,
                        in_support=None, out_support=None, out_perm=None,
                        in_gather=None, mesh=None, device_kind=None)
y = plan(x, start=None, size=None, *, pre_kvecs=None, post_kvecs=None,
         pre_phase_sign=1, post_phase_sign=1)
```

Computes pruned separable $y = R_{\rm out} F_{\rm sign,norm} E_{\rm in} x$ on one device over up to three axes in `complex128`, with optional pre/post Bloch-phase application (`pre_kvecs`, `post_kvecs`). Each axis runs as a dense DFT GEMM when $N$ lies in `GEMM_CROSSOVER` and $n_{\rm in} n_{\rm out} \le \kappa N^2$ ($\kappa = 0.54$), otherwise joining an FFT group (`plan.stages` records the split):

- **NVIDIA A100/H100/H200/GH200/B200:** GEMM on **16–64** (3-D) and **32–64** (1-D/2-D); axes with $N > 64$ route to staged pruned 1-D cuFFT. Lowers to `lorrax_fourier_plan_mathdx` (cuBLAS + fused cuBLASDx trailing pair + cuFFT).
- **AMD MI250X/MI300A/MI300X:** GEMM on **12–80** (3-D) and **16–128** (2-D), with restriction GEMMs disabled and device-leg FFT enabled. Lowers to `lorrax_fourier_plan_rocm` (rocBLAS + hipFFT).
- **CPU / unknown devices:** FFT on every axis via XLA `tensordot`/`jnp.fft`.

On CUDA and ROCm, non-trailing contiguous FFT runs with `left > 1` and `right > 1` transpose to trailing unit-stride slots via coalesced `RemapT2D` passes (fusing per-run embed/restrict, or `remap_phase_sep`/`remap_phase` when Bloch phases are fused) so cuFFT/hipFFT executes as a single in-place launch (`loops == 1`) with zero extra scratch. Agrees with `np.fft` to relative $10^{-12}$; sizes above $2^{31}-1$ raise `ValueError`.

## Extending and gotchas {: #extending }

To add a new equal-time centroid kernel, pick the existing factory whose k-axis position matches your tile (transposing adds a full device-memory pass): `make_kconv_klead[_unfold]` for $\sum_\bq A_{\bk-\bq} B_\bq$, `make_kconv_chi_unfold` or pair factories for $\sum_\bk \overline{A_\bk} B_{\bk+\bq}$, and `make_flat_k_fft` for single transforms. A new native mode needs a C++ handler, registration in `ffi_loader` and `ffi.fft.KCONV_TARGETS`, a router factory with its XLA composition, and a parity test in `tests/gates/test_kconv_xla_gate.py` (relative $10^{-12}$ against `xla_reference()`). Never mutate an existing target's operand contract; define a new target name instead.

### Invariants and gotchas {: #gotchas }

- **Cross-backend parity is relative $10^{-12}$, not bitwise.** FFT engines and BLAS libraries reassociate; within one backend, reruns on a fixed device/toolkit are bitwise identical.
- **Unfold tables are mesh- and plan-specific.** Mismatched tables raise; always pass device-placed `load=` tables in production to keep HLO small.
- **First-call compilation caches failures too.** NVRTC/hipRTC images compile on first use and cache on disk; a build failure is cached per build key.
- **Check router logs before benchmarking.** Grids exceeding axis or shared-memory caps demote to XLA with a warning.

## Where LORRAX uses it {: #where-used }

| module | kernels |
|---|---|
| `gw.w_isdf`, `gw.screening` | Green GEMM, $\chi^0$ node (mode 11), flat-k FFT, $W$ wedge to $\bR$ (mode 9) |
| `gw.ppm_tau_kernel`, `gw.cohsex_sigma`, `gw.mpa.sector_sigma` | Green GEMM, mode 9, $\Sigma$ convolutions (modes 7, 2, 8), band projection |
| `gw.photon_sigma`, `gw.wavefunction_bundle`, `gw.plane_wave_pipeline` | band projection, `LocalFourierPlan` |
| `gw.qsgw_head`, `bandstructure` | flat-k FFT |
| `isdf.core`, `isdf.zeta_mubatch` | $\zeta$-fit pair Gram (modes 0, 1, 6), plane FFT + gather (mode 10) |
| `bse.bse_stack_matvec`, `bse.bse_ring_comm`, `tdagw.{dynsig,model}` | BSE $W$ term (outer/fused/mode 2), ring rung (mode 4), flat-k FFT (mode 5) |
| `common.mtxel_sweep`, `common.wfn_transforms` | box FFT |
| `symmetry_maps` (`qgrid_trs`) | `ffi.lg_project.lg_project_local` |

Related: [minimax](minimax.md), [distrib_la](distrib_la.md), [symmetry_maps](symmetry_maps.md), [zeta_loader](zeta_loader.md), [wfn_loader](wfn_loader.md).
