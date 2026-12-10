# Parallel algorithms

`runtime`, `isdf.zeta_mubatch`, `gw.w_isdf`, `gw.ppm_accumulators` 2D square-mesh data layout, streaming convolutions, dense solves, and memory/I/O pricing.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Process mesh and layouts {: #par-mesh }

`common.collectives.resolve_mesh` · `common.wfn_layout.psi_specs` · `distrib_la.panel_matmul`
{: .in-code }

<span id="par-mesh-grid"></span><span id="par-mesh-faces"></span><span id="par-mesh-summa"></span>Every driver runs on a square mesh of $P=p_x\times p_y$ devices ($p_x=p_y=\sqrt{P}$), strictly one MPI process per GPU (non-square $P$ or multi-GPU processes stop at startup).

Two-index operators ($V_\bq, W_\bq, G_\bk$) use 2D **faces** `P(None, 'x', 'y')` ($\mu$ on `x`, $\nu$ on `y`, $\bk/\bq$ replicated for local $\bk$-convolutions), scaling leading storage as $1/P$. Canonical orbitals $\psi_{n\bk}(\br_\mu)$ are stored at parent $\bk$-points in two transposed `(band, centroid)` faces ($2\cdot 16\,n_{\mathrm{par}}n_sN_\mu N_b/P$ bytes/rank); band-complete carriers scale as $1/\sqrt{P}$ and are priced against bounded face streaming. Green's functions $G_\bk(t)=\psi\,\mathrm{diag}(w_n(t))\,\psi^\dagger$ run via batched 2D SUMMA [1] (panels of $\le N_b/p$ bands weighted on entry and all-gathered along `y`/`x` with no trailing reduction).

## <span class="n">2</span> The k-convolution {: #par-kconv }

`ffi.fft` · `gw.subtile_stream.plan_windows`
{: .in-code }

<span id="par-kconv-op"></span><span id="par-kconv-unfold"></span><span id="par-kconv-passes"></span>Every $\bk$-convolution ($\zeta$ fit, $\chi^0$, $\Sigma^c$, BSE $W$ kernel) executes on the Born–von Kármán lattice, cutting per-rank cost from $N_k^2N_\mu^2/P$ to $N_kN_\mu^2\log N_k/P$ with zero distributed FFTs:

$$ \sum_\bk \overline{A_\bk(\mu,\nu)}\,B_{\bk+\bq}(\mu,\nu) = \mathrm{FFT}_{\bR\to\bq}\Big[\,\overline{A_\bR(\mu,\nu)}\,B_\bR(\mu,\nu)\Big], \qquad A_\bR = \mathrm{IFFT}_{\bk\to\bR}\,A_\bk \tag{2.1} $$

Operators stay on irreducible $\bk$/$\bq$ wedges: fused CUDA `mathdx` kernels (modes 7, 8, 9, 11 and `make_fused_conv_kplane`; ROCm k-box or XLA fallback elsewhere) apply centroid permutations, wrap/translation phases, spinor rotations, and antiunitary conjugation/transpose directly during the load, keeping only parent outputs ([Symmetry §6.1](symmetry.md#sym-work)). Large tiles stream local $\mu$-row passes ending on whole symmetry orbits inside one `lax.scan`, sized to the 1 GiB tile (§6).

## <span class="n">3</span> The ζ fit in G space {: #par-zeta }

`isdf.pair_kernels` · `isdf.zeta_mubatch.make_route_g_kernel` · `isdf.zeta_mubatch.ZetaG.contract_v` · `gw.gflat_memory_model.plan_zeta_route_g`
{: .in-code }

<span id="par-zeta-proj"></span><span id="par-zeta-batch"></span><span id="par-zeta-solve"></span><span id="par-zeta-cost"></span>Normal equations collapse to band-linear projectors ([ISDF](isdf.md#isdf-fit), [2]):

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption><strong>Fig. G1.</strong> Route-G $\zeta$ fit: band projectors (1), $\bk$-convolution and Gram solve on the $\zeta$ sphere (2), and $\bG$-tiled Coulomb contraction into $V_\bq$ (3).</figcaption>
</figure>

$$ \tilde P^X_{\bar\bk}(\br_\mu,\bG) = \sum_{n\in X}\psi_{n\bar\bk}(\br_\mu)\,\overline{c_{n\bar\bk}(\bG)}, \qquad Z_\bq(\br_\mu,\br) = \frac{1}{N_k}\sum_\bk P^L_\bk(\br_\mu,\br)\,\overline{P^R_{\bk+\bq}(\br_\mu,\br)} \tag{3.1} $$

With $\overline{\psi(\bG)}$ split across $P$ ranks ($16n_pn_bn_sN_{G\psi}/P$), each batch of $b=Pc$ centroids evaluates local projector GEMMs, exchanges via all-to-all to the owning rank, runs local unfold + FFT + $\bk$-convolution onto the $\zeta$ sphere, and writes $Z_\bq(\mu,\bG)$ ($16QN_\mu N_\bG/P$) to host RAM (within 80% free RAM) or SlabIO scratch disk. Next, $\bG$ tiles stream back onto faces to apply $C_\bq^+=B_\bq B_\bq^\dagger$ and accumulate $V_\bq$ (`relativity = "4c"` current channels share steps 1–4 and use per-$\bq$ LU into face outputs; total FFT work scales as $N_\mu N_kn_s^2N_r(\log N_r+\log N_k)/P$):

$$ \zeta_\bq(\mu,\bG_t) = B_\bq\big(B_\bq^\dagger Z_\bq(\mu,\bG_t)\big), \qquad V_\bq(\mu,\nu)\mathrel{+}=\sum_{\bG\in t}\zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG) \tag{3.2} $$

## <span class="n">4</span> Time nodes one at a time {: #par-time }

`gw.w_isdf._get_chi_minimax_kernel_fused` · `gw.response_bank.integrate_response_group` · `gw.ppm_accumulators._device_window_runner`
{: .in-code }

<span id="par-time-chi"></span><span id="par-time-bank"></span><span id="par-time-sigma"></span>Time nodes are built, accumulated, and discarded one at a time so memory scales with output count, never nodes $\times$ outputs (Figs. G3–G4):

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../assets/figures/g3.png)](../assets/figures/g3.png)
<figcaption><strong>Fig. G3.</strong> Streaming $\chi^0$ loop: build $G^{\gtrless}(t_\ell)$, multiply in $\bR$, fold into $\chi^0_\bR(z_o)$ (2), then FFT and Dyson solve (3).</figcaption>
</figure>

- **Fixed-rule $\chi^0$:** one `lax.scan` accumulates $\chi^0_\bR(z_o)$ ($16n_{\mathrm{out}}N_kN_\mu^2/P$), followed by one $\bR\to\bq$ FFT.
- **Tangential response bank:** one shared complex-time sweep computes all support values and $\partial_s$ derivatives; oversized accumulators stream finished row passes to host RAM (≤50% host budget) or per-rank scratch files rather than repeating Green's-function builds.
- **$\Sigma^c$ windows:** each product window compiles as one device loop (pairing two nodes on CUDA to overlap $W^c$ synthesis with $\bk$-convolution when memory allows), projecting onto target bands and folding directly into on-shell slots and exact $\partial_\omega$:

$$ \chi^0_\bR(\br_\mu,\br_\nu;z_o) \mathrel{+}= \alpha_{\ell o}\,\chi^0_\bR(\br_\mu,\br_\nu;t_\ell) \tag{4.1} $$

$$ \Sigma^c_{mn\bk}(\omega_{m\bk})\mathrel{+}=p\,\alpha_\ell\,e^{-i(E_{\mathrm{ref}}-s\,\omega_{m\bk})t_\ell}\,\langle m\bk|\Sigma^c_\bk(t_\ell)|n\bk\rangle \tag{4.2} $$

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../assets/figures/g4.png)](../assets/figures/g4.png)
<figcaption><strong>Fig. G4.</strong> One $\Sigma^c$ node: build $G^{\gtrless}(t_\ell)$ and $W^c(t_\ell)$ (1), multiply in $\bR$ (2), and fold band elements into on-shell frequencies (3).</figcaption>
</figure>

## <span class="n">5</span> Dense per-q linear algebra {: #par-dense }

### <span class="n">5.1</span> The Dyson solve {: #par-dense-dyson }

`gw.w_isdf._dyson_route`
{: .in-code }

Solving $W_\bq=[I-V_\bq\chi^0_\bq]^{-1}V_\bq$ over $Q$ matrices of size $N_\mu$ chooses between two exact-agreement plans (`route W Dyson …`):

- **Local (`[expert] linalg = "local"`, default):** stages parents in rounds of at most $P$ matrices (1 whole matrix/rank/round: 3 whole parent buffers + 2 LU buffers $= 5\cdot 16N_\mu^2 = 80N_\mu^2$ plus 3 face stacks $48QN_\mu^2/P$), running local dense LU and returning via two single-axis all-to-alls whenever

$$ 80\,N_\mu^2 + 48\,QN_\mu^2/P \le B \tag{5.1} $$

- **Distributed (`[expert] linalg = "distributed"`, or above $B$):** forms $I-V\chi^0$ on faces via SUMMA and solves across all $P$ ranks with batched distributed LU (cuSOLVERMp on CUDA, ScaLAPACK on CPU, partial-pivot `native2d` on ROCm).

### <span class="n">5.2</span> Tangential constructor and BSE seeds {: #par-dense-sp }

`gw.tangential_constructor`
{: .in-code }

<span id="par-bse-seeds"></span>The tangential pole constructor likewise runs local one-parent-per-rank rounds when the pencil fits, else mesh-distributed face eigensolves. BSE Davidson initialization selects lowest transitions distributively on owned band tiles via a bounded cached executable (subspace TSQR retains a $Pm^2$ replicated factor floor).

## <span class="n">6</span> Memory and I/O {: #par-mem }

`lxkit.memory.resolve` · `runtime.tiles.tile_units` · `file_io.slab_io.SlabIO`
{: .in-code }

<span id="par-mem-budget"></span><span id="par-mem-tile"></span><span id="par-mem-io"></span>Planners share one minimum-across-ranks per-device budget $B$ (capped downwards by `[expert] memory_per_device_gb`; $T_{\mathrm{ord}}=16$ MiB; ~31.6 GB on A100-40GB):

$$ B = (L-O_{\mathrm{pend}})(1-r)-T_{\mathrm{ord}} \tag{6.1} $$

Streamed loops size chunks purely from array shapes to a deterministic **1 GiB** tile; over-budget prices warn and run at minimum size (only a compiled module exceeding total card memory stops before launch). See the [cluster guide](../using/clusters.md#resident-memory) and [cluster memory guidance](../using/clusters.md#budget). Bulk arrays transfer via parallel HDF5 hyperslabs (`SlabIO`) in mesh-independent logical order (64 MiB strips per rank).

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $P=p_x\times p_y$; $N_\mu, N_k, n_{\mathrm{par}}, Q, N_b, n_s$ | devices; centroids, full/parent $\bk$, stored $\bq$, bands, spinor count |
| $N_\bG, N_{G\psi}, N_r$; $\tilde P^X, B_\bq$; $t_\ell, \alpha_{\ell o}, B, L, r$ | spheres/grid; projectors, $C_\bq^+$ factor; time nodes/weights, budget |

## References {: #refs }

1. R. A. van de Geijn and J. Watts, Concurrency: Pract. Exper. 9, 255 (1997).
2. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
