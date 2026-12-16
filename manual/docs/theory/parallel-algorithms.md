# Parallel algorithms

`LORRAX` Square 2D processor-mesh distribution, rank-local FFT $\bk$-convolutions, 2D sub-tile streaming, $O(N_q^0)$ three-tier residency, automatic dense per-$\bq$ linear algebra, and parallel HDF5 I/O.
{: .page-summary }

Every LORRAX driver runs on a square 2D mesh of $P = p_x \times p_y$ devices with one MPI process per GPU or CPU device. Distributing the $N_\mu$ interpolation-point indices across both mesh axes scales each 2D operator face as $M = 16\,n_s^2 N_\mu^2 / P$ bytes per rank and keeps every $\bk$- and $\bq$-column rank-local, so no FFT is ever distributed. Streaming single $\bq$-faces, 2D $(\mu_b, \nu_c)$ sub-tiles, and complex time nodes one at a time holds GPU HBM and Tier-3 host workspaces at **$O(N_q^0)$**—bounded by a single active tile rather than momentum-grid size or quadrature node count.

## Square process mesh and local k-convolutions {: #par-mesh }

At startup, LORRAX arranges all $P$ processes into a square $p_x \times p_y$ grid ($p_x = p_y = \sqrt{P}$) with strictly one MPI process per GPU, halting immediately on non-square counts or multi-GPU processes. Two-index ISDF operators—$V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;z)$, and $G_\bk(\br_\mu,\br_\nu;t)$—are partitioned into 2D **faces** with $\mu$ along `x`, $\nu$ along `y`, and the entire $\bk$ or $\bq$ axis resident on every rank, dividing face storage by $P$.

Canonical parent orbitals $\psi_{n\bar{\bk}}(\br_\mu)$ live at the raw irreducible parent $\bk$-points. On square non-bispinor meshes, GW and `lorrax downfold` retain a single resident orbital face (bands along `x`, interpolation points along `y`, costing $16\,n_{\mathrm{par}} n_s N_\mu N_b / P$ bytes per rank). Transposed slices are derived on demand via one point-to-point partner swap; four-component bispinor routes retain both orientations.

Constructing a Green's function $G_\bk(t) = \psi\,\mathrm{diag}(w_n(t))\,\psi^\dagger$ at a time node uses either a fused axis-sharded contraction or a batched 2D SUMMA multiplication [1]. Under SUMMA (on CPUs or indivisible orbits), band panels of at most $N_b/\sqrt{P}$ columns are weighted on the fly and all-gathered along mesh axes. Local multiplications then populate each rank's face without ever replicating the full band set.

Every momentum convolution—across the $\zeta$ fit, $\chi^0$, $\Sigma^c$, $\Sigma^x$, and the BSE direct kernel—evaluates as a pointwise product on the Born–von Kármán lattice:

$$
\sum_\bk \overline{A_\bk(\mu,\nu)}\,B_{\bk+\bq}(\mu,\nu) = \mathrm{FFT}_{\bR\to\bq}\Big[\,\overline{A_\bR(\mu,\nu)}\,B_\bR(\mu,\nu)\Big],
\qquad
A_\bR = \mathrm{IFFT}_{\bk\to\bR}\,A_\bk.
$$

This reduces per-rank work from $O(N_k^2 N_\mu^2/P)$ to $O(N_k N_\mu^2\log N_k/P)$. Because each column of $N_k$ values belongs to one rank, every lattice FFT executes strictly locally with zero inter-rank communication. Operators remain stored solely on irreducible $\bk$ and $\bq$ parents; fused device kernels apply point permutations, wrap phases, spinor rotations, and antiunitary rules on the fly during loads and write back only irreducible outputs ([symmetry](symmetry.md#sym-work)).

Whenever an unsplit operator pass would exceed GPU headroom, LORRAX switches automatically to **2D $(\mu_b, \nu_c)$ sub-tile streaming**, looping column-outer over $\nu_c$ and row-inner over $\mu_b$ along symmetry-aligned orbit cuts. Orbit alignment keeps symmetry unfolding strictly rank-local, holds inter-node row traffic to a single pass, reuses one compiled kernel across all slabs, and caps GPU HBM at the $O(N_q^0)$ tile floor.

## The G-space ζ fit {: #par-zeta }

To compute ISDF interpolation vectors without ever forming pair densities or storing $\zeta(\br)$ in real space, LORRAX collapses the normal equations into band-linear projectors spanning interpolation points and plane waves ([ISDF and V(q)](isdf.md#isdf-fit), [2]):

$$
\tilde{P}^X_{\bar{\bk}}(\br_\mu, \bG) = \sum_{n\in X} \psi_{n\bar{\bk}}(\br_\mu)\,\overline{c_{n\bar{\bk}}(\bG)},
\qquad
Z_\bq(\br_\mu, \br) = \frac{1}{N_k}\sum_\bk P^L_\bk(\br_\mu, \br)\,\overline{P^R_{\bk+\bq}(\br_\mu, \br)}.
$$

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption markdown="span"><strong>Fig. G1.</strong> Route-G $\zeta$ fit: forming band projectors (1), evaluating the $\bk$-convolution and Gram solve directly on the $\zeta$ sphere (2), and accumulating $V_\bq$ by $\bG$-tiled Coulomb contraction (3).</figcaption>
</figure>

The Stage-1 planner selects one of **three plane-wave residency tiers** automatically with no user switches. **Tier 1** holds $\overline{\psi(\bG)}$ sharded across GPU HBM when space permits; **Tier 2** keeps it in host RAM and double-buffers H2D transfers; **Tier 3** streams multi-pass right-band slabs whenever the full wavefunction exceeds host RAM.

Interpolation points execute in batches of $b = P c$ points, with each rank owning $c$ points in complete symmetry orbits. For every batch, LORRAX gathers $\psi_{n\bar\bk}(\br_\mu)$ from the resident orbital face, contracts local projectors on each rank's $\bG$ slice, and redistributes them via one all-to-all to the owning rank. Local kernels then run the symmetry unfold, real-space FFT, and $\bk$-convolution directly onto the $\zeta$ sphere. The resulting $Z_\bq(\mu, \bG)$ rows ($16\,Q N_\mu N_\bG / P$ bytes per rank) stay in host RAM when headroom permits or spill to unlinked rank-local scratch files under bounded staging buffers.

Once all point batches complete, $\bG$ tiles stream back onto 2D faces to apply the rank-truncated pseudoinverse $C_\bq^+ = B_\bq B_\bq^\dagger$ and accumulate $V_\bq$. The factor $B_\bq$ itself streams one $\bq$ at a time from GPU HBM, host RAM, or rank-local scratch:

$$
\zeta_\bq(\mu, \bG_t) = B_\bq\big(B_\bq^\dagger Z_\bq(\mu, \bG_t)\big),
\qquad
V_\bq(\mu, \nu) \mathrel{+}= \sum_{\bG\in t} \zeta^*_{\bq\mu}(\bG)\,v(\bq + \bG)\,\zeta_{\bq\nu}(\bG).
$$

When `tmp/zeta.h5` is omitted (`[gw] write_zeta = false`, the default) and $N_\bG > 4\,N_\mu$ with adequate headroom, LORRAX instead evaluates the equivalent two-GEMM identity $V_\bq = \operatorname{conj}(B_\bq M_\bq B_\bq^\dagger)$. It accumulates $M_\bq = \sum_{\bG} Z_\bq^\dagger(\bG)\,v(\bq+\bG)\,Z_\bq(\bG)$ across $\bG$ tiles and applies $B_\bq$ once at the end. Four-component transverse-current channels share the same projector and convolution stages, applying per-$\bq$ pivoted LU solves before accumulating on 2D faces. Summed over all batches, total FFT and convolution work scales as $O\big(N_\mu N_k n_s^2 N_r(\log N_r + \log N_k)/P\big)$ per rank.

## Streaming time nodes for χ⁰ and Σᶜ {: #par-time }

Both $\chi^0$ and $\Sigma^c$ evaluate sums over complex time nodes ([time–frequency transforms](time-frequency.md#frame-node)). Each time node is constructed, contracted, and discarded before the next begins: LORRAX builds the Green's functions at that node, multiplies them on the Born–von Kármán lattice $\bR$, and folds the weighted product directly into every requested frequency. Device memory therefore tracks the active sub-tile rather than the product of output frequencies and time nodes (Figs. G3 and G4).

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../assets/figures/g3.png)](../assets/figures/g3.png)
<figcaption markdown="span"><strong>Fig. G3.</strong> Streaming $\chi^0$ loop: building $G^{\gtrless}(t_\ell)$ and multiplying in $\bR$ one node at a time, folding directly into $\chi^0_\bR(z_o)$ (2), then transforming to $\bq$ for the Dyson solve (3).</figcaption>
</figure>

On static and plasmon-pole routes, one device loop accumulates $\chi^0_\bR(z_o)$ in real space before a single final $\bR \to \bq$ FFT:

$$
\chi^0_\bR(\br_\mu, \br_\nu; z_o) \mathrel{+}= \alpha_{\ell o}\,\chi^0_\bR(\br_\mu, \br_\nu; t_\ell).
$$

When an unsplit face exceeds device headroom, $\chi^0$ streams over 2D $(\mu_b, \nu_c)$ sub-tiles. Finished slabs spill in bounded strips to host RAM (Tier 2) or rank-local scratch (Tier 3), holding both GPU HBM and Tier-3 host RAM at $O(N_q^0)$. On the production tangential route, every support shares one complex-time response bank over the same 2D sub-tile stream, yielding both values and $\partial_s$ derivatives in a single Green's-function sweep.

For $\Sigma^c$, each product window compiles into one device loop over the active `(c, b)` sub-tile. Poles stream in bounded strips from GPU HBM, host RAM, or rank-local scratch (`tmp/screening/model.h5`) to synthesize $W^c_\bq(t_\ell)$ and multiply with $G^{\gtrless}(t_\ell)$ in $\bR$. Each node then projects onto target bands and folds straight into on-shell matrix elements and exact frequency derivatives, overlapping two nodes on CUDA when headroom permits:

$$
\Sigma^c_{mn\bk}(\omega_{m\bk}) \mathrel{+}= p\,\alpha_\ell\,e^{-i(E_{\mathrm{ref}} - s\,\omega_{m\bk})t_\ell}\,\langle m\bk|\Sigma^c_\bk(t_\ell)|n\bk\rangle.
$$

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../assets/figures/g4.png)](../assets/figures/g4.png)
<figcaption markdown="span"><strong>Fig. G4.</strong> One $\Sigma^c$ time node: constructing $G^{\gtrless}(t_\ell)$ and $W^c(t_\ell)$ (1), multiplying in $\bR$ (2), and folding band matrix elements directly into on-shell energies (3).</figcaption>
</figure>

## Dense per-q linear algebra {: #par-dense-dyson }

Solving the RPA Dyson equation $W_\bq = [I - V_\bq\chi^0_\bq]^{-1} V_\bq$ across $Q$ irreducible matrices of size $N_\mu$ routes automatically between two bit-compatible execution paths. Routing depends solely on whether one full parent matrix fits alongside the face stacks within the agreed per-device budget $B$:

$$
80\,N_\mu^2 + 48\,Q N_\mu^2/P \le B.
$$

- **Local rounds (when the bound holds):** LORRAX stages up to $P$ whole matrices per round—one per rank—executes local dense LU on each device independently, and redistributes results back to 2D faces via two single-axis all-to-alls.
- **1-$\bq$ distributed mesh (whenever the bound is exceeded):** LORRAX streams one $\bq$-point at a time across the $P$-rank 2D face (requiring only $3\text{–}4\,M$ per GPU for strict $O(N_q^0)$ scaling), forms $I - V_\bq\chi^0_\bq$ by SUMMA, and solves it via donated in-place distributed LU using cuSOLVERMp on CUDA, ScaLAPACK on CPU, or distributed ROCm LU. Finished static $W(0)$ slabs stream directly to `tmp/interactions.h5`, while fitted tangential poles stream into `tmp/screening/model.h5` or rank-local scratch.

Gram factorizations (via donated distributed `eigh`), tangential pole constructors, and `lorrax downfold` projections (`downfold/tmp/interactions.h5`) obey the same automatic local-round versus 1-$\bq$ distributed split. Likewise, BSE Davidson initialization selects the lowest-energy transitions distributively across owned band tiles without ever gathering the full transition table onto the host.

## Memory budgeting, three-tier spill, and parallel I/O {: #par-mem }

Every planner shares one agreed per-device memory budget $B$, taken as the minimum live headroom across all ranks (~31.6 GB usable on a 40 GB A100; optionally capped via `[expert] memory_per_device_gb`). Above the $O(N_q^0)$ single-tile floor ($3\text{–}4\,M$), additional GPU HBM and host RAM keep operands in Tier 1 (GPU) or Tier 2 (host RAM) and widen batches for throughput. Under tighter budgets, Tier 3 spills intermediate slabs to unlinked rank-local scratch while keeping every H2D/D2H transfer in bounded $\le 256\text{–}512\ \text{MiB}$ strips so pinned host pools never grow unbounded. Streamed stages pick the lowest-memory route automatically when an estimate approaches $B$, halting before launch only if a compiled executable itself exceeds physical device memory. See [Running on clusters](../using/clusters.md#workspace-heuristics) and [Execution & memory taxonomy](../developers/execution_taxonomy.md) for sizing rules.

All persistent bulk arrays—`tmp/interactions.h5`, `tmp/screening/model.h5`, optional `tmp/zeta.h5`, and `downfold/tmp/interactions.h5`—transfer through collective parallel HDF5 hyperslabs with size-aware Lustre prestriping and asynchronous contiguous writes. Each rank reads and writes strictly its own hyperslab, never funneling bulk arrays through rank 0. Because every file stores logical arrays independent of processor layout, an interaction bundle written at one $P$ restarts directly at another.

## References

1. R. A. van de Geijn and J. Watts, *Concurrency: Pract. Exper.* **9**, 255 (1997).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
