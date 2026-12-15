# Parallel algorithms

`LORRAX` Square 2D processor-mesh distribution, rank-local FFT $\bk$-convolutions, 2D sub-tile streaming, $N_q^0$ three-tier spill, dense per-$\bq$ solvers, and parallel HDF5 I/O.
{: .page-summary }

Every LORRAX driver runs on a square 2D mesh of $P = p_x \times p_y$ devices with one MPI process per GPU or CPU device. Distributing ISDF centroid indices across both mesh axes scales each 2D operator face as $M = 16\,n_s^2 N_\mu^2 / P$, keeps entire $\bk$- and $\bq$-columns local so no FFT is ever distributed, and streams single $\bq$-faces, 2D $(\mu_b, \nu_c)$ sub-tiles, and complex time nodes one at a time so GPU and Tier-3 host workspaces stay **$N_q^0$** (set by one tile, independent of momentum-grid size and quadrature node count).

## Square process mesh and local k-convolutions {: #par-mesh }

At startup, LORRAX arranges all $P$ processes into a square $p_x \times p_y$ grid ($p_x = p_y = \sqrt{P}$) with strictly one MPI process per GPU, stopping immediately on non-square counts or multi-GPU processes. Two-index operators in the ISDF basis—$V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;z)$, and $G_\bk(\br_\mu,\br_\nu;t)$—are partitioned into 2D **faces** with $\mu$ distributed along `x`, $\nu$ along `y`, and the entire $\bk$ or $\bq$ axis kept local on every rank (`P(None, 'x', 'y')`), dividing face storage by $P$.

Canonical parent orbitals $\psi_{n\bk}(\br_\mu)$ are held at the raw irreducible parent $\bk$-points. On square non-bispinor meshes, GWJAX and `downfold` retain strictly **`1×` resident face** (`psi_nmu_parent`, bands on `x` and centroids on `y`, $16\,n_{\mathrm{par}} n_s N_\mu N_b / P$ bytes per rank at padded extents), deriving transposed row/column slices on demand via one point-to-point `to_transpose_partner` swap; bispinor and TD-aGW routes retain both faces ($2\times$).

Building a Green's function $G_\bk(t) = \psi\,\mathrm{diag}(w_n(t))\,\psi^\dagger$ at a time node uses either a prepared `"axis"` carrier or a batched 2D SUMMA multiplication [1]. In SUMMA fallback (CPU or indivisible orbits), band panels of at most $N_b/\sqrt{P}$ columns are weighted on the fly, all-gathered along the mesh axes, and multiplied directly into each rank's local face without any rank holding all bands simultaneously.

Every momentum-space convolution—in the $\zeta$ fit, $\chi^0$, $\Sigma^c$, $\Sigma^x$, and the BSE direct kernel—is evaluated as a pointwise product on the Born–von Kármán lattice:

$$
\sum_\bk \overline{A_\bk(\mu,\nu)}\,B_{\bk+\bq}(\mu,\nu) = \mathrm{FFT}_{\bR\to\bq}\Big[\,\overline{A_\bR(\mu,\nu)}\,B_\bR(\mu,\nu)\Big],
\qquad
A_\bR = \mathrm{IFFT}_{\bk\to\bR}\,A_\bk.
$$

This lowers per-rank cost from $O(N_k^2 N_\mu^2/P)$ to $O(N_k N_\mu^2\log N_k/P)$. Each column of $N_k$ values belongs to one rank, so no FFT is distributed. Operators remain stored solely on irreducible $\bk$ and $\bq$ parents; fused device kernels apply the centroid permutations, wrap phases, spinor rotations, and antiunitary rules on the fly during the load and write back only irreducible parent outputs ([symmetry](symmetry.md#sym-work)).

When an unsplit `1×1` `"axis"` pass exceeds `0.84 B` on GPU, LORRAX switches automatically to **2D $(\mu_b, \nu_c)$ sub-tile `"axis"` streaming** (`SubTile2DGrid`), iterating column-outer over $\nu_c$ and row-inner over $\mu_b$ along symmetry-aligned orbit cuts. That keeps every symmetry orbit rank-local, holds inter-node `'x'` traffic at `1×`, shares a single compiled kernel across all `(c, b)` slabs, and bounds GPU HBM to the $N_q^0$ tile floor.

## The G-space ζ fit {: #par-zeta }

To compute the ISDF interpolation vectors without ever forming pair densities or storing $\zeta(\br)$ on the real-space grid, LORRAX collapses the normal equations into band-linear projectors with one leg at a centroid and the other in plane-wave space ([ISDF and V(q)](isdf.md#isdf-fit), [2]):

$$
\tilde{P}^X_{\bar{\bk}}(\br_\mu, \bG) = \sum_{n\in X} \psi_{n\bar{\bk}}(\br_\mu)\,\overline{c_{n\bar{\bk}}(\bG)},
\qquad
Z_\bq(\br_\mu, \br) = \frac{1}{N_k}\sum_\bk P^L_\bk(\br_\mu, \br)\,\overline{P^R_{\bk+\bq}(\br_\mu, \br)}.
$$

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption><strong>Fig. G1.</strong> Route-G $\zeta$ fit: forming band projectors (1), evaluating the $\bk$-convolution and Gram solve directly on the $\zeta$ sphere (2), and accumulating $V_\bq$ by $\bG$-tiled Coulomb contraction (3).</figcaption>
</figure>

The planner (`plan_zeta_route_g`) chooses one of **three $\overline{\psi(\bG)}$ residency tiers** automatically with zero user switches: **Tier 1** keeps $\overline{\psi(\bG)}$ split across GPU HBM when it fits, **Tier 2** holds it in host RAM and streams double-buffered `128 MiB` H2D chunks through `RouteGHostPipeline`, and **Tier 3** runs multi-pass right-band slabs (`host_passes` on GPU or `device_passes` on CPU) when full $\overline{\psi(\bG)}$ exceeds host RAM.

Centroids are processed in batches of $b = P c$ points (each rank owning $c$ points in whole symmetry orbits). For each batch, LORRAX gathers $\psi_{n\bar\bk}(\br_\mu)$ straight from the resident `psi_nmu_parent` face (zero direct-DFT over $\bG$ slots), forms local projector products on each rank's $\bG$ slice, exchanges projectors by one all-to-all to the owning rank, runs the local symmetry unfold, real-space FFT, and $\bk$-convolution directly onto the $\zeta$ sphere, and writes $Z_\bq(\mu, \bG)$ rows ($16\,Q N_\mu N_\bG / P$ bytes per rank) to host RAM when it fits `0.8` of available node memory or to an unlinked rank-local `ZDiskSpill` scratch file (`RankLocalScratchFile`, $\le 256\ \text{MiB}$ staging cap) otherwise.

Once all centroid batches finish, $\bG$ tiles stream back onto 2D faces to apply the rank-truncated pseudoinverse factor $C_\bq^+ = B_\bq B_\bq^\dagger$—held on GPU (Tier 1), in `QHostSpill` (Tier 2), or in `QDiskSpill` (Tier 3) and streamed one $\bq$ at a time—and accumulate $V_\bq$ directly in face layout:

$$
\zeta_\bq(\mu, \bG_t) = B_\bq\big(B_\bq^\dagger Z_\bq(\mu, \bG_t)\big),
\qquad
V_\bq(\mu, \nu) \mathrel{+}= \sum_{\bG\in t} \zeta^*_{\bq\mu}(\bG)\,v(\bq + \bG)\,\zeta_{\bq\nu}(\bG).
$$

When `tmp/zeta_q.h5` is not requested (`[gw] write_zeta_file = false`) and $N_\bG > 4.0\,N_\mu$ with $3.5\,M \le 0.85\,\text{room}$, GWJAX uses the equivalent two-GEMM identity $V_\bq = \operatorname{conj}(B_\bq M_\bq B_\bq^\dagger)$ with $M_\bq = \sum_{\bG} Z_\bq^\dagger(\bG)\,v(\bq+\bG)\,Z_\bq(\bG)$ accumulated directly across $\bG$ tiles before applying $B_\bq$ once at the end. Four-component current channels share the same projector and convolution stages and apply per-$\bq$ LU solves before accumulating on 2D faces. Summed over all batches, total FFT and convolution work scales cleanly as $O\big(N_\mu N_k n_s^2 N_r(\log N_r + \log N_k)/P\big)$ per rank.

## Streaming time nodes for χ⁰ and Σᶜ {: #par-time }

Both $\chi^0$ and $\Sigma^c$ evaluate sums over complex time nodes ([time–frequency transforms](time-frequency.md#frame-node)). Each time node is built, contracted, and discarded before the next begins: LORRAX evaluates the Green's functions at that node, multiplies them in $\bR$, and folds the weighted product directly into every requested output frequency. Device memory therefore scales with the active sub-tile rather than with outputs times nodes (Figs. G3 and G4).

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../assets/figures/g3.png)](../assets/figures/g3.png)
<figcaption><strong>Fig. G3.</strong> Streaming $\chi^0$ loop: building $G^{\gtrless}(t_\ell)$ and multiplying in $\bR$ one node at a time, folding directly into $\chi^0_\bR(z_o)$ (2), then transforming to $\bq$ for the Dyson solve (3).</figcaption>
</figure>

On fixed-rule screening routes (static and plasmon-pole), one device loop accumulates $\chi^0_\bR(z_o)$ directly in real space before a single final FFT $\bR \to \bq$:

$$
\chi^0_\bR(\br_\mu, \br_\nu; z_o) \mathrel{+}= \alpha_{\ell o}\,\chi^0_\bR(\br_\mu, \br_\nu; t_\ell).
$$

When the full face exceeds `0.84 B`, $\chi^0$ runs over `SubTile2DGrid` $(\mu_b, \nu_c)$ slabs and writes finished sub-tiles in $\le 512\ \text{MiB}$ strips to `QHostSpill` (Tier 2) or `QDiskSpill` (Tier 3), keeping both GPU HBM and Tier-3 host RAM at $N_q^0$. On the production tangential route, all frequency supports share one complex-time bank via the same shared 2D sub-tile stream, generating every support's value and $\partial_s$ derivative in a single Green-function sweep and spilling finished row passes to host RAM or rank-local scratch when needed.

For $\Sigma^c$, each product window compiles into a single device loop over the active `(c, b)` sub-tile that streams poles from GPU (`MemoryPoleSource`), host RAM (`QHostSpill`), or rank-local scratch (`DiskPoleSource`) in $\le 256\text{–}512\ \text{MiB}$ strips, synthesizes $W^c_\bq(t_\ell)$, multiplies by $G^{\gtrless}(t_\ell)$ in $\bR$, projects onto target bands, and folds straight into the on-shell matrix elements and exact frequency derivative (overlap-scheduling two nodes at once on CUDA when memory allows):

$$
\Sigma^c_{mn\bk}(\omega_{m\bk}) \mathrel{+}= p\,\alpha_\ell\,e^{-i(E_{\mathrm{ref}} - s\,\omega_{m\bk})t_\ell}\,\langle m\bk|\Sigma^c_\bk(t_\ell)|n\bk\rangle.
$$

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../assets/figures/g4.png)](../assets/figures/g4.png)
<figcaption><strong>Fig. G4.</strong> One $\Sigma^c$ time node: constructing $G^{\gtrless}(t_\ell)$ and $W^c(t_\ell)$ (1), multiplying in $\bR$ (2), and folding band matrix elements directly into on-shell energies (3).</figcaption>
</figure>

## Dense per-q linear algebra {: #par-dense-dyson }

Solving the RPA Dyson equation $W_\bq = [I - V_\bq\chi^0_\bq]^{-1} V_\bq$ across $Q$ matrices of size $N_\mu$ chooses between two bit-compatible execution routes depending on whether a whole parent matrix fits alongside the face stacks within the per-device memory budget $B$:

$$
80\,N_\mu^2 + 48\,Q N_\mu^2/P \le B.
$$

- **Local rounds (`[expert] linalg = "local"`, default when the bound holds):** LORRAX stages up to $P$ whole matrices per round, one per rank, executes local dense LU on each device independently, and redistributes the results back to 2D faces via two single-axis all-to-alls.
- **1-$\bq$ distributed mesh (`[expert] linalg = "distributed"`, or whenever the bound is exceeded):** LORRAX streams one $\bq$ at a time onto the $P$-rank 2D face (`3–4 M` per GPU, strict $N_q^0$ scaling), forms $I - V_\bq\chi^0_\bq$ by SUMMA, and solves it with donated in-place distributed LU (`3 M + lu_ws`) using cuSOLVERMp on CUDA (with relabeled block sizes decoupled to `mb <= 1020`, targeting `mb ~ 988` below cuSOLVERMp 0.9.1's `1024` workspace cliff), ScaLAPACK on CPU, or distributed ROCm LU. Finished static $W(0)$ slabs stream directly to parallel HDF5 (`DirectW0SlabWriter`) and fitted poles spill to host RAM or `DiskPoleSource`.

Gram factorizations ($C_\bq$ via donated `4 M` distributed `eigh`), tangential pole constructors, and `downfold` projections use the same local-round versus 1-$\bq$ mesh-distributed split. Likewise, BSE Davidson initialization selects the lowest-energy transitions distributively across owned band tiles without gathering the full transition table onto the host.

## Memory budgeting, three-tier spill, and parallel I/O {: #par-mem }

All internal planners share one agreed per-device memory budget $B$ taken as the minimum available room across all ranks (around 31.6 GB usable on a 40 GB A100), which you can optionally lower via `[expert] memory_per_device_gb`. Above the $N_q^0$ single-tile floor (`3–4 M`), extra GPU HBM and host RAM keep operands in Tier 1 (GPU) or Tier 2 (Host RAM) and widen batches for speed; under tighter memory, Tier 3 (`RankLocalScratchFile` backing `QDiskSpill`, `ZDiskSpill`, and `DiskPoleSource`) holds host RAM at $N_q^0$ while keeping every H2D/D2H strip at $\le 256\text{–}512\ \text{MiB}$ so PJRT's pinned host pool stays bounded. Streamed stages warn and pick the lowest-memory route if an estimated stage exceeds $B$, halting before launch only if a compiled executable exceeds physical device memory. See [Running on clusters](../using/clusters.md#workspace-heuristics) and [Execution & memory taxonomy](../developers/execution_taxonomy.md) for practical sizing rules.

All persistent bulk arrays—$V_\bq$, $W_\bq(0)$, $\zeta$, tangential models, and response banks—go through `SlabIO` parallel HDF5 hyperslabs (with size-aware Lustre prestriping, async contiguous writes, and `4 × 64 MiB` POSIX prefetch). Each rank reads and writes only its own hyperslab, never gathering bulk arrays onto one rank or one host. The file holds the logical array independent of the mesh that wrote it, so an ISDF tensor bundle written at one $P$ reads at another.

## References

1. R. A. van de Geijn and J. Watts, *Concurrency: Pract. Exper.* **9**, 255 (1997).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
