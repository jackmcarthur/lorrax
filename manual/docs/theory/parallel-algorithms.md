# Parallel algorithms

`LORRAX` Square 2D processor-mesh distribution, rank-local FFT $\bk$-convolutions, single-node time streaming, dense per-$\bq$ solvers, and parallel HDF5 I/O.
{: .page-summary }

Every LORRAX driver runs on a square 2D mesh of $P = p_x \times p_y$ devices with one MPI process per GPU or CPU device. Distributing the ISDF centroid indices across both mesh axes scales leading two-particle storage as $1/P$, keeps entire $\bk$- and $\bq$-columns local so no FFT is ever distributed, and streams complex time nodes one at a time so device memory stays independent of the quadrature node count.

## Square process mesh and local k-convolutions {: #par-mesh }

At startup, LORRAX arranges all $P$ processes into a square $p_x \times p_y$ grid ($p_x = p_y = \sqrt{P}$) with strictly one MPI process per GPU, stopping immediately on non-square counts or multi-GPU processes. Two-index operators in the ISDF basis—$V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;z)$, and $G_\bk(\br_\mu,\br_\nu;t)$—are partitioned into 2D **faces** with $\mu$ distributed along `x`, $\nu$ along `y`, and the entire $\bk$ or $\bq$ axis kept local on every rank, reducing leading storage by $1/P$. Canonical parent orbitals $\psi_{n\bk}(\br_\mu)$ are stored across two transposed `(band, centroid)` faces, scaling as $2\cdot 16\,n_{\mathrm{par}} n_s N_\mu N_b / P$ bytes per rank.

Building a Green's function $G_\bk(t) = \psi\,\mathrm{diag}(w_n(t))\,\psi^\dagger$ at a time node uses a batched 2D SUMMA multiplication [1]. Band panels of at most $N_b/\sqrt{P}$ columns are weighted on the fly, all-gathered along the mesh axes, and multiplied directly into each rank's local face with no trailing reduction and without any rank ever holding all bands simultaneously.

Every momentum-space convolution—in the $\zeta$ fit, $\chi^0$, $\Sigma^c$, and the BSE direct kernel—is performed as a pointwise product on the Born–von Kármán lattice:

$$
\sum_\bk \overline{A_\bk(\mu,\nu)}\,B_{\bk+\bq}(\mu,\nu) = \mathrm{FFT}_{\bR\to\bq}\Big[\,\overline{A_\bR(\mu,\nu)}\,B_\bR(\mu,\nu)\Big],
\qquad
A_\bR = \mathrm{IFFT}_{\bk\to\bR}\,A_\bk.
$$

This lowers per-rank cost from $O(N_k^2 N_\mu^2/P)$ to $O(N_k N_\mu^2\log N_k/P)$. Each column of $N_k$ values belongs to one rank, so no FFT is distributed. Operators remain stored solely on irreducible $\bk$ and $\bq$ parents; fused device kernels apply the centroid permutations, wrap phases, spinor rotations, and antiunitary rules on the fly during the load and write back only irreducible parent outputs ([symmetry](symmetry.md#sym-work)). When a rank's face tile is too large to transform in one shot, LORRAX processes it in symmetry-aligned passes of local $\mu$ rows so that every symmetry orbit stays rank-local.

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

The plane-wave coefficients $\overline{\psi(\bG)}$ of all parent $\bk$-points stay split across all $P$ ranks. Centroids are processed in batches of $b = P c$ points (with each rank owning $c$ points in whole symmetry orbits). For each batch, every rank evaluates local projector matrix products on its $\bG$ slice, exchanges projectors by one all-to-all to the owning rank, performs the local symmetry unfold, real-space FFT, and $\bk$-convolution directly onto the $\zeta$ sphere, and writes the resulting $Z_\bq(\mu, \bG)$ rows ($16 Q N_\mu N_\bG / P$ bytes per rank) to host RAM when space permits or to parallel scratch disk otherwise.

Once all centroid batches finish, $\bG$ tiles stream back onto 2D faces to apply the pseudoinverse factor $C_\bq^+ = B_\bq B_\bq^\dagger$ and accumulate $V_\bq$ directly in face layout:

$$
\zeta_\bq(\mu, \bG_t) = B_\bq\big(B_\bq^\dagger Z_\bq(\mu, \bG_t)\big),
\qquad
V_\bq(\mu, \nu) \mathrel{+}= \sum_{\bG\in t} \zeta^*_{\bq\mu}(\bG)\,v(\bq + \bG)\,\zeta_{\bq\nu}(\bG).
$$

Four-component current channels share the same projector and convolution stages and apply per-$\bq$ LU solves before accumulating on 2D faces. Summed over all batches, total FFT and convolution work scales cleanly as $O\big(N_\mu N_k n_s^2 N_r(\log N_r + \log N_k)/P\big)$ per rank.

## Streaming time nodes for χ⁰ and Σᶜ {: #par-time }

Both $\chi^0$ and $\Sigma^c$ evaluate sums over complex time nodes ([time–frequency transforms](time-frequency.md#frame-node)). Each time node is built, contracted, and discarded before the next begins: LORRAX evaluates the Green's functions at that node, multiplies them in $\bR$, and folds the weighted product directly into every requested output frequency. Device memory therefore scales with the number of outputs rather than with outputs times nodes (Figs. G3 and G4).

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../assets/figures/g3.png)](../assets/figures/g3.png)
<figcaption><strong>Fig. G3.</strong> Streaming $\chi^0$ loop: building $G^{\gtrless}(t_\ell)$ and multiplying in $\bR$ one node at a time, folding directly into $\chi^0_\bR(z_o)$ (2), then transforming to $\bq$ for the Dyson solve (3).</figcaption>
</figure>

On fixed-rule screening routes (static and plasmon-pole), one device loop accumulates $\chi^0_\bR(z_o)$ directly in real space before a single final FFT $\bR \to \bq$:

$$
\chi^0_\bR(\br_\mu, \br_\nu; z_o) \mathrel{+}= \alpha_{\ell o}\,\chi^0_\bR(\br_\mu, \br_\nu; t_\ell).
$$

On the production tangential route, all frequency supports share one complex-time bank, so a single sweep of Green-function products generates every support's value and $\partial_s$ derivative simultaneously. Whenever the combined support accumulator exceeds device memory, LORRAX streams finished row passes to host RAM or per-rank scratch files rather than repeating the expensive Green-function builds.

For $\Sigma^c$, each product window compiles into a single device loop that synthesizes $W^c_\bq(t_\ell)$ from the resident poles, multiplies by $G^{\gtrless}(t_\ell)$ in $\bR$, projects onto the requested target bands, and folds straight into the on-shell matrix elements and exact frequency derivative (overlap-scheduling two nodes at once on CUDA when memory allows):

$$
\Sigma^c_{mn\bk}(\omega_{m\bk}) \mathrel{+}= p\,\alpha_\ell\,e^{-i(E_{\mathrm{ref}} - s\,\omega_{m\bk})t_\ell}\,\langle m\bk|\Sigma^c_\bk(t_\ell)|n\bk\rangle.
$$

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../assets/figures/g4.png)](../assets/figures/g4.png)
<figcaption><strong>Fig. G4.</strong> One $\Sigma^c$ time node: constructing $G^{\gtrless}(t_\ell)$ and $W^c(t_\ell)$ (1), multiplying in $\bR$ (2), and folding band matrix elements directly into on-shell energies (3).</figcaption>
</figure>

## Dense per-q linear algebra {: #par-dense-dyson }

Solving the RPA Dyson equation $W_\bq = [I - V_\bq\chi^0_\bq]^{-1} V_\bq$ across $Q$ matrices of size $N_\mu$ chooses between two bit-compatible execution routes that produce identical results, depending on whether a whole parent matrix fits alongside the face stacks within the per-device memory budget $B$:

$$
80\,N_\mu^2 + 48\,Q N_\mu^2/P \le B.
$$

- **Local rounds (`[expert] linalg = "local"`, default when the bound holds):** LORRAX stages up to $P$ whole matrices per round, one per rank, executes local dense LU on each device independently, and redistributes the results back to 2D faces via two single-axis all-to-alls.
- **Distributed mesh (`[expert] linalg = "distributed"`, or whenever the bound is exceeded):** Each matrix remains distributed across all $P$ ranks. LORRAX forms $I - V_\bq\chi^0_\bq$ by SUMMA and solves it with batched distributed LU using cuSOLVERMp on CUDA, ScaLAPACK on CPU, or distributed ROCm LU.

The tangential pole constructor uses the exact same local-round versus mesh-distributed split for its per-$\bq$ pencil eigensolves. Likewise, BSE Davidson initialization selects the lowest-energy transitions distributively across owned band tiles without ever gathering the full transition table onto the host.

## Memory budgeting and parallel I/O {: #par-mem }

All internal planners share one agreed per-device memory budget $B$ taken as the minimum available room across all ranks (around 31.6 GB usable on a 40 GB A100), which you can optionally lower via `[expert] memory_per_device_gb`. Streamed stages size their passes deterministically from array shapes and issue a warning rather than stopping if an estimated stage exceeds $B$, halting before launch only if a compiled kernel exceeds total physical device memory. See the [cluster guide](../using/clusters.md#resident-memory) and [cluster memory guidance](../using/clusters.md#budget) for practical sizing rules.

All bulk arrays—$V_\bq$, $W_\bq(0)$, $\zeta$, tangential models, and response banks—are transferred through parallel HDF5 hyperslabs. Each rank reads and writes only its own hyperslab, and no array is gathered onto one rank or one host. The file holds the logical array; its bytes do not depend on the mesh that wrote it, so an ISDF tensor file written at one $P$ reads at another.

## References

1. R. A. van de Geijn and J. Watts, *Concurrency: Pract. Exper.* **9**, 255 (1997).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
