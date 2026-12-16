# Short- and long-range W

`srlr` Real-space densification of static $W(0)$ from a coarse GW mesh onto a fine BSE mesh by separating its singular long-range block from the smooth short-range remainder.
{: .page-summary }

Exciton binding energies demand far denser $\bk$-grids than GW quasiparticle gaps, especially in 2D semiconductors where dielectric screening varies steeply near $\Gamma$. Plane-wave dual-grid BSE interpolates coarse kernel elements onto fine wavefunctions (`WFN_fi`/`WFNq_fi`), yet inherits severe coarse-grid exciton overbinding [2].

LORRAX removes both the fine-grid DFT files and the dual-grid binding error: because its matrix-free BSE acts directly with real-space $W_\bR(\mu,\nu)$, it densifies static $W(0)$ itself from the coarse mesh $\bq_{\mathrm{co}}$ to the fine mesh $\bq_{\mathrm{fi}}$. Plain Fourier interpolation rings badly near $\Gamma$ because $W_\bq(\mu,\nu;0)$ diverges as $1/q^2$ in 3D bulk and develops $1/q$ and out-of-plane $G_z\ne 0$ cusps in 2D slabs. Following polar-phonon and electron–phonon interpolation [4], LORRAX separates $W = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ in the ISDF basis: the smooth short-range remainder $W^{\mathrm{SR}}$ is Fourier-interpolated in real space, while the singular long-range part $W^{\mathrm{LR}}$ is reconstructed analytically at every fine point $\bq_{\mathrm{fi}}$.

## Separating short- and long-range screening {: #overview }

Writing the fine-grid static interaction as the sum of a Fourier-interpolated smooth remainder and an analytical long-range term gives

$$
W_{\bq_{\mathrm{fi}}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]^{\mathrm{interp}}_{\bq_{\mathrm{fi}}}(\mu,\nu) + W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu).
$$

Subtracting $W^{\mathrm{LR}}$ on $\bq_{\mathrm{co}}$ and restoring it on $\bq_{\mathrm{fi}}$ reproduces every coarse point identically. This `srlr` route is LORRAX's sole densification method; by contrast, a simpler head-only subtraction scheme (`c1`), which removes only the $\Gamma$ point before Fourier interpolation and leaves nearby small-$\bq$ singularities unsubtracted, overshoots sharply near $\Gamma$ (Fig. 1).

<figure class="flowchart" markdown>
[![W along a line through Γ: the split and the two routes](../assets/figures/theory-wrange-split.png)](../assets/figures/theory-wrange-split.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Split along a line through $\Gamma$ (top) and 4× densification (bottom). `srlr` tracks exact $W$ across the zone, whereas head-only `c1` overshoots near $\Gamma$.</figcaption>
</figure>

<span id="channels"></span>To separate singular from smooth channels cleanly, LORRAX partitions reciprocal-lattice vectors at each $\bq$ into a small **long-range set $\bG_L$** carrying all small-$|\bq+\bG|$ singularities and a smooth **short-range complement $\bG_S$**. From $v^{\mathrm{3D}}(\bq+\bG)=8\pi/|\bq+\bG|^2$ or Ismail–Beigi $v^{\mathrm{2D}}(\bq+\bG)=(8\pi/|\bq+\bG|^2)(1-e^{-z_c|\bq_\parallel+\bG_\parallel|}\cos G_z z_c)$ with half-cell height $z_c=\pi/b_{3z}$ [3] (zeroed at $\bq+\bG=0$), the choice of $\bG_L$ matches the system dimensionality: in 3D bulk (`coulomb_truncation = "none"`), $\bG_L$ is the single Wigner–Seitz-nearest vector $\bG_{\mathrm{ws}}(\bq)=\arg\min_\bG|\bq+\bG|$ ($N_L=1$); in 2D slabs (`"slab"`), it is the out-of-plane column $\bG_{\mathrm{ws}}+n\mathbf{b}_3$ ($|n|\le n_z=\max(2,\lfloor 1\,\mathrm{bohr}^{-1}/|\mathbf{b}_3|\rfloor)$, e.g. $N_L=7$ on MoS₂), capturing both the $1/|\bq_\parallel|$ head and finite-$|\bq_\parallel|$ cusps at $G_z\ne 0$.

## Exact Schur-complement split on the GW grid {: #split }

<span id="rows"></span><span id="dressed"></span>During the coarse GW $V_\bq$ build, LORRAX captures the bare ISDF rows $\zeta_{\bq\mu}(\bG_L)$ in memory and computes the range split alongside the static Dyson solve. Partitioning $W=(1-v\chi)^{-1}v$ into $\bG_L$ and $\bG_S$ blocks and taking the Schur complement on $\bG_L$ gives an exact decomposition on $\bq_{\mathrm{co}}$:

$$
W = W^{\mathrm{SR}} + \Lambda^\dagger D\Lambda,\qquad
P = \chi_{LL}+\chi_{LS}v_S(1-\chi_{SS}v_S)^{-1}\chi_{SL},\qquad
D = \big[v_L^{-1}-P\big]^{-1},
$$

with local-field dressing operator $\Lambda=(1,\ \chi_{LS}v_S(1-\chi_{SS}v_S)^{-1})$. Physically, $P$ is the Adler–Wiser macroscopic polarizability on $\bG_L$ [1], $D$ is the screened interaction on $\bG_L$ (reducing to $v/\varepsilon_M$ in 3D), and $\Lambda$ folds all short-range local fields into $N_L$ dressed ISDF vectors $\tilde\zeta_{\bq\mu}(\bG_L)$ per $\bq$:

$$
W^{\mathrm{LR}}_\bq(\mu,\nu) = \frac{1}{V_{\mathrm{cell}}}\sum_{\bG_L,\bG_L'}\tilde\zeta^*_{\bq\mu}(\bG_L)\,D_\bq(\bG_L,\bG_L')\,\tilde\zeta_{\bq\nu}(\bG_L'),\qquad
\tilde\zeta_{\bq\mu}(\bG_L) = \zeta_{\bq\mu}(\bG_L)+\sum_{\bG_S}\Lambda_\bq(\bG_L,\bG_S)\,\zeta_{\bq\mu}(\bG_S).
$$

Woodbury's identity evaluates $\tilde\zeta$ and $P$ directly in the ISDF basis without forming large $\bG_S$ matrices, keeping head, wings, and directional body corrections intact. <span id="w0lr"></span>Because each irreducible $\bq$-point requires only $N_L N_\mu$ complex entries for $\tilde\zeta$ plus the tiny $N_L\times N_L$ matrix $P$, LORRAX embeds these long-range channels directly in `tmp/interactions.h5` (see storage layout below). Fine-grid BSE and `lorrax exciton-bands` never require `tmp/zeta.h5`.

<figure class="flowchart" markdown>
[![Static W for the BSE](../assets/figures/b4.png)](../assets/figures/b4.png)
<figcaption markdown="span"><strong>Fig. B4.</strong> Densifying static $W(0)$: coarse screening (1), Schur complement on $\bG_L$ yielding $P$, $D$, and $\tilde\zeta$ (2), and direct real-space assembly of $W_\bR^{\mathrm{fi}}$ with the fine $\Gamma$ head (3).</figcaption>
</figure>

## Local fitting and direct R-space assembly {: #interp }

<span id="fit"></span><span id="remainder"></span><span id="head"></span><span id="c1"></span>Let $q_{\mathrm{ins}}$ denote the inscribed radius of the first Brillouin zone (the shortest distance from $\Gamma$ to a zone boundary), so every point inside $|\bq|<0.9\,q_{\mathrm{ins}}$ stays strictly within one Wigner–Seitz cell. During fine-grid BSE, LORRAX unfolds the stored long-range channels and fits the smooth, phase-stripped vectors $\tilde\zeta_{\bq\mu}(\bG_L)e^{i\bq\cdot\br_\mu}$ and polarizability $P_\bq$ to low-order polynomials inside $|\bq|<0.9\,q_{\mathrm{ins}}$, anchoring $P$'s $\bq\to 0$ head to the exact static macroscopic polarizability tensor $S$. Exact screening is then evaluated analytically at every fine point $\bq_{\mathrm{fi}}$ via $D_{\bq_{\mathrm{fi}}}=(1-v_L P_{\bq_{\mathrm{fi}}})^{-1}v_L$.

A smooth $C^2$ taper $w(|\bq|)$—equal to $1$ below $q_{\mathrm{ins}}/3$ and vanishing at $0.9\,q_{\mathrm{ins}}$—isolates the short-range remainder $W^{\mathrm{SR}}=W-w W^{\mathrm{LR}}$ without introducing discontinuities near the zone boundary. Mapping coarse lattice vectors $\bR$ onto minimal Wigner–Seitz images [5], LORRAX assembles $W_\bR^{\mathrm{fi}}$ directly in real space under $1/\sqrt{N_{k,\mathrm{fi}}}$ scaling, halving peak fine-$W$ GPU memory and accommodating non-commensurate grids:

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{V_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\,\zeta^*_{\Gamma\mu}(\mathbf 0)\,\zeta_{\Gamma\nu}(\mathbf 0).
$$

The final term restores the $\Gamma$ head via $h_{\mathrm{fi}}=\bar W_{00}\langle s\rangle_{\Gamma_f}/\langle s\rangle_{\Gamma_c}$ with $s(\bq)=v(\bq)/[1-v(\bq)\,\bq\cdot S\cdot\bq]$ ([q → 0 head](q0-head.md#minibz-avg)), eliminating the coarse-neighbor overshoot of head-only `c1` (Fig. 1).

## Availability and downfolding {: #files }

<span id="writers"></span>Long-range channel data writes automatically into `tmp/interactions.h5` on static-Dyson GW routes (`cohsex`, `gn_ppm`, `hl_ppm`, one-shot non-4c `tangential`) and activates whenever `[bse] kgrid_fine` differs from `[system] kgrid` (or under `[bse] qgrid` / `exciton-bands --w-coarse-grid`); QSGW, 4c, `hf`, and `cd` omit it.

On large supercells, pairing SR/LR interpolation with **[`lorrax downfold`](../utilities/downfold.md)** keeps fine-grid BSE memory tractable. Downfolding compresses $V$, $W(0)$, and the dressed long-range vectors onto a smaller BSE-window basis ($\tilde F_S=\tilde F_L T_\bq^\dagger$, preserving $P$, $\bG_L$, and $v$), cutting interaction memory by $(N_{\mu_L}/N_{\mu_S})^2$ while running fine-grid `srlr` natively from `downfold/tmp/interactions.h5`.

<span id="keys"></span>

??? note "HDF5 storage layout in `tmp/interactions.h5`"
    - **`W0_lr/`** (`W0_lr/Ft`, `W0_lr/P`, `gvec`, `v`, `q_frac`): dressed long-range vectors $\tilde\zeta$, macroscopic polarizability $P$, $\bG_L$ vectors, bare Coulomb weights, and irreducible wedge $\bq$-points ($N_L N_\mu$ complex numbers per wedge point).
    - **`S_cart_head`**: static Cartesian long-wavelength polarizability tensor $S$ used to anchor the $\bq\to 0$ head of $P_\bq$ and compute $\langle s\rangle_{\Gamma}$.
    - **`zeta_vq_lr`**: compact low-$\bG$ slab shells embedded for analytical 2D bare exchange in `lorrax exciton-bands`.

## Measured accuracy {: #example }

Across the lowest 40 TDA excitons (8v × 8c, identical QP energies), `srlr` matches direct fine-grid LORRAX BSE within 3 meV where dual-grid interpolation incurs large binding errors:

| System, coarse → fine grid | $\Omega_1$ direct (eV) | `srlr` mean abs. / signed (meV) | BerkeleyGW direct (meV) | BerkeleyGW dual-grid (meV) |
|---|---|---|---|---|
| Si (SOC), 4×4×4 → 8×8×8 ($N_L=1$) | 2.96915 | 1.41 / +1.41 | 0.37 | +36.97 |
| MoS₂, 9×9×1 → 12×12×1 ($N_L=7$) | 2.91743 | 2.65 / +0.42 | 1.90 | −178.7 |

## References {: #refs }

1. Adler, *Phys. Rev.* **126**, 413 (1962); Wiser, *Phys. Rev.* **129**, 62 (1963).
2. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000); Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
3. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006).
4. Gonze & Lee, *Phys. Rev. B* **55**, 10355 (1997); Verdi & Giustino, *Phys. Rev. Lett.* **115**, 176401 (2015).
5. Pizzi et al., *J. Phys.: Condens. Matter* **32**, 165902 (2020).
