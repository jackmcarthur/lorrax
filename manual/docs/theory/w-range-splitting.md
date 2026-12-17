# Short- and long-range W

`srlr` Densifying static $W_\bq(\mu,\nu;0)$ from a coarse GW mesh onto a fine BSE mesh by splitting out its singular long-range plane-wave block.
{: .page-summary }

Converging exciton binding energies demands far denser $\bk$-grids than GW gaps, especially in 2D semiconductors. Instead of running fine-grid DFT (`WFN_fi`/`WFNq_fi`) and using dual-grid kernel interpolation—which inherits severe coarse-grid exciton overbinding [2]—LORRAX densifies the static screened interaction $W_\bq(\mu,\nu;0)$ directly from the coarse GW grid $\bq_{\mathrm{co}}$ to the fine BSE grid $\bq_{\mathrm{fi}}$.

Static screening can be written either in plane waves $W_\bq(\bG,\bG';0)$ or in the compact ISDF basis $W_\bq(\mu,\nu) \equiv W_\bq(\mu,\nu;0)$ (suppressing the zero-frequency argument below). You can Fourier-interpolate $W_\bq(\mu,\nu)$ directly across the Brillouin zone, *except* that the Coulomb singularity at $\bq + \bG \to 0$ causes severe ringing near $\Gamma$. Following electron–phonon and polar-phonon interpolation [4], LORRAX splits $W_\bq(\mu,\nu) = W^{\mathrm{SR}}_\bq(\mu,\nu) + W^{\mathrm{LR}}_\bq(\mu,\nu)$: the singular long-range block $W^{\mathrm{LR}}$ is built from a handful of $\bG$-space matrix elements and reconstructed analytically at every $\bq_{\mathrm{fi}}$, leaving a smooth short-range remainder $W^{\mathrm{SR}}$ that Fourier-interpolates cleanly in real space (Fig. 1).

## Core decomposition: splitting out the singular $\bG_L$ block {: #overview }

<span id="split"></span><span id="rows"></span><span id="dressed"></span><span id="channels"></span><span id="w0lr"></span>Partition reciprocal-lattice vectors at each $\bq$ into a small singular **long-range set $\bG_L$** and a smooth **short-range complement $\bG_S$**. In 3D bulk (`coulomb_truncation = "none"`), $\bG_L$ is just the single Wigner–Seitz-nearest vector $\bG_{\mathrm{ws}}(\bq) = \arg\min_\bG |\bq + \bG|$ ($N_L = 1$); see [2D slabs](#slabs) below for the out-of-plane column used in 2D.

Taking the Schur complement of $W = (I - v\chi^0)^{-1}v$ on the $\bG_L$ block separates $W$ cleanly on $\bq_{\mathrm{co}}$ into a smooth short-range matrix $W^{\mathrm{SR}}_{SS} = (I - v_S\chi^0_{SS})^{-1}v_S$ plus a low-rank long-range term [1]:

$$
\begin{aligned}
W &= W^{\mathrm{SR}} + \Lambda^\dagger D\Lambda, \qquad D = \big[v_L^{-1} - P\big]^{-1}, \\
P &= \chi^0_{LL} + \chi^0_{LS}v_S(I - \chi^0_{SS}v_S)^{-1}\chi^0_{SL},
\end{aligned}
$$

with local-field dressing $\Lambda = (I,\ \chi^0_{LS}v_S(I - \chi^0_{SS}v_S)^{-1})$. In the ISDF $(\mu,\nu)$ basis, this writes the singular long-range part in terms of just $N_L$ dressed vectors $\tilde\zeta_{\bq\mu}(\bG_L)$ and the tiny $N_L \times N_L$ macroscopic polarizability matrix $P_\bq$:

$$
\begin{aligned}
W^{\mathrm{LR}}_\bq(\mu,\nu) &= \frac{1}{V_{\mathrm{cell}}}\sum_{\bG_L,\bG_L'}\tilde\zeta^*_{\bq\mu}(\bG_L)\,D_\bq(\bG_L,\bG_L')\,\tilde\zeta_{\bq\nu}(\bG_L'), \\
\tilde\zeta_{\bq\mu}(\bG_L) &= \zeta_{\bq\mu}(\bG_L) + \sum_{\bG_S}\Lambda_\bq(\bG_L,\bG_S)\,\zeta_{\bq\mu}(\bG_S).
\end{aligned}
$$

Woodbury's identity evaluates $P_\bq$ and $\tilde\zeta_{\bq\mu}(\bG_L)$ directly in the ISDF basis alongside the coarse static Dyson solve, storing only $N_L N_\mu$ entries per irreducible $\bq$ inside `tmp/interactions.h5` (no `tmp/zeta.h5` required).

<figure class="flowchart" markdown>
[![W along a line through Γ: the split and the two routes](../assets/figures/theory-wrange-split.png)](../assets/figures/theory-wrange-split.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Range split along a line through $\Gamma$ (top) and 4× densification (bottom). Full range splitting (`srlr`) tracks exact fine-grid $W$, whereas head-only subtraction at $\Gamma$ (`c1` in the legend) overshoots near $\Gamma$.</figcaption>
</figure>

## Interpolation and direct real-space assembly {: #interp }

<span id="fit"></span><span id="remainder"></span><span id="head"></span><span id="c1"></span>Because the $1/q^2$ (or $1/q$) singularity sits entirely inside $v_L$, both the phase-stripped dressed vectors $\tilde\zeta_{\bq\mu}(\bG_L)e^{i\bq\cdot\br_\mu}$ and $P_\bq$ are smooth around $\Gamma$. On the fine BSE grid, LORRAX fits both to low-order polynomials inside $|\bq| < 0.9\,q_{\mathrm{ins}}$ (where $q_{\mathrm{ins}}$ is the Brillouin-zone inscribed radius, anchoring $P_{\bq \to 0}$ to the exact static local-field head tensor $S^{\mathrm{eff}}(0)$) and evaluates $D_{\bq_{\mathrm{fi}}} = (I - v_L P_{\bq_{\mathrm{fi}}})^{-1}v_L$ analytically at every $\bq_{\mathrm{fi}}$.

A smooth $C^2$ taper $w(|\bq|)$ ($1$ below $q_{\mathrm{ins}}/3$, $0$ at $0.9\,q_{\mathrm{ins}}$) isolates the smooth short-range remainder $W^{\mathrm{SR}} = W - w W^{\mathrm{LR}}$ without zone-boundary discontinuities. Mapping coarse lattice vectors $\bR$ onto minimal Wigner–Seitz images [5], LORRAX assembles the fine real-space interaction $W^{\mathrm{fi}}_\bR(\mu,\nu)$ directly in $\bR$-space using unitary ($1/\sqrt{N_{k,\mathrm{fi}}}$) lattice FFT/IFFT (handling non-commensurate grids at half peak GPU memory):

$$
\begin{aligned}
W_{\bR}^{\mathrm{fi}}(\mu,\nu) &= \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] \\
&\quad + \frac{h_{\mathrm{fi}}}{V_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\,\zeta^*_{\Gamma\mu}(\mathbf 0)\,\zeta_{\Gamma\nu}(\mathbf 0),
\end{aligned}
$$

where the final term restores the fine $\Gamma$ head via $h_{\mathrm{fi}} = \bar W_{00}(0)\langle s\rangle_{\Gamma_{\mathrm{fi}}}/\langle s\rangle_{\Gamma_{\mathrm{co}}}$ with $s(\bq) = v(\bq)/[1 - v(\bq)\,\bq\cdot S^{\mathrm{eff}}(0)\cdot\bq]$ ([q → 0 head](q0-head.md#minibz-avg)). On commensurate grids ($\bq_{\mathrm{co}} \subset \bq_{\mathrm{fi}}$), subtracting $W^{\mathrm{LR}}$ on $\bq_{\mathrm{co}}$ and restoring it on $\bq_{\mathrm{fi}}$ reproduces every coarse point identically.

<figure class="flowchart" markdown>
[![Static W for the BSE](../assets/figures/b4.png)](../assets/figures/b4.png)
<figcaption markdown="span"><strong>Fig. B4.</strong> Densifying static $W(0)$: coarse screening (1), Schur complement on $\bG_L$ yielding $P$, $D$, and $\tilde\zeta$ (2), and direct real-space assembly of $W_\bR^{\mathrm{fi}}$ with the fine $\Gamma$ head (3).</figcaption>
</figure>

## Measured accuracy {: #example }

Across the lowest 40 TDA excitons (8v × 8c, identical QP energies), `srlr` matches direct fine-grid LORRAX BSE within 3 meV where BerkeleyGW dual-grid interpolation incurs large binding errors:

| System, coarse → fine grid | $\Omega_1$ direct (eV) | `srlr` mean abs. / signed (meV) | BerkeleyGW direct (meV) | BerkeleyGW dual-grid (meV) |
|---|---|---|---|---|
| Si (SOC), 4×4×4 → 8×8×8 ($N_L = 1$) | 2.96915 | 1.41 / +1.41 | 0.37 | +36.97 |
| MoS₂, 9×9×1 → 12×12×1 ($N_L = 7$) | 2.91743 | 2.65 / +0.42 | 1.90 | −178.7 |

## 2D slabs, downfolding, and storage details {: #slabs }

<span id="files"></span><span id="writers"></span><span id="keys"></span>

- **2D slabs (`coulomb_truncation = "slab"`):** The Ismail–Beigi truncated kernel $v^{\mathrm{2D}}(\bq + \bG) = (8\pi/|\bq + \bG|^2)(1 - e^{-z_c|\bq_\parallel + \bG_\parallel|}\cos G_z z_c)$ ($z_c = \pi/b_{3z}$ [3]) has a $1/|\bq_\parallel|$ singularity at $G_z = 0$ and finite-$|\bq_\parallel|$ cusps at $G_z \ne 0$. LORRAX therefore takes $\bG_L$ to be the out-of-plane column $\bG_{\mathrm{ws}} + n\mathbf{b}_3$ ($|n| \le n_z = \max(2, \lfloor 1\;\mathrm{bohr}^{-1}/|\mathbf{b}_3|\rfloor)$, e.g. $N_L = 7$ on MoS₂), capturing all out-of-plane cusps in the same $N_L \times N_L$ Schur split.
- **Availability and downfolding:** Long-range channels are written automatically to `tmp/interactions.h5` on all `cohsex` and `gn_ppm` runs (both $G_0W_0$ and QSGW), as well as one-shot $G_0W_0$ `hl_ppm` and `tangential` runs on scalar or two-component SOC insulators; they activate whenever `[bse] kgrid_fine` differs from `[system] kgrid`. [`lorrax downfold`](../utilities/downfold.md) projects $\tilde\zeta$ directly onto the smaller BSE basis while keeping $P$, $\bG_L$, and $v$ exact, cutting fine-grid BSE memory by $(N_\mu/N_{\mu_S})^2$.

??? note "HDF5 storage layout in `tmp/interactions.h5`"
    - **`W0_lr/`** (`W0_lr/Ft`, `W0_lr/P`, `gvec`, `v`, `q_frac`): dressed long-range vectors $\tilde\zeta$, polarizability $P$, $\bG_L$ vectors, bare Coulomb weights, and irreducible wedge $\bq$-points.
    - **`S_cart_head`**: static Cartesian local-field polarizability tensor $S^{\mathrm{eff}}(0)$ anchoring $P_{\bq \to 0}$ and $\langle s \rangle_\Gamma$.
    - **`zeta_vq_lr`**: compact low-$\bG$ slab shells for analytical 2D bare exchange in `lorrax exciton-bands`.

## References {: #refs }

1. Adler, *Phys. Rev.* **126**, 413 (1962); Wiser, *Phys. Rev.* **129**, 62 (1963).
2. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000); Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
3. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006).
4. Gonze & Lee, *Phys. Rev. B* **55**, 10355 (1997); Verdi & Giustino, *Phys. Rev. Lett.* **115**, 176401 (2015).
5. Pizzi et al., *J. Phys.: Condens. Matter* **32**, 165902 (2020).
