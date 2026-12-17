# Symmetry

`WFN.h5` + `data-file-schema.xml` Space-group and time-reversal unfolding, spinor/magnetic handling, and orbit-closed points.
{: .page-summary }

LORRAX stores wavefunctions on Quantum ESPRESSO's irreducible $\bk$-wedge and unfolds full-zone operators on the fly. Unlike BerkeleyGW—which does not use time-reversal symmetry for $\bk$-grid reduction and therefore requires `kgrid.x`—LORRAX uses full spatial and time-reversal symmetry natively, ingesting QE's unshifted `K_POINTS automatic` mesh directly without `kgrid.x` ([QE requirements](../utilities/qe2wfn.md#dft-requirements)).

## Space-group operations and QE hygiene {: #sym-used }

Each crystal operation $g_s=\{R_s\vert\boldsymbol\tau_s\}$ acts as $\br\mapsto R_s\br+\boldsymbol\tau_s$ and $\bk\mapsto S_s\bk$ ($S_s=(R_s^{-1})^{\mathsf T}$), including non-symmorphic translations via phase factors. Because `WFN.h5` omits which operations QE paired with time reversal $\Theta$, LORRAX binds `data-file-schema.xml` for exact unitary vs. antiunitary (`t_rev = 1`) labels and `<spinorbit>` metadata.

**Never set `nosym`, `noinv`, or `no_t_rev` in QE.** Disabling symmetry inflates storage, ISDF fitting, $V_\bq$, and Dyson solves by up to the point-group order and breaks consistency with magnetic reduced meshes. Stage `data-file-schema.xml` beside `WFN.h5` (`lorrax qe2wfn` copies it automatically).

<span id="sym-parent-k"></span>Each full-zone $\bk$ maps to a unique WFN parent $\bar{\bk}_p$ via $\bk=S_s\bar{\bk}_p+\mathbf{g}_0$ ($\mathbf{g}_0\in\mathbb{Z}^3$). Outputs use the **file wedge** (QE's `WFN.h5` $\bk$-points, for `.dat` tables and `WFN_qp.h5`) or the **star wedge** (one parent per star, for `sigma_mnk.h5`, `/kin_ion`, and QSGW).

## Time reversal, SOC, and magnetism {: #sym-trs }

<span id="sym-trs-verdict"></span>LORRAX establishes one time-reversal verdict per WFN. Scalar wavefunctions ($n_{\mathrm{spinor}}=1$) obey $\Theta=K$ automatically. Collinear `nspin = 2` files halt at load; magnetic crystals must run noncollinear (`noncolin = .true.`), giving two-component spinors with $\Theta=i\sigma_y K$.

For spinors, TRS holds only if `data-file-schema.xml` lists no `t_rev = 1` operations, absolute magnetization is $<10^{-4}\,\mu_B$/cell, and the occupied density matrix $D_\bk=\sum_n f_{n\bk}|\psi_{n\bk}\rangle\langle\psi_{n\bk}|$ passes Kramers invariance across up to 12 $\bk$-points:

$$
\frac{\|D_{\bk'}-\Theta D_\bk\Theta^{-1}\|_F}{(\|D_{\bk'}\|_F^2+\|D_\bk\|_F^2)^{1/2}}\le 10^{-6}.
$$

Without a matching schema beside a spinor WFN, LORRAX warns and assumes broken TRS. <span id="sym-trs-consumers"></span>Under TRS, $\pm\bq$ share one parent and $W^c(z)$ is even in frequency. When magnetism breaks TRS, $\pm\bq$ stay independent and screening uses non-TRS tangential $W^c(z)$ pairing $+\bq$ and $-\bq$ (or odd-residue GN-PPM); TRS-only modes (`hl_ppm`, `screening = "bse_ladder"`) halt.

## Wavefunction and operator transport {: #sym-psi-pw }

In plane waves, unitary ($s$) and antiunitary ($n_t+s$) rows unfold from parent $\bar{\bk}$ as

$$
\begin{aligned}
c_\bk(S_s\bG-\mathbf{g}_0) &= \mathcal{U}_s\,e^{-i(S_s\bG)\cdot\mathbf{t}_s}\,c_{\bar{\bk}}(\bG), \\[4pt]
c_\bk(-S_s\bG-\mathbf{g}_0) &= \mathcal{U}_{n_t+s}\,e^{+i(S_s\bG)\cdot\mathbf{t}_s}\,\overline{c_{\bar{\bk}}(\bG)},
\end{aligned}
$$

with $\mathbf{t}_s=2\pi\boldsymbol\tau_s$ and spin matrix $\mathcal{U}_s$ ($1$, $U_s\in SU(2)$, or $\mathrm{diag}(U_s,\det R_s\,U_s)$).

<span id="sym-two-point"></span>On orbit-closed points, unitary operations unfold two-point operators by point permutation, lattice-wrap phases, and $\mathcal{U}_s$ conjugation. Under antiunitary operations, static Hermitian operators ($V_\bq$, $W_\bq(0)$) conjugate, whereas dynamical operators at fixed complex time or frequency—$G_\bk(t)$, $W^c$ poles, and $\Sigma_\bk(z)$—**transpose** instead:

$$
G_{\Theta\bk}(\br,\br';t)=\Theta\,G_\bk(\br',\br;t)^{\mathsf T}\Theta^{-1},
\qquad
\Sigma_{\Theta\bk,mn}(z)=\Sigma_{\bk,nm}(z).
$$

Conjugating $G(t)$ would invert $t\to-t$ and flip $\mathrm{Im}\,\Sigma$. Band windows must respect multiplet closure ([band counts](../utilities/qe2wfn.md#bands)).

## Orbit-closed interpolation points {: #sym-work }

`interp_points.dat` is orbit-closed when every space-group operation maps points onto the table within $10^{-5}$ fractional units (`lorrax interp-points` enforces this by construction). Unclosed tables fall back to the identity group (refused by ladder screening). Closure confines $\zeta$ fits, $V_\bq$, Dyson solves, and pole models to irreducible $\bq$-parents while grid convolutions unfold inside fused FFT kernels.

## References

1. C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids* (Clarendon Press, 1972).
2. J. Deslippe *et al.*, *Comput. Phys. Commun.* **183**, 1269 (2012); P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **29**, 465901 (2017).
