# Symmetry

`WFN.h5` + `data-file-schema.xml` Space-group and time-reversal unfolding from Quantum ESPRESSO, spinor/magnetic handling, and orbit-closed interpolation points.
{: .page-summary }

LORRAX stores wavefunctions exclusively on Quantum ESPRESSO's irreducible $\bk$-wedge and unfolds full-zone operators on the fly. QE's reduced `K_POINTS automatic` mesh feeds straight into `WFN.h5` without `kgrid.x` ([required DFT inputs](../using/inputs-from-dft.md#kgrid)).

## Space-group operations and QE hygiene {: #sym-used }

Each spatial operation $g_s=\{R_s\vert\boldsymbol\tau_s\}$ in `WFN.h5` sits in crystal coordinates as integer matrix $M_s=R_s^{-1}$ and translation $\boldsymbol\tau_s=\mathbf{t}_s/(2\pi)$, acting as $\br\mapsto R_s\br+\boldsymbol\tau_s$ and $\bk\mapsto S_s\bk$ ($S_s=M_s^{\mathsf T}$). Non-symmorphic screw axes and glide planes enter directly through translation phases and lattice-commensurate point wraps. Because `WFN.h5` omits which operations QE paired with time reversal $\Theta$, LORRAX binds QE's `data-file-schema.xml`—verifying `kgrid`, `nspinor`, $\bk$-points, and symmetries—to read exact unitary and antiunitary (`t_rev = 1`) labels plus `<spinorbit>` metadata.

**Never set `nosym`, `noinv`, or `no_t_rev` in Quantum ESPRESSO.** Disabling symmetry discards wedge compression, inflating wavefunction storage, ISDF fitting, $V_\bq$, and Dyson solves by up to the point-group order. On magnetic crystals, suppressing `t_rev` or dropping the XML schema also breaks consistency with QE's reduced mesh and leaves full-zone $\bk$-points unreachable. Keep QE's symmetry detection intact and stage `data-file-schema.xml` beside `WFN.h5` (`lorrax qe2wfn` copies it automatically).

<span id="sym-parent-k"></span>Every full-zone $\bk$ maps within $10^{-6}$ to a unique WFN parent $p$ and operation $s$, $\bk=S_s\bar{\bk}_p+\mathbf{g}_0$ ($\mathbf{g}_0\in\mathbb{Z}^3$). Energies are constant on a star, whereas wavefunctions carry $\bk$-dependent gauges and always unfold from their designated parent. Outputs use two reduced sets: the **file wedge** (`.dat` tables, `WFN*.h5`) and the **star wedge** (`sigma_mnk.h5`, `onebody.h5` `/kin_ion`, QSGW).

## Time reversal, SOC, and magnetism {: #sym-trs }

<span id="sym-trs-verdict"></span>LORRAX establishes one time-reversal verdict per WFN across GW and BSE. Scalar wavefunctions ($n_s=1$) have a real Kohn–Sham Hamiltonian and satisfy $\Theta=K$ automatically. Collinear `nspin = 2` files stop at load; magnetic crystals must run noncollinear (`noncolin = .true.`), yielding two-component spinors with $\Theta=i\sigma_y K$.

For spinor WFNs, time reversal holds only if `data-file-schema.xml` lists no `t_rev = 1` operations, reports absolute magnetization below $10^{-4}\,\mu_B$/cell, and passes a Kramers test on the occupied density matrix $D_\bk=\sum_n f_{n\bk}|\psi_{n\bk}\rangle\langle\psi_{n\bk}|$ across up to 12 $\bk$-points:

$$
\frac{\|D_{\bk'}-\Theta D_\bk\Theta^{-1}\|_F}{(\|D_{\bk'}\|_F^2+\|D_\bk\|_F^2)^{1/2}}\le 10^{-6}.
$$

Without a matching schema beside a spinor WFN, LORRAX warns and treats TRS as broken (`LORRAX_TRS_CHECK=strict` halts instead).

<span id="sym-trs-consumers"></span>Under TRS, all $2n_t$ operations apply, $\pm\bq$ share one parent, and $W^c(z)$ is even in frequency. When magnetism breaks TRS, unfolding restricts to QE's unitary and `t_rev = 1` rows, $\pm\bq$ remain independent, and screening routes through ordered tangential $W^c(z)$ (including signed $\Gamma$ heads and Drude terms) or odd-residue GN-PPM. Only TRS-only options (`hl_ppm`, `screening = "bse_ladder"`) halt on broken-TRS crystals.

## Wavefunction and operator transport {: #sym-psi-pw }

In plane waves, unitary rows $s$ and antiunitary rows $n_t+s$ unfold from parent $\bar{\bk}$ as

$$
c_\bk(S_s\bG-\mathbf{g}_0)=\mathcal{U}_s e^{-i(S_s\bG)\cdot\mathbf{t}_s}c_{\bar{\bk}}(\bG),\qquad
c_\bk(-S_s\bG-\mathbf{g}_0)=\mathcal{U}_{n_t+s} e^{+i(S_s\bG)\cdot\mathbf{t}_s}\overline{c_{\bar{\bk}}(\bG)},
$$

where $\mathcal{U}_s$ is $1$ for scalars, $U_s\in SU(2)$ (antiunitary $i\sigma_y\overline{U_s}$) for two-component spinors, and $\mathrm{diag}(U_s,\det R_s\,U_s)$ for four-component bispinors.

<span id="sym-two-point"></span>On an orbit-closed point set, each operation permutes $\br_\mu\mapsto\br_{\alpha_s(\mu)}$ up to lattice wrap $\mathbf{L}_{s\mu}=M_s(\br_\mu-\boldsymbol\tau_s)-\br_{\alpha_s(\mu)}$. Unitary rows unfold two-point operators ($G_\bk$, $\chi^0_\bq$, $V_\bq$, $W_\bq$) by index permutation, wrap phases $e^{2\pi i\bar{\mathbf{p}}\cdot(\mathbf{L}_{s\mu}-\mathbf{L}_{s\nu})}$, and $\mathcal{U}_s$ conjugation. Under antiunitary operations, static Hermitian operators ($V_\bq$, $W_\bq(0)$) conjugate, whereas dynamical operators at fixed complex time or frequency—$G_\bk(t)$, $W^c$ poles, and $\Sigma_\bk(z)$—**transpose** instead:

$$
G_{\Theta\bk}(\br,\br';t)=\Theta\,G_\bk(\br',\br;t)^{\mathsf T}\Theta^{-1},\qquad \Sigma_{\Theta\bk,mn}(z)=\Sigma_{\bk,nm}(z).
$$

Conjugating $G(t)$ would invert $t\to-t$ and flip $\mathrm{Im}\,\Sigma$. Band edges must likewise respect multiplet closure ([band counts](../using/inputs-from-dft.md#bands)).

## Orbit-closed interpolation points {: #sym-work }

`interp_points.dat` is orbit-closed when every space-group operation maps every point back onto the table within $10^{-5}$ fractional units: $\max_\mu\min_\nu\|M_s(\br_\mu-\boldsymbol\tau_s)-\br_\nu\|_{\mathbb{T}^3}\le 10^{-5}$. `lorrax interp-points` enforces closure by construction, and packing complete orbits onto mesh shards makes unfolding strictly rank-local with zero MPI collectives. Unclosed external tables warn and fall back to the identity spatial group (ladder screening refuses them). Symmetry removes redundant linear algebra—$\zeta$ fits, $V_\bq$, Dyson solves, and pole models run solely on irreducible $\bq$-parents stored in `tmp/interactions.h5` and `tmp/screening/model.h5`—while grid convolutions unfold inside fused device FFT kernels.

## References

1. C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids* (Clarendon Press, 1972).
2. J. Deslippe *et al.*, *Comput. Phys. Commun.* **183**, 1269 (2012); P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **29**, 465901 (2017).
