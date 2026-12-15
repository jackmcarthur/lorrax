# Symmetry

`WFN.h5` How LORRAX uses crystal space-group operations and measured time-reversal symmetry to fold $\bk$ and $\bq$ wedges and transport wavefunctions, $\zeta$ vectors, and two-point operators.
{: .page-summary }

LORRAX stores wavefunctions only at the parent $\bk$ points present in `WFN.h5` and unfolds full-grid quantities on the fly using the crystal symmetries recorded in the WFN header. Because LORRAX handles both space-group and time-reversal unfolding internally, Quantum ESPRESSO's reduced `K_POINTS automatic` grid works directly without running `kgrid.x` ([required DFT inputs](../using/inputs-from-dft.md#kgrid)).

## Space-group operations and reduced wedges {: #sym-used }

LORRAX uses every symmetry operation stored in `WFN.h5`—never adding operations absent from the header—together with time-reversal symmetry whenever it holds for the mean field:

| Operation | Example | Transported quantities | Requirement |
|---|---|---|---|
| Proper and improper rotations ($\det R_s = \pm 1$) | $C_{4z}$, $I$, mirrors | $\bk/\bq$ wedges; $\psi, G, \zeta, V, W, \Sigma$; centroid orbits | stored in `WFN.h5` |
| Non-symmorphic $\{R_s \vert \boldsymbol\tau_s\}$ | screws and glides (Si $Fd\bar{3}m$) | same, via translation phases and centroid wraps | commensurate with FFT grid |
| Time reversal $\Theta$ and $\Theta g_s$ | $\bk \to -\bk$ | $\bk$ unfolding, $\pm\bq$ pairing, antiunitary transport | verified TRS |
| Magnetic $\Theta g_s$ (`t_rev = 1`) | bcc Fe with SOC | antiunitary transport on `t_rev = 1` rows only | broken TRS + bound QE schema |

Without a bound Quantum ESPRESSO schema, every stored operation is treated as unitary. Magnetism is handled exclusively through two-component or four-component spinor wavefunctions; collinear spin-polarized (`nspin = 2`) WFNs stop at load.

Each spatial operation $s = 0, \dots, n_t - 1$ is recorded in `WFN.h5` in crystal coordinates as an integer matrix $M_s$ in `mtrx` and a translation $\mathbf{t}_s$ in `tnp`, defining the Seitz operation $g_s = \{R_s \vert \boldsymbol\tau_s\}$ with $R_s = M_s^{-1}$ and $\boldsymbol\tau_s = \mathbf{t}_s/(2\pi)$:

$$
\br \mapsto R_s\br + \boldsymbol\tau_s, \qquad
g_s^{-1}\br = M_s(\br - \boldsymbol\tau_s), \qquad
\bk \mapsto S_s\bk, \quad S_s = M_s^{\mathsf T}.
$$

Because `WFN.h5` does not tag which operations QE composed with time reversal $\Theta$, LORRAX pairs each unitary row $s$ with an antiunitary candidate row $n_t + s$ representing $\Theta g_s$:

$$
S_{n_t+s} = -S_s, \qquad
\Theta = i\sigma_y K \;\;(n_s = 2), \qquad
\Theta = K \;\;(n_s = 1),
$$

where $K$ is complex conjugation and $n_s$ is the spinor component count.

<span id="sym-parent-k"></span>Every full-grid point $\bk$ is assigned to a parent WFN row $p$ and permitted operation $s$ matching within $10^{-6}$ in crystal coordinates (breaking ties by highest parent row, then lowest operation):

$$
\bk = S_s\bar{\bk}_p + \mathbf{g}_0, \qquad \mathbf{g}_0 \in \mathbb{Z}^3.
$$

An energy or an occupation is constant on a star and may be read from any member. A wavefunction may not: members differ by a gauge, so $\psi$ at a full-grid $\bk$ is always the transported image of its own parent row. Momentum transfers $\bq$ choose the lexicographically smallest member of each orbit as their parent. Band-matrix files use two reduced $\bk$ sets: the **file wedge**, which contains the stored WFN rows and serves `.dat` outputs, `WFN*.h5`, and $\Sigma$ projection, and the **star wedge**, which keeps one row per symmetry orbit and serves `sigma_mnk.h5`, `kin_ion.h5`, and QSGW when `sc_on_ibz = true`.

## Time-reversal symmetry {: #sym-trs }

<span id="sym-trs-verdict"></span>Whether $\Theta$ is a symmetry of the mean field is determined once per WFN and shared uniformly across every stage of GW and BSE. Scalar wavefunctions ($n_s = 1$) have a real Kohn–Sham Hamiltonian and always satisfy time-reversal symmetry. Two-component spinor wavefunctions satisfy TRS only when a bound Quantum ESPRESSO `data-file-schema.xml` ([symmetry record](../using/inputs-from-dft.md#schema))—validated against `kgrid`, `nspinor`, stored $\bk$ points, `mtrx`, and `tnp`—contains no `t_rev = 1` operations, reports SCF absolute magnetization below $10^{-4}\,\mu_B$ per cell, and passes a Kramers occupied density-matrix check on up to 12 $\bk$-points:

$$
r = \frac{\big\| D_{\bk'} - \Theta D_{\bk}\Theta^{-1} \big\|_F}{\big(\|D_{\bk'}\|_F^2 + \|D_{\bk}\|_F^2\big)^{1/2}} \le 10^{-6},
\qquad
D_\bk = \sum_n f_{n\bk}\,|\psi_{n\bk}\rangle\langle\psi_{n\bk}|.
$$

Completed verdicts are cached per WFN header in `wfn_trs` so reruns skip the measurement. If no matching QE schema is found near a two-component WFN, LORRAX logs a provenance warning and treats TRS as broken; setting `LORRAX_TRS_CHECK=strict` stops the run on any broken or inconclusive verdict ([environment variables](../using/environment.md#lorrax_trs_check)).

<span id="sym-trs-consumers"></span>Every module follows this single measured TRS verdict:

| Stage or route | TRS holds | TRS broken |
|---|---|---|
| $\bk$ map, $\bq$ axis, $\chi^0$, GN-PPM | all $2n_t$ rows; $\pm\bq$ paired; unordered $\chi^0$; 1 residue | QE-typed rows; $\pm\bq$ split; ordered $\chi^0$; extra odd residue ([frequency treatments](frequency-treatments.md#ppm-odd)) |
| `"hl_ppm"` and `screening = "bse_ladder"` | supported | unsupported (stops with an error) |
| `relativity = "4c"` (`full_tangential`) | unsupported | supported |
| `head_correction = "full"` with `"tangential"` | supported | supported via signed $\Gamma$ body (including magnetic metals using static Thomas–Fermi at $z = 0$; [q → 0 head](q0-head.md)) |

## Transport of wavefunctions {: #sym-psi-pw }

Children are transported from parent wavefunctions on the fly rather than stored on the full grid. In plane waves, unitary rows $s$ and antiunitary rows $n_t + s$ unfold according to

$$
c_{\bk}(S_s\bG - \mathbf{g}_0) = \mathcal{U}_s\,e^{-i(S_s\bG)\cdot\mathbf{t}_s}\,c_{\bar{\bk}}(\bG),
\qquad
c_{\bk}(-S_s\bG - \mathbf{g}_0) = \mathcal{U}_{n_t+s}\,e^{+i(S_s\bG)\cdot\mathbf{t}_s}\,\overline{c_{\bar{\bk}}(\bG)}.
$$

On antiunitary rows, both the spinor rotation $\mathcal{U}_{n_t+s}$ and the negation of $\bG$ act together so that $\psi(\br)$ transforms cleanly under $\Theta g_s$. The band-independent gauge phase $e^{-2\pi i(S_s\bar{\bk})\cdot\boldsymbol\tau_s}$ is omitted because it cancels identically inside $G_\bk$ and every same-$\bk$ band matrix.

On an orbit-closed centroid set, each spatial operation maps every point $\br_\mu$ back onto another centroid $\br_{\alpha_s(\mu)}$ plus an integer lattice wrap $\mathbf{L}_{s\mu}$, giving exact real-space transport:

$$
M_s(\br_\mu - \boldsymbol\tau_s) = \br_{\alpha_s(\mu)} + \mathbf{L}_{s\mu},
\qquad
\psi_{n\bk}(\br_\mu) = \mathcal{U}_s\,\mathcal{T}_s\Big[e^{2\pi i\bar{\bk}\cdot\mathbf{L}_{s\mu}}\,\psi_{n\bar{\bk}}(\br_{\alpha_s(\mu)})\Big].
$$

Here $\mathcal{T}_s$ is complex conjugation on antiunitary rows and the identity otherwise. Writing $U_s \in SU(2)$ for the spinor rotation corresponding to the proper Cartesian rotation $\det(R_s)R_s$, the spinor factor $\mathcal{U}_s$ depends on the spinor component count $n_s$:

| Representation | Unitary row $\mathcal{U}_s$ | Antiunitary row $\mathcal{U}_{n_t+s}$ |
|---|---|---|
| Scalar ($n_s = 1$) | $1$ | $1$ |
| Pauli spinor ($n_s = 2$) | $U_s$ | $i\sigma_y\overline{U_s}$ |
| Four-component bispinor ($n_s = 4$) | $\mathrm{diag}(U_s,\ \det R_s\,U_s)$ | $\mathrm{diag}(i\sigma_y\overline{U_s},\ \det R_s\,i\sigma_y\overline{U_s})$ |

## Two-point operators, ζ vectors, and band matrices {: #sym-two-point }

In the centroid basis, two-point operators with Bloch vector $\mathbf{p}$—such as $G_\bk$, $\chi^0_\bq$, $V_\bq$, and $W_\bq$—unfold on unitary rows by permuting endpoints and multiplying by lattice wrap phases:

$$
X_{S_s\bar{\mathbf{p}}}(\mu,\nu) = e^{2\pi i\bar{\mathbf{p}}\cdot(\mathbf{L}_{s\mu} - \mathbf{L}_{s\nu})}\;\mathcal{U}_s\,X_{\bar{\mathbf{p}}}\big(\alpha_s(\mu), \alpha_s(\nu)\big)\,\mathcal{U}_s^\dagger.
$$

On antiunitary rows, static Hermitian operators such as $V_\bq$ and static $W_\bq$ are conjugated, whereas operators at a fixed complex time or frequency—such as $G_\bk(t)$ or the residues of $W^c$—are transposed because their weights $e^{-iEt}$ or $1/(z - E)$ multiply $\psi\psi^\dagger$ without conjugation:

$$
X_{-S_s\bar{\mathbf{p}}}(\mu,\nu) = e^{-2\pi i\bar{\mathbf{p}}\cdot(\mathbf{L}_{s\mu} - \mathbf{L}_{s\nu})}\,\overline{X_{\bar{\mathbf{p}}}\big(\alpha_s(\mu), \alpha_s(\nu)\big)},
\qquad
G_{\Theta\bk}(\br,\br';t) = \Theta\,G_{\bk}(\br',\br;t)^{\mathsf T}\,\Theta^{-1}.
$$

Conjugating instead would send $G(t)$ to $G(-t)$ and flip the sign of $\mathrm{Im}\,\Sigma$, the lifetime.

The ISDF vectors $\zeta_{\bq\mu}(\bG')$ unfold from their irreducible $\bar{\bq}$ parent at $\bq + \bG' = S_s(\bar{\bq} + \bG)$ (with overall conjugation on antiunitary rows):

$$
\zeta_{\bq\mu}(\bG') = e^{-i S_s(\bar{\bq}+\bG)\cdot\mathbf{t}_s}\,e^{-2\pi i\bar{\bq}\cdot\mathbf{L}_{s\mu}}\,\zeta_{\bar{\bq}\,\alpha_s(\mu)}(\bG).
$$

When TRS holds, $\bq$ and $-\bq$ share a single spatial parent, and self-negative momenta (such as $\Gamma$ or zone-boundary TRIM points) are projected onto $(A + \overline{A})/2$; when TRS is broken, $\bq$ and $-\bq$ remain independent parents. Likewise, band matrices broadcast across a $\bk$ star by transpose for dynamical $\Sigma$ and by conjugation for Hermitian observables:

$$
\Sigma_{\Theta\bk,mn}(z) = \Sigma_{\bk,nm}(z),
\qquad
O_{\Theta\bk,mn} = \overline{O_{\bk,mn}}.
$$

A band window whose edge splits a degenerate multiplet is not a closed representation of the little group, causing $\Sigma$ to differ across a star—by about 2 meV in a silicon COHSEX test, compared with exact zero for a multiplet-clean window ([band counts](../using/inputs-from-dft.md#bands)).

## Orbit-closed centroids and where symmetry applies {: #sym-work }

A centroid table is orbit-closed when every spatial operation in `WFN.h5` maps every point onto another point in the table within $10^{-5}$ fractional units:

$$
d_s = \max_\mu\,\min_\nu\,\big\| M_s(\br_\mu - \boldsymbol\tau_s) - \br_\nu \big\|_{\mathbb{T}^3} \le 10^{-5}.
$$

If a centroid file fails this closure check, LORRAX logs a warning and runs with the identity spatial group while keeping the measured TRS verdict; ladder screening (`"bse_ladder"` and `"w_rpa_resolvent"`) strictly requires closed sets. Because whole symmetry orbits are packed onto processor-mesh shards together, centroid transport runs locally on each rank with no MPI collectives.

Symmetry replaces per-$\bk$ and per-$\bq$ linear algebra and storage, never a lattice convolution. Thus wavefunction loads, $\zeta$ fitting, $V_\bq$, Dyson solves, and tangential pole models run on irreducible parents, while $\bk$- and $\bq$-grid convolutions unfold on load into full-mesh FFTs. Across output files, `.dat` tables and `WFN*.h5` use the file wedge, `sigma_mnk.h5` and `kin_ion.h5` use the star wedge, `isdf_tensors_<N_mu>.h5` and `zeta_q.h5` store $\bq$ parents with self-contained unfold tables, and `dipole.h5` stores the full grid.

No GW flag disables symmetry directly; to run without symmetry, generate `WFN.h5` with [`nosym = true`](../drivers/nscf/keywords.md#nosym) in `[nscf]` (or QE `nosym` and `noinv`). Storage formats can be tuned with `[expert]` options (`restart_q_storage`, `qp_rotations_k_storage`, `sc_on_ibz`, `bgw_vcoul_sym_wfn`). LORRAX stops rather than approximating if a stored $\bk$ lies more than $10^{-6}$ off the grid, if any full-grid $\bk$ is unreachable (stage QE's `.save` schema alongside `WFN.h5`), if multiple schemas conflict, if a zero-moment spinor WFN fails the Kramers check, or if a restart file's symmetry digest does not match.

## References

1. C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids* (Clarendon Press, Oxford, 1972).
2. J. Deslippe, G. Samsonidze, D. A. Strubbe, M. Jain, M. L. Cohen, and S. G. Louie, *Comput. Phys. Commun.* **183**, 1269 (2012); P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **29**, 465901 (2017).
