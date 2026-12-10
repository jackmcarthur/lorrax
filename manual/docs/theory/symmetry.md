# Symmetry

`symmetry_maps` Space-group operations and time reversal: irreducible $\bk$/$\bq$ wedges and symmetry transport of $\psi$, $G$, $\zeta$, $V$, $W$, and $\Sigma$.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Operations and wedges {: #sym-ops }

LORRAX stores wavefunctions only at parent $\bk$ rows in `WFN.h5` and unfolds full-grid objects on the fly using the crystal operations in the WFN header; QE's reduced `K_POINTS automatic` grid works directly without `kgrid.x` ([Required DFT inputs](../using/inputs-from-dft.md#kgrid)).
{: .intro }

### <span class="n">1.1</span> Operations used and Seitz form {: #sym-used }

`symmetry_maps.SymMaps.active_symmetry_rows` · `symmetry_maps.SymMaps`
{: .in-code }

<span id="sym-seitz"></span><span id="sym-antiunitary"></span>

| Operation | Example | Transported quantities | Condition |
|---|---|---|---|
| Proper & improper rotations ($\det R_s=\pm 1$) | $C_{4z}$, $I$, mirrors | $\bk/\bq$ wedges; $\psi, G, \zeta, V, W, \Sigma$; centroid orbits | in `WFN.h5` |
| Non-symmorphic $\{R_s\vert\boldsymbol\tau_s\}$ | screws, glides (Si $Fd\bar 3m$) | same; phase (3.1) and $(\alpha_s,\mathbf L_{s\mu})$ (3.2) | commensurate with FFT grid |
| Time reversal $\Theta$ and $\Theta g_s$ | $\bk\to -\bk$ | $\bk$ unfold, $\pm\bq$ pairing, antiunitary transport | verified TRS (§2) |
| Magnetic $\Theta g_s$ (`t_rev = 1`) | bcc Fe with SOC | antiunitary transport on `t_rev = 1` rows only | broken TRS + bound QE schema |

Absent operations are never added; without a bound QE schema every stored operation is unitary, and collinear `nspin = 2` WFNs stop at load (magnetism uses 2c/4c spinors). Each stored operation $s=0,\dots,n_t-1$ (`mtrx` $=M_s$, `tnp` $=\mathbf t_s$, $\boldsymbol\tau_s=\mathbf t_s/2\pi$, $R_s=M_s^{-1}$) has a unitary row $s$ and antiunitary row $n_t+s$ ($\Theta g_s$):

$$ \br \mapsto R_s\br + \boldsymbol\tau_s, \qquad g_s^{-1}\br = M_s(\br - \boldsymbol\tau_s), \qquad \bk \mapsto S_s\bk, \quad S_s = M_s^{\mathsf T} \tag{1.1} $$

$$ S_{n_t+s} = -S_s, \qquad \Theta = i\sigma_y K \;\;(n_s = 2), \qquad \Theta = K \;\;(n_s = 1) \tag{1.2} $$

The SYMMETRY report prints `operations`, `time reversal`, and (under verbose) `QE types` with the `op / QE-TR / used as` table.

### <span class="n">1.4</span> Parent k and reduced wedges {: #sym-parent-k }

`symmetry_maps.map_full_kpoints_to_irreducible` · `symmetry_maps.find_irreducible_bz_points`
{: .in-code }

<span id="sym-wedges"></span>Each full-grid $\bk$ maps to a parent WFN row $p$ and operation $s$ (within $10^{-6}$ fractional; tie-break: highest parent row, lowest op):

$$ \bk = S_s\bar\bk_p + \mathbf g_0, \qquad \mathbf g_0 \in \mathbb Z^3 \tag{1.3} $$

Wavefunctions retain parent-specific gauges and always unfold from their assigned parent. $\bq$ parents pick the lexicographically smallest orbit member. Band arrays use two reduced $\bk$ sets: the **file wedge** (stored WFN rows: `.dat`, `WFN*.h5`, $\Sigma$ projection) and the **star wedge** (one row per orbit: `sigma_mnk.h5` $\Sigma$ cube, `kin_ion.h5`, QSGW under `sc_on_ibz`).

## <span class="n">2</span> Time reversal {: #sym-trs }

`symmetry_maps.check_spinor_reference_trs` · `symmetry_maps.resolve_qe_symmetry_binding` · `symmetry_maps.SymMaps.trs_allowed`
{: .in-code }

<span id="sym-trs-verdict"></span><span id="sym-schema"></span><span id="sym-trs-consumers"></span>Scalar WFNs ($n_s=1$) always satisfy TRS. Two-component WFNs satisfy TRS only when a bound QE `data-file-schema.xml` (verified on `kgrid`, `nspinor`, $\bk$, `mtrx`, `tnp`; [DFT inputs](../using/inputs-from-dft.md#schema)) has no `t_rev = 1` row, magnetization $<10^{-4}\,\mu_B$/cell, and Kramers density-matrix check passing on up to 12 $\bk$-points (cached in `wfn_trs`; missing schema warns `SYMMETRY PROVENANCE WARNING` and sets TRS false; `LORRAX_TRS_CHECK=strict` stops on broken/inconclusive verdicts, [environment](../using/environment.md#lorrax_trs_check)):

$$ r = \frac{\big\| D_{\bk'} - \Theta D_{\bk}\Theta^{-1} \big\|_F}{\big(\|D_{\bk'}\|_F^2 + \|D_{\bk}\|_F^2\big)^{1/2}} \le 10^{-6},\qquad D_\bk = \sum_n f_{n\bk}\,|\psi_{n\bk}\rangle\langle\psi_{n\bk}| \tag{2.1} $$

| Consumer of `SymMaps.trs_allowed` | TRS holds | TRS broken |
|---|---|---|
| $\bk$ map, $\bq$ axis, $\chi^0$, GN-PPM | all $2n_t$ rows; $\pm\bq$ paired; unordered $\chi^0$; 1 residue | QE-typed rows; $\pm\bq$ split; ordered $\chi^0$; odd residue ([PPM](frequency-treatments.md#ppm-odd)) |
| `"hl_ppm"` / `screening = "bse_ladder"` | runs | unsupported (stops with an error) |
| `relativity = "4c"`, `bispinor_route = "full_tangential"` | unsupported | runs |
| `head_correction = "full"`, tangential | runs | runs with signed $\Gamma$ body (including ordered metals, using static Thomas–Fermi row at $z=0$; [q → 0 head](q0-head.md)) |

## <span class="n">3</span> Wavefunctions {: #sym-psi }

### <span class="n">3.1</span> Plane-wave coefficients, centroids and spinors {: #sym-psi-pw }

`symmetry_maps.unfold_psi` · `symmetry_maps.centroid_source_map_and_wrap` · `symmetry_maps.spinor_rotation_for_sym_row`
{: .in-code }

<span id="sym-psi-centroids"></span><span id="sym-spinor"></span>Plane-wave coefficients unfold on unitary ($s$) and antiunitary ($n_t+s$) rows (omitting the band-independent gauge $e^{-2\pi i(S_s\bar\bk)\cdot\boldsymbol\tau_s}$), while centroids define an exact permutation $\alpha_s$ and lattice wrap $\mathbf L_{s\mu}$ ($\mathcal T_s=K$ on antiunitary rows):

$$ c_{\bk}(S_s\bG - \mathbf g_0) = \mathcal U_s\, e^{-i(S_s\bG)\cdot\mathbf t_s}\, c_{\bar\bk}(\bG), \qquad c_{\bk}(-S_s\bG - \mathbf g_0) = \mathcal U_{n_t+s}\, e^{+i(S_s\bG)\cdot\mathbf t_s}\, \overline{c_{\bar\bk}(\bG)} \tag{3.1} $$

$$ M_s(\br_\mu - \boldsymbol\tau_s) = \br_{\alpha_s(\mu)} + \mathbf L_{s\mu}, \qquad \psi_{n\bk}(\br_\mu) = \mathcal U_s\,\mathcal T_s\Big[e^{2\pi i\bar\bk\cdot\mathbf L_{s\mu}}\,\psi_{n\bar\bk}(\br_{\alpha_s(\mu)})\Big] \tag{3.2} $$

Spinor factors $\mathcal U_s$ use $U_s\in SU(2)$ for proper rotation $\det(R_s)R_s$: $1$ ($n_s=1$); $U_s$ / $i\sigma_y\overline{U_s}$ ($n_s=2$); $\mathrm{diag}(U_s, \det R_s\,U_s)$ / $\mathrm{diag}(i\sigma_y\overline{U_s}, \det R_s\,i\sigma_y\overline{U_s})$ ($n_s=4$).

## <span class="n">4</span> Two-point operators {: #sym-two-point }

`symmetry_maps.unfold_isdf_operator` · `gw.qgrid_symmetry.qgrid_trs_policy_for` · `symmetry_maps.star_broadcast`
{: .in-code }

<span id="sym-op-unitary"></span><span id="sym-op-antiunitary"></span><span id="sym-op-q"></span><span id="sym-op-band"></span>Centroid-basis operators ($G_\bk, \chi^0_\bq, V_\bq, W_\bq$) unfold by double gather + wrap phases on unitary rows; on antiunitary rows static Hermitian operators conjugate (`conj`) while complex-time/frequency propagators transpose (`pair_transpose`) so weights $e^{-iEt}$ keep the sign of $\mathrm{Im}\,\Sigma$:

$$ X_{S_s\bar{\mathbf p}}(\mu,\nu) = e^{2\pi i\bar{\mathbf p}\cdot(\mathbf L_{s\mu}-\mathbf L_{s\nu})}\;\mathcal U_s\,X_{\bar{\mathbf p}}\big(\alpha_s(\mu),\alpha_s(\nu)\big)\,\mathcal U_s^\dagger \tag{4.1} $$

$$ X_{-S_s\bar{\mathbf p}}(\mu,\nu) = e^{-2\pi i\bar{\mathbf p}\cdot(\mathbf L_{s\mu}-\mathbf L_{s\nu})}\,\overline{X_{\bar{\mathbf p}}\big(\alpha_s(\mu),\alpha_s(\nu)\big)}, \qquad G_{\Theta\bk}(\br,\br';t) = \Theta\,G_{\bk}(\br',\br;t)^{\mathsf T}\,\Theta^{-1} \tag{4.2} $$

ISDF vectors $\zeta_{\bq\mu}(\bG)$ unfold from parent $\bar\bq$ (conjugated on antiunitary rows; under TRS, self-negative $\bq$ projects onto $(A+\overline A)/2$), and band matrices broadcast across stars by transpose for $\Sigma$ and conjugation for observables (keep `number_bands*` multiplet-clean so $\Sigma$ is star-invariant, [Band counts](../using/inputs-from-dft.md#bands)):

$$ \zeta_{\bq\mu}(\bG') = e^{-iS_s(\bar\bq+\bG)\cdot\mathbf t_s}\,e^{-2\pi i\bar\bq\cdot\mathbf L_{s\mu}}\,\zeta_{\bar\bq\,\alpha_s(\mu)}(\bG) \tag{4.3} $$

$$ \Sigma_{\Theta\bk,mn}(z) = \Sigma_{\bk,nm}(z), \qquad O_{\Theta\bk,mn} = \overline{O_{\bk,mn}} \tag{4.4} $$

## <span class="n">5</span> Orbit-closed centroid sets {: #sym-closure }

`symmetry_maps.verify_centroid_orbit_closure` · `symmetry_maps.SymMaps.trivial_view` · `common.centroid_basis.PackedCentroidBasis`
{: .in-code }

<span id="sym-closure-test"></span><span id="sym-trivial"></span><span id="sym-packed"></span>Centroids are closed when every spatial operation permutes the set within $10^{-5}$ fractional units:

$$ d_s = \max_\mu\,\min_\nu\,\big\| M_s(\br_\mu-\boldsymbol\tau_s) - \br_\nu \big\|_{\mathbb T^3} \le 10^{-5} \tag{5.1} $$

If closure fails, LORRAX warns and runs with the identity group (keeping the TRS verdict); `screening = "bse_ladder"` and `"w_rpa_resolvent"` require closed sets. On the $s\times s$ mesh, whole orbits pack onto shards so (4.1) is rank-local with zero collectives.

## <span class="n">6</span> Where symmetry is used {: #sym-use }

### <span class="n">6.1</span> Domain, file storage and validation {: #sym-work }

<span id="sym-files"></span><span id="sym-keys"></span><span id="sym-refusals"></span>Linear algebra ($\psi, G, \zeta, V_\bq$, Dyson, pole fits) runs on irreducible parents while $\bk/\bq$ convolutions unfold on load. File wedges: `.dat`, `WFN*.h5`; star wedges: `sigma_mnk.h5`, `kin_ion.h5`; $\bq$ parents with self-contained unfold tables: `isdf_tensors_<N_mu>.h5`, `zeta_q.h5`; full grid: `dipole.h5`. Disable symmetry via [`nosym = true`](../drivers/nscf/keywords.md#nosym) in `[nscf]`; storage controls (`restart_q_storage`, `qp_rotations_k_storage`, `sc_on_ibz`, `bgw_vcoul_sym_wfn`) are in `[expert]`. Runs stop on off-grid $\bk$ ($>10^{-6}$), unreachable full-grid $\bk$ (stage QE `.save` schema alongside `WFN.h5`), conflicting schemas, failed zero-moment Kramers checks (2.1), or table digest mismatches.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $n_t, s$; $M_s, \mathbf t_s$; $\{R_s\vert\boldsymbol\tau_s\}$; $S_s, \Theta, K$ | spatial/antiunitary ops; `mtrx`/`tnp`; Seitz op; $M_s^{\mathsf T}$, time reversal, conjugation |
| $n_s, U_s, \mathcal U_s$; $\alpha_s(\mu), \mathbf L_{s\mu}$; $D_\bk, d_s$ | spinor factor; centroid map and wrap; occupied density operator, closure residual |

## References {: #refs }

1. C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids* (Clarendon Press, Oxford, 1972).
2. J. Deslippe *et al.*, Comput. Phys. Commun. 183, 1269 (2012); P. Giannozzi *et al.*, J. Phys.: Condens. Matter 29, 465901 (2017).
