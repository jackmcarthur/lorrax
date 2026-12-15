---
driver: gw
page: files
---

# Files

`gw.gw_jax` Formats and path rules for every file the GW driver reads and writes.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="files"></div>

## Inputs {: #inputs }

Here `<run>` denotes the directory containing the `-i` input file, and `tmp/` is always `<run>/tmp`. If `<run>` is on CFS or DVS, symlink `tmp` to a striped directory on `$PSCRATCH`.

| File | `lorrax.toml` key | Produced by | Role |
|---|---|---|---|
| `lorrax.toml` | `-i` (CLI) | user | Unified input deck; legacy `[cohsex]` INI also parses. |
| `WFN.h5` | `[system] wfn_file` | QE + `pw2bgw`, or [nscf](../nscf/index.md) | BerkeleyGW wavefunction whose SHA-256 fingerprint is recorded in restart and rotation files. |
| `centroids_frac_<N>.txt` | `[gw] centroids_file` (auto-discovered) | [centroids](../../utilities/centroids.md) | $N_\mu$ ISDF points whose content hash is verified on restart. |
| `centroids_frac_<N>_current.txt` | `[gw] centroids_file_current` (auto-discovered) | [centroids](../../utilities/centroids.md) | Transverse-current centroids for `relativity = "4c"` only. |
| `kin_ion.h5` | `[gw] kin_ion_file` | [kin-ion](../../utilities/kin-ion.md) | $\langle m\bk\vert T + V^{\mathrm{ion}}\vert n\bk\rangle$ without the Hartree term. |
| `dipole.h5` | fixed `<run>/dipole.h5` | [dipole](../../utilities/dipole.md) | Velocity matrix elements for the $\bq \to 0$ head; `gw.gw_jax` always reads `<run>/dipole.h5`. |
| `<dense_dipole.h5>` | `[gw] head_correction = "<path>.h5"` | [dipole](../../utilities/dipole.md) | Optional dense-$\bk$ velocity file for scalar insulator DFT heads (`head_dense_file`). |
| `parallel_transport.h5` | `[gw] parallel_transport_file` | [dipole](../../utilities/dipole.md) | Berry curvature data for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$. |
| `static_gauge_hall.h5` | `[expert] static_gauge_hall_file` | [dipole](../../utilities/dipole.md) | Optional Hall pseudovector for four-current runs; empty means $\sigma_H = 0$. |
| `hubbard_input`, `occup.txt` | `[gw] hubbard_input`, `hubbard_occupations` | QE DFT+U | Required when `WFN.h5` binds a DFT+U QE XML schema. |
| `qp_wfn_rotations.h5` | `[gw] sc.initial_qp_rotations_file` | earlier GW run | Seeds QSGW; a matching `sc_checkpoint.h5` in the same directory resumes Anderson history. |
| `tmp/isdf_tensors_<N>.h5` | `[gw] restart = "auto"` or `true` | earlier GW run | Reusable [ISDF tensor bundle](#restart), paired with `tmp/v_q_bispinor.h5` on 4c runs. |
| `tmp/zeta_q.h5` | fixed | earlier GW run | Reused on fresh fits with matching provenance; optional on GW restarts when `W0_lr_bare` is embedded in `tmp/isdf_tensors_<N>.h5` ([Caches](dependencies.md#caches)). |
| `eps0mat.h5`, `vcoul`, `cd_chi0_rules.pkl` | `[expert]` keys | BGW / `gw.cd.chi0_rules` | Optional comparison or contour-deformation inputs. |

Relative paths in deck keys resolve against `<run>`, except `mc_average_placement_vcoul`, `cd_chi0_rules_file`, `sigma_freq_debug_file`, and `sc_dump_dir`, which resolve against the process working directory.

## Outputs at a glance {: #outputs }

Text outputs are written on the WFN irreducible wedge, with one block per WFN $\bk$-point.

| File | Written when | Contents |
|---|---|---|
| `<run>/gwjax.out` | always (`report_file`) | 92-column production report ([format](#report)), mirrored to rank-0 stdout. |
| `<run>/eqp0.dat`, `<run>/eqp1.dat` | always | BerkeleyGW-format QP energies ([format](#eqp)); identical in QSGW. |
| `<run>/sigma_diag.dat` | always (`sigma_diag_file`) | Per-band diagonal $\Sigma$ breakdown ([format](#sigma-diag)). |
| `<run>/eqp_g0w0.dat` | dynamic one-shot | Diagonal $T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(E_{n\bk})$ ([format](#eqp-g0w0)). |
| `<run>/sigma_mnk.h5` | dynamic modes | Band-matrix $\Sigma$ tensor and assembly receipts ([format](#sigma-mnk)). |
| `<run>/qp_wfn_rotations.h5` | always | Unitary rotations $U_\bk$ and $E^{\mathrm{QP}}$ ([format](#rotations)). |
| `<run>/WFN_qp.h5` | `write_wfn_h5 = true` | Rotated BerkeleyGW wavefunction ([format](#wfn-qp)). |
| `tmp/isdf_tensors_<N>.h5` | `write_restart_tensors = true` | ISDF bundle v3 with $V_\bq$, $W_0$, head scalars, `W0_lr/`, embedded `W0_lr_bare`, and parent faces ([format](#restart)). |
| `tmp/zeta_q.h5` | `write_restart_tensors` and `[gw] write_zeta_file` | Reciprocal-space $\zeta_{\bq\mu}(\bG)$ vectors; skip with `write_zeta_file = false` to save ~0.4–5 TB on large grids ([format](#zeta)). |
| `tmp/mpa/<label>_tangential/` | tangential mode | Shared-pole model `model.h5` and JSON receipts ([format](#tangential-stores)). |
| `tmp/sigma_checkpoint_oneshot*.h5` | slow one-shot tangential | On-shell or debug-grid $\Sigma$ checkpoint reused on `restart = true`. |
| `<run>/sc_seed/sc_checkpoint.h5`, `eqp0_iter<NNNN>.dat`, `dipole_qsgw.h5` | QSGW | Anderson checkpoint, per-map QP energies, and QP velocity ([QSGW outputs](../../theory/qsgw.md#out-files)). |
| `sigma_freq_debug.dat` | `sigma_freq_debug_output = true` | Detailed per-band and head decomposition ([format](#freq-debug)). |
| `sigma_lorentz_{oneshot,iterNNNN}.h5` | 4c + `sigma_lorentz_debug_output` | On-shell CC, CT+TC, and TT matrices ([format](#bispinor)). |
| `cd_sigma_own_energy.npz`, `cd_sigma_receipt.json`, `cd_leak_ledger.csv` | `frequency_dependence = "cd"` | Contour-deformation diagonal self-energy, receipt, and pole-leak ledger. |

## Text outputs and run report {: #eqp }

**`eqp0.dat` and `eqp1.dat`** follow BerkeleyGW's standard `eqp` text layout. Numeric $\bk$-point blocks begin immediately on line 1, while provenance, bispinor carrier, and QSGW `#` comments are placed in the footer after the last block so BerkeleyGW parsers read the file without modification:

```text
  0.000000000  0.000000000  0.000000000       8
       1       1   -5.812330000   -6.420118000
       1       2    6.204411000    5.719882000
     ...
# Generated by LORRAX <version> at <UTC timestamp>
```

Each block header lists the crystal $\bk$-point and band count in `(3f13.9, i8)` format. Each subsequent row uses `(2i8, 2f15.9)` format to list the spin channel `1`, the 1-based band index from `1` to $b_3 = n_{\mathrm{occ}} + n_{\mathrm{cond}}$, the starting energy $E_{n\bk}$, and the quasiparticle energy $E^{\mathrm{QP}}_{n\bk}$ in eV. In one-shot runs, `eqp0.dat` records $E_{n\bk} + \Delta_{n\bk}$ and `eqp1.dat` records $E_{n\bk} + Z_{n\bk}\Delta_{n\bk}$ using the exact unclipped $Z_{n\bk}$. Any non-finite $Z$ or energy stops the run unless `LORRAX_ALLOW_NONFINITE_RESULT=1` is set. Static treatments have $Z = 1$ so both files agree, and QSGW writes the converged eigenvalues to both files. When band extrapolation is enabled, compare the `eqp0_raw` and `eqp1_raw` columns of `sigma_diag.dat` against unextrapolated BerkeleyGW runs at the same `number_bands`.

<span id="sigma-diag"></span>**`sigma_diag.dat`** opens with header comments followed by one `k-point <i>:` and `# kcrys` block per wedge $\bk$-point, with all energies in eV and 0-based band index `n` within the $\Sigma$ window. Dynamic runs print `sigX`, `sigC`, and `sigXC`, while static runs print `sigSX`, `sigCOH`, and `sigTOT`, followed by `VH` (plus `Hdir` when transverse direct fields are present), `Eo`, and unclipped `Z` on linearized one-shot runs. Four-component runs add the sector breakdown `sigCC`, `sigTT`, `sigCT`, and `sigC_odd`, and runs with band extrapolation append the unextrapolated `sigC_raw`, `eqp0_raw`, and `eqp1_raw` columns. Because on-shell dynamic QSGW does not evaluate $\Sigma^c$ at $E_{\mathrm{DFT}}$, `sigC` and `sigXC` are omitted and listed on `# omitted:` unless `sigma_omega_grid_debug = true`.

<span id="eqp-g0w0"></span>**`eqp_g0w0.dat`** is written on dynamic one-shot runs (`gn_ppm`, `hl_ppm`, and `tangential`) using the same $\bk$-block layout as `sigma_diag.dat`. Each row prints the band index `n`, $E_{\mathrm{DFT}}$, and the complex diagonal `Re` and `Im` of $T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(E_{n\bk})$ in eV. These values are diagonal matrix elements rather than eigenvalues of the quasiparticle Hamiltonian.

<span id="freq-debug"></span>**`sigma_freq_debug.dat`** is an optional tab-separated diagnostic table enabled by `sigma_freq_debug_output = true`. For each band it breaks down `E_dft`, `Edft-Ef`, `kin_ion`, `V_H`, `Hdir`, bare exchange, head terms, correlation (or static `sex_0` and `coh_0`), and the assembled `eqp0` and `eqp1`. Dynamic on-shell QSGW skips this file unless `sigma_omega_grid_debug = true`.

<span id="report"></span>**`gwjax.out`** is a fixed-width 92-column report using decimal GB throughout, written by rank 0 and mirrored to rank-0 stdout with no JSON sidecar. Its sections appear in order:

1. **Banner and `RESOURCES`:** MPI ranks, CPU cores, GPUs, and memory budget, with `--verbose` adding processor-mesh and math-kernel details.
2. **`INPUT FLAGS`, `METHOD`, `PARAMETERS`:** non-default keys grouped by TOML table, physical route summary, and effective parameters with their deck or default source.
3. **`INPUT FILES`:** upfront preflight table checking every required file, size, $\bk$-grid and band extent, and WFN provenance before Stage 1.
4. **`WAVEFUNCTIONS`, `SYMMETRY`, `K POINTS`, `BAND WINDOWS`:** system summary, $\bk$-point list, and 1-based `[lo:hi]` band slices for occupied states, requested valence, protected QP, $\chi^0$ and $\Sigma$ sums, $\zeta$ fit, semicore, and centroid count.
5. **`MEMORY PLAN`:** estimated per-stage device peak (`Est Peak`), fraction of budget, headroom, `Host Est` (per-rank host RAM peak on GPU runs, plus `host peak est.` summary and upfront host-RAM warnings above 85% of node RAM), dominant allocation, and upfront OOM warnings naming the minimum square GPU grid $P$.
6. **Numbered stages (`[i/N]`):** timestamped `[HH:MM:SS]` milestones, compact one-line `[minimax]` quadrature and `[head_dft]` $\bq \to 0$ head summaries (showing rule nodes/error, head source, band range, and static `eps0` or metallic `Drude` diagonal), file writes, and `=>` summaries covering four stages on screened one-shot runs, or three stages on `hf` and QSGW runs with per-map `SC map N` cards and a convergence table.
7. **`RESULTS`, `TIMING`, `WARNINGS`, `OUTPUT FILES AND INPUTS`:** gap table on insulators (DFT, `eqp0`, `eqp1`, `H(QP)` or QSGW) or shift summary on metals, hierarchical wall times with `device GB` and `host GB` memory peaks, warning rollup, file inventory, and a `COMPLETED` or `ERROR` footer.

## Quasiparticle and self-energy HDF5 files {: #sigma-mnk }

**`sigma_mnk.h5`** is written by dynamic modes (`gn_ppm`, `hl_ppm`, and `tangential`) in eV on the symmetry-star wedge. Because star-wedge order can permute `WFN.h5`'s $\bk$-list on reduced meshes, match rows to WFN data by comparing `kpoints_stored_crys` modulo a reciprocal lattice vector rather than by row index. By default, the file uses the on-shell layout containing `sigma_total_kij_ev` and `sigma_c_kij_ev` (shape `[2, N_s, N_b, N_b]`, with slots 0 and 1 evaluated at $E_m$ and $E_n$), `sigma_sx_kij_ev`, `hartree_kij_ev`, the exact on-shell derivative `sigma_c_onshell_dsigma_kn`, optional band-extrapolation arrays, and `sigma_xc_qsgw_kij_ev` when `write_qsgw_datasets = true`. Enabling `sigma_omega_grid_debug = true` replaces the on-shell arrays with `omega_ev` and full `[N_omega, N_s, N_b, N_b]` cubes. QSGW writes `sigma_mnk.h5` once after convergence in the converged QP basis.

<span id="rotations"></span>**`qp_wfn_rotations.h5`** stores the unitary rotations `U_mnk` ($U_{kmn} = \langle m\,\mathrm{DFT} \mid n\,\mathrm{QP}\rangle$), quasiparticle energies `E_qp_nk_rydberg` and `E_qp_nk_hartree`, the 0-based `band_range` $[b_0, b_3)$, $\bk$-point maps, the source-WFN SHA-256 fingerprint, and QSGW occupation metadata. One-shot runs normally store the full Brillouin zone, while `qp_rotations_k_storage = "ibz"` or `"auto"` reduces storage to the wedge whenever exact unfolding holds. During QSGW, intermediate maps also write `sc_seed/qp_wfn_rotations.h5` for checkpointing.

<span id="wfn-qp"></span>**`WFN_qp.h5`** is a BerkeleyGW-format wavefunction on the source WFN's $\bk$-set and G-vectors, with active bands $[b_0, b_3)$ rotated by $U_\bk$ and `mf_header/kpoints/el` updated to $E^{\mathrm{QP}}$ (along with fixed-$N$ smeared occupations in metallic QSGW). Root metadata records the QP-WFN scheme, active band range, and source details so downstream readers block applying a second QP correction on top. One-shot runs on a symmetry-reduced WFN skip writing `WFN_qp.h5` with a message because one-shot $\Sigma$ is assembled on the full zone, whereas QSGW writes it directly on the WFN wedge.

## Restart, screening, and bispinor caches {: #restart }

**`tmp/isdf_tensors_<N_mu>.h5`** is the reusable ISDF tensor bundle (schema v3, with v2 files still readable) shared by GW restarts, downfolding, and BSE. It stores a single orientation of the parent-$\bk$ wavefunctions `psi_parent_y`, transposed on device rather than duplicated on disk, together with `V_qmunu`, static screening `W0_qmunu`, head scalars (`vhead`, `whead`, `S_cart_head`), long-range channels `W0_lr/` for fine-grid BSE densification, embedded bare long-range channels `W0_lr_bare/` (allowing GW restarts, downfolding, and fine-grid BSE to rebuild or use `W0_lr/` without `tmp/zeta_q.h5` on disk), and provenance covering the WFN SHA-256, centroid hashes, band windows, and Coulomb policy. On `restart = true`, $V_\bq$ and `W0_lr_bare/` are reused while `W0_qmunu` and the head scalars refresh in place. Under `hf`, `W0_qmunu` remains an unready placeholder. With `screening = "bse_ladder"`, `W0_qmunu` keeps the RPA $W(0)$ rung while file provenance records that ladder diagrams were used for $\Sigma$ (static COHSEX and GN-PPM also store `W0_ladder_qmunu` and `whead_ladder`).

<span id="zeta"></span>**`tmp/zeta_q.h5`** stores the reciprocal-space interpolation vectors `zeta_q_G` on $|\bq+\bG|^2 \le$ `zeta_cutoff` together with wavefunction headers, centroid coordinates, and fit provenance. It is written when both `write_restart_tensors` and `[gw] write_zeta_file` are `true`. Setting `[gw] write_zeta_file = false` skips writing `tmp/zeta_q.h5`—saving roughly 0.4–5 TB on large grids—while keeping GW `restart = true`, `downfold`, and default `kgrid_fine` BSE working because `W0_lr_bare` is embedded in `tmp/isdf_tensors_<N_mu>.h5`. Keep `write_zeta_file = true` only when you need BerkeleyGW `epsmat`/`bsemat` export, `exciton_bands --vq-mode interp`, `bgw_metal_q0_treatment = "bgw_q0shift"` restarts, or legacy `w_head_densify = zeta`. Because the filename omits $N_\mu$, two runs with different centroid counts should use separate directories.

<span id="tangential-stores"></span>**`tmp/mpa/<label>_tangential/`** (where `<label>` is `oneshot` or `sc_<NNNN>`) holds the tangential screening model `model.h5` and JSON provenance receipts. Inside `model.h5`, `factor` stores $\sqrt{2\Omega_{j\bq}}\,b_{j\bq}(\mu)$, `poles2_ry2` stores $\Omega_{j\bq}^2$, and `K` gives the active pole count per irreducible $\bq$, alongside symmetry unfold tables. Setting `write_poles = true` exports `tmp/mpa/<label>_poles.h5`, and `write_w = true` dumps the debug response bank `tmp/mpa/<label>_w.h5`, which no downstream consumer reads.

<span id="bispinor"></span>**Bispinor and QSGW continuation files** extend this layout on four-component and self-consistent runs. Four-component (`relativity = "4c"`) runs add current-channel fits `tmp/zeta_q_mu{1,2,3}.h5`, transverse wavefunction faces in `tmp/isdf_tensors_<N>.h5`, and the Lorentz-sector bare interaction `tmp/v_q_bispinor.h5`. With `sigma_lorentz_debug_output = true`, one-shot runs write `<run>/sigma_lorentz_oneshot.h5` and QSGW writes `<run>/sigma_lorentz_iter<NNNN>.h5` containing the on-shell CC, CT+TC, and TT matrices. QSGW continuation files (`eqp0_iter<NNNN>.dat`, `sc_seed/`, `sc_checkpoint.h5`, and `dipole_qsgw.h5`) are documented on [Terminal files](../../theory/qsgw.md#out-files).
