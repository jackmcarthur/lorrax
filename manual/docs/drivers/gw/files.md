---
driver: gw
page: files
---

# Files

`gw.gw_jax` Formats and path rules for every file the GW driver reads and writes.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="files"></div>

## Inputs {: #inputs }

`<run>` is the directory containing the `-i` input file, and `tmp/` is always `<run>/tmp` (symlink `tmp` to striped `$PSCRATCH` if `<run>` is on CFS/DVS).

| File | `lorrax.toml` key | Produced by | Role |
|---|---|---|---|
| `lorrax.toml` | `-i` (CLI) | user | Unified input deck (legacy `[cohsex]` INI also supported). |
| `WFN.h5` | `[system] wfn_file` | QE + `pw2bgw`, or [nscf](../nscf/index.md) | BerkeleyGW wavefunction; SHA-256 fingerprint is stored in restart and rotation outputs. |
| `centroids_frac_<N>.txt` | `[gw] centroids_file` (auto-discovered) | [centroids](../../utilities/centroids.md) | $N_\mu$ ISDF points; content hash verified on restart. |
| `centroids_frac_<N>_current.txt` | `[gw] centroids_file_current` (auto-discovered) | [centroids](../../utilities/centroids.md) | Transverse-current centroids (`relativity = "4c"` only). |
| `kin_ion.h5` | `[gw] kin_ion_file` | [kin-ion](../../utilities/kin-ion.md) | $\langle m\bk\vert T + V^{\mathrm{ion}}\vert n\bk\rangle$ without Hartree. |
| `dipole.h5` | fixed `<run>/dipole.h5` | [dipole](../../utilities/dipole.md) | Velocity matrix elements for the $\bq \to 0$ head (`gw_jax` always reads `<run>/dipole.h5`). |
| `<dense_dipole.h5>` | `[gw] head_correction = "<path>.h5"` | [dipole](../../utilities/dipole.md) | Optional dense-$\bk$ velocity file for scalar insulator DFT heads (`head_dense_file`). |
| `parallel_transport.h5` | `[gw] parallel_transport_file` | [dipole](../../utilities/dipole.md) | Berry curvature data for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$. |
| `static_gauge_hall.h5` | `[expert] static_gauge_hall_file` | [dipole](../../utilities/dipole.md) | Optional Hall pseudovector for four-current runs (empty means $\sigma_H = 0$). |
| `hubbard_input`, `occup.txt` | `[gw] hubbard_input`, `hubbard_occupations` | QE DFT+U | Required when `WFN.h5` binds a DFT+U QE XML schema. |
| `qp_wfn_rotations.h5` | `[gw] sc.initial_qp_rotations_file` | earlier GW run | Seeds QSGW; a matching `sc_checkpoint.h5` in the same directory resumes Anderson history. |
| `tmp/isdf_tensors_<N>.h5` | `[gw] restart = "auto"` or `true` | earlier GW run | Reusable [ISDF tensor bundle](#restart) (paired with `tmp/v_q_bispinor.h5` on 4c runs). |
| `tmp/zeta_q.h5` | fixed | earlier GW run | Reused on matching provenance ([Caches](dependencies.md#caches)). |
| `eps0mat.h5`, `vcoul`, `cd_chi0_rules.pkl` | `[expert]` keys | BGW / `gw.cd.chi0_rules` | Optional comparison or contour-deformation inputs. |

Relative paths in deck keys resolve against `<run>`, except `mc_average_placement_vcoul`, `cd_chi0_rules_file`, `sigma_freq_debug_file`, and `sc_dump_dir`, which resolve against the process working directory.

## Outputs {: #outputs }

Text outputs are written on the WFN irreducible wedge (one block per WFN $\bk$-point).

| File | Written when | Contents |
|---|---|---|
| `<run>/gwjax.out` | always (`report_file`) | 92-column production report ([format](#report)), mirrored to rank-0 stdout. |
| `<run>/eqp0.dat`, `<run>/eqp1.dat` | always | BerkeleyGW-format QP energies ([format](#eqp)); identical in QSGW. |
| `<run>/sigma_diag.dat` | always (`sigma_diag_file`) | Per-band diagonal $\Sigma$ breakdown ([format](#sigma-diag)). |
| `<run>/eqp_g0w0.dat` | dynamic one-shot | Diagonal $T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(E_{n\bk})$ ([format](#eqp-g0w0)). |
| `<run>/sigma_mnk.h5` | dynamic modes | Band-matrix $\Sigma$ tensor and assembly receipts ([format](#sigma-mnk)). |
| `<run>/qp_wfn_rotations.h5` | always | Unitary rotations $U_\bk$ and $E^{\mathrm{QP}}$ ([format](#rotations)). |
| `<run>/WFN_qp.h5` | `write_wfn_h5 = true` | Rotated BerkeleyGW wavefunction ([format](#wfn-qp)). |
| `tmp/isdf_tensors_<N>.h5` | `write_restart_tensors = true` | ISDF bundle v3 ($V_\bq$, $W_0$, head scalars, parent faces; [format](#restart)). |
| `tmp/zeta_q.h5` | `write_restart_tensors` & `write_zeta_file` | G-space $\zeta_{\bq\mu}(\bG)$ vectors ([format](#zeta)). |
| `tmp/mpa/<label>_tangential/` | tangential mode | Shared-pole model `model.h5` and JSON receipts ([format](#tangential-stores)). |
| `tmp/sigma_checkpoint_oneshot*.h5` | slow one-shot tangential | On-shell or debug-grid $\Sigma$ checkpoint reused on `restart = true`. |
| `<run>/sc_seed/sc_checkpoint.h5`, `eqp0_iter<NNNN>.dat`, `dipole_qsgw.h5` | QSGW | Anderson checkpoint, per-map QP energies, and QP velocity ([QSGW outputs](../../theory/qsgw.md#out-files)). |
| `sigma_freq_debug.dat` | `sigma_freq_debug_output = true` | Detailed per-band and head decomposition ([format](#freq-debug)). |
| `sigma_lorentz_{oneshot,iterNNNN}.h5` | 4c + `sigma_lorentz_debug_output` | On-shell CC, CT+TC, and TT matrices ([format](#bispinor)). |
| `cd_sigma_own_energy.npz`, `cd_sigma_receipt.json`, `cd_leak_ledger.csv` | `frequency_dependence = "cd"` | Contour-deformation diagonal self-energy, receipt, and pole-leak ledger. |

## eqp0.dat and eqp1.dat {: #eqp }

`eqp_bgw.write_bgw_eqp`
{: .in-code }

Plain text matching BerkeleyGW's `sigma_main.f90` layout. Numeric $\bk$-point blocks begin on **line 1**; provenance, bispinor carrier, and QSGW `#` comments are written in the **footer** after the last $\bk$-point block so BerkeleyGW parsers stop cleanly:

```text
  0.000000000  0.000000000  0.000000000       8
       1       1   -5.812330000   -6.420118000
       1       2    6.204411000    5.719882000
     ...
# Generated by LORRAX <version> at <UTC timestamp>
```

Each block header `(3f13.9, i8)` gives crystal $\bk$ and band count; each row `(2i8, 2f15.9)` gives spin (`1`), 1-based band index (`1` to $b_3 = n_{\mathrm{occ}} + n_{\mathrm{cond}}$), $E_{n\bk}$ (eV), and $E^{\mathrm{QP}}_{n\bk}$ (eV). In one-shot runs `eqp0.dat` stores $E_{n\bk} + \Delta_{n\bk}$ and `eqp1.dat` stores $E_{n\bk} + Z_{n\bk}\Delta_{n\bk}$ with exact unclipped $Z_{n\bk}$ (non-finite $Z$ or energies stop with an error unless `LORRAX_ALLOW_NONFINITE_RESULT=1`). Static treatments have $Z = 1$, so both files match; QSGW writes the converged eigenvalues to both files. When band extrapolation is on, compare the `eqp0_raw`/`eqp1_raw` columns of `sigma_diag.dat` against unextrapolated BerkeleyGW runs.

## sigma_diag.dat {: #sigma-diag }

`sigma_output.write_sigma_to_file`
{: .in-code }

Header comments followed by one `k-point <i>:` / `# kcrys` block per wedge $\bk$-point (all values in eV, 0-based `n` within the $\Sigma$ window). Columns: `sigX`/`sigC`/`sigXC` (dynamic) or `sigSX`/`sigCOH`/`sigTOT` (static), `VH` (plus `Hdir` for transverse direct fields), `Eo`, unclipped `Z` (when linearized), `sigCC`/`sigTT`/`sigCT` and `sigC_odd` (4c runs), and `sigC_raw`/`eqp0_raw`/`eqp1_raw` (unextrapolated reference when band extrapolation is active). Dynamic on-shell QSGW omits `sigC`/`sigXC` at $E_{\mathrm{DFT}}$ and lists them on `# omitted:` unless `sigma_omega_grid_debug = true`.

## eqp_g0w0.dat {: #eqp-g0w0 }

`sigma_output.write_eqp_g0w0`
{: .in-code }

Written on dynamic one-shot runs (`gn_ppm`, `hl_ppm`, `tangential`) with the same $\bk$-block layout as `sigma_diag.dat`. Each row prints `n`, `E_DFT`, and the complex diagonal `Re`/`Im` of $T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(E_{n\bk})$ in eV (diagonal elements, not eigenvalues).

## sigma_freq_debug.dat {: #freq-debug }

`gw_output.write_freq_debug`
{: .in-code }

Tab-separated diagnostic table (`sigma_freq_debug_output = true`) with per-band `E_dft`, `Edft-Ef`, `kin_ion`, `V_H`, `Hdir`, `x_bare`, head breakdown, `sig_c` (or `sex_0`/`coh_0`), `eqp0`, and `eqp1`. Dynamic on-shell QSGW skips it unless `sigma_omega_grid_debug = true`.

## gwjax.out {: #report }

Fixed-width 92-column report using decimal GB (`1e9` bytes) throughout, written by rank 0 and mirrored to rank-0 stdout (no JSON sidecar). Sections appear in order:

1. **Banner & `RESOURCES`**: MPI ranks, CPU cores, GPUs, and memory budget (`--verbose` adds mesh, JAX details, and `MATH KERNELS`).
2. **`INPUT FLAGS`, `METHOD`, `PARAMETERS`**: non-default keys grouped by TOML table, physical route summary, and effective parameters with `deck`/`default` source.
3. **`INPUT FILES`**: upfront preflight table checking every required file, size, $\bk$-grid/band extent, and WFN provenance before Stage 1.
4. **`WAVEFUNCTIONS`, `SYMMETRY`, `K POINTS`, `BAND WINDOWS`**: system summary, k-point list, and 1-based `[lo:hi]` band slices (occupied, requested valence, protected QP, $\chi^0$ sum, $\Sigma$ sum, $\zeta$ fit, semicore, and centroid count).
5. **`MEMORY PLAN`**: estimated per-stage peak, % budget, headroom, main allocation, and upfront OOM warnings with the minimum square GPU grid $P$.
6. **Numbered stages (`[i/N]`)**: timestamped `[HH:MM:SS]` milestones, file writes, and `=>` summaries (4 stages for screened one-shot; 3 stages for `hf` or QSGW, with per-map `SC map N` cards and convergence table).
7. **`RESULTS`, `TIMING`, `WARNINGS`, `OUTPUT FILES AND INPUTS`**: gap table (insulators: DFT, `eqp0`, `eqp1`, `H(QP)` or QSGW) or shift summary (metals), hierarchical wall times and device/host peaks, warning rollup, file inventory, and `COMPLETED` / `ERROR` footer.

## ISDF tensor file {: #restart }

`restart_bundle.write_restart_bundle_v3`
{: .in-code }

`tmp/isdf_tensors_<N_mu>.h5` stores the reusable ISDF tensors and static screening for restarts, downfolding, and BSE (schema `restart_format_version = 3`; v2 files remain readable):

- **Provenance & commit:** `lorrax_io_committed`, `restart_format_version` (`3`), `qp_state_source_provenance` (WFN SHA-256), `@centroids_charge_md5`, `@charge_representation`, `kgrid`, `band_window*`, `zeta_fit_windows`, `coulomb_policy`, and optional `charge_zeta_identity` / `bispinor_v_receipt`.
- **Wavefunctions & bare Coulomb:** `V_qmunu` (`[N_q, N_mu, N_mu]` + optional `V_qmunu__qirr/`), `G0_mu_nu`, `enk_full`, `psi_parent_k_rows`, `psi_parent_y` (`[N_p, N_b, n_s, N_mu]`), plus `psi_parent_y_transverse` on 4c runs. Schema v3 drops the duplicate `*_mun` arrays on disk and transposes on-device.
- **Static screening & head:** `W0_qmunu` (filled after screening; stays placeholder under `hf`), `vhead`, `whead`, `S_cart_head`, `W0_lr/` (long-range channels for BSE densification), optional `W0_ladder_qmunu`/`whead_ladder` (ladder COHSEX/GN-PPM), and `tangential_member`.

Under `restart = true`, $V_\bq$ is reused while $W_0$ and head scalars refresh in place. With `screening = "bse_ladder"`, `W0_qmunu` stores the RPA $W(0)$ rung while the file attribute `gw_screening_diagrams` records the ladder diagrams used for $\Sigma$.

## zeta_q.h5 {: #zeta }

`isdf_fitting.fit_zeta_to_h5`
{: .in-code }

`tmp/zeta_q.h5` stores `zeta_q_G` (`complex128[N_q, N_mu, ngkmax]`) on $|\bq+\bG|^2 \le$ `zeta_cutoff`, along with `mf_header/`, `isdf_header/` (centroids, `gvec_components`, `ngk`, `zeta_is_done`, `fit_provenance`), and `lorrax_io_committed`. It is written when both `write_restart_tensors` and `[expert] write_zeta_file` are `true` (if `write_zeta_file = false`, bare long-range channels stay in host memory during Stage 1 so `W0_lr/` is still written into `tmp/isdf_tensors_<N>.h5`, while `restart`, `exciton_bands`, and BGW exports require `tmp/zeta_q.h5`). Because the filename does not include $N_\mu$, two runs with different centroid counts cannot share one directory.

## Tangential stores {: #tangential-stores }

`tangential_store.write_tangential_model`
{: .in-code }

Tangential runs write `tmp/mpa/<label>_tangential/` (`<label>` = `oneshot` or `sc_<NNNN>`) containing `model.h5` (schema `lorrax.tangential.v1`) and JSON receipts (`bank_receipt.json`, `moments_receipt.json`, `head_receipt.json`, `construction_receipt.json`). `model.h5` stores `factor` $= \sqrt{2\Omega_{j\bq}}\,b_{j\bq}(\mu)$ (`complex128[N_q, N_mu, c, K_max]`), `poles2_ry2` $= \Omega_{j\bq}^2$, active pole counts `K`, symmetry unfold tables (`qirr/`, `operations/`), `header_json`, and commit flags. Setting `write_poles = true` exports `tmp/mpa/<label>_poles.h5`; `write_w = true` dumps the debug response bank `tmp/mpa/<label>_w.h5` (not needed by any downstream consumer).

## sigma_mnk.h5 {: #sigma-mnk }

`sigma_output.write_sigma_omega_h5`
{: .in-code }

Written by dynamic modes (`gn_ppm`, `hl_ppm`, `tangential`) in eV on the symmetry-star wedge (with `irr_idx_k`, `sym_idx_k`, `kpoints_stored_crys`, and `kpoints_full_crys`—match rows by crystal $\bk$, not WFN index):

- **On-shell layout (default):** `sigma_total_kij_ev` and `sigma_c_kij_ev` (`[2, N_s, N_b, N_b]`, slots 0/1 = $\Sigma_{mn}(E_m), \Sigma_{mn}(E_n)$), `sigma_sx_kij_ev`, `hartree_kij_ev`, `onshell_*_rel_ev`, `sigma_c_onshell_dsigma_kn` ($\partial_\omega\Sigma^c_{nn}$), optional band-extrapolation arrays, one-shot `eqp_assembly_*` receipts, and `sigma_xc_qsgw_kij_ev` (when `write_qsgw_datasets = true`).
- **Debug grid (`sigma_omega_grid_debug = true`):** replaces on-shell arrays with `omega_ev` and full `[N_omega, N_s, N_b, N_b]` cubes.

QSGW writes `sigma_mnk.h5` once after convergence in the converged QP basis (`sigma_eval_provenance = self_consistent_qp`).

## qp_wfn_rotations.h5 {: #rotations }

`qp_wfn.write_qp_rotations_h5`
{: .in-code }

Stores unitary rotations `U_mnk` (`complex128[N_k, N_b, N_b]`, $U_{kmn} = \langle m\,\mathrm{DFT} \mid n\,\mathrm{QP}\rangle$), `E_qp_nk_rydberg` / `E_qp_nk_hartree`, `band_range` (`[b0, b3)`), k-point maps, source-WFN SHA-256 (`@source_wfn_fingerprint`), and QSGW occupation/policy metadata. `N_k` is the full BZ on one-shot runs or the wedge under `qp_rotations_k_storage = ibz` / `auto` when exact round-trip holds. QSGW also writes `sc_seed/qp_wfn_rotations.h5` after each intermediate map.

## WFN_qp.h5 {: #wfn-qp }

`qp_wfn.write_qp_wfn_h5`
{: .in-code }

BerkeleyGW-format wavefunction on the source WFN's $\bk$-set and G-vectors, with active bands $[b_0, b_3)$ rotated by $U_\bk$ and updated `mf_header/kpoints/el` (plus fixed-$N$ smeared occupations in metallic QSGW). Root attributes (`@qp_wfn_scheme = lorrax-qp-wfn-v1`, band range, source metadata) prevent downstream consumers from applying a second QP correction. One-shot runs on a symmetry-reduced WFN skip `WFN_qp.h5` with a message because one-shot $\Sigma$ is assembled on the full zone; QSGW writes it on the WFN wedge.

## Bispinor files {: #bispinor }

Four-component (`relativity = "4c"`) runs add `tmp/zeta_q_mu{1,2,3}.h5` (`density = current`, $N_T$ rows), transverse faces in `tmp/isdf_tensors_<N>.h5`, and `tmp/v_q_bispinor.h5` (`V_qmunu_CC`, unique symmetric `V_qmunu_TT_<ij>` tiles, `photon_g0_vectors_<0..3>`, unfold tables, and `v_qmunu_generation_receipt`). With `sigma_lorentz_debug_output = true`, one-shot runs write `<run>/sigma_lorentz_oneshot.h5` and QSGW writes `<run>/sigma_lorentz_iter<NNNN>.h5` containing the on-shell CC, CT+TC, and TT matrices. QSGW continuation files (`eqp0_iter<NNNN>.dat`, `sc_seed/`, `sc_checkpoint.h5`, `dipole_qsgw.h5`) are documented in [Terminal files](../../theory/qsgw.md#out-files).
