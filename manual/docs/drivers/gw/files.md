---
driver: gw
page: files
---

# Files

`lorrax gw` (`gw.gw_jax`) Formats and path rules for every file the GW driver reads and writes.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="files"></div>

## Inputs {: #inputs }

Here `<run>` denotes the directory containing the `-i` input file (auto-discovering `./lorrax.in` under `lorrax gw`), and `tmp/` is always `<run>/tmp`. If `<run>` is on CFS or DVS, symlink `tmp` to a striped directory on `$PSCRATCH`.

| File | `lorrax.in` key | Produced by | Role |
|---|---|---|---|
| `lorrax.in` | `-i` (CLI, default `./lorrax.in`) | user | Unified input deck (TOML syntax; `lorrax.toml` and legacy `[cohsex]` INI also parse). |
| `WFN.h5` | `[system] wfn_file` | [`lorrax qe2wfn`](../../utilities/qe2wfn.md), `pw2bgw`, or [nscf](../nscf/index.md) | BerkeleyGW wavefunction whose SHA-256 fingerprint is recorded in restart and rotation files. |
| `interp_points.dat` | `[gw] interp_points_file` (auto-discovered) | [`lorrax interp-points`](../../utilities/centroids.md) or GW `do_preprocessing` | $N_\mu$ ISDF points whose content hash is verified on restart; legacy `centroids_frac_<N>.txt` files still auto-discover. |
| `interp_points_current.dat` | `[gw] interp_points_file_current` (auto-discovered) | [`lorrax interp-points`](../../utilities/centroids.md) or GW `do_preprocessing` | Transverse-current interpolation points for `relativity = "4c"` only (legacy `centroids_frac_<N>_current.txt` also read). |
| `onebody.h5` | `[gw] onebody_file` (auto-discovered) | [`lorrax onebody`](../../utilities/kin-ion.md) or GW `do_preprocessing` | Single-pass container holding `/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall`. Legacy standalone `kin_ion.h5`, `dipole.h5`, `parallel_transport.h5`, and `static_gauge_hall.h5` are still auto-read (and overridable in `[expert]`). |
| `<dense_dipole.h5>` | `[gw] head_correction = "<path>.h5"` | [`lorrax onebody`](../../utilities/dipole.md) / `lorrax dipole` | Optional dense-$\bk$ velocity file for scalar insulator DFT heads (`head_dense_file`). |
| `hubbard_input`, `occup.txt` | `[gw] hubbard_input`, `hubbard_occupations` | QE DFT+U | Required when `WFN.h5` binds a DFT+U QE XML schema. |
| `sigma_mnk.h5` (`/qp_rotations`) | `[gw] sc.initial_qp_rotations_file` | earlier GW run | Seeds QSGW; a matching `sc_checkpoint.h5` in the same directory resumes Anderson history (legacy standalone `qp_wfn_rotations.h5` also read). |
| `tmp/interactions.h5` | `[gw] restart = "auto" \| "do_preprocessing" \| true` | earlier GW run | Reusable [ISDF interaction bundle](#restart) (legacy `tmp/isdf_tensors_<N>.h5` also read), paired with `tmp/v_bispinor.h5` on 4c runs. |
| `tmp/zeta.h5` | `[gw] write_zeta = true` | earlier GW run | Optional reciprocal-space $\zeta$ cache (legacy `tmp/zeta_q.h5` also read); skipped by default ([Caches](dependencies.md#caches)). |
| `eps0mat.h5`, `vcoul`, `cd_chi0_rules.pkl` | `[expert]` keys | BGW / `gw.cd.chi0_rules` | Optional comparison or contour-deformation inputs. |

Relative paths in deck keys resolve against `<run>`, except `mc_average_placement_vcoul`, `cd_chi0_rules_file`, `sigma_freq_debug_file`, and `sc_dump_dir`, which resolve against the process working directory.

## Outputs at a glance {: #outputs }

Text outputs are written on the WFN irreducible wedge, with one block per WFN $\bk$-point.

| File | Written when | Contents |
|---|---|---|
| `<run>/gw.out` | always (`[expert] report_file`) | 92-column production report ([format](#report)), mirrored to rank-0 stdout. |
| `<run>/eqp0.dat`, `<run>/eqp1.dat` | always | BerkeleyGW-format QP energies ([format](#eqp)); identical in QSGW. |
| `<run>/sigma_diag.dat` | always (`sigma_diag_file`) | Per-band diagonal $\Sigma$ breakdown ([format](#sigma-diag)). |
| `<run>/eqp_g0w0.dat` | dynamic one-shot | Diagonal $T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(E_{n\bk})$ ([format](#eqp-g0w0)). |
| `<run>/sigma_mnk.h5` | always | Embedded `/qp_rotations` ($U_\bk$, $E^{\mathrm{QP}}$) on all modes, plus band-matrix $\Sigma$ tensors and receipts on dynamic modes ([format](#sigma-mnk)). No standalone `qp_wfn_rotations.h5` is written. |
| `<run>/WFN_qp.h5` | `[gw] write_wfn = true` | Rotated BerkeleyGW wavefunction ([format](#wfn-qp)). |
| `tmp/interactions.h5` | `[expert] write_restart_tensors = true` | ISDF bundle with $V_\bq$, optional split `V_qmunu_scr`, $W_0$, head scalars, `W0_lr/`, `W0_lr_bare/`, embedded 2D-slab `zeta_vq_lr` + fit metadata, and parent faces ([format](#restart)). |
| `tmp/zeta.h5` | `write_restart_tensors` and `[gw] write_zeta = true` | Reciprocal-space $\zeta_{\bq\mu}(\bG)$ vectors; **off by default** (`write_zeta = false`), needed only for BerkeleyGW `epsmat`/`bsemat` exports ([format](#zeta)). |
| `tmp/v_bispinor.h5` | 4c + `write_restart_tensors = true` | Four-current Lorentz-sector bare Coulomb tiles ([format](#bispinor)). |
| `tmp/mpa/<label>_tangential/` | tangential mode | Shared-pole model `model.h5` and JSON receipts; optional `tmp/mpa/<label>_poles.h5` when `write_poles = true` ([format](#tangential-stores)). |
| `tmp/sigma_checkpoint_oneshot*.h5` | slow one-shot tangential | On-shell or debug-grid $\Sigma$ checkpoint reused on restart. |
| `<run>/sc_seed/sigma_mnk.h5`, `sc_checkpoint.h5`, `eqp0_iter<NNNN>.dat`, `dipole_qsgw.h5` | QSGW | Warm seed (`/qp_rotations`), Anderson checkpoint, per-map QP energies, and QP velocity ([QSGW outputs](../../theory/qsgw.md#out-files)). |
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

<span id="report"></span>**`gw.out`** is a fixed-width 92-column report using decimal GB throughout, written by rank 0 and mirrored to rank-0 stdout with no JSON sidecar. Its sections appear in order:

1. **Banner and `RESOURCES`:** MPI ranks, CPU cores, GPUs, and memory budget, with `--verbose` adding processor-mesh and math-kernel details.
2. **`INPUT FLAGS`, `METHOD`, `PARAMETERS`:** non-default keys grouped by TOML table, physical route summary, and effective parameters with their deck or default source.
3. **`INPUT FILES`, `PREPROCESSING CHECKLIST`, and `RESTART CHECKLIST`:** upfront preflight check of `WFN.h5`, interpolation points, `onebody.h5` groups, `tmp/interactions.h5`, optional `tmp/zeta.h5`, and resumable checkpoints, printing each artifact's on-disk status (`done`, `missing`, `partial`, `stale/mismatch`) and planned action (`reuse`, `resume`, `will run`, `will backfill`, `will rebuild`, `skip`) before Stage 1.
4. **`WAVEFUNCTIONS`, `SYMMETRY`, `K POINTS`, `BAND WINDOWS`:** system summary, $\bk$-point list, and 1-based `[lo:hi]` band slices for occupied states, requested valence, protected QP, $\chi^0$ and $\Sigma$ sums, $\zeta$ fit, semicore, and point count.
5. **`MEMORY PLAN`:** estimated per-stage device peak (`Est Peak`), fraction of budget, headroom, `Host Est` (per-rank host RAM peak on GPU runs, plus upfront host-RAM warnings above 85% of node RAM), dominant allocation, and upfront OOM warnings naming the minimum square GPU grid $P$.
6. **Numbered stages (`[i/N]`):** timestamped `[HH:MM:SS]` milestones, compact one-line `[minimax]` quadrature and `[head_dft]` $\bq \to 0$ head summaries (showing rule nodes/error, head source, band range, and static `eps0` or metallic `Drude` diagonal), file writes, and `=>` summaries covering four stages on screened one-shot runs, or three stages on `hf` and QSGW runs with per-map `SC map N` cards and a convergence table.
7. **`RESULTS`, `TIMING`, `WARNINGS`, `OUTPUT FILES AND INPUTS`:** gap table on insulators (DFT, `eqp0`, `eqp1`, `H(QP)` or QSGW) or shift summary on metals, hierarchical wall times with `device GB` and `host GB` memory peaks, warning rollup, file inventory, and a `COMPLETED` or `ERROR` footer.

## Quasiparticle and self-energy HDF5 files {: #sigma-mnk }

<span id="rotations"></span>**`sigma_mnk.h5`** is the unified self-energy and quasiparticle-rotation file written by every GW run on the symmetry-star wedge. Because star-wedge order can permute `WFN.h5`'s $\bk$-list on reduced meshes, match rows to WFN data by comparing `kpoints_stored_crys` modulo a reciprocal lattice vector rather than by row index.

- **Self-energy datasets (dynamic modes):** By default, the file uses the on-shell layout containing `sigma_total_kij_ev` and `sigma_c_kij_ev` (shape `[2, N_s, N_b, N_b]`, with slots 0 and 1 evaluated at $E_m$ and $E_n$), `sigma_sx_kij_ev`, `hartree_kij_ev`, the exact on-shell derivative `sigma_c_onshell_dsigma_kn`, optional band-extrapolation arrays, and `sigma_xc_qsgw_kij_ev` when `[gw] write_qsgw_datasets = true`. Enabling `sigma_omega_grid_debug = true` replaces the on-shell arrays with `omega_ev` and full `[N_omega, N_s, N_b, N_b]` cubes. QSGW writes the self-energy datasets once after convergence in the converged QP basis.
- **Embedded `/qp_rotations` group (all modes):** Stores the unitary rotations `U_mnk` ($U_{kmn} = \langle m\,\mathrm{DFT} \mid n\,\mathrm{QP}\rangle$), quasiparticle energies `E_qp_nk_rydberg` and `E_qp_nk_hartree`, the 0-based `band_range` $[b_0, b_3)$, $\bk$-point maps, the source-WFN SHA-256 fingerprint, and QSGW occupation metadata. No standalone `qp_wfn_rotations.h5` file is written, though downstream readers and QSGW seeds still read legacy `qp_wfn_rotations.h5` files transparently. Storage automatically picks the wedge when exact unfolding holds (overridable via [`LORRAX_QP_ROTATIONS_K_STORAGE`](../../using/environment.md#memory)). During QSGW, intermediate maps write `sc_seed/sigma_mnk.h5` (`/qp_rotations`) alongside `sc_seed/sc_checkpoint.h5`.

<span id="wfn-qp"></span>**`WFN_qp.h5`** is an opt-in BerkeleyGW-format wavefunction (`[gw] write_wfn = true`, default `false`, or generated offline with `lorrax rotate-wfn`) on the source WFN's $\bk$-set and G-vectors, with active bands $[b_0, b_3)$ rotated by $U_\bk$ and `mf_header/kpoints/el` updated to $E^{\mathrm{QP}}$ (along with fixed-$N$ smeared occupations in metallic QSGW). Root metadata records the QP-WFN scheme, active band range, and source details so downstream readers block applying a second QP correction on top.

## Restart, screening, and bispinor caches {: #restart }

**`tmp/interactions.h5`** is the single reusable ISDF interaction bundle (legacy `tmp/isdf_tensors_<N_mu>.h5` files remain readable) shared by GW restarts, downfolding, BSE, and `lorrax exciton-bands`. It stores a single orientation of the parent-$\bk$ wavefunctions `psi_parent_y` (transposed on device rather than duplicated on disk), `V_qmunu`, optional `V_qmunu_scr` when `[gw] screened_coulomb_cutoff` is set below `bare_coulomb_cutoff`, static screening `W0_qmunu`, head scalars (`vhead`, `whead`, `S_cart_head`, `G0_mu_nu`), long-range channels `W0_lr/` and `W0_lr_bare/`, embedded 2D-slab low-$\bG$ shells `zeta_vq_lr` and lightweight fit metadata (`r_mu_fft_idx`, `zeta_fit_provenance`) so `kgrid_fine` BSE and all `lorrax exciton-bands` modes work without `tmp/zeta.h5`, and full provenance (WFN SHA-256, point hashes, band windows, and Coulomb cutoffs). On restart, $V_\bq$, `W0_lr_bare/`, and `zeta_vq_lr` are reused while `W0_qmunu` and the head scalars refresh in place as needed. Under `hf`, `W0_qmunu` remains an unready placeholder. With `screening = "bse_ladder"`, `W0_qmunu` keeps the RPA $W(0)$ rung while file provenance records that ladder diagrams were used for $\Sigma$ (static COHSEX and GN-PPM also store `W0_ladder_qmunu` and `whead_ladder`).

<span id="zeta"></span>**`tmp/zeta.h5`** stores the reciprocal-space interpolation vectors `zeta_q_G` on $|\bq+\bG|^2 \le$ `zeta_cutoff` together with wavefunction headers, point coordinates, and fit provenance (legacy `tmp/zeta_q.h5` remains readable). By default **`[gw] write_zeta = false`**, so `tmp/zeta.h5` is skipped—saving roughly 0.4–5 TB of scratch space on large grids—while GW restarts, BSE (including `kgrid_fine`), `lorrax exciton-bands` (`ongrid`, `refit`, and `interp`), `lorrax downfold`, and TD-aGW all run directly from `tmp/interactions.h5`. Enable `write_zeta = true` only when exporting plane-wave matrices to BerkeleyGW (`lorrax epsmat` or `lorrax bsemat`). If a finished GW run skipped it, backfill `tmp/zeta.h5` cheaply in the same directory without recomputing $\chi^0$ or touching `W0_qmunu` by setting `restart = true`, `write_zeta = true`, and `frequency_dependence = "hf"` ([BerkeleyGW export](../berkeleygw-export.md)).

<span id="tangential-stores"></span>**`tmp/mpa/<label>_tangential/`** (where `<label>` is `oneshot` or `sc_iter<NNNN>`) holds the tangential screening model `model.h5` and JSON provenance receipts. Inside `model.h5`, `factor` stores $\sqrt{2\Omega_{j\bq}}\,b_{j\bq}(\mu)$, `poles2_ry2` stores $\Omega_{j\bq}^2$, and `K` gives the active pole count per irreducible $\bq$, alongside symmetry unfold tables. Setting `[gw] write_poles = true` exports `tmp/mpa/<label>_poles.h5`, and `[expert] write_w = true` dumps the debug response bank `tmp/mpa/<label>_w.h5`, which no downstream consumer reads.

<span id="bispinor"></span>**Bispinor and QSGW continuation files** extend this layout on four-component and self-consistent runs. Four-component (`relativity = "4c"`) runs add transverse wavefunction faces in `tmp/interactions.h5`, the Lorentz-sector bare interaction `tmp/v_bispinor.h5` (legacy `tmp/v_q_bispinor.h5`), and—only when `write_zeta = true`—current-channel fits `tmp/zeta_mu{1,2,3}.h5`. With `sigma_lorentz_debug_output = true`, one-shot runs write `<run>/sigma_lorentz_oneshot.h5` and QSGW writes `<run>/sigma_lorentz_iter<NNNN>.h5` containing the on-shell CC, CT+TC, and TT matrices. QSGW continuation files (`eqp0_iter<NNNN>.dat`, `sc_seed/`, `sc_checkpoint.h5`, and `dipole_qsgw.h5`) are documented on [Terminal files](../../theory/qsgw.md#out-files).
