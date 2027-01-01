# Driver reference

LORRAX has six core drivers behind a unified `lorrax <subcommand>` CLI (`cli`):
GW preprocessing runs either in one pass (`psp.get_onebody_mtxels`, producing
`onebody.h5`) or as two standalone modules (`psp.get_dipole_mtxels` and
`gw.kin_ion_io`). In chain order:

| stage | module | produces |
|---|---|---|
| ISDF points | `centroid.kmeans_cli` | `centroids_frac_<N>.txt` |
| unified one-body preprocessing | `psp.get_onebody_mtxels` | `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`, optional `/hall`) |
| velocity operator (standalone) | `psp.get_dipole_mtxels` | `dipole.h5` |
| one-body Hamiltonian (standalone) | `gw.kin_ion_io` | `kin_ion.h5` |
| GW | `gw.gw_jax` | `eqp0.dat`, `eqp1.dat`, `qp_wfn_rotations.h5`, the restart bundle |
| band interpolation | `bandstructure.htransform` | `bandstructure.dat` ([how-to](how-to/htransform-and-exciton-bands.md)) |
| optical BSE | `bse.bse_jax` | exciton energies, `eigenvectors.h5` |
| exciton dispersion | `bse.exciton_bands` | `E_S(Q)` table and plot |

[`gw.downfold_cli`](#downfold-gwdownfold_cli) sits beside the chain: it
compresses a finished GW restart for the two BSE drivers.
[`tdagw.tdgw_jax`](#td-agw-tdagwtdgw_jax) also sits beside it: it propagates
real-time TD-aGW on the header of a TDGW run.
[`tdagw.kernel_export` and `tdagw.tdgw_bridge`](#tdgw-kernel-and-bridge-tdagwkernel_export-tdagwtdgw_bridge)
sit beside it too: they hand the BSE interaction to TDGW's real-time propagation.
[`gw.epsmat_cli`](#epsmat-gwepsmat_cli) also sits beside it: it converts a
finished bundle's static W to and from BerkeleyGW's ε⁻¹ files.
So does [`bse.bsemat_cli`](#bsemat-bsebsemat_cli): it writes a
finished bundle's static W as BerkeleyGW 4.0's `bsemat.h5`.

Every driver brings up the runtime with one module-top call,
`runtime.initialize_communicator_stack` (mesh, communicators, startup report).
`gw_jax`, `kin_ion_io`, `kmeans_cli`, `downfold_cli`, `tdgw_jax`, `epsmat_cli` and
`bsemat_cli` answer `--help` and bad arguments before that call
(`runtime.cli_seam`). Launch geometry is owned by
the machine pages ([Perlmutter](environment/machines/perlmutter.md),
[Frontera](environment/machines/frontera.md)); every deck key is in the
[input reference](input_reference.md). The tables below list only the keys
and flags that change what a driver computes.

## centroids — `centroid.kmeans_cli`

Selects the $N_\mu$ real-space interpolation points $r_\mu$ of the ISDF
factorization $\psi^*_m(r)\psi_n(r) \approx \sum_\mu \zeta_\mu(r)\,
\psi^*_m(r_\mu)\psi_n(r_\mu)$ ([theory](theory/physics.md)). Weighted k-means
runs on the real-space FFT grid with the mass

$$w(r) = \Big[\sum_k w_k \sum_{m\in L,\,n\in R} |\psi^\dagger_{mk}(r)\psi_{nk}(r)|^2\Big]^{P},$$

$P$ = `--weight-power` (5/6: Lloyd's point density goes as $w^{3/5}$, so the
points follow the feature norm), unit band weights over the left/right fit
windows $L, R$ (occupations do not enter), for
$\lceil N_\mu \cdot \text{oversample}\rceil$ candidates. Orbit-blocked QRCP on
a Khatri–Rao Gaussian sketch of the $q = 0$ pair matrix over the same windows
then prunes the pool to $N_\mu$
([centroid selection](theory/centroid-selection.md#sketched-prune)). In
`current` mode the sketch stacks the three Dirac-current components, one
Gaussian draw each. With orbit mode the candidates are closed under the
decorated atoms' spatial Seitz group (improper and nonsymmorphic operations
included) and pruning admits only whole orbits that fit the budget. Numerical
flatness of the pool is reported, not refused, because an over-complete
interpolation set can be accurate; a point budget below every orbit and invalid
pivots refuse ([rank policy](architecture/rank_truncation_policy.md)). The header's `pool
rank=` line names the stop: `pool spent` (no unpicked candidate's residual
is above the floor, so the count is the pool's rank, a lower bound on the
pair-set rank) or `point budget` (the pool still held directions; the rank is
not measured and kmeans warns `CentroidRankNotEstablished`). For the charge channel, `centroid.count_rule` computes the target point count
`n_centroids = auto` for `[interp_points]` / `[gw]` `eqp_tolerance` / `--tolerance`
(default `5.0`, continuous float in `1.0`–`10.0` meV bare-exchange RMS; values
outside `[1.0, 10.0]` are rejected)
from the local Thomas–Fermi phase-space floor (`phase_space_floor`, falling
back to the band-count floor when window densities are absent), and under
`--refine auto|coulomb`, the selector writes that predicted count and ranks
multi-start seeds by the near-gap bare-exchange estimate
`refine_stage.exchange_score` rather than growing $N_\mu$ on $J_v$
([Coulomb refinement](architecture/coulomb_refinement.md#physics)).

Reads the deck's `wfn_file` (`-i`; relative to the deck), else `WFN.h5` in the
working directory. Writes `centroids_frac_<n>[<suffix>].txt`
(fractional coordinates, with a provenance header) and `kmeans[<suffix>].out`.
The GW deck names the table with `centroids_file`, and the current-channel table
with `centroids_file_current`. The GW run guards reuse by the table's content
hash, so regenerating centroids invalidates its ζ and restart tensors.
A table may instead hold rows of a finer lattice: its header ends with
`# centroid lattice: M1 M2 M3` and every row is `n1/M1 n2/M2 n3/M3`
(`file_io.centroids.write_centroid_file`). `lorrax gw` runs on such a table
for the charge set of a scalar or spinor deck, and so do the drivers after it:
the BSE (its restart reader, static-W rebuild and `kgrid_fine`), htransform,
exciton bands, `lorrax bsemat`, the downfold and `lorrax doctor`. A bispinor deck
and TD-GW refuse it (`GATE centroid_lattice_unported`).

Invoke: `python3 -m centroid.kmeans_cli [n_centroids] -i deck.in [--density-mode current]`.
The projector sweep partitions IBZ parents across ranks, so useful parallelism
is capped by the parent count; the full-grid projector carriers are priced and
refused before loading if they do not fit.

| flag | default | meaning |
|---|---|---|
| `n_centroids` (positional) | `auto` | target centroid count after pruning (`auto` uses `centroid.count_rule` for `--tolerance`; integer pins the count) |
| `--oversample` | 3 | k-means candidate factor; 1.0 disables pruning |
| `-i` / `--input` | unset | GW deck; left window = occupied + its `ncond`, right window = every WFN band; without `-i` the left window widens to every band and says so |
| `--fit-window L0:L1,R0:R1` | unset | explicit left/right windows for candidates and pruning, in place of the deck's |
| `--density-mode` | `scalar` | `scalar` charge Gram; `current` transverse three-current Gram (needs the symmetries; suffix `_current`) |
| `--no-symmetries` | off | literal points; by default the set is closed under the atom group whenever it has more than one operation |
| `--weight-power P` | 5/6 | k-means mass $= (\operatorname{diag} K_{q=0})^P$ |
| `--sketch-rows` | 0 (auto) | sketch rows $r' \ge N_\mu$; auto $N_\mu + \max(64, \lceil 0.1 N_\mu\rceil)$ |
| `--sketch-block` | 0 (auto) | orbits per select block; auto $\max(1, \lfloor m_b / \lvert O\rvert_{\max}\rfloor)$, $m_b \le 1024$ columns and one fixed tile of $r'$ rows |
| `--sketch-gamma` | 0.7 | in-block acceptance cut $\gamma$, $0 < \gamma \le 1$ |
| `--seed` | 0 | k-means start and the sketch (and the probes of `--refine`) |
| `--out-suffix` | `''` / `_current` | table and report suffix |
| `--tolerance` | `5.0` | target bare-exchange RMS error in meV (`[1.0, 10.0]`, continuous float; values outside are rejected; deck key `[interp_points]` / `[gw]` `eqp_tolerance`) for `n_centroids auto` and multi-start seed ranking (`refine_stage.exchange_score`) |
| `--start` | `auto` | initial point generator: `auto` (`density` on 3-D bulk with Coulomb refinement; unpruned full-window `pool` on `sys_dim < 3` vacuum cells when fit window has unoccupied bands; else `pool`), `density`, or `pool` |
| `--starts` | `0` (`auto`) | number of seeds to try (`0` = auto: stop once `--tolerance` is met, capped at 10 when `< 12` orbits else 3) |
| `--refine` | `auto` | `auto`: refine when `refine_policy` allows, else fall back to `none`; `coulomb`: require Coulomb refinement (refuse if ineligible); `none`: skip refinement |
| `--refine-step` | `face` | `face`: Gen-2 2-D sharded 1-$q$ face step ([refine face step](architecture/coulomb_refinement.md#refine-face)); `kernel`: compact single-program step |
| `--refine-iterations N` | `200` | cap on L-BFGS-B iterates of Coulomb refinement |
| `--refine-probes P` | `auto` | Coulomb probes per $q$: `auto` uses 4 descent + 8 validation probes on `face`, and `max(8, min(16, ceil(64 / n_q)))` on `kernel` (1 deterministic on largest $v_q(G)$ + random) |
| `--refine-sketch` | unset (`auto`) | expert `L,O,V` band-sketch override for `face` (`auto`: `K,K,2K` with `K >= 32` multiple of 16, floor `1.5` pairs/point) |
| `--refine-face-route` | `auto` | `auto` \| `owners` \| `mesh` execution route for `--refine-step face` |
| `--refine-stop-at` | `0.0` | experimental early-stop factor × `--tolerance` on `face` (checked every 5th accepted iterate; `0.0` disables) |
| `--semicore-bands` | unset | display-only semicore band count for the by-hand count-rule table in `kmeans.out` |

`--refine auto` (default when eligible) or `--refine coulomb` adds the
Coulomb-refinement stage ([Coulomb refinement](architecture/coulomb_refinement.md),
[refine face step](architecture/coulomb_refinement.md#refine-face)). It moves one representative
per orbit inside its site-symmetry subspace downhill in
$J = \tfrac12(J_v + J_x)$, the Coulomb-weighted residual of the ISDF fit of
the pair densities of the same windows ($J_x$ on the pairs whose right band
is occupied), estimated with probes of covariance $v_q(G)$ on one $q$ per
star. $v_q(G)$ is the GW run's own bare kernel, taken from the deck (`-i`
is required): `sys_dim` (3 bulk, 2 the slab truncation), `bare_coulomb_cutoff`,
`mc_average_vcoul_body`, `vhead`. Every trial position is a row of the fine
invariant lattice and the images are regenerated by exact integer
arithmetic, so the table stays closed under the crystal's symmetries and
degeneracies stay exact; it is written with the `centroid lattice:` line and
one more header line, `refine: coulomb J <start> -> <end>, ...`. Descent
stops when $J$ fell by less than 3 % over 5 iterates; that is all
"converged" claims (the landscape has several minima). Refusals:
`GATE refine_coulomb_settings` (no deck, `sys_dim` 0, `use_bgw_vcoul`,
`mc_average_placement` other than `off`), `GATE refine_wfn_kgrid` (the WFN is not the full uniform $k$ grid),
`GATE refine_occupations` (a metal or smeared occupations),
`GATE refine_density_mode` (`--density-mode current`),
`GATE centroid_orbit_closure` (the set or its result is not closed),
`GATE refine_point_count` (two orbits met or an orbit shrank), and
`GATE refine_not_converged` (the cap was reached first; no file is written).
A ζ file fitted on another point set refuses in `lorrax gw`
(`GATE isdf_centroid_lattice`).

Both windows must start at band 0 and hold every occupied band; a window that
drops one refuses (`CentroidWindowDropsOccupiedError`), here and when `gw_jax`
reads the table's header. A header whose left window stops below the Σ
conduction window (a table selected before the deck's `ncond` set the left
window) only warns.

## dipole — `psp.get_dipole_mtxels`

Computes the velocity matrix elements
$\langle mk|\hat v_a|nk\rangle = \langle mk|2(k+G)_a + \partial V_\mathrm{NL}/\partial k_a|nk\rangle = \langle mk|i[H, r_a]|nk\rangle$
(Ry atomic units) for every full-BZ $k$ and Cartesian $a$, with the nonlocal
term from the analytic $k$-derivative of the projectors. Consumed by
`gw.head_correction` for the $q\to0$ head $S(\omega)$ of Σ and by the BSE. The
operator, the links and the artifact are owned by
[the velocity operator](theory/qp-velocity.md).

Reads the deck (`wfn_file`, `nval`, `ncond`, `number_bands`, `bispinor`) and the
`*.upf` files (deck directory, then `../qe/scf`, `../qe/nscf`). Writes
`dipole.h5` (`file_io.dipole`): `dipole_cart` `(3, nk, nb_rows, nb)` (square
`nb_rows = nb` by default, or rectangular `nb_rows = N` with
`--dipole-band-rows N`, stamped as root attribute `dipole_band_rows` =
`DIPOLE_BAND_ROWS_ATTR`), `band_energies` `(nk, nb)` (readers derive $E_b - E_{b'}$), and root provenance attributes (`prov_wfn_sha256` and its
fingerprint scheme, `prov_{nval,ncond,nband,nb_written,wfn_file}`, the
representation, V_NL and $q\to0$-operator schemes) and `format_version` (2).
Every reader refuses a file without format version 2 (`GATE
dipole_format_version`), and `check_dipole_provenance` refuses a file whose
WFN, band extent, representation or V_NL inclusion does not match the run, or
whose operator scheme is unstamped; the fix is to rerun this driver. The sweep shards bands over the mesh and SlabIO writes the
velocity from those shards; no rank gathers the table.

Invoke: `python3 -m psp.get_dipole_mtxels -i deck.in [--out dipole.h5]`.

| flag | default | meaning |
|---|---|---|
| `--vnl-mode` | `analytic` | nonlocal velocity by analytic $dZ/dK$, or `numeric` finite differences (`--vnl-h`, `--vnl-h-rel`, `--vnl-num-scheme naive\|richardson`) |
| `--skip-vnl` | off | write $\hat p$ only (BerkeleyGW `use_momentum`) |
| `--pseudo-dir` | deck directory | where the `*.upf` live |
| `--with-finite-q` / `--iq-list` | off / all | also write the `finite_q/` group (`rho_cvkq`, symmetrized `v_cvkq`, `kminq_idx`); its conduction axis is sized by the producer's `ncond` |
| `--parallel-transport-out` | `parallel_transport.h5` beside `--out` | the Berry curvature and velocity artifact for the QSGW commutator $[\mathbf{A}_{\mathbf{k}}, \Sigma_{\mathbf{k}}]$ read by `sc_head_update` ([its schema](theory/qp-velocity.md#9-the-artifact-parallel_transporth5)). `--no-parallel-transport` skips it; `--parallel-transport-velocity-only` writes only the velocity stage |
| `--dipole-band-rows` | `0` (square `nb × nb`) | write only the leading `N` band rows to `dipole_cart` `(3, nk, N, nb)` and stamp `dipole_band_rows = N` (`DIPOLE_BAND_ROWS_ATTR`); sufficient for one-shot GW DFT heads (`N >= n_occ_hi`, avoiding `O(nb^2)` disk/HBM on 10k–20k-band decks) and automatically caps default parallel transport unless `--parallel-transport-bands` is given. Consumers requiring rows past `N` (e.g. full-square QP-rotated BSE or self-consistent heads) refuse with a clear hint to increase or omit `--dipole-band-rows` |
| `--parallel-transport-bands` | `0`: min(WFN bands, ⌈1.25 × deck bands⌉) | outer band set of the links ([why](theory/qp-velocity.md#4-links-and-the-covariant-derivative)) |
| `--parallel-transport-validation-rtol`, `--parallel-transport-rcond` | 5e-3, 1e-10 | the link-error warning threshold and the polar-factor cutoff ([link error](theory/qp-velocity.md#6-the-link-error-and-what-it-means)) |

## kin-ion — `gw.kin_ion_io`

Writes $\langle mk|T + V_\mathrm{loc} + V_\mathrm{NL}|nk\rangle$ to `kin_ion.h5`.
Hartree is not in it: GW builds $V_H$ live ([theory](theory/hartree.md)). The
operator commutes with the space group and time reversal, so it is computed on
the orbit parents and unfolded through the symmetry service.

Invoke: `python3 -m gw.kin_ion_io -i deck.in [-o kin_ion.h5]`. The deck
owns the system, band window and spinor settings; `WFN.h5` and the
pseudopotentials are stamped as provenance, and a GW run refuses a file whose
k storage, spinor representation, system dimension, band extent, WFN, input or
pseudopotential stamp differs from its own. The sweep shards bands over the
mesh and `file_io.kin_ion.write_kin_ion` writes the star-wedge slab from those
shards through SlabIO; no rank gathers it. The file covers exactly the bands
GW reads, `[0, nelec + ncond)` (`number_bands_protected` resolved as GW
resolves it); a `WFN.h5` with fewer bands refuses.

| key / flag | default | meaning |
|---|---|---|
| `--sys_dim` | the deck's | may only confirm the deck; a contradiction refuses |
| `--pseudo_dir` | deck directory, then `../qe/{scf,nscf}` | `*.upf` location |
| `kin_ion_file` (deck) | `kin_ion.h5` | the file GW reads |

A launcher that starts P tasks while `jax.distributed` joins a world of one
refuses, because every rank would compute and write the whole file.

## gw — `gw.gw_jax`

Computes quasiparticle energies from the ISDF-compressed GW self-energy. The
stages, in `main()` order:

1. ζ fit and bare Coulomb: $\zeta_{q\mu}(r)$ by least squares from the
   pair-density Gram, then $V_{q,\mu\nu}$ in G-space
   ([ISDF and $V_q$](theory/isdf-zeta-vq.md), [μ-batch & face-ψ ζ fit](architecture/zeta_fit_mubatch.md)).
2. Screening: $\chi_0$ on a minimax imaginary-time grid built on G's spectral
   range, then the per-$q$ Dyson solve $W = (1 - V\chi_0)^{-1} V$ at the
   frequencies the Σ scheme requests ([minimax quadrature](theory/minimax-quadrature.md)).
3. Self-energy: $\Sigma_x \oplus \Sigma_c$ in the ansatz the deck selects,
   with the $q\to0$ head carried as a scalar channel through every stage
   ([Σ(ω) quadrature](theory/sigma-quadrature-problem.md),
   [tangential W](theory/tangential-w-model.md),
   [metals](theory/metallic-mpa-screening.md)).
4. QP extraction per `qp_solver`, then $\mathrm{eigh}(T + V_\mathrm{ion} + V_H + \Sigma)$.

G(τ) is never materialized; it exists only as $\psi\psi^*$ phases inside the
χ₀ and Σ kernels.

**Inputs.** The deck, `WFN.h5`, `centroids_file`, `kin_ion.h5`, `dipole.h5`
(for the head); on bispinor runs also `centroids_file_current`.

**Outputs.** Formats, columns, units and band conventions of every file:
[outputs](how-to/berkeleygw-users.md#outputs).

| file | content |
|---|---|
| `eqp0.dat`, `eqp1.dat` | BerkeleyGW-format QP energies on the WFN wedge; in SC runs, the converged SC spectrum |
| `sigma_diag.dat` | the Σ diagonal decomposition per k and band |
| `band_tail_indicators.dat` | with `band_tail_indicators = true` and `band_tail_moments = 5` or `band_tail_outside`: per state, the closure of the omitted internal states, half the distance of its two estimates and the outside term ([band tail](theory/band-tail.md#indicators)) |
| `eqp_g0w0.dat` | dynamic one-shot runs: $H_0 + \Sigma_{xc}(E_\mathrm{DFT})$ |
| `sigma_mnk.h5` | dynamic modes: the on-shell Σ band matrices Σ_mn(E_m), Σ_mn(E_n) and diagonals |
| `qp_wfn_rotations.h5` | the QP eigensystem $U$, $E_\mathrm{QP}$ with the source-WFN fingerprint, read by htransform, BSE and SC seeding |
| `WFN_qp.h5` | ψ rotated by U with QP energies (`write_wfn_h5`); a one-shot run on a symmetry-reduced WFN writes none |
| `rpa_forces.dat`, `gw_density_forces.dat` | forces on the atoms, with `rpa_forces` and `gw_density_file` ([how-to](how-to/forces.md#output)) |
| `tmp/zeta_q.h5` | ζ, plus `zeta_q_mu{1,2,3}.h5` on bispinor runs |
| `tmp/isdf_tensors_<N_mu>.h5` | the restart bundle with the static W0; the BSE input |
| `gwjax.out` | the run report |

`qp_wfn_rotations.h5` converts to a QP WFN through the same writer:
`python -m postprocess.rotate_wfn_to_qp WFN.h5 qp_wfn_rotations.h5`.

**Band windows** (`wavefunction_bundle.BandSlices` from `Meta.from_system`). The
Σ/QP window is $[0, n_\mathrm{elec} + n_\mathrm{cond})$. `nval` sets only the
interior edge $b_1 = n_\mathrm{elec} - n_\mathrm{val}$. The band-sum top is
`number_bands`, rounded up to the world size with zero pads.

Invoke: `python -m gw.gw_jax -i gw.in`.

| key | default | meaning |
|---|---|---|
| `number_bands` / `nval` / `ncond` | 100 / 5 / 5 | χ₀ and Σ band-sum top / interior valence edge / Σ conduction count. `number_bands_chi` and `number_bands_sigma` split the two sums |
| `compute_mode` | `auto` | Σ ansatz: `x_only` \| `cohsex` \| `gn_ppm` \| `hl_ppm` \| `tangential` \| `cd`. `auto` never selects `tangential` or `cd`. `gn_ppm` refuses metallic occupations ([input reference](input_reference.md)). Production: `compute_mode = tangential` ([production QSGW](how-to/production-qsgw.md)) |
| `qp_solver` | `auto` → `one_shot_dft` | `one_shot_dft`: full-matrix effective H with Σ at $E_\mathrm{DFT}$, Hermitian-symmetrized; `self_consistent`: the QSGW loop, Σ read at each map's own energies. No QP equation is solved; `fixed_point` is retired and refuses by name ([self-consistency](self_consistency.md)) |
| `sigma_omega_grid_debug` | false | debug: Σ_c on the whole ω grid instead of on shell (the `sigma_mnk.h5` Σ(ω) cube, the grid freq-debug table, `qp_omega0_ev`, the ±0.5 eV Z); see [on-shell Σ_c](theory/sigma-on-shell.md#grid-debug). `write_eqp2` and the `eqp2_*` keys are retired and refuse by name |
| `restart` | false | `true` reuses `tmp/isdf_tensors_<N_mu>.h5` after authentication |

*(The `linalg` deck key is retired; local vs distributed dense linear algebra
routing is chosen automatically by `distrib_la.plan.decide_route`.)*

**Reuse.** Two caches, each refusing or refitting on mismatch, never reusing
wrongly.
(1) `tmp/isdf_tensors_<N_mu>.h5` is reused under `restart = true` only when
the band window, $N_\mu$ and k-grid attributes match and the centroid content
hashes (`centroids_charge_md5`, `centroids_transverse_md5`) match: same count,
different points refuses. Its QP-state record carries the WFN fingerprint, so a
changed WFN refuses at every state join.
(2) `tmp/zeta_q.h5` is reused when `zeta_is_done` is set, the stored centroid
table equals this run's, and the `fit_provenance` JSON is byte-identical (band
ranges, pair-training domain, cutoffs, effective `zeta_rcond`, FFT
grid, cutoffs, WFN identity). Mesh and P are excluded: a fit at P=4 is reusable
at P=64. `LORRAX_FORCE_REFIT=1` forces a refit.

Operating at thousands of centroids (the distributed plan, per-rank scalings):
[dense solves on P devices](architecture/dense_linear_algebra.md#stage-plans). Environment variables:
[registry](reference/env_vars.md).

### Contour-deformation frequency integration (`compute_mode = cd`)

The one dynamic-Σ dispatch (`gw.sigma_dispatch._compute_mpa_sigma`) and the one finalizer
(`finalize_dynamic_sigma`) are shared with the pole models; only the body kernel changes.
`gw.cd.sigma.compute_sigma_c_cd_omega_grid` streams the ISDF W(z) at the CD nodes and knots, built
from the tangential bank's response-quadrature χ⁰ (`gw.cd.sigma.bank_chi0`), and accumulates Σ_c on
the file k wedge inside one `shard_map` over q; W(z) is never persisted.  Besides `sigma_mnk.h5` the
run writes `cd_sigma_own_energy.npz`, `cd_sigma_receipt.json` and `cd_leak_ledger.csv`; with
`cd_checkpoint = write | resume` also `tmp/cd_checkpoint.h5`, and under `LORRAX_CD_STOP_AFTER`
`cd_stop_receipt.json`.  The χ⁰ rules are built in the job (written to `cd_chi0_rules.pkl`) or
precomputed on a CPU node with `python -m gw.cd.chi0_rules ... --out FILE` and read through
`cd_chi0_rules_file`.  Keys: [input reference](input_reference.md#sigma); equations, owners,
memory, rules and refusals: [dev note](dev/cd_frequency_integration.md).

## downfold — `gw.downfold_cli`

Compresses a finished GW restart onto a compact BSE-window ISDF basis ($\mu_L \to \mu_S$)
using a 1-$q$ $Q_{\mathrm{ibz}}$ 2D-sharded streaming overlap transfer (`mode = overlap`,
default — fresh orbit-closed BSE-window centroids without forming $S_{LL}$; or
`mode = cur` for an orbit-closed parent subset). Preserves native $Q_{\mathrm{ibz}}$
storage, transports `W0_lr` (enabling `kgrid_fine` SR/LR densification),
covariant head wings, and optional `zeta_q.h5`, stamps the child's retained window as
`zeta_fit_windows`, writes a self-contained child centroid table, stages a ready-to-run
`bse.in` deck, and writes a 92-column `downfold.out` report (`--report-file`) with
pre-flight `MEMORY PLAN`. Invoke:
`python3 -u -m gw.downfold_cli -i downfold.in [--report-file downfold.out]`
(`--print-schema` lists every `[downfold]` key without starting JAX).
[The downfold page](downfold.md) owns the equations, the 1-$q$ $Q_{\mathrm{ibz}}$
architecture, the validation procedure, the outputs and the refusals; the `[downfold]`
keys are in the [input reference](input_reference.md#downfold-the-downfold-input-file).

## epsmat — `gw.epsmat_cli`

Writes a finished GW bundle's static W as BerkeleyGW 4.0 `eps0mat.h5` /
`epsmat.h5` (`mode = export`), or projects BerkeleyGW's files onto the
bundle's ζ and writes a copy of the bundle whose `W0_qmunu` is theirs
(`mode = project`). Invoke: `python3 -u -m gw.epsmat_cli -i epsmat.in`
(`--print-schema` lists the keys). [The theory page](theory/bgw_epsmat_export.md)
owns the equations, the outputs and the refusals; the `[epsmat]` keys are in the
[input reference](input_reference.md#epsmat-the-epsmat-input-file).
`epsmat_ecut` (Ry, default 0 = the full sphere) sets the G cutoff of the
written files; a smaller value writes the leading sub-block of the converged
ε⁻¹, not a re-inversion ([theory §3](theory/bgw_epsmat_export.md#ecut)).


## bsemat — `bse.bsemat_cli`

Writes BerkeleyGW 4.0's kernel file `bsemat.h5` (TDA, or every block with
`extended_kernel = true`) from a finished static-Dyson GW bundle. The head, wing and body at
every q come from the stored V, W and one ζ column per q, so no plane-wave pair
density is formed. Invoke:
`python3 -u -m bse.bsemat_cli -i cohsex.in --wfn-co WFN_co.h5 --bgw-eps epsmat.h5`, with kernel.x's keys `number_val_bands`, `number_cond_bands`, `extended_kernel` and `exciton_Q_shift` in the deck
on a square mesh. `--wfn-co` is the explicit full-grid WFN that BerkeleyGW's
absorption reads (`no_symmetries_coarse_grid`); the file is written in its
coefficient gauge and k order. `--bgw-eps` supplies the q list that fixes
BerkeleyGW's head slot at zone-boundary ties. A retired BSE key in the input file refuses with
`GATE bse_retired_key`, as in `bse.bse_jax`, and a band count above what the ISDF tensor file holds
refuses with `GATE bse_band_count`. The run prints BerkeleyGW's
`kernel.out` Frobenius lines and writes `<output>.json` with every gate's
measured value. `--mu-small` (default `off`) first downfolds the bundle onto the
file's band window (an integer, `kx` = k·N_b of the parent's centroids with
N_b = NV + NC, or `auto` for the eigenvalue-rank ceiling; `--downfold-rcond`) with
the [downfold](downfold.md) driver's selection and transfer, and builds the rows
by GEMMs over the small W; the theory page gives its measured accuracy. `--q0-body dipole` adds the
3-D q0 body term from the bundle's stored q → 0 wings. `--gauge`
(`--no-gauge-map` = `--gauge identity`), `--q0-body` and `--mu-small` each take
several values; one run then writes one file per combination from a single load
of the bundle, head split and gauge map, named `<stem>_<tag><ext>` after `-o`
(for example `--gauge map identity` writes `bsemat_map.h5` and
`bsemat_nomap.h5`). The kernel form (`extended_kernel`) is one per run. Each `<file>.json` carries `stages`, the wall
seconds of every stage, and rank 0 prints the `common.timing` stage table at the end.
`exciton_Q_shift Qflag Qx Qy Qz` (kernel.x's key and sign: the exciton momentum is
−(Qx, Qy, Qz); default `1 0 0 0`) writes the finite-momentum TDA kernel: on the
restart grid from the restart's own states (Qflag 2); off it, `--wfn-co` is the restart grid shifted by +Q, the
electron leg comes from the deck's htransform and `--wfnq-co` is the restart
grid's WFN (Qflag 0; not yet validated, so it refuses unless the restart's ζ
covers the full zone). BerkeleyGW 4.0's absorption needs a compensating
`eqp.dat` at Qflag 2 ([theory](theory/bgw-bsemat-export.md#finite-q)).
[The theory page](theory/bgw-bsemat-export.md) owns the equations, the conventions and the
refusals.

## htransform — `bandstructure.htransform`

Interpolates band energies from the coarse grid to the deck's
`K_POINTS {crystal_b}` path: the window's states are expanded in one
k-independent Galerkin basis, $f(H)_k = \sum_n f(\varepsilon_{nk})c_{nk}c_{nk}^\dagger$
is Fourier-interpolated, and $f$ is inverted at each path point. Optional
routes put QP energies on the path (`--qp-rotations` or `--eqp-file`), color
the bands by spin, orbital character or the modern-theory orbital moment
(`--color`, the last with `--velocity`), print the coarse per-cell orbital and
spin moments (`--velocity`) and sum the spin on a uniform grid (`--moments-grid`).

Reads the deck, `WFN.h5` (or `--wfn-file WFN_qp.h5`) and `centroids_file`.
Writes `bandstructure.dat` (eV, VBM at 0), `htransform.out` and the reusable
basis `galerkin_dft.h5`; rank 0 writes.

Invoke: `python -m bandstructure.htransform -i ht.in [--qp-rotations qp_wfn_rotations.h5 | --eqp-file eqp1.dat] [--color spin|orbital] [--velocity dipole.h5] [--moments-grid 40 40 40]`.

[Band interpolation and exciton bands](how-to/htransform-and-exciton-bands.md)
owns the method, every flag and key, the output formats and the refusals.

## bse — `bse.bse_jax`

Solves the Bethe–Salpeter equation for $Q = 0$ excitons in the transition
basis $|vk \to ck\rangle$: the Tamm–Dancoff resonant block $A$ by default,
the full problem with `full_bse = true`. The kernel is the screened
$D + wV - W$ by default (the spinor kernel on a spinor WFN; `spin_singlet`,
or `spin_triplet`, on a non-spinor one); `local_fields = true` drops $W$. The
Hamiltonian, the inputs, the screened W(0) handoff, the matvec and its
kernels, the solvers, the dipoles, the outputs and the refusals are on
[the BSE page](architecture/bse.md).

Invoke: `python -u -m bse.bse_jax -i gw.in` in the GW run directory. Every
setting is a deck key in `gw.in`, under BerkeleyGW's absorption.x name where
the meaning matches; BerkeleyGW's `key value` and bare-flag lines are
accepted. The command line keeps `-i`, `--px`/`--py` (square, every device),
`--report-file` and `--out-prefix`; an old flag refuses with its deck key.
A key that only another solver reads refuses. The keys of the FEAST route,
retired 2026-11-27 (`feast`, `feast_*`, `gmres_*`), and of the KPM
density-of-states route, retired 2026-12-01 (`kpm_dos`, `kpm_*`), refuse too,
with `GATE bse_retired_key`, and `python -m bse.absorption_haydock` stops with `GATE bse_retired_entry`;
`full_bse = true` with
`full_bse_solver = davidson` solves the full BSE, `haydock = true` gives the
absorption spectrum.

| deck key | default | meaning |
|---|---|---|
| `number_val_bands_fine` / `number_cond_bands_fine` | required | the BSE window, counted from the occupied boundary (BerkeleyGW's names); a count above what the ISDF tensor file holds refuses (`GATE bse_band_count`) |
| `highest_occupied_band` | the WFN's `ifmax` | occupied-band count |
| `full_bse` | false | the full BSE at $Q = 0$ (`bse_nontda`; the structure-preserving Davidson unless `full_bse_solver = dense`); off = TDA. `bse.exciton_bands` reads the same three keys for the full BSE at finite $Q$ ([below](#exciton-bands-bseexciton_bands)) |
| `full_bse_solver` | `davidson` | read with `full_bse = true` only. `davidson` (the default): the structure-preserving Davidson over the pair applier ([BSE](architecture/bse.md#solvers)), no size limit, residual stop `davidson_tol_mev` (`GATE nontda_davidson_converged`); it reads `solver_max_iter`, `davidson_tol_mev`, `davidson_margin`, `davidson_margin_tol_mev`, `davidson_precond`, `davidson_eps_shift`, `davidson_olsen` (the Olsen correction in the metric $\Sigma$) and `davidson_m_max` (here the basis capacity in real-form vectors, default 20·n_eig, storage twice that), and refuses every `lanczos_*` / `trlan_*` key. `dense`: the reference, $A$ and $B$ assembled, host eigensolve, N ≤ 4096 (`GATE nontda_dense_size`). Under either value `solver` other than its default refuses (`block_size` is retired and refuses at any value with `GATE bse_retired_key`); under `dense`, `solver_max_iter` and `davidson_tol_mev` refuse too |
| `full_bse_instability` | `refuse` | read with `full_bse_solver = davidson` only: what to do when $\mathcal K = [[A, B], [B^*, A^*]]$ is found not positive definite (an unstable reference state). `refuse` stops with the measured $\lambda_{\min}$ (`GATE sp_davidson_definite`). `continue` solves on, reports the unstable roots (imaginary, complex or not positive) in the log and RESULTS and writes the positive roots above them |
| `spin_singlet` / `spin_triplet` | singlet | non-spinor WFN only: $D + 2V - W$ or $D - W$; refuse on a spinor WFN, whose kernel is $D + V - W$. Only the scalar exchange weight changes |
| `local_fields` / `spinor` | false / the WFN's | RPA with local fields ($D + wV$), never the default / an assertion on the WFN |
| `band_degeneracy` / `degeneracy_check_override` / `degeneracy_tol_ry` | `strict` / false / 1 meV | a window edge inside a multiplet: `strict` refuses and names working counts, `snap` widens outward, `off` proceeds (`degeneracy_check_override` = `off`) |
| `eqp_corrections` / `eqp_co_corrections` | none | QP energies (eqp1.dat format): without / with `kgrid_fine`. A bare key reads `eqp.dat` / `eqp_co.dat` beside the deck, a value names the file |
| `qp_rotations_file` | none | solve in the eigenbasis of the GW run's $H_{QP}$; under `kgrid_fine` the band interpolation is built from $f(H_{QP})$ and W stays the GW run's own; exclusive with the eqp keys ([QP-rotated basis](architecture/bse.md#the-qp-rotated-basis)) |
| `kgrid_fine` / `kgrid_fine_shift` | none / `0 0 0` | fine grid `NX NY NZ` and kgrid.x's offset dk (fractions of one fine step, k = (i + dk)/N); W stays on the unshifted fine q grid |
| `number_cond_bands_coarse` | `ncond` | conduction bands of the coarse grid in the band interpolation; ≥ `number_cond_bands_fine`, ≥ 4 more recommended. `number_val_bands_coarse` is ignored with a warning |
| `head_minibz_average` | false | read only under `kgrid_fine`: rebuilds the q = 0 exchange tile with the fine grid's mini-BZ head ([LT head](theory/lt-exchange-head.md)); must match the GW run |
| `solver` | `davidson` | TDA eigensolver. `davidson` is the only value: exact diagonal, residual stop `davidson_tol_mev` (0.01 meV), `GATE davidson_converged`. The thick-restart and block Lanczos (`solver = trlan`, `solver = block_lanczos`, and the keys `block_size`, `lanczos_rtol`, `lanczos_check_every`, `lanczos_n_reorth`, `trlan_m_max`, `trlan_n_keep`) were retired 2026-11-27 and refuse by name (`GATE bse_retired_key`). With `full_bse = true` it is not read (pick the full-BSE eigensolver with `full_bse_solver`) |
| `number_eigenvalues` / `solver_max_iter` | 5 / auto | roots; iteration budget of every Tamm–Dancoff solver, and of `full_bse_solver = davidson` (refused under `full_bse_solver = dense`) |
| `davidson_margin` / `davidson_margin_tol_mev` / `davidson_precond` / `davidson_m_max` | 8 / `davidson_tol_mev` / `exact` / 10·n_eig | Davidson internals |
| `dipole_file` | none | per-state dipoles $\langle 0\lvert\hat r\rvert S\rangle$ (`eigenvalues_b1..3.dat`; under `full_bse` from both halves, $\sum_t X_t d^*_t - Y_t d_t$), the spectra below and, on the TDA, the Haydock seed. Under `kgrid_fine` the coarse WFN's file, carried through the band interpolation ([dipoles](architecture/bse.md#dipoles-and-absorption)); `dipole_position_fix` gives the exact position of fine QP states. `use_momentum` / `use_velocity` assert the file's operator |
| `energy_resolution` / `gaussian_broadening` / `lorentzian_broadening` | 0.1 eV / on / off | broadening of `absorption_eh.dat` and `absorption_noeh.dat` (BerkeleyGW's files, from the computed states and the window's transitions; `bse.out` states the broadening of each spectrum file; complete below the highest root) |
| `polarization` / `omega_min_ev` / `omega_max_ev` / `delta_frequency` / `no_eps1` | the three axes / 0 / 15 / 0.01 / false | polarization along b1 b2 b3 (the Cartesian vector is normalized); the frequency grid in eV; `no_eps1 = true` writes ε₁ as ones in the Haydock HDF5 |
| `write_eigenvectors` | 0 | `eigenvectors.h5`: 0 none, N > 0 the lowest N, < 0 every computed state |
| `exciton_weights` | none | one number per state from the lowest up: writes `exciton_gradient.h5`, the amplitudes, density matrix and pair distribution of these excitons, for [forces on the atoms](how-to/forces.md#excited). Tamm–Dancoff on the GW k grid (`GATE exciton_gradient`) |
| `helicity_table` | false | with `dipole_file`: in-plane circular strengths $I_\pm = \lvert D_x \mp i D_y\rvert^2/(2N_k)$ in `bse.out` ([helicity](architecture/bse.md#dipoles-and-absorption)) |
| `haydock` / `number_iterations` | false / 200 | after the eigensolve, Haydock steps on the same payload; writes `absorption_haydock.h5` and `absorption_haydock*_eh.dat`; with `--out-prefix P` the files are `P_haydock…`. Column 4 of the text files is `eps2(omega) without electron-hole interaction` |

Absorption comparisons with BerkeleyGW:
[BerkeleyGW users](how-to/berkeleygw-users.md#bse).

## exciton bands — `bse.exciton_bands`

Computes the finite-momentum exciton dispersion $E_S(Q)$ along the deck's
`K_POINTS {crystal_b}` path: of the TDA Hamiltonian $H_Q = D_Q + V_Q - W$ in
the basis $|vk \to c\,k{+}Q\rangle$ by default, and of the full BSE
$\mathcal K z = \Omega\,\Sigma z$ with `full_bse = true` ([the finite-$Q$
form](architecture/bse.md#the-full-bse-at-a-finite-pair-momentum)). The shifted
states come from htransform, W is the coarse-grid convolution of the GW restart, and the
exchange tile at off-grid $Q$ comes from `bse.vq_interp`. Each $Q$'s lowest
roots come from `bse_solve`' Davidson (the default: one planned solver for
the path, residual stop, a $Q$ that does not converge refuses).
The full BSE takes `full_bse_solver = davidson` (the default: the unpaired structure-preserving
Davidson) or `dense` (the reference). Writes `<prefix>.dat` and `<prefix>.png` (rank 0).

Invoke: `python -u -m bse.exciton_bands -i cohsex.in`, with the BSE deck keys it shares with `bse.bse_jax` (`number_val_bands_fine`, `number_cond_bands_fine`, `number_eigenvalues`, `solver`, `solver_max_iter`, `davidson_tol_mev`, `eqp_corrections`, `dipole_file`, `full_bse`, `full_bse_solver`, `full_bse_instability`, and the Davidson's tuning keys `davidson_precond`, `davidson_olsen`, `davidson_eps_shift`, `davidson_margin`, `davidson_margin_tol_mev`, `davidson_m_max`) in the deck; the exciton-band flags stay on the command line. The tuning keys refuse under the dense full solve. A `kgrid_fine_shift` refuses. With `full_bse = true`, `full_bse_solver` defaults to `davidson` (`dense` is the reference, at most 4096 transitions per $Q$), `full_bse_instability` is read under `davidson` only, and `nval` must cover `number_val_bands_fine` (`GATE exb_full_bse_key`, `GATE exb_full_bse_valence_window`). `qp_rotations_file` and `highest_occupied_band` refuse here (`GATE exb_unserved_key`).

[Band interpolation and exciton bands](how-to/htransform-and-exciton-bands.md#7-exciton-bands)
owns the method, the exchange routes (`--vq-mode`) and their certification,
the flags, the output format and the refusals.

## td-agw — `tdagw.tdgw_jax`

Propagates the real-time TD-aGW equation of motion of TDGW (Xiaoxun Gong's
code) for one or several drives: $\dot\rho = -i[H(t), \rho] - i\mathbf
E\cdot[\mathbf r^\mathrm{intra}, \rho] - \Gamma\circ(\rho - \rho^\mathrm{eq})$
with $H = \mathrm{diag}(E^\mathrm{QP}) + \mathbf E\cdot\mathbf r +
\Delta\Sigma[\rho]$, in TDGW's units and conventions. It reads a TDGW deck,
takes energies, k grid and dipoles from the header of a TDGW run, and writes
`tdgw.h5` + `tdgw.toml` that `tdgw-pp` reads unchanged, and one run log,
`tdagw.out`, in `outdir` ([reading it](how-to/td-agw-run.md#log)). The equation, the
integrators, the layout and the output are on
[TD-aGW propagation](theory/td_agw_propagation.md); the whole chain, from the GW
run to a drive, is [TD-aGW end to end](how-to/td-agw-workflow.md).

Invoke: `python -u -m tdagw.tdgw_jax -i tdgw.toml`. The only flag is
`-i/--input`; everything else is a deck key
([input reference](input_reference.md#td-agw)). The mesh is the run's
startup mesh; the k axis is sharded over every device.

| deck key | default | what it changes |
|---|---|---|
| `control.files.load_header_from` | required | the TDGW run whose header (band window, k grid, energies, dipole) is propagated |
| `lorrax.method` | `dp54` | `dp54` takes TDGW's RK45 steps (the parity mode); `etdrk4`, `cfm4`, `magnus2`, `rk4` take a fixed `lorrax.dt` |
| `lorrax.model` | by `calc_type` | ΔΣ[ρ]: `none`, TDGW's `kernel.h5` (`tdgw_kernel`) or the ISDF model of a GW restart bundle (`isdf`, with `lorrax.isdf_input`) |
| `lorrax.trials` | one drive | several `{E_x, E_y, E_z}` drives propagated together; one `trial-<i>/` output each |
| `lorrax.intraband` | `true` | the intraband commutator $\mathbf E\cdot[\mathbf r^\mathrm{intra}, \rho]$ |

## TDGW kernel and bridge — `tdagw.kernel_export`, `tdagw.tdgw_bridge`

Both read a GW restart bundle through the BSE loader and build the TD-aGW
interaction $\Delta\Sigma = K\,\delta\rho$ (screened exchange plus Hartree,
$G = 0$ excluded) on a band window. `tdagw.kernel_export` writes $K$ as a
TDGW `kernel.h5` (Rydberg, TDGW's band order and the k order of its `WFN.h5`),
which an unmodified TDGW run reads in place of a BerkeleyGW kernel. At TDGW
41a5c34 only the TDA file (`--tda`) propagates natively: TDGW's
extended-kernel reader drops the run's parallel k axis. `tdagw.tdgw_bridge`
runs TDGW with its self-energy update replaced by the matrix-free operator,
the full kernel by default and TDGW's TDA semantics with `--tda`, so no dense
kernel is formed. Both refuse a `WFN.h5`
whose k-points are not the full bundle grid. On more than one rank the bridge
needs an h5py built against parallel HDF5, because TDGW writes its output
collectively, and refuses otherwise.

Invoke: `python -m tdagw.kernel_export --input cohsex.in --wfn WFN.h5 --ibndmin 129 --ibndmax 132 --ivbm 130 --out kernel.h5 [--terms both|sex|hartree] [--tda] [--receipt r.json]`
and `python -m tdagw.tdgw_bridge tdgw.toml --input cohsex.in [--terms both|sex|hartree] [--tda] [--receipt r.json]`.
[The TD-aGW interaction model](theory/td_agw.md) owns the equations, the
units, the kernel-file convention and the cost.
