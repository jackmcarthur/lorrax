# Driver suite on the magnetic H2⁻ spinor and bcc Na fixtures

The test suite is the production drivers run end to end on two tiny systems,
a magnetic H2⁻ spinor cell and a bcc Na metal, at P4 on one node, checked
against stored outputs.

## Fixture

`fixture/`: two H atoms with three electrons (`tot_charge = -1`),
noncollinear with spin-orbit, magnetized along y (total moment 1.000 μB), in
an 8 × 9 × 10 bohr monoclinic cell with a y screw axis (rotation
diag(−1, 1, −1), translation (0, ½, 0)). LDA (`input_dft = 'pz'`) on the PBE
`H.upf`, 8 Ry cutoff, 9 two-component bands, 5 × 5 × 1 k-grid (25 full, 9
stored). The indirect gap is 0.072 eV, the occupied set is three bands and
time reversal is broken. At Γ each band density of bands 1–7 is invariant
under the header's four operations to 3e-10. Built 2026-09-30 by QE 7.4.1
SCF → NSCF → pw2bgw with the SOC branch-selection patch, then wfn2hdf;
`scf_receipt.json` is the registered SCF parser's receipt. It is a software
fixture, not a converged physical reference.

Why not H2⁺, and why not GGA: with one electron |m| = ρ at every grid point
to round-off. QE's spin-polarized gradient correlation (`gcc_spin`,
`XClib/qe_drivers_gga.f90:1078-1082`) skips a point where |ζ| > 1 and clamps
ζ to 1 − 10⁻⁶ elsewhere, so round-off picks the points, and the potential
does not have the cell's symmetry. QE's general noncollinear GGA branch takes
the same path. The H2⁺ PBE fixture it replaces had Γ band densities that
moved by 5e-3 to 9e-2 under the screw axis and the inversion, and a
symmetry-reduced run printed two q↔−q reciprocity `SANITY FAILURE` lines.
LDA on H2⁺ still leaves a (1 − ζ)^(1/3) round-off floor in the minority
potential (5e-8 on bands 3–4). With three electrons the minority density is
finite.

`fixture_na/`: bcc Na, one atom, PseudoDojo nc-sr-04 PBE (9 electrons:
2s at −64 eV and 2p at −22 eV lie 20 eV below the 3s band), 25 Ry cutoff,
Fermi-Dirac k_BT = 0.01 Ry, 3 × 3 × 3 k-grid (27 full, 4 stored), 14 scalar
bands, E_F = 1.99 eV. Built 2026-09-29 by QE 7.5 SCF → NSCF → pw2bgw →
wfn2hdf. It is the
smallest metal with a ≥ 4 eV-gapped semicore manifold. The WFN has one band
above the deck's 13: the ζ fit's right window must have a measured upper gap,
and the SC energy ladder (13 padded to 14 at P4) must hold the velocity's
bands. The Na stages run in `run/na/`.

Na's pristine `kin_ion.h5` is a fixed input beside its WFN and pseudopotential;
metallic occupations and SC presets do not change this operator. It comes from
a passing P4 qualification run, where its numeric members
were compared with the former Na generator reference. `kin_ion_provenance.json`
binds the three input files by SHA-256; staging refuses a changed file. The
normal GW reader still checks the operator's spinor, band and k-storage
contract. Na no longer tests the kinetic/ionic generator; the H2 two-component and
four-component stages retain that coverage and their numerical references.

## The chain (`chain.py`)

| stage | driver | option covered |
|---|---|---|
| kmeans | `centroid.kmeans_cli` | symmetric (orbit-closed) charge centroids |
| onebody | `psp.get_onebody_mtxels` | unified single-pass `onebody.h5` (`/kin_ion` + `/dipole` with analytic V_NL velocity) |
| gnppm | `gw.gw_jax` | fresh ζ fit, GN-PPM one-shot, `head_correction = full`, spectral_shell band extrapolation, automatic dense-LA routing |
| bse | `bse.bse_jax` | TDA Davidson on the GN-PPM restart bundle, screened direct term (D + V − W) |
| bse_full | `bse.bse_jax` | the full (non-Tamm–Dancoff) BSE on the `bse` stage's window (1 valence × 2 conduction bands, 2 roots), `full_bse = true`, `full_bse_solver = davidson` (structure-preserving Davidson, residual stop 0.01 meV, `solver_max_iter = 40`), on the scissored energies below; the rank-0 root table is compared with `chain.ATOL["bse_ev"]` |
| bse_full_dense | `bse.bse_jax` | the same operator with `full_bse_solver = dense` (assembled K, at most 4096 transitions; its input file drops `solver_max_iter`, which `bse_jax` refuses under the dense solve). It has its own reference, and its roots must equal `bse_full`'s within `chain.ATOL["bse_ev"]` = 0.1 meV (`CHECKS["bse_full_dense"]["stdout_twin"]`, `chain.stdout_twin_problems`; the existing `twin` rule compares h5 members only) |
| htransform | `bandstructure.htransform` | Galerkin band interpolation on a G–X–M path with two interior points per segment (`htransform.in`): the 5 × 5 × 1 grid has spacing 0.2, so the interior points at multiples of 2/15 are off the grid; the corners are on it |
| exciton_bands | `bse.exciton_bands` | fH interpolation, then finite-Q TDA (1v × 1c) on the same path |
| exciton_bands_full | `bse.exciton_bands` | the full BSE at every Q of the same G–X–M path (`--vq-mode ongrid`, `--q-per-segment 1`), `full_bse = true`, `full_bse_solver = davidson`, the same scissor; own `--out-prefix exciton_full` and `--report-file exciton_full.out`, `exciton_full.dat` compared as `exciton.dat` is. K at each Q is built from one joint-window interpolation (valence bands at k + Q for the antiresonant pair) and `W(q) = conj W(−q)` is measured once |
| cohsex | `gw.gw_jax` | static COHSEX one-shot, restarted |
| sp_export | `gw.gw_jax` | tangential one-shot with `write_w`/`write_poles` (the file-model path), restarted; the W bank is compared by value, the pole model by member shapes |
| onebody_bisp | `psp.get_onebody_mtxels` | unified single-pass `onebody_bisp.h5` (four-component `/kin_ion` + two-spinor `/dipole` for `nval = 1`) |
| bt_twin | `gw.gw_jax` | the null test's two-component twin: the `bisp_bt` deck with `relativity = "2c"` (tangential one-shot, fresh ζ on the same centroids, scalar `onebody.h5:/kin_ion`, and `onebody_bisp.h5:/dipole`, whose band-window stamps are this deck's: the scalar `onebody` stage's file is stamped for `nval = 3` and the head refuses it); no reference of its own, judged through `bisp_bt_null` |
| bisp_bt | `gw.gw_jax` | `bispinor_gw = bare_transverse` tangential one-shot (the default bispinor route), fresh charge + transverse ζ: CC screening on the two-component (Pauli) charge, the transverse direct field and the bare transverse exchange Σ^B; the one-shot reference stage, so its reference moves with the carrier and with either transverse term; with `sigma_lorentz_debug_output` it writes and compares `sigma_lorentz_oneshot.h5` (CC, CT+TC, TT; TT = Σ^B) |
| bisp_bt_null | `gw.gw_jax` | the null test: `bisp_bt` with `bispinor_transverse_hartree = false` and `bispinor_transverse_exchange = false`; `hartree_scalar_kij_ev`, `sigma_sx_kij_ev` and `sigma_c_kij_ev` must equal `bt_twin`'s element by element within `chain.ATOL["null_ev"]` = 0.05 meV, and `hartree_transverse_kij_ev` must be exactly zero (`chain.twin_problems`; no stored reference) |
| bisp_sc | `gw.gw_jax` | `bispinor_gw = full_tangential` through the SC driver, 2 maps: fresh charge + transverse ζ (both on the charge centroid set), ordered CC/CT/TC/TT sector poles, direct four-current Γ head, `sc_head_update = dft_velocity`, live four-current density, the default band extrapolation (on the CC class); map 0 is the one-shot |
| bse_bisp | `bse.bse_jax` | TDA Davidson after `bisp_sc` on the four-component restart: the final map's W0 = V + W_c,CC(0) (charge sector only) |
| kmeans_auto_refine | `centroid.kmeans_cli` | 1.0 production centroid defaults: `n_centroids auto` + `--refine auto` against `gnppm.in` (`--out-suffix _auto_refine`). H₂⁻ is an insulator (`ifmax = 3` at every k) on an IBZ-unfolded 5 × 5 × 1 uniform k-grid with 4 nonsymmorphic spatial operations, so `refine_policy` activates Coulomb refinement, on the default step (`--refine-step face`: `REQUIRED_LINES` asks for its `band sketch` line), onto a fine invariant centroid lattice (bcc Na is a metal, where `refine_policy` cleanly declines via `refine_occupations`). Self-verified (`chain.auto_refine_centroid_problems` + `REQUIRED_LINES`): strict `J` descent, fine lattice multiple of the FFT box, WFN 4-op orbit closure; leaves `interp_points.dat`, `interp_points.out`, and stored `.npz` references untouched |
| na_onebody | `psp.get_onebody_mtxels` | unified `na/onebody.h5` (`--components dipole,parallel_transport`): q→0 velocity plus the parallel-transport link artifact beside fixed `fixture_na/kin_ion.h5` |
| na_sc | `gw.gw_jax` | metal tangential QSGW, 2 maps to a 1.5 eV criterion, production defaults: Fermi-Dirac fixed-N occupations and metal head, `number_bands_protected = 8` (QP matrix 1–8, tail 9–13), 2s and 2p read on two coarse windows at η 5 eV, `sc_semicore = dft`, the rigid tail with min(Z, 1/Z) weights, spectral_shell extrapolation, held Σ windows re-planned on escape, `write_qsgw_datasets`, the unnamed `sc_head_update`, which resolves to `parallel_transport` (the 3³ links fail `GATE pt_head_window_hybridized`, so the map runs with the Σ term D_kΔH zeroed) with its per-map head block, automatic dense-LA routing (distributed path exercised via `LORRAX_FORCE_DISTRIBUTED_LA=1`, as on opt-in `bisp_sc3`) |

The default chain has 20 driver stages (80 rank records at P4; 19 stages compared against stored `.npz` references plus the self-verified `kmeans_auto_refine` stage). Every stage deck is written in canonical 1.0 `lorrax.in` TOML syntax. Na reads the
fixed kinetic/ionic input; it is not counted as an executed or compared stage.

The three full-BSE stages run on a scissored spectrum. On the DFT energies this
fixture's Tamm–Dancoff roots are negative (−0.89 eV in the `bse` and
`exciton_bands` references), so the resonant block A is not positive definite,
neither is K = [[A, B], [B\*, A\*]], and the dense solve and the Davidson under
`full_bse_instability = refuse` refuse it by design. Each of the three stages
therefore reads `full_bse_eqp.dat` (`eqp_corrections`), which the lead rank
writes from `gnppm_eqp1.dat` before the stage (`chain.write_full_bse_eqp`): the
DFT column of that file, with every band above the three occupied ones raised by
`chain.FULL_BSE_SCISSOR_EV` = 5 eV. With one valence band every transition rises
by 5 eV, K → K + 5 eV·I, and K is positive definite unless ‖B‖ exceeds about 4 eV.
The kernel (V and W of the GN-PPM restart) is unchanged. These stages are
regression stages of the full BSE's two solvers and of the finite-Q path, not an
exciton calculation; they need the `gnppm` stage's output, so `--only` must name
`gnppm` (and its predecessors) with them.
Its 56 orbit-closed centroids (fitted on the ζ legs, 8 × 13) are also stored
in `fixture_na/`.

All stages run in one Python process per rank (`chain.run_stage` calls each
driver's `main` in sequence): one `jax.distributed` world, one FFI load, one
compile cache. No driver code changes were needed for re-entry. Between
drivers the runner runs `gc.collect()` and `jax.clear_caches()`. The
restarted steps read the `tmp/` state (ζ, V(q), W0) the chain has written.

The `na_sc` rank-0 log must also show, by name, each default the stage
covers (`chain.REQUIRED_LINES`): the partition line, the two coarse windows
at η 5 eV, the `sc_semicore = dft` pin, the Z-weighted tail at map 1, the
unnamed head's `parallel_transport` map with the Σ term zeroed, the Fermi-Dirac
metal head, the map-1 head block with a 0.0000 eV gap, and the
map-1 Σ window re-plan.

Every stage is then checked on its outputs, not its exit code: the
eqp0/eqp1 columns, every numeric member of the h5 files it writes, and its
eigenvalue tables, against `reference/`. Tolerances are in `chain.ATOL`.

Every rank scans its own stage log for failure signatures
(`chain.FAILURE_SIGNATURES`, and a GATE refusal carried by an exception,
`chain.REFUSAL`) and joins the others with its exit status, hits, GATE
names and, on a failure, the log's last 60 lines. A GATE name that a rank
r > 0 logs and rank 0 does not is a failure too. Any failed rank fails the
test on every rank; the assertion names the stage and rank and carries the
log tail, which pytest prints. `summary.json` holds every rank's records
(`rank_records`). A failed rank waits `chain.FAIL_JOIN_S` for the others;
if they are blocked in a collective it writes `summary.rank<r>.json`, fails
alone, and `conftest.py` ends the process with `os._exit` after pytest's
report, so srun ends the step. The per-rank stage logs stay in
`run/<stage>.rank<r>.log`. `HSUITE_INJECT_REFUSAL=stage:rank[:before]` (test
only) makes one rank refuse after (or before) a stage's driver, to check
this path.

Not covered:
- GN-PPM through the SC driver: the tangential stages are the SC runs;
- `screening_diagrams = w_bse`: it refuses on a time-reversal-broken
  reference (`GATE w_bse_requires_measured_trs`);
- the planners' chunked paths: at μ = 6 every object is KB-sized, and a
  `memory_per_device_gb` small enough to chunk leaves the live set no room
  (at 0.05 GB the planners warn over budget and take their smallest sizes);
- the `parallel_transport` head itself: the 3³ Na links fail the window
  gate, so the unnamed default runs `dft_velocity`;
- the W line-site re-plan: it first fires at Na map 2 (and runs there,
  with every multiplet degenerate), but `na_sc` converges at its 1.5 eV
  criterion after map 1, and the two more maps a tighter criterion needs
  would take the suite past its wall budget;
- `full_static_cohsex` and the 2-D slab head;
- the linearity of the transverse terms in alpha^2: the scale is an
  import-time constant (`LORRAX_DIAG_ALPHA_FS_SCALE`), and every stage runs in
  one process, so it is checked separately (see `tests/unit/test_unit_bispinor.py`).

The bispinor stages run last: their fresh ζ fit rewrites the `tmp/` restart
the scalar restarted steps read.

## Commands

[Contributing](../../docs/contributing.md#the-test-suite) owns the canonical
invocation (`srun -N 1 -n 4 --gpus-per-node=4 python -m pytest tests/hsuite`)
and the regenerate command.

`--only` accepts driver-stage names from the table; unknown names, including
the removed `na_kin_ion`, refuse rather than pass an empty selection. The Na
chain alone is `--only na_onebody na_sc` and uses the same fixed input.
`--regenerate` rewrites driver output references only, never the Na input. Under `--regenerate missing` a stage without a reference prints `reference missing; written to reference/<stage>.npz` and is listed in `summary.json` `references_written_missing`; that run is no verdict for it. The `bisp_bt` reference (`bbt_eqp0/1.dat`, `bbt_sigma.h5`, `sigma_lorentz_oneshot.h5`) comes from the first P4 run on the hardening branch and is committed only after a numeric review of its transverse terms.
`reference/walls.json` is a historical regeneration receipt, not a current
stage-count or timing assertion. Any `--regenerate` run rewrites it from that
run's walls (with `--only`, from the stages it ran).

The references of `bse_full`, `bse_full_dense` and `exciton_bands_full`
(`reference/<stage>.npz`) are generated by one full run of
`python3 -m tests.hsuite.chain --out DIR --regenerate missing` at P4: only a
stage without a reference is written, the existing ones are compared as in a
normal run, and the new files are committed after a numeric review (`bse_full_dense` must
agree with `bse_full`, which the run checks first). Plain `--regenerate` rewrites
every reference and should not be used for this.

To replace the fixed Na operator after an intentional WFN, pseudopotential or
operator change, run `python -m gw.kin_ion_io -i na.in` separately in a staged
Na directory on the qualified P4 stack. Review its provenance and pristine
operator metadata, replace `fixture_na/kin_ion.h5`, update the three hashes
and generating-run receipt in `kin_ion_provenance.json`, then run the suite
against the unchanged downstream Na references. Do not regenerate those
references merely to accept a changed input.

## Wall time and caches

On one node at P4 the fixtures' arithmetic takes seconds; most of a run's wall
is the compile path, and a warm run still traces and lowers every program
([compilation §4](../../docs/architecture/compilation.md#4-where-the-time-goes)
has the request count and the cold and warm splits). Two caches make a second
run cheaper. Both live under `$SCRATCH/.cache/lorrax/`, at the same path on
every rank:

- **JAX's persistent compile cache.** With `HSUITE_CACHE_DIR` unset, the suite
  uses the runtime's cache: `ISDF_JAX_CACHE_DIR` if exported, else the
  runtime's namespace for `np4`
  ([env_vars §2e](../../docs/reference/env_vars.md#2e-compile-cache)).
- **The NVRTC cubin cache** (`kconv_mathdx/`). A release links its prebuilt
  images into it from `<source root>/cubin_store`; NVRTC builds any other
  image the first time a process meets its key
  ([compilation §2](../../docs/architecture/compilation.md#2-native-kernels-and-nvrtc-images)).
  Its path is in every mathdx program's JAX key, so a run is warm only under
  the `SCRATCH` that filled the JAX cache.

`HSUITE_CACHE_DIR=<empty dir>` gives a cold JAX cache with warm cubins, the
state a release's first run meets. A fresh `SCRATCH` as well makes both
caches cold. `python -m tests.hsuite.chain` run directly takes its JAX cache
from `--cache-dir`, which defaults to a new `<out>/jax-cache`, so without it
every run is JAX-cold.

`summary.json` `compile_s` splits each stage's wall, as seen from rank 0:

- `trace`, `lower` and `compile` are the union of JAX's own compile-path spans
  (`jax._src.dispatch` events). `compile` covers `compile_or_get_cached`: a
  cache read, or an XLA compile. `compile_path` is the union of all three.
- `cache_lookups`, `read_s`, `fingerprint_s` and `agreement_s` come from
  `common.jax_compile_cache`. The last two are the cross-rank compile
  agreement: the module hash, and the exchange.
- `xla_compiles`, `xla_s` and `cache_hits` are the sums of the
  compile receipts in the stage log. Each stage ends with its own receipt,
  which also closes the receipt window, so an SC driver's map-0 receipt counts
  that driver only.
- `nvrtc_builds` and `nvrtc_s` count the cubins the stage built or rebuilt.

What remains of the wall, `wall - compile_path - nvrtc_s`, is execution, host
work and I/O.

## Steady compiles (`bisp_sc3`)

The opt-in stage `bisp_sc3` runs the `bisp_sc` deck on the distributed face
route (`LORRAX_FORCE_DISTRIBUTED_LA=1` at P4) for
three maps (it ends unconverged by design and has no reference). Its check
reads the SC maps' compile receipts: from map 2 on nothing compiles, and no
program carries a host callback. JAX 0.12 can store callback programs in its
persistent cache; the no-callback condition here checks the intended device path.
Run it a second time on the same `--cache-dir` and its receipts show what a
warm process still compiles.

    srun -N 1 -n 4 --gpus-per-node=4 python3 -m tests.hsuite.chain --out DIR --cache-dir CACHE \
        --only kmeans onebody onebody_bisp bisp_sc3
