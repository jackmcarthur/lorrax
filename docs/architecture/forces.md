# Where the force code lives {#forces-architecture}

The forces ([ground state](../theory/rpa-forces.md), [excitons](../theory/exciton-forces.md)) are one backward pass through
$\chi^0$, W, the band tail, $\Sigma$ and the DFT ground state. This page says which part of that pass stands beside which
routine, what stays in `gw/forces`, and how the code, memory plan, and shared stages fit together. State: 29 December 2026,
band-tail branch `ag/band-tail-audit-20261227` (all 10 planned moves + Waves 1–4 landed and Perlmutter-verified).

## What the forces need that a GW run does not make

* $\ln\det(1+K)$ with the bare V at 8 to 64 imaginary frequencies. The full-frequency run solves for W with the weakened V, at a
  few other points, and fits poles.
* One leg on all points of the FFT grid, or of an atom's sphere, wherever an orbital varies. The interpolation vectors and the atomic
  bases were made for products of the unvaried orbitals. With both legs in the atomic bases the $E_c$ force is 51 % off in GaAs;
  with both at the interpolation points the force in silicon is 9 % off.

So the pass cannot be the GW run in reverse, and **a backward routine with a free leg is not the transpose of its forward
twin**. A dot-product test against the twin fails by design. Whoever "repairs" that spoils the forces.

## The rule

1. A backward routine written by hand stands directly below the routine it belongs to, and is called `..._pull`, as
   `moment_program` and `pull_program` already are.
2. Where JAX differentiates, the call stands beside the function whose value it takes (`psp.ionic_gspace.ionic_gradient`).
3. What has no twin in LorraX stays in `gw/forces`: it gets no file elsewhere just to be near something.
4. A backward routine takes arrays and small tables as arguments, never the whole preparation. Only then can it be profiled alone.
5. Its need of memory is a function beside it, and the memory plan adds these up.

## Layout

All 10 moves from the original integration plan (the 7 immediate moves and the 3 band-tail-settled moves) have landed:

| part | lives in | status |
|---|---|---|
| tail functional and its pull (`functional`, `pull`) | `solvers/moment_tail.py`, below `dynamic_value_and_vectors`; 5-GEMM `functional` and the residue loop of `stationary_moments` calls the same `pull(..., shift=...)` | landed |
| matrix-free streamed nonlocal projectors & slopes (`VNLStreamingPack`, `apply_vnl_streamed`, `apply_vnl_velocity_streamed`, `vnl_projector_gradient_streamed_program`, `apply_H_k_streamed`) | `psp/vnl_ops.py` and `psp/dft_operators.py`; `< 2 MiB` pack eliminates monolithic host/GPU projector tables (`_z_host` deleted) | landed |
| Hartree and xc kernel (`compute_V_H_and_V_xc_jvp`) | `psp/dft_operators.py`, below `compute_V_H_and_V_xc` | landed |
| values at the points and their adjoint (`SphereBoxPlan.from_points`) | `common/sphere_fft.py`, beside `to_points` (on-grid pruned FFT and float64-split off-grid ES-NUFFT adjoint) | landed |
| `exciton_gradient.h5` reader (`ExcitonGradient`, `read_exciton_gradient`, `read_pair_distribution`) + distributed `SlabIO` `psi_slope`, analytical Wirtinger backward in `_direct_program`, triplet exchange skip, `k_shift != 0` gate, device-streamed `dm` (`_dm_accum_program`), `shard_map` virial (`_virial_program`) | `bse/bse_gradient.py`, beside its writer | landed |
| average of the cell around Γ (`minibz_cell_nodes`) | `services/vcoul` (`vcoul/minibz.py`); exact radial integrals in the cell radius (LorraX's Monte Carlo average of $1/q^2$ is 0.84 % low) | landed |
| reverse-mode transpose for pruned and native FFI FFT plans (`LocalFourierPlan._call_ffi` via `linear_call` + `_trailing_transpose_plan`) | `common/fourier_plan.py`; unlocks 11/15 pruned FFTs in closure differentiation and native FFI reverse mode including ROCm | landed |
| pull with one leg on the sphere: products `s_kappa F` as rows (`turned_rows_program`), from them the table on the grid (`turned_pull_program`) and the atoms (`half_pull_program`), `ch65`/`ch42` G-space table compression + real-at-$\Gamma$ 2-for-1 packing | `gw/band_tail_fields.py`, beside `pull_program` | landed |
| closure per orbital, value and slopes: the part on the grid (`closure_orbital_pull`, `band_tail_moments.table_value_and_slope`) and that of the atoms as fixed matrices (`atom_matrices_program`, `closure_on_atoms`, `real_coupling`) | `gw/band_tail_electrons.py`, beside `_closure_part`; an orbital on a sphere is a sum of the local functions of `band_tail_moments.LocalFunctions` | landed |
| public distributed row and real-row pairing helpers (`real_rows`, `real_rows_sharded_program`, `pad_leading_to_mesh`, `pair_rows`, `unpair_rows`, `from_real_rows`, `pair_real_rows`, `mirrored`, `wave_chunks`, `padded`, `compiled`, `apply_face_to_wave_rows`) | `gw/wave_rows.py`, shared by `gw/band_tail_fields`, `gw/band_tail_moments`, and `gw/forces/planewaves` | landed |
| **stays:** stages of one frequency (and dual RPA+carrier screening), hybrid contiguous-occupied + cyclic-empty stored bands with zero-comm `cut_sums` and `float64` real-$\Gamma$ overlaps, their backward step for a few outer states (`Backward.few`), separable 1D `Convolution.phase`, active-band Sternheimer CG, cell around Γ (`VNLStreamingPack`, SVD bypass, 2-for-1 real-$\Gamma$ waves), rule for $\Sigma_c$, `Stack` stores, order of steps, output files | `gw/forces/` (`preparation`, `quadrature`, `matrices`, `bands`, `closure`, `head`, `meanfield`, `planewaves`, `kernel`, `active` for excitons between quasiparticle states, `energies`, `driver`) | stays |

Duplicated helpers were removed in favour of LorraX's own routines: `load_orbitals` reads directly via `WfnLoader.load` into `P(None, ('x', 'y'), None, None)`, `kernel.line` uses a distributed local k-FFT (`_to_momenta_program`), energy-difference quotients are unified in `_energy_diff_program`, and `Closure` differentiates `band_tail_orbitals.orbital_functions_sharded` (via `closure_orbital_pull`) directly on distributed `ShardedProjectors`. `band_tail_moments.orbital_functions` remains intact for non-forces callers and unit tests.

## What notices a change

* **Names.** `tools/lint/test_internal_imports_and_callbacks_lint.py` checks every name used across modules. It protects the forces only
  if they are in the tree where the tail is rewritten. Commit 306b3e04e removed five functions they use, and nothing said so.
* **Meaning.** One CPU test per pair, in the test file of the forward routine: the open pull, projected on the atomic basis, equals the kernel of
  `pull_program`; the closure per orbital equals `OrbitalBlocks.values` plus `atom_state_values`; the tail functional is
  linear in the moments; $\sum{\rm Tr}\,ZX=\sum f\langle n\vert Y\vert n\rangle$ if every grid point is an interpolation point; projector and ionic slopes against
  moved atoms.
* **Runs.** `GATE forces_closure` compares the value that is differentiated with the one in the energy (1e-7 today). `check_forces.sh` and
  `check_soc.sh` compare with exact derivatives in one and four minutes.

## Integration and shared runtime

0. **Follow the tail branch (landed).** The forces use the Arch P-G pull of $\Sigma$'s tail on G rows (`empty_pull_for_crystal`,
   `turned_rows_program`, `turned_pull_program`, `finish_and_fold_pull_g_program(..., with_constant=True)`,
   `expand_table_g_to_rbox_program`).
1. **One tree and all 10 moves (landed).** Force code, shared primitives, and pair tests live together on the band-tail branch so
   `test_internal_imports_and_callbacks_lint.py` guards every cross-module boundary. Forces `Closure` now runs
   `orbital_functions_sharded` / `orbital_phi_sharded` via `band_tail_electrons.closure_orbital_pull` with distributed
   `ShardedProjectors` (`sharded_hoisted` and `sharded_stream` modes); `band_tail_moments.orbital_functions` remains intact for
   non-forces callers and unit tests.
2. **Memory planning (`forces_plan`, landed).** `gw/stage_inventory.py:forces_plan` is wired into `common/memory_plan.py`
   (`MemoryPlan`) and `gw/production_report.py` (skipping GW screening and $\Sigma$ in `forces_only` runs). It models the persistent
   device pools (`fields_dev`, `orbitals_dev`), the `Stack` pool ($(2N_\tau+10)\,QM_{\rm eff}$ for RPA or
   $(2N_\tau+2N_{\rm line}+21)\,QM_{\rm eff}$ with carriers, spilling to host/disk and parking `fields_aside` when remaining room
   falls below `max(0.4 * budget, 60 * group_m)`), and peak per-rank HBM across the four sub-stages:
   `forces.orbitals`, `forces.matrices`, `forces.bands`, and `forces.closure`. The closure and stored moments (8 or 16 matrices) always
   wait on the host. Where the room is short the atoms' arrays do too while the stored bands work (`Closure.aside`), the occupied orbitals
   stand on the grid only where they are used (`MeanField.psi`), and the closure sizes its parts by the room that is left.
3. **Unified dual ground-state + carrier screening (landed).** When both `rpa_forces` and `gw_density_file` are active in one run,
   `energies.rpa_and_carrier_energies` calls `energies._screen_both` and `matrices.frequency_stage_both`. The tail (`tail_stage`),
   trial vectors `t`, $K$, Cholesky factor of $1+K$, and $S=(1+K)^{-1}K$ are computed once per frequency while keeping RPA and
   carrier stacks separate. By exact linearity of `solvers.moment_tail.pull`, RPA's occupied-state tail pull reuses
   $g_s\times\texttt{carrier\_pull}$ off-$\Gamma$ (saving five $N_\mu^3$ GEMMs per frequency and $q$) and adds only the rank-3
   `head_pull` at $\Gamma$ when `head_correction = full`.
4. **Host-RAM `Stack` operations and zero-copy D2H (landed).** Read-only stacks (`frame`, `closure`, `stored`, `band_sums`,
   `kernel.line`) allocate `QHostSpill(readonly_ok=True)` in `common/host_spill.py` for zero-copy host read-back. On Tier-2 host
   stacks, `Stack.mixed` combines multiple host rows in parallel NumPy threads (`HostQStore.combine_slots_to_device` /
   `_parallel_lincomb_2d`) before a single H2D transfer, and `Stack.add` D2Hs `parts` once and accumulates all active $N_\tau$ rows
   in host RAM via `axpy_slot` (reducing $2N_\tau$ PCIe transfers to `len(parts)`). `driver.run_forces`, `Workspace`, and
   `Preparation` wrap every `Stack` in `try/finally` release guards.

Every landed step preserves the force outputs to the last printed digit where no sum is reordered.

## Examined and left

* **The GW run in reverse, each stage with its own rule.** Only tables, fields and moments of the tail lie on the path of these energies.
  The k convolution of $\chi^0$, distributed products of three or more panels, and callbacks have no transpose. An automatic transpose
  of the closure loop would keep about 14 grid functions per pair of fields. A protocol for all stages adds about 100 lines and removes none.
* **LorraX's $\Sigma$ kernel for the stored bands.** Possible only for matrix elements between stored bands. The two largest products stay, because the parts
  outside the stored bands need the free leg. By count it adds more work than it saves.
* **New files for every part** (`psp/ground_state_response`, `solvers/conjugate_gradients`, ...). They would have one user. Move them when a second one comes;
  the distributed conjugate gradients would suit `psp/run_sternheimer`, which runs on one GPU.
