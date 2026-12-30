# Where the force code lives {#forces-architecture}

The forces ([ground state](../theory/rpa-forces.md), [excitons](../theory/exciton-forces.md)) are one backward pass through
$\chi^0$, W, the band tail, $\Sigma$ and the DFT ground state. This page says which part of that pass stands beside which
routine, what stays in `gw/forces`, and how the code, memory plan, and shared stages fit together. State: 30 December 2026,
band-tail + forces integration (all 10 planned moves, Waves 1–7, quasiparticle-state excitons, `level_shift`, `energy_pseudo_dir`, and NLCC).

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
| `exciton_gradient.h5` reader/writer (`ExcitonGradient`, `read_exciton_gradient`, `read_pair_distribution`, `read_between`, `turned` QP datasets), separate occupied/empty QP diagonalization (`bse/qp_apart.py`), rank-0 `rank0_read_payload` rotation reads, `GATE exciton_gradient_qp_rotation`, Wave 7A physics gates (`q0_head`, `spin`, `trs`, `occupations`, `complex_w`, `exciton_weights_degeneracy`), distributed `SlabIO` `psi_slope`, analytical Wirtinger backward in `_direct_program`, triplet exchange skip, device-streamed `dm` (`_dm_accum_program`), `shard_map` virial (`_virial_program`) | `bse/bse_gradient.py` and `bse/qp_apart.py`, beside the BSE solver | landed |
| shifted DFT starting levels (`level_shift` parser & `GATE level_shift`) and NLCC core-charge XC (`nlcc = true` default, `core_xc_state`, `ionic_potential`, `density_for_core_xc`, `GATE nlcc`, `GATE kin_ion_nlcc`) | `gw/start_levels.py`, `psp/scf_potential.py`, and `gw/hartree.py` | landed |
| average of the cell around Γ (`minibz_cell_nodes`) | `services/vcoul` (`vcoul/minibz.py`); exact radial integrals in the cell radius (LorraX's Monte Carlo average of $1/q^2$ is 0.84 % low) | landed |
| reverse-mode transpose for pruned and native FFI FFT plans (`LocalFourierPlan._call_ffi` via `linear_call` + `_trailing_transpose_plan`) | `common/fourier_plan.py`; unlocks 11/15 pruned FFTs in closure differentiation and native FFI reverse mode including ROCm | landed |
| pull with one leg on the sphere (`pull_program(..., with_half=True)` fused 1× IFFT, lazy `_prep_fields`, `_FIELD_BOXES_SHARE`/`_FIELD_BOXES_MIN_BYTES`, in-place `turned(y)`/`turned(y_wide)`, `lax.optimization_barrier` super-batching, `turn_fields_program`, `half_pull_program`, `summed_half_pull_program(..., scatter_atoms=True)`, `ch65`/`ch42` G-space table compression) + real-at-$\Gamma$ 2-for-1 packing | `gw/band_tail_fields.py`, below `pull_program` | landed |
| closure per orbital, value and slopes (`closure_orbital_pull`, `closure_orbital_pull_program`, `closure_orbital_pull_bytes`, `atom_closure_value`, `real_coupling`, Wall F4 shrunk FFT tape) | `gw/band_tail_electrons.py`, beside `_closure_part`; runs `orbital_functions_sharded` / `orbital_phi_sharded` on `ShardedProjectors`, sharded `half_own`/`b_own`/`c_own` via `all_to_all`, 1-pass `jax.vjp`, and Regime A/B `ch65`/`ch42` table streaming | landed |
| public distributed row and real-row pairing helpers (`real_rows`, `real_rows_sharded_program`, `pad_leading_to_mesh`, `pair_rows`, `unpair_rows`, `from_real_rows`, `pair_real_rows`, `mirrored`, `wave_chunks`, `padded`, `compiled`, in-place `apply_face_to_wave_rows`) | `gw/wave_rows.py`, shared by `gw/band_tail_fields`, `gw/band_tail_moments`, and `gw/forces/planewaves` | landed |
| **stays:** stages of one frequency (and 1-FACE streaming dual RPA+carrier screening), hybrid contiguous-occupied + cyclic-empty stored bands with zero-comm `cut_sums` and `float64` real-$\Gamma$ overlaps, separable 1D `Convolution.phase`, `QStore`-backed `prep.fields` (Wall F1), explicit `shard_map` zero-replication `_behind_program`, lazy `MeanField.psi` (Wall F2, `energy_pseudo_dir` with `allow_fallback=False`), on-device `MeanField.relax` / `_kernel_rep_program` (`_replaced_ground_rep` for `nlcc`), fixed-matrix per-atom `Closure`, cell around Γ (`VNLStreamingPack`, SVD bypass, 2-for-1 real-$\Gamma$ waves), rule for $\Sigma_c$, `Stack` stores, order of steps, output files | `gw/forces/` (`preparation`, `quadrature`, `matrices`, `bands`, `closure`, `head`, `meanfield`, `planewaves`, `kernel`, `active` for excitons between quasiparticle states with rank-0 broadcast in `States.of`, `energies`, `driver`) | stays |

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
   `pull_program(..., return_turned=True)`, `finish_and_fold_pull_g_program(..., with_constant=True)`,
   `expand_table_g_to_rbox_program`).
1. **One tree and all 10 moves (landed).** Force code, shared primitives, and pair tests live together on the band-tail branch so
   `test_internal_imports_and_callbacks_lint.py` guards every cross-module boundary. Forces `Closure` now runs
   `orbital_functions_sharded` / `orbital_phi_sharded` via `band_tail_electrons.closure_orbital_pull` with distributed
   `ShardedProjectors` (`sharded_hoisted` and `sharded_stream` modes); `band_tail_moments.orbital_functions` remains intact for
   non-forces callers and unit tests.
2. **Memory planning (`forces_plan`) and Walls F1–F4 (landed).** `gw/stage_inventory.py:forces_plan` is wired into `common/memory_plan.py`
   (`MemoryPlan`) and `gw/production_report.py` (skipping GW screening and $\Sigma$ in `forces_only` runs). It models the persistent
   device pools (`fields_dev`, `orbitals_dev`), the `Stack` pool ($(2N_\tau+18)\,QM_{\rm eff}$ for RPA or
   $(2N_\tau+2N_{\rm line}+37)\,QM_{\rm eff}$ with carriers, spilling to host/disk and parking `fields_aside` via `QStore` when
   remaining room falls below `max(0.5 * budget, 80 * group_m)`), and peak per-rank HBM across the four sub-stages:
   `forces.orbitals`, `forces.matrices`, `forces.bands`, and `forces.closure`. Four memory-wall defenses bound peak HBM at scale:
   - **Wall F1 (`QStore` `prep.fields`):** per-q fields stream from host/disk `QStore` rather than pinning all q-faces on GPU.
   - **Wall F2 (lazy `MeanField.psi` & on-device Sternheimer):** `MeanField` builds its ground density and ionic/core
     potentials once (refusing missing/incomplete `energy_pseudo_dir` with `GATE forces_energy_pseudos`), keeps `psi` lazy
     until Sternheimer CG when `> 12%` of device budget, and runs 1-sync donated CG with `_kernel_rep_program` on device.
   - **Wall F3 (1-FACE streaming & live `_can_pack_mm`):** `matrices.frequency_stage_both` and `energies._screen` stream one q-face
     at a time and pack matrix multiplies only when live headroom permits.
   - **Wall F4 (closure FFT tape shrink & fixed-matrix atoms):** `closure_orbital_pull` shrinks its VJP FFT tape via
     checkpointed scan FFTs and exact analytical $e_n$-linearity, and `Closure` evaluates atoms in one orbital pass via
     `band_tail_electrons.atom_matrices_program`.
3. **Unified dual ground-state + carrier screening (landed).** When both `rpa_forces` and `gw_density_file` are active in one run,
   `energies.rpa_and_carrier_energies` calls `energies._screen(..., both=True)` and `matrices.frequency_stage_both`. The tail (`tail_stage`),
   trial vectors `t`, $K$, Cholesky factor of $1+K$, and $S=(1+K)^{-1}K$ are computed once per frequency while keeping RPA and
   carrier stacks separate. By exact linearity of `solvers.moment_tail.pull`, RPA's occupied-state tail pull reuses
   $g_s\times\texttt{carrier\_pull}$ off-$\Gamma$ (saving five $N_\mu^3$ GEMMs per frequency and $q$) and adds only the rank-3
   `head_pull` at $\Gamma$ when `head_correction = full`.
4. **Host-RAM `Stack` operations and zero-copy D2H (landed).** Read-only stacks (`frame`, `closure`, `stored`, `band_sums`,
   `kernel.line`) allocate `QHostSpill(readonly_ok=True)` in `common/host_spill.py` for zero-copy host read-back whenever
   `prep.roomy()` routes them off-device. On Tier-2 host
   stacks, `Stack.mixed` combines multiple host rows in parallel NumPy threads (`HostQStore.combine_slots_to_device` /
   `_parallel_lincomb_2d`) before a single H2D transfer, and async `Stack.add` D2Hs `parts` once and accumulates all active $N_\tau$ rows
   in host RAM via `axpy_slot` (reducing $2N_\tau$ PCIe transfers to `len(parts)`). `driver.run_forces`, `Workspace`, and
   `Preparation` wrap every `Stack` in `try/finally` release guards.
5. **Physics gates, quasiparticle states, start-level shifts, and NLCC (landed).** Wave 7A startup and runtime gates enforce
   `GATE forces_sys_dim`, `GATE forces_head_policy`, `GATE forces_spin`, `GATE forces_trs`, `GATE forces_magnetic_soc`,
   `GATE forces_multiplet_split`, `GATE exciton_weights_degeneracy`, and `GATE exciton_gradient_{q0_head,spin,trs,occupations,complex_w,qp_rotation}`.
   Excitons between quasiparticle states (`active.States`) broadcast degenerate density-matrix eigenvectors from rank 0
   (`States.of(..., mesh=mesh_xy)`) and append rotated states to `band_sums` via explicit `shard_map` with bounded `lax.ppermute`
   realignment (`preparation._behind_program`), preserving zero-replication $O(N^3/P)$ scaling. `start_levels` (`level_shift`),
   `energy_pseudo_dir`, and `nlcc = true` (`MeanField._replaced_ground_rep` on both REP and host paths) integrate cleanly without
   breaking single-pass forces.
6. **Structured `forces.h5` (Schema v1), 92-col report cards, and multi-state `ForceSession` amortization (landed).**
   `src/file_io/forces_output.py` publishes atomic, commit-receipt-guarded (`create_aligned_h5`, `set_commit_state`,
   `open_h5_settled`, `agreed_path_exists`, `rank0_atomic_file_transaction`) `forces.h5` archives with geometry, basis/band-tail
   metadata (`tail_kept_mask`), canonical forces (`F = -dE/dR` in `Ry/bohr` and `eV/A`), additive decompositions
   (`MeanField.force(..., return_parts=True)` at zero extra GPU ops), energies, ASR/CG diagnostics (`conjugate_gradients(..., stats=...)`),
   and `system_basis_fingerprint`-checked `mode="merge"` / `merge_forces_h5`. `gw.forces.driver.ForceSession` amortizes one
   `Preparation` + `Workspace` across RPA and $M$ carrier/exciton states using opt-in `Preparation(..., keep_carrier_reuse=True)`
   (lazy `_build_carrier_reuse_atoms`) and `Preparation.update_carriers` (recomputing only rows `4..7` via `btf.moment_program(..., n_sets=1)` and
   `bt._stored_moments(..., only_set1=True)` while `_outer_slope` isolates set-0 and set-1 atomic bases and local functions on `Closure`).
   Per-group `whole` routing in `Preparation.run`, `energies._screen`, and `band_tail.py` routes partial tail groups (`len(rows) < P`)
   to distributed faces so no GPUs sit idle on non-multiple $N_q$.

Every landed step preserves the force outputs to the last printed digit where no sum is reordered.

## Examined and left

* **The GW run in reverse, each stage with its own rule.** Only tables, fields and moments of the tail lie on the path of these energies.
  The k convolution of $\chi^0$, distributed products of three or more panels, and callbacks have no transpose. An automatic transpose
  of the closure loop would keep about 14 grid functions per pair of fields. A protocol for all stages adds about 100 lines and removes none.
* **LorraX's $\Sigma$ kernel for the stored bands.** Possible only for matrix elements between stored bands. The two largest products stay, because the parts
  outside the stored bands need the free leg. By count it adds more work than it saves.
* **New files for every part** (`psp/ground_state_response`, `solvers/conjugate_gradients`, ...). They would have one user. Move them when a second one comes;
  the distributed conjugate gradients would suit `psp/run_sternheimer`, which runs on one GPU.
