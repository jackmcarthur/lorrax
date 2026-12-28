# Where the force code lives {#forces-architecture}

The forces ([ground state](../theory/rpa-forces.md), [excitons](../theory/exciton-forces.md)) are one backward pass through
$\chi^0$, W, the band tail, $\Sigma$ and the DFT ground state. This page says which part of that pass stands beside which
routine, what stays in `gw/forces`, and in which order the code moves there. State: 28 December 2026, band-tail branch
f81cdc72b.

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

| part | lines | goes to | when |
|---|---|---|---|
| tail functional and its pull (`matrices.functional`, `pull`) | 25 | `solvers/moment_tail`, below `dynamic_value_and_vectors`; the loop of `stationary_moments` calls the same pull | now |
| slope of the projectors (`meanfield._projector_program`) | 25 | `psp/vnl_ops`, beside `apply_vnl_velocity_to_ket` | now |
| Hartree and xc kernel (`meanfield._kernel_program`) | 10 | `psp/dft_operators`, below `compute_V_H_and_V_xc` | now |
| values at the points and their adjoint | 20 | `common/sphere_fft`, beside `to_points` | now |
| reader of `exciton_gradient.h5` | 80 | `bse/bse_gradient`, beside its writer | now |
| average of the bulk cell around Γ (`head.cell_nodes`) | 20 | `services/vcoul`. LorraX's own average of $1/q^2$ is 0.84 % low; this one is exact in the radius | now |
| a transpose for the pruned FFT plans | +12 | `common/fourier_plan._linear_ffi`, as a `linear_call` | now |
| pull with one leg on the sphere (`closure._half_program`) | 100 | `gw/band_tail_fields`, below `pull_program`, which also hands over the product `s F` it has made | tail settled |
| closure per orbital, value and slopes | 170 | `gw/band_tail_electrons`, beside `_closure_part`, the same value without slopes | tail settled |
| row helpers `_apply_face_to_wave_rows`, `_padded`, `_mirrored`, `_wave_chunks`, `_compiled` | 75 | a public module; two packages use them | tail settled |
| **stays:** stages of one frequency, stored bands with a free leg, cell around Γ, response of the ground state, rule for $\Sigma_c$, stores, order of the steps, files | 2,700 | `gw/forces` | |

About 130 lines disappear, because LorraX has the routine: `load_orbitals` (`WfnLoader.load`), `piece` (`window_rows`), three of
four programs that divide by energy differences, the second making of pseudopotentials, density and projector powers, the sum over
lattice vectors in `kernel.line` (an FFT), `quadrature.shared`.

## What notices a change

* **Names.** `tools/lint/test_internal_imports_and_callbacks_lint.py` checks every name used across modules. It protects the forces only
  if they are in the tree where the tail is rewritten. Commit 306b3e04e removed five functions they use, and nothing said so.
* **Meaning.** One CPU test per pair, in the test file of the forward routine: the open pull, projected on the atomic basis, equals the kernel of
  `pull_program`; the closure per orbital equals `OrbitalBlocks.values` plus `atom_state_values`; the tail functional is
  linear in the moments; $\sum{\rm Tr}\,ZX=\sum f\langle n\vert Y\vert n\rangle$ if every grid point is an interpolation point; projector and ionic slopes against
  moved atoms.
* **Runs.** `GATE forces_closure` compares the value that is differentiated with the one in the energy (1e-7 today). `check_forces.sh` and
  `check_soc.sh` compare with exact derivatives in one and four minutes.

## Order

0. **Follow the tail branch.** Done for f81cdc72b: the forces use the pull of $\Sigma$'s tail on G rows (`empty_pull_for_crystal`,
   `pull_program`, `finish_and_fold_pull_g_program`, `expand_table_g_to_rbox_program`). The third got the option `with_constant`, the pull of a
   constant field, which only the forces need.
1. **One tree.** Force code and the pair tests go into the branch where the tail is rewritten.
2. The parts marked "now", one commit each. None touches a file of the sweep except `solvers/moment_tail`.
3. The parts marked "tail settled". Then the closure also differentiates `_orbital_functions_sharded`, which production runs.
   Today it differentiates `band_tail_moments.orbital_functions`, and that branch has no other caller left.
4. `forces_plan` in `stage_inventory`: $2N_\tau+18$ matrices per q, the fields of all q, and the largest stage.
5. One backward pass for ground state and exciton together: slopes add, K and $1-(1+K)^{-1}$ are made once. By count 150 of 755 s for
   108 atoms if both files are wanted, 240 s if only the sum is.

Every step must leave the force files as they are, to the last printed digit where no sum is reordered.

## Examined and left

* **The GW run in reverse, each stage with its own rule.** Only tables, fields and moments of the tail lie on the path of these energies.
  The k convolution of $\chi^0$, distributed products of three or more panels, and callbacks have no transpose. An automatic transpose
  of the closure loop would keep about 14 grid functions per pair of fields. A protocol for all stages adds about 100 lines and removes none.
* **LorraX's $\Sigma$ kernel for the stored bands.** Possible only for matrix elements between stored bands. The two largest products stay, because the parts
  outside the stored bands need the free leg. By count it adds more work than it saves.
* **New files for every part** (`psp/ground_state_response`, `solvers/conjugate_gradients`, ...). They would have one user. Move them when a second one comes;
  the distributed conjugate gradients would suit `psp/run_sternheimer`, which runs on one GPU.
