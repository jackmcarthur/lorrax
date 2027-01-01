# Forces from a GW or BSE run

From a finished GW and BSE run to forces on the atoms: in the ground state, with RPA in place of the PBE xc energy,
and for excited electrons and holes ([theory, accuracy, limits](../theory/rpa-forces.md); [keys](../input_reference.md#forces)).

## What the run needs {#needs}

- **DFT.** PBE (`nlcc = true` by default preserves nonlinear core XC when pseudopotentials carry a core charge), one spin channel or nonmagnetic spinors with spin–orbit coupling, a gap, `sys_dim = 2` or `3`, norm-conserving pseudopotentials with nonlocal projectors. The SCF and the
  NSCF run use the same k grid, and it contains Γ. Set `tprnfor = .true.` in the SCF run for the DFT forces.
  Excited states need a WFN made with `nosym = .true.` and `noinv = .true.`, for the whole chain.
- **GW.** One-shot, tangential W, the band tail on (INI: `qp_solver = one_shot_dft`, `compute_mode = tangential`), with the
  [settings below](#settings):

```toml
[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
number_bands         = 60      # an example; number_bands_sigma does not enter the forces
w_band_tail          = true
write_zeta           = true    # keeps tmp/zeta.h5, which a restart with the band tail reads
```

## Settings for any insulator {#settings}

1. **Stored bands up to 55 eV above the valence edge**, no more. Their number follows from the volume of the cell alone, about one orbital per 5 bohr³
   in a solid and per 6 to 7 in a sheet with its vacuum, and twice that for spinors. Let the NSCF run make a few more, then count them in the WFN.
   With bands to 35 to 41 eV the $E_c$ force was 1.7 % off in CO, 1.1 % in GaAs and 2.2 % in hBN.
2. **Interpolation points by tolerance, for exactly these bands:** `lorrax interp-points` with `p_tolerance = 5.0` (meV) and the `number_bands` of the run. Never raise
   `number_bands` with old points: with 1 to 2 points per band the $E_c$ force of silicon was 1 to 11 % off, although more bands were stored.
   Oxygen needs this more than other atoms. In 184 atoms of an aluminosilicate, with 12,800 of the 21,890 points that `interp-points` predicts and bands up to 32 eV, twice the points change
   the $E_c$ force on O by 6 % (0.04 eV/Å, rms), and so do twice the bands with these points ([numbers](../theory/rpa-forces.md#accuracy)).
   In 46 atoms of the same material the $E_c$ force on O was 5 % off with 25 points per occupied band, 1.2 % with 50 and about 0.5 % with 100.
3. **Everything else stays at its default.** Frequencies and times follow from the gap.
4. **Look at what the run says about itself:** the edge of the stored bands, and the sum of each force over the atoms, which should vanish. The run warns below
   45 eV and when the per-atom RMS net-force error ($|\sum F|/\sqrt{3}\,N_{\rm at}$) exceeds 5 % of the RMS force. Symmetry can make the sum zero, and a small sum does not prove the $E_c$ part.
5. **Repeat the ground-state pass once with `p_tolerance = 2.0`.** The change is the error of the points. It costs minutes, because nothing before W is needed.
6. **Compare total energies of different geometries only with the same number of points and of stored bands,** both given by hand. A tolerance picks another number of points for every geometry, and
   an edge counted from the valence band another number of bands. In a cell of 46 atoms with $E_c=-408.6$ eV, $E_c$ fell by 1 meV per point (1.25 eV between tolerances of 5 and 2 meV) and by 5 meV per
   stored band, 0.17 eV from 874 to 907. Set `force_frequencies` by hand as well, because the run takes more of them at a smaller gap.
   What the points leave out follows [one law](../theory/rpa-forces.md#total) for all geometries, to about 0.1 eV here. The forces changed by 0.007 eV/Å and the exciton energies by 3 meV, so integrate the
   forces along a path as well.

These settings, none adjusted, against exact derivatives in four cells with displaced atoms (soft, with a 3d shell, a polar sheet, a sheet with 4s4p semicore and
spin–orbit coupling):

| error of | Si | GaAs | hBN sheet | MoS₂ sheet |
|---|---|---|---|---|
| $E_x-E_{xc}$ | 0.1 % | 1.0 % | 1.1 % | 0.4 % |
| $E_c$ | 0.06 % | 0.5 % | 2.2 % | 0.2 % |
| electrons and holes | 1.9 % (3.1 and 2.5 eV deep), 2.4 % (2.8 eV) | | 0.3, 0.1, 1.9 % (2.6, 3.7, 5.3 eV) | gap at K: 3 of 88 meV/bohr |
| for comparison, bands to 30 eV, 10 points per band: $E_c$ | 0.2 % | 0.6 % | 4.6 % | 0.1 % |
| bands to 45 eV, 5 points per band: $E_x-E_{xc}$ | 4.4 % | 7.4 % | 0.8 % | 1.9 % |

## Ground state {#ground}

Add three keys and run `lorrax gw` again. Without `tmp/zeta.h5` leave out `restart`. The forces come before the screening
stage. Without `forces_only` the run then goes on as an ordinary GW run.

```toml
rpa_forces  = true
forces_only = true
restart     = true
```

`rpa_forces_outside = true` adds to $E_c$ and to its force the pairs of transitions into omitted bands whose products the interpolation vectors do not
span ([equations and numbers](../theory/rpa-forces.md#outside)). Without it $E_c$ changes by 110 to 400 meV per two atoms between 50 and 200 points per occupied
band, with it by 30 meV or less, and the $E_c$ force on atoms with a hard shell (O, Na, Ga) hardly depends on the point set: with 100 points and six stored bands
per occupied band two sets differ by 0.0001 to 0.001 eV/Å instead of 0.003 to 0.010. It is off by default and changes nothing for carriers and excitons.

With `head_correction = "full"`, the default, the forces hold the [cell of the k grid around Γ](../theory/rpa-forces.md#head). It falls as one over the
number of k points, but on a coarse grid it can be the largest part of the correction, and with a small gap at Γ it means nothing
there. Check the forces on two grids. Excitons do not contain it, single electrons and holes do.

## Excited states {#excited}

Three runs, each on the files of the one before.

**1. GW**, one-shot, as above, with `write_zeta = true`. If the deck has [`band_tail = true`](../theory/band-tail.md#settings), name `band_tail_moments = 4`,
`band_tail_outside = false` and `band_tail_exact = false` as well (or a force key, such as `exciton_weights`): the force pass knows four moments only, and $W(0)$ of the BSE and of the force
pass must come from one closure. Otherwise the BSE gets a $W(0)$ with five moments, and the force pass refuses it only if the attraction differs by more than 5 % and by more
than 0.02 eV (`GATE exciton_gradient_screening`).

**2. BSE** on its restart file, Tamm–Dancoff, on the GW k grid (no `kgrid_fine`) and with its energies:

```toml
[bse]
eqp_corrections   = "eqp0.dat"   # the energies the force pass differentiates, without the factor Z
exciton_weights   = [1.0]        # of the lowest states; [0.0, 1.0] is the second one, [0.5, 0.5] a mixture
```

`exciton_weights` writes `exciton_gradient.h5`: the amplitudes of these excitons, their density matrix and where electron and hole are relative to each other.
The weights are divided by their sum; degenerate excitons must be given equal weights (`GATE exciton_weights_degeneracy`). One force pass serves any mixture; each
exciton with a weight adds one product with all fields to it, two at Γ if its amplitude is complex ([cost](../theory/exciton-forces.md#kernel)).

**3. The force pass**, `lorrax gw` again:

```toml
[gw]
gw_density_file = "exciton_gradient.h5"   # a relative path counts from the deck
forces_only     = true
restart         = true
```

`gw_density_forces.dat` is then minus the gradient of the exciton energy, [exchange and attraction
included](../theory/exciton-forces.md#kernel). Rank 0 prints that energy next to the one of the BSE run; they differ by some
meV in small cells and by 0.02 to 0.06 eV for defects in hackmanite with 184 and 368 atoms. With both `rpa_forces = true` and `gw_density_file` one run writes both
files (`rpa_forces.dat` and `gw_density_forces.dat`) and prepares orbitals, fields, and closure once. For other excitons repeat steps 2 and 3. Keep `restart`: without it
step 3 replaces `tmp/interactions.h5` by one without $W$, and step 2 stops.

### Quasiparticle states instead of DFT bands {#quasiparticle}

One-shot GW gives every band an energy and keeps its orbital. If the DFT start has the wrong orbital at the gap, a defect level or the end of a charge transfer, that can be
wrong by up to 1 eV. Then let the BSE take the eigenstates of the whole quasiparticle matrix between the bands of the $\Sigma$ window, which the GW run leaves in
`sigma_mnk.h5` ([theory and test](../theory/exciton-forces.md#active)):

```toml
[bse]
eqp_corrections = "sigma_mnk.h5"   # an .h5 file: energies and mixing; INI: qp_rotations_file
exciton_weights = [1.0]
```

Step 3 stays as it is: `exciton_gradient.h5` brings the mixing along. The states mix only inside the window, so let it reach some 10 eV beyond the bands of the exciton. The WFN needs
every k point (`nosym`, `noinv`), as for all excited states.

**When a filled and an empty level come close**, as at the end of a charge transfer, diagonalize the two kinds apart ([why](../theory/exciton-forces.md#active)):

```bash
python -m bse.qp_apart sigma_mnk.h5 sigma_apart.h5 --occupied 543
```

and give the new file as `eqp_corrections` (INI: `qp_rotations_file`). `exciton_gradient.h5` carries what the forces need. At a GW gap of several eV both files give the same excitons to about 10 meV.

### A DFT run without a gap {#no-gap}

At the atoms of an excited state PBE can put the filled level next to an empty one or above it, and the closed shell that GW starts from does not converge.

**Keep the filling by hand.** `occupations = 'from_input'` in `pw.x` (one k point only) names the filled bands, the level that stays empty among them. Start it from the density and the orbitals
of a run that has this filling, not from random ones. Then write the WFN with the filled bands first, and lower their level in $G$ and $W$ until it lies below the empty ones, best to where GW puts it:

```toml
[gw]
level_shift = "542-543: -3.2"   # eV, bands from 1
```

Density and orbitals stay those of PBE. How far the level moves matters little: 2 eV changed the lowest exciton by 0.11 eV in 46 atoms (below) and by 0.14 eV in 184 atoms.

**For forces move only the level in question.** The orbitals respond with the moved levels. For one level of 543 that is a small error; the force along a path agreed with the slope of the exciton energies to 1 % at the
coloured form of hackmanite (184 atoms). With all filled levels 3.2 eV lower the whole crystal screens too little: the forces on O came out 0.7 times and those on Cl with the wrong sign, while the energies stay meaningful.

**Iterate to self-consistency with this filling.** LORRAX takes the Hartree potential from the orbitals of the WFN, the levels come from the density that QE had. Orbitals of a single `bands` run in the
potential of another density bring both apart. The run warns when they are (`w_band_tail_start`: mean $\vert\langle n\vert H-\varepsilon_n\vert n\rangle\vert$ of the filled levels above 2 mRy). With several k points,
where `from_input` is not possible, repeat: orbitals from a `bands` run, density of the levels to be filled, mixing, next `charge-density.hdf5`; six rounds were enough.

**A local potential is second best.** `energy_pseudo_dir` names the real pseudopotentials when the DFT run had other *local* ones, for example a repulsive Gaussian in an empty site as the
pseudopotential of an atom without charge and projectors. Make `kin_ion.h5` with the real ones too. The potential itself is taken out of all energies. The density that it leaves is not: one-shot
GW keeps it in the Hartree potential. The same 46 atoms, an S₂ pair and an electron that has moved to an empty site next to it:

| start | GW gap (eV) | lowest exciton (eV) | gap in QSGW from this start (eV) |
|---|---|---|---|
| filling by hand, self-consistent, level lowered by 3.2 eV | 1.09 | −0.03 | |
| the same, orbitals only one step from the density of the next row | 1.56 | 0.42 | 2.42 |
| Gaussian of 0.7 Ry in the empty site | 1.28 | 0.18 | 2.57 |
| the same, level lowered by 2 eV | 1.28 | 0.07 | |
| flat well of 0.35 Ry on S₂ | 0.08 | −1.38 | 1.96 |

Self-consistency matters as much as the potential. A potential where hardly any electrons are costs 0.2 eV here, one on the filled level 1.4 eV. The last column does not depend on the start
except through the 45 empty bands that may mix. Use the quasiparticle states above in any case.

### Weights alone {#weights}

Without the interaction of electron and hole, `gw_density_file` takes the `eigenvectors.h5` of a BSE run
(`write_eigenvectors`), whose amplitudes must be between DFT bands, and the number of the exciton:

```toml
gw_density_file  = "eigenvectors.h5"
gw_density_state = 1                   # counts from 1, the lowest exciton
```

**Single carriers, or many excitons.** It also takes an HDF5 file with a dataset `density`
`(n_k, n_bands)` for the lowest bands of the WFN: electrons positive, holes negative. For one pair per cell they sum
to 1 and −1 over all k and bands. A dataset `kpts` (crystal) allows any order of k. This averages many excitons with
the probabilities `prob`, one number per exciton in the file, for example the light that each absorbs:

```python
import h5py, numpy as np
with h5py.File("eigenvectors.h5") as f, h5py.File("weights.h5", "w") as out:
    a2 = (f["exciton_data/eigenvectors"][0, ..., 0, :] ** 2).sum(-1)   # (exciton, k, c, v), v from the top down
    a2 = np.einsum("s,skcv->kcv", prob / prob.sum() / a2.sum((1, 2, 3)), a2)
    p = np.hstack([-a2.sum(1)[:, ::-1], a2.sum(2)])                    # holes, then electrons
    out["density"] = np.pad(p, ((0, 0), (n_occ - a2.shape[2], 0)))     # n_occ: occupied bands of the WFN
    out["kpts"] = f["exciton_header/kpoints/kpts"][()]
```

A BSE file gives a weight to every band of the BSE window. The run leaves out the smallest ones, together 0.2 %
of the electrons or of the holes. One of the others deeper than 0.75 of the gap makes it take W next to the real axis and
broaden every pair ([why](../theory/exciton-forces.md#rule)).

## Dynamics {#dynamics}

A trajectory is a loop over complete runs: SCF, NSCF, points, and for an exciton GW, BSE and its gradient, then one force pass with `rpa_forces = true` and `gw_density_file`. What a CO molecule needed to conserve energy
([ground state](../theory/rpa-forces.md#accuracy), [exciton](../theory/exciton-forces.md#accuracy)):

1. **The total energy** is that of `pw.x`, plus what the header of `rpa_forces.dat` tells to add, plus the energy of the exciton (`eigenvalues.dat`), plus the kinetic energy of the atoms.
2. **The same numbers of points, stored bands and functions in the fit (`zeta_rank`) and the same `force_frequencies` at every step**, all given by hand. Take `zeta_rank` about 7 % below the `effective rank` that the log of the first step reports, because the number falls by up to 6 % on the way:
    it takes two thirds of the scatter out of $E_c$ ([numbers](../theory/rpa-forces.md#accuracy)). Choose the points anew at every step, for the bands of the run. Bands up to 35 eV conserved the energy of CO
    about as well as bands up to 62 eV ([numbers](../theory/rpa-forces.md#accuracy)). Where the highest stored band and the next one come closer than 1 meV, GW stops (`BandWindowDegeneracyError`). Take one band more for this step.
3. **Take the common force of all atoms out,** with the masses as weights. The code prints it and leaves it in.
4. **Follow an exciton by its character, not by its number.** Excitons of other symmetry cross it. The next one is that with the largest

    $$
    \Bigl|\sum_{cv,c'v'}A_{cv}^*\,\langle c\vert c'\rangle\,A'_{c'v'}\,\langle v'\vert v\rangle\Bigr|^2 ,
    $$

    with the amplitudes $A$ and $A'$ from `eigenvectors.h5` (`write_eigenvectors`; valence bands count from the top down) and the orbitals from the WFN of both steps. Give its place to `exciton_weights`, `[0.0, 1.0]` for the second.
5. **Leave deep bands such as O 2s out of the BSE window** (`number_val_bands_fine`). A hole there needs $W$ next to the real axis over 20 eV, whatever its weight, and stops the run.

Several runs side by side on one node need CPU cores of their own, 16 per GPU. `srun --overlap` with a small `-c` gives all of them the same cores, and the integration rules then take a minute instead of two seconds.

## Size {#size}

About 100 atoms with 28,000 interpolation points fit on four nodes with 16 A100. The number of GPUs must be a square.
`MEMORY PLAN` prices the force pass across its four sub-stages (`forces.orbitals`, `forces.matrices`, `forces.bands`,
`forces.closure`, omitting GW screening and $\Sigma$ when `forces_only = true`).
Take the nodes with 80 GB per GPU and `memory_per_device_gb = 70` for the force pass: then the matrices stay on the GPUs between the
stages. With less they wait in host memory, for 368 atoms and 20,000 points on four GPUs 90 GB per process, and on disk where a node does not have
that much. 184 atoms with 12,800 points took 310 s on four GPUs with 60 GB each and 391 s with 35 GB. 368 atoms with 20,000 points run on one node with
`memory_per_device_gb = 50`: 27 minutes, against 7 on four nodes. That needs a node with 512 GB of host memory (100 GB per process); one with 256 GB
stops the run. A sheet of 108 atoms took 6 minutes for the ground state and 8 for the lowest exciton level, 13 for both in one run, and 16.5 on cards with 40 GB
([steps](../theory/rpa-forces.md#cost)). One node holds the force pass as well, but takes several times as long. Start with 16 atoms, or with `forces_only` on the final cell: it stops before W.

For excitons the GW run before is the larger one, because the BSE needs its self-energies: 18 minutes for that sheet on the same GPUs, with
`memory_per_device_gb = 30` and at most 27 GB per GPU, so cards with 40 GB are enough. The BSE and its slopes are small beside it: 27 s there, and
60 excitons of a 16-atom cell took under a second.

## Output {#output}

Every force run writes a structured HDF5 archive **`forces.h5`** (Schema v1, atomic commit-receipt guarded with `lorrax_io_committed = 1`) beside the human-readable text tables (forces in eV/Å, one line per atom in WFN order):

| file | contents |
|---|---|
| `forces.h5` | Schema v1 HDF5 archive (`sign_convention = "force = -dE/dR"`): `/system/` (cell, reciprocal lattice, fractional/bohr/Å coordinates, atomic numbers and symbols), `/calculation/` (k/q grids, frequencies/times, `/calculation/band_tail/` kept/dropped mask and receipt, `/calculation/timings_s/`), and `/states/<name>/` (`total_force` in Ry/bohr, `total_force_ev_a` in eV/Å, `components/` with `exchange_minus_xc`, `rpa_correlation`, `local_ionic_nlcc`, `nonlocal`, `nonlocal_explicit`, `energies/`, and `diagnostics/` with ASR & CG residuals) |
| `rpa_forces.dat` | x, y, z of the sum to add to the DFT forces; of its part $E_x-E_{xc}$; of its part $E_c$. The header notes that each individual part omits a cancelling finite-$\Gamma$ piece and is meaningful only in their sum (and records `energy_pseudo_dir` when used), and the energy that belongs to these forces, what to add to the total energy of the DFT run. Do not build it with the "xc contribution" of `pw.x`, which contains the [core charge](../theory/rpa-forces.md#slope) |
| `gw_density_forces.dat` | x, y, z of the force of the carriers, or of the excitons (plus `gw_density_forces_<name>.dat` per state when evaluating multiple states in one pass). The header lists the parts of the energy and their sum, in eV: weights times $\varepsilon_{\rm DFT}$, $-V_{xc}$, $\Sigma_x$, $\Sigma_c$ and the head of `head_correction = full`, and with a BSE file exchange and attraction instead of the head. `H - levels` is what $\langle H\rangle$ of the ground state, whose slope the force is, has more than the levels in the WFN: up to 0.3 eV for a state in an empty cage, because QE cuts the core charge at its density cutoff and the force pass does not |

**Reading `forces.h5` in Python / ASE:**

```python
from ase import Atoms
from file_io import read_forces_h5

data = read_forces_h5("forces.h5")
atoms = Atoms(symbols=data["system"]["atom_symbols"],
              scaled_positions=data["system"]["atom_positions_crys"],
              cell=data["system"]["cell_ang"], pbc=True)
f_rpa_ev_a = data["states"]["rpa"]["total_force_ev_a"]   # shape (nat, 3), F = -dE/dR
```

### Multiple excited states in one pass (`ForceSession`) {#multi-state}

To amortize the ground-state preparation (`Preparation`), orbital tables, Coulomb frame, and $\chi^0(\tau)$ stack across RPA and multiple excited states, pass multiple files or states in the deck (or use a single HDF5 container with `/states/<label>/density` datasets):

```toml
[gw]
rpa_forces       = true
gw_density_file  = ["ex1_gradient.h5", "ex2_gradient.h5"]   # INI: comma-separated paths
gw_density_state = [1, 2, 3]                                # INI: "1, 2, 3" or "1-3" (for eigenvectors.h5)
forces_only      = true
```

`ForceSession` evaluates RPA and each carrier/exciton state sequentially with strictly separate trial vectors (so RPA and carriers never share $K$/$S$), then calls `Preparation.update_carriers` to recompute only the carrier closure and stored moments (rows `4..7`) for states `1..M-1`, storing every state under `/states/<name>/` in `forces.h5` (and printing a 92-column milestone card in `gwjax.out` with basis, band-tail kept/dropped count, CG steps/residuals, ASR check, component breakdown, and per-atom forces — all atoms for $N_{\rm at} \le 32$, or top 16 by $|F|$ pointing to `forces.h5` for larger cells). Multiple `forces.h5` files from identical geometry/basis/physics runs can also be combined atomically with `file_io.merge_forces_h5` (guarded by `system_basis_fingerprint`).

Neither `rpa_forces.dat` nor `gw_density_forces.dat` nor `forces.h5` contains the DFT forces. Quantum ESPRESSO prints those in Ry/bohr, 1 Ry/bohr = 25.711 eV/Å.

- Ground state: DFT forces + first three force columns of `rpa_forces.dat` (or `forces.h5:/states/rpa/total_force_ev_a`).
- Excited state: the ground-state forces, DFT or RPA, + pairs per cell × `gw_density_forces.dat` (or `forces.h5:/states/<name>/total_force_ev_a`). Its header says
  whether the attraction of electron and hole is in it.

**Check.** Rank 0 prints the 92-column per-state force card to `gwjax.out` along with the largest component and the acoustic-sum-rule (ASR) net-force check. Exact
forces sum to zero. A large sum means a large error: take more interpolation points or more stored bands.
