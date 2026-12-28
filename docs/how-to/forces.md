# Forces from a GW or BSE run

From a finished GW and BSE run to forces on the atoms: in the ground state, with RPA in place of the PBE xc energy,
and for excited electrons and holes ([theory, accuracy, limits](../theory/rpa-forces.md); [keys](../input_reference.md#forces)).

## What the run needs {#needs}

- **DFT.** PBE, scalar orbitals, a gap, norm-conserving pseudopotentials with nonlocal projectors. The SCF and the
  NSCF run use the same k grid, and it contains Γ. Set `tprnfor = .true.` in the SCF run for the DFT forces.
  Excited states need a WFN made with `nosym = .true.` and `noinv = .true.`, for the whole chain.
- **GW.** One-shot, tangential W, the band tail on (INI: `qp_solver = one_shot_dft`, `compute_mode = tangential`). Stored
  bands up to about 40 eV above the occupied states, and 60 to 150 interpolation points per occupied band ([accuracy](../theory/rpa-forces.md#accuracy)):

```toml
[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
number_bands         = 60      # an example; number_bands_sigma does not enter the forces
w_band_tail          = true
write_zeta           = true    # keeps tmp/zeta.h5, which a restart with the band tail reads
```

## Ground state {#ground}

Add three keys and run `lorrax gw` again. Without `tmp/zeta.h5` leave out `restart`. The forces come before the screening
stage. Without `forces_only` the run then goes on as an ordinary GW run.

```toml
rpa_forces  = true
forces_only = true
restart     = true
```

## Excited states {#excited}

Run the BSE on the GW k grid (no `kgrid_fine`), Tamm–Dancoff, with `[bse] write_eigenvectors = true`. After a
one-shot GW run its amplitudes are between DFT bands, as they must be. Then name the file and the exciton in
`[gw]`, and run `lorrax gw` again with `forces_only` and `restart` as above:

```toml
gw_density_file  = "eigenvectors.h5"   # a relative path counts from the deck
gw_density_state = 1                   # counts from 1, the lowest exciton
```

**A mixture, or single carriers.** `gw_density_file` also takes an HDF5 file with a dataset `density`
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

An `eigenvectors.h5` gives a weight to every band of the BSE window. The run leaves out the smallest ones, together 0.2 %
of the electrons or of the holes. One of the others deeper than 0.75 of the gap makes it take W next to the real axis and
broaden every pair ([why](../theory/exciton-forces.md#rule)).

## Size {#size}

About 100 atoms with 25,000 interpolation points fit on four nodes with 16 A100. The number of GPUs must be a square.
Take the nodes with 80 GB per GPU: a sheet of 108 atoms used up to 34 of 40 GB.
The ground state took 5 to 9 minutes, an electron and a hole at the band edges 7 to 16
([steps](../theory/rpa-forces.md#cost)). Start with 16 atoms, or with `forces_only` on the final cell: it stops before W.

## Output {#output}

Text files beside the deck, one line per atom in the order of the WFN, forces in eV/Å:

| file | columns after atom number and Z |
|---|---|
| `rpa_forces.dat` | x, y, z of the sum to add to the DFT forces; of its part $E_x-E_{xc}$; of its part $E_c$ |
| `gw_density_forces.dat` | x, y, z of the force of the carriers. The header lists the sums of their weights times $\varepsilon_{\rm DFT}$, $-V_{xc}$, $\Sigma_x$ and $\Sigma_c$ and the total, in eV, without the terms of $q+G=0$ |

Neither file contains the DFT forces. Quantum ESPRESSO prints those in Ry/bohr, 1 Ry/bohr = 25.711 eV/Å.

- Ground state: DFT forces + first three force columns of `rpa_forces.dat`.
- Excited state: the ground-state forces, DFT or RPA, + pairs per cell × `gw_density_forces.dat`. The attraction of
  electron and hole is [not in it](../theory/exciton-forces.md#missing).

**Check.** Rank 0 prints the largest component of every force and the sum over the atoms to its standard output. Exact
forces sum to zero. A large sum means a large error: take more interpolation points or more stored bands.
