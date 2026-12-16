# Band-structure interpolation

`lorrax bands` (`bandstructure.htransform`) Interpolates DFT, G$_0$W$_0$, or QSGW band structures along a Brillouin-zone path, with optional spin, atomic-orbital, or orbital-moment coloring.
{: .page-summary }

The standalone [H-transform utility](htransform.md) evaluates band energies and optional band-character projections along a high-symmetry path from a coarse-grid calculation. Shared window, basis, and quasiparticle keys are documented on the [overview](htransform.md#keywords).
{: .lead }

## Running {: #run }

=== "Local"
    ```bash
    lorrax bands
    ```
=== "Perlmutter"
    ```bash
    module load lorrax    # or: source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax bands
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m bandstructure.htransform -i lorrax.in
    ```

When `lorrax.in` sits in the current directory, `-i lorrax.in` can be omitted (`lorrax bands`). Add a `[bands]` section to your existing `lorrax.in` (parsed as TOML; `lorrax.toml` also accepted); interpolation-point tables (`interp_points.dat` or legacy `centroids_frac_*.txt`) and quasiparticle files are discovered automatically from the deck directory, and legacy `[cohsex]` INI decks with `K_POINTS {crystal_b}` blocks remain supported:

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[gw]
nval  = 13
ncond = 8

[bands]
kpath           = { points = ["G", "M", "K", "G"], n_per_segment = 20 }
# Non-hexagonal cells: pass explicit crystal coordinates and labels instead:
# kpath         = { coords = [[0,0,0], [0.5,0,0], [0.5,0.5,0]], labels = ["G","X","M"], n_per_segment = 20 }
eqp_corrections = "auto"   # reads sigma_mnk.h5 (/qp_rotations) for QSGW, else eqp1.dat
```

You can override quasiparticle inputs on the command line with `-wfn WFN_qp.h5`, `--qp-rotations sigma_mnk.h5` (or legacy `qp_wfn_rotations.h5`), or `--eqp-file eqp1.dat`.

## Band character {: #character }

Set `[bands] color = [...]` or repeat `--color` on a two-component spinor wavefunction to write `bands_<color>.png` plots and `band_operators_path.npz`:

| `color` value | Quantity plotted | Extra input |
|---|---|---|
| `"spin"` | $\langle\boldsymbol\sigma\cdot\hat{\mathbf n}\rangle$ along the magnetization axis $\hat{\mathbf n}$ from the QE schema (default $z$) | None |
| `"orbital:d"`, `"orbital:Fe:d"` | Weight on Löwdin-orthogonalized `s`, `p`, `d`, or `f` atomic orbitals (optionally restricted to one element) | `*.upf` (`PP_PSWFC`) in the deck directory |
| `"orbital"` | Multiplet-averaged band orbital moment $\hat{\mathbf n}\cdot\mathbf m_{n\bk}$ ([Orbital magnetization](../theory/orbital-magnetization.md)) | Auto-probes `dipole_qsgw.h5`, then `onebody.h5` (`/dipole`), then legacy `dipole.h5` (or `--velocity`) |

## Keywords {: #keywords }

### `kpath` / `K_POINTS {crystal_b}` {: .kw data-type="table | block" data-default="required for path" #k-points }

In `lorrax.in`, `[bands] kpath` accepts three forms (with `n_per_segment = 16` by default). Hexagonal cells can use shorthand point names via `{ points = ["G", "M", "K", "G"], n_per_segment = 20 }`, recognizing `G`/`GAMMA`/`Γ`, `M`, `K`, `A`, `H`, and `L`. General crystals specify explicit fractional coordinates through `{ coords = [[...]], labels = [...], n_per_segment = 20 }` (or per-segment `counts = [...]`) or `{ segments = [{ k = [...], n = 20, label = "G" }, ...] }`.

Legacy INI decks use Quantum ESPRESSO's `K_POINTS {crystal_b}` block, where each corner's integer count gives the number of steps along the segment starting at that corner, yielding $1 + \sum_{i<N} n_i$ points in total. Along any path, LORRAX returns the `nval + ncond` eigenstates with the largest weight in the interpolated returned-window projector, sorted by energy.

Path & operator flags
{: .kw-group }

| Key / flag | Default | Meaning |
|---|---|---|
| `-o`, `--output-file`, `--plot` | `bandstructure.dat`, off | Band table output path; interactive matplotlib preview |
| `[bands] color` / `--color` | none | Band-character coloring: `spin`, `orbital`, or `orbital:[EL:]l` |
| `--velocity`, `--moments-grid` | auto for `orbital`, none | `dipole_qsgw.h5`, `onebody.h5` (`/dipole`), or legacy `dipole.h5` matching the WFN; uniform `NX NY NZ` grid for `moments.txt` |
| `[gw] smearing` | unset (`1e-4` Ry step) | Fermi–Dirac $k_B T$ for moment sums (eV in TOML; `occ_smearing_width_ry` in INI) |

## Output format {: #output }

<div class="file-list" markdown>

`bandstructure.dat`
:   Interpolated band energies along the path in eV, referenced to the path VBM for insulators or QE's DFT $E_F$ for metals.

`htransform.out`
:   Summary table listing all returned bands when there are at most 16 (otherwise the top 4 valence and 4 conduction bands around the VBM), together with the path gap, energy zero, and coincident coarse-$\bk$ check.

`bands_<color>.png`, `band_operators_path.npz`, `moments.txt`
:   Colored band plots, raw path operator arrays, and uniform-grid spin moments.

</div>

### `bandstructure.dat` {: #bandstructure-dat }

Each file is a plain-text table beginning with four comment headers that report `# energy_zero=VBM` for insulators or `# energy_zero=E_F (DFT)` for metals. Each data row gives the 0-based path index `idx_k`, window-relative band index `idx_b` (absolute band `b0 + idx_b`), crystal coordinates, cumulative arc length `s`, and shifted energy in eV:

```text
# idx_k idx_b kx ky kz s energy_eV
# energy_reference_eV=10.523410000000001
# energy_zero=VBM
# absolute_band_window=[0,21) fit_bands=25 guard_bands=4
   0    0  0.00000000  0.00000000  0.00000000  0.00000000 -11.94512031
   0    1  0.00000000  0.00000000  0.00000000  0.00000000  -0.00008112
```

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - Unrecognized label in `kpath.points` (use `coords` and `labels` for non-hexagonal cells), a metal wavefunction lacking a matching `data-file-schema.xml` with `fermi_energy`, or a band-selection tie wider than the multiplet tolerance.
    - Non-spinor wavefunction (`nspinor != 2`) combined with `--color`, `--velocity`, or `--moments-grid`, or `--color`/`--plot` requested without a path.
    - `--velocity` paired with `--eqp-file` or `--qp-rotations`, `--color orbital` without a velocity file (`dipole_qsgw.h5`, `onebody.h5`, or `dipole.h5`), `--color orbital:[EL:]l` without `*.upf` files in the deck directory, or `--moments-grid` with a top band occupied above $10^{-6}$ (raise `ncond`).

Shared window, basis, and quasiparticle checks are listed on the [overview](htransform.md#refusals).
