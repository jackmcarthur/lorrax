# Band-structure interpolation

`bandstructure.htransform` Interpolates DFT, G$_0$W$_0$, or QSGW band structures along a Brillouin-zone path, with optional spin, atomic-orbital, or orbital-moment coloring.
{: .page-summary }

Uses the [H-transform method](htransform.md) to evaluate band energies and optional band-character projections along a high-symmetry path; shared window, basis, and QP keys are on the [overview](htransform.md#keywords).
{: .lead }

## Running {: #run }

=== "Local"
    ```bash
    uv run python -u -m bandstructure.htransform -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source config/perlmutter/gpu_env.sh
    srun -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 \
      --gpus-per-node=4 src/ffi/cpp/select_gpu.sh \
      .venv/bin/python -u -m bandstructure.htransform -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    "$LORRAX_PY" -u -m bandstructure.htransform -i lorrax.toml  # in a copy of config/frontera/templates/gw_dev.sbatch
    ```

Add `[bands]` to your `lorrax.toml` (centroids and QP files are auto-discovered from the deck directory; legacy `[cohsex]` INI + `K_POINTS {crystal_b}` decks also work):

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[gw]
nval  = 13
ncond = 8

[bands]
kpath           = { points = ["G", "M", "K", "G"], n_per_segment = 20 }
# Non-hexagonal cells: use explicit crystal coords/labels instead of points:
# kpath         = { coords = [[0,0,0], [0.5,0,0], [0.5,0.5,0]], labels = ["G","X","M"], n_per_segment = 20 }
eqp_corrections = "auto"   # uses qp_wfn_rotations.h5 if [gw] calculation = "qsgw", else eqp1.dat
```

Override QP inputs on the CLI with `-wfn WFN_qp.h5`, `--qp-rotations qp_wfn_rotations.h5`, or `--eqp-file eqp1.dat`.

## Band character {: #character }

Set `[bands] color = [...]` (or repeat `--color`; requires a 2-component spinor WFN) to write `bands_<color>.png` and `band_operators_path.npz`:

- **Spin (`"spin"`):** $\langle\boldsymbol\sigma\cdot\hat{\mathbf n}\rangle$ along the QE-schema magnetization axis $\hat{\mathbf n}$ (default $z$).
- **Atomic orbital (`"orbital:d"`, `"orbital:Fe:d"`):** Weight on Löwdin-orthogonalized atomic orbitals (`s`/`p`/`d`/`f`, optionally per element) from `PP_PSWFC` in `*.upf` files in the deck directory.
- **Orbital moment (`"orbital"`):** Multiplet-averaged $\hat{\mathbf n}\cdot\mathbf m_{n\bk}$. Under `lorrax.toml`, `dipole_qsgw.h5` or `dipole.h5` is auto-discovered (or pass `--velocity`); see [Orbital magnetization](../theory/orbital-magnetization.md).

## Keywords {: #keywords }

### `kpath` / `K_POINTS {crystal_b}` {: .kw data-type="table | block" data-default="required for path" #k-points }
Accepts three `lorrax.toml` `[bands] kpath` forms (default `n_per_segment = 16`): `{ points = [...], n_per_segment = 20 }` (built-in labels `G`/`GAMMA`/`Γ`, `M`, `K`, `A`, `H`, `L` only), `{ coords = [[...]], labels = [...], n_per_segment = 20 }` (or `counts = [...]`), or `{ segments = [{ k = [...], n = 20, label = "G" }, ...] }`. Legacy INI decks use QE's `K_POINTS {crystal_b}` ($1 + \sum_{i<N} n_i$ points). Returned bands are the `nval + ncond` eigenstates with largest weight in the interpolated returned-window projector, sorted by energy.

Path & operator flags
{: .kw-group }

| Key / flag | Default | Meaning |
|---|---|---|
| `-o`, `--output-file`, `--plot` | `bandstructure.dat`, off | Band table output path; interactive matplotlib plot |
| `[bands] color` / `--color` | none | `spin`, `orbital`, or `orbital:[EL:]l` (repeatable) |
| `--velocity`, `--moments-grid` | auto for `orbital`, none | `dipole*.h5` matching the WFN; uniform `NX NY NZ` grid for `moments.txt` |
| `[gw] smearing` | unset (`1e-4` Ry step) | Fermi–Dirac $k_B T$ (eV in TOML; `occ_smearing_width_ry` in INI) for moment sums |

## Output format {: #output }

<div class="file-list" markdown>

`bandstructure.dat`
:   Path band energies (eV) relative to path VBM (insulators) or QE's DFT $E_F$ (metals).

`htransform.out`
:   `RESULTS` prints all bands if $\le 16$, else top 4 valence + 4 conduction bands around VBM, path gap, energy zero, and coincident coarse-$\bk$ error.

`bands_<color>.png`, `band_operators_path.npz`, `moments.txt`
:   Band-character plots, operator arrays, and uniform-grid spin moments.

</div>

### `bandstructure.dat` {: #bandstructure-dat }

Plain text: four header lines (`# energy_zero=VBM` for insulators, `# energy_zero=E_F (DFT)` for metals from QE `data-file-schema.xml`), then `idx_k idx_b kx ky kz s energy_eV` (0-based path index, window-relative band `idx_b` = absolute `b0 + idx_b`, crystal coords, cumulative arc length `s`, shifted energy in eV):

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
    - Unrecognized label in `kpath.points` (use `coords`+`labels`); metal WFN lacking a matching `data-file-schema.xml` with `fermi_energy`; subspace-selection tie wider than the multiplet tolerance.
    - `--velocity` paired with `--eqp-file`/`--qp-rotations`; `--color orbital` without velocity; non-spinor WFN (`nspinor != 2`) with any `--color`, `--velocity`, or `--moments-grid`; `--color`/`--plot` without a path; `--color orbital:[EL:]l` without `*.upf` files; `--moments-grid` top band occupied above $10^{-6}$ (raise `ncond`).

Shared window, basis, and QP checks are on the [overview](htransform.md#refusals).
