# Band-structure interpolation

`lorrax bands` (`bandstructure.htransform`) Interpolates DFT, $G_0W_0$, or QSGW band structures and spin/orbital character along Brillouin-zone paths.
{: .page-summary }

`lorrax bands` evaluates high-symmetry paths directly from a coarse `WFN.h5`, writing `bands.out` and `bandstructure.dat` while caching `interp_basis_<N>.h5`. Respect the [H-transform](htransform.md) band-window contract: always fit **from band 1 (all valence bands)**—dropping deep semicore states only across a verified $\ge 3.0\text{ eV}$ gap—plus **at least 4 protecting conduction guard bands** above the plotted window (`lorrax bands` appends 4 automatically via `--guard-bands`).
{: .lead }

## Running {: #run }

```bash
lorrax bands                                  # local; reads ./lorrax.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax bands # Perlmutter
```

Add `[bands]` to `lorrax.in`; `interp_points.dat` and GW outputs are discovered automatically:

```toml
[system]
coulomb_truncation = "slab"
kgrid              = [6, 6, 1]

[gw]
nval  = 13   # all valence bands from band 1
ncond = 8    # +4 guard bands added automatically

[bands]
kpath        = ["G", "M", "K", "G"]
kpath_points = 30
# Cubic/general lattices:
# kpath      = [[0.5, 0.5, 0.5, "L"], [0.0, 0.0, 0.0, "G"], [0.0, 0.5, 0.5, "X"]]
# eqp_corrections = "auto" by default; set "dft" for bare DFT bands
```

## Path syntax and keywords {: #keywords }

<span id="k-points"></span>**`kpath` and `kpath_points`** (default `30` points per segment) accept unambiguous hexagonal labels (`["G", "M", "K", "G"]`: `G`/`GAMMA`/`Γ`, `M`, `K`, `A`, `H`, `L`) or inline fractional coordinates (`[[0.5, 0.5, 0.5, "L"], [0.0, 0.0, 0.0, "G"], [0.0, 0.5, 0.5, "X"]]`). Each inline vertex accepts `[kx,ky,kz]`, `[kx,ky,kz,"Label"]`, or `[kx,ky,kz,"Label",n_pts]`; explicit `coords` or `segments` tables also work.

<span id="eqp_corrections"></span>**`eqp_corrections`** defaults to `"auto"`, selecting `sigma_mnk.h5` (`/qp_rotations`) on QSGW or `eqp1.dat` on $G_0W_0$, and falling back to DFT when neither is present. Set `"dft"` to interpolate unshifted DFT bands beside finished GW outputs, or pass an explicit `.h5` or `.dat` path. CLI overrides include `-o` (`bandstructure.dat`), `--report-file` (`bands.out`), `--plot`, `--velocity`, and `--moments-grid NX NY NZ` (writing `moments.txt` at `[gw] smearing` in eV).

## Band character {: #character }

For spinor wavefunctions (`nspinor = 2`), setting `[bands] color` (string or list, or repeatable `--color`) writes `bands_<color>.png` and `band_operators_path.npz`:

| `color` | Quantity | Extra input |
|---|---|---|
| `"spin"` | $\langle\boldsymbol{\sigma}\cdot\hat{\mathbf n}\rangle$ along QE's magnetization axis | None |
| `"orbital:d"`, `"orbital:Fe:d"` | Löwdin `s`/`p`/`d`/`f` atomic weight | `*.upf` (`PP_PSWFC`) |
| `"orbital"` | Orbital moment $\hat{\mathbf n}\cdot\mathbf{m}_{n\bk}$ ([Orbital magnetization](../theory/orbital-magnetization.md)) | `dipole_qsgw.h5` or `onebody.h5` (`/dipole`) |

## Outputs and checks {: #output }

`bands.out` logs basis fidelity, real-space hopping decay, path gap, and coarse-$\bk$ consistency. <span id="bandstructure-dat"></span>`bandstructure.dat` tabulates energies in eV relative to the VBM (insulators) or DFT $E_F$ (metals) beneath a `# LORRAX 1.0` header:

```text
# LORRAX 1.0 | bands | QSGW | 21 bands x 91 k-points | rel. VBM
# idx_k idx_b kx ky kz s energy_eV
# energy_zero=VBM
# absolute_band_window=[0,21) fit_bands=25 guard_bands=4
   0    0  0.00000000  0.00000000  0.00000000  0.00000000 -11.94512031
```

<span id="refusals"></span>Startup halts on Bravais-dependent symmetry labels (such as `X` or `W`) without explicit coordinates, `--color`/`--velocity`/`--moments-grid` on scalar `WFN.h5`, missing UPFs or velocity containers for orbital coloring, or an occupied top band under `--moments-grid`. Shared H-transform checks live on the [overview](htransform.md#refusals).
