# Band Structure and Fine-Grid Interpolation

`lorrax bands` H-transform interpolation of DFT, $G_0W_0$, and QSGW band structures, wavefunctions, and fine grids using the method of Wu *et al.* (2025) ([1](#refs)).
{: .page-summary }

<div class="workflow-map" data-driver="bands" data-page="files"></div>

LORRAX uses the **H-transform** method of Wu *et al.* (2025) ([1](#refs); see that paper for the full theory) to interpolate eigenvalues and wavefunctions by interpolating the **lowest-energy subspace of a Hamiltonian** from its minimum eigenvalue up to a smooth upper cutoff. Starting from quasiparticle energies and self-energy matrices ($\Sigma_{n\bk}$ / rotated QSGW orbitals) on a somewhat coarse GW grid, it yields wavefunctions and energies at **any $\bk$-point in the Brillouin zone**—driving both band-structure $\bk$-paths (`lorrax bands`) and fine-grid meshes in `lorrax bse` and `lorrax exciton-bands` without running fine-grid DFT (`WFN_fi`). It serves as an alternative to Wannier interpolation that requires **no disentanglement procedure** or initial projections and is far less sensitive to user parameters than Wannier90.
{: .lead }

<span id="window"></span>

!!! warning "Band window and coarse $\bk$-grid guidelines"
    - **Start at band 1 + protecting conduction bands:** Unlike `inteqp.x` or Wannier90, the H-transform **requires starting at band 1 (all valence bands, `nval` $= n_{\mathrm{occ}}$)** so the occupied projector stays analytic across $\bk$ (drop deep semicore states only across a verified $\ge 3.0\;\text{eV}$ gap). Because the smooth filter $f(H)$ rolls off to zero over an upper shoulder, **pad by a couple eV above your highest target band** (at least **4 protecting conduction guard bands**, more when conduction bands are closely spaced). `lorrax bands` adds 4 automatically ([`--guard-bands`](#-guard-bands)); fine-grid BSE adds none, so keep `[bse] number_cond_bands_coarse` $\ge$ `[bse] ncond + 4` (and $\le$ `[bse] ncond + 16` in `exciton-bands`).
    - **Coarse $\bk$-grid density:** H-transform interpolation can develop artifacts if the coarse GW $\bk$-grid is too sparse, whereas **$4\times 4\times 4$ or denser on 3D materials** and **$6\times 6\times 1$ or denser on 2D materials** generally suppress artifacts cleanly (see Wu *et al.* [1] for details).

## How it works {: #how }

<figure class="flowchart" markdown>
[![H-transform band interpolation](../assets/figures/h1.png)](../assets/figures/h1.png)
<figcaption markdown="span"><strong>Fig. H1.</strong> H-transform of Wu *et al.* (2025): compressed $\bk$-independent basis (1), smooth filter $f(H)$ (2), Fourier interpolation of $f(H)_\bR$ (3), eigensolve and Newton inversion (4).</figcaption>
</figure>

1. **Nodal basis:** Orbit-closed ISDF nodes with NNLS weights $W$ and Löwdin orthonormalization $C_\bk = W^{1/2}\Phi_\bk G_\bk^{-1/2}$ define a $\bk$-independent representation (cached in `interp_basis_<N>.h5`).
2. **Smooth filter $f(H)$:** Linear ($f'=1$) across target bands and smoothly vanishing over an error-function shoulder ($a = 4W(b_a)$) absorbed by the guards; gauge invariance removes disentanglement:

    $$
    f(H_{\bk_{\mathrm{co}}}) = C_{\bk_{\mathrm{co}}}\,f(E_{\bk_{\mathrm{co}}})\,C_{\bk_{\mathrm{co}}}^\dagger.
    $$

3. **Fourier interpolation:** Real-space hoppings $f(H)_\bR$ evaluate via Wigner–Seitz shifts (paths) or box-pruned FFT with bit-exact 1-$\bR$ streaming (fine grids; batched via `LORRAX_WFN_FI_Q_CHUNK`).
4. **Eigensolve:** Subspace iteration diagonalizes $f(H_{\bk_{\mathrm{fi}}})$, Newton inversion recovers $E_{n\bk_{\mathrm{fi}}}$, and eigenvectors give $\psi_{n\bk_{\mathrm{fi}}}(\br_\mu)$ (projected onto [downfolded](downfold.md) points for downfolded BSE).

## Running and keywords {: #run }

```bash
lorrax bands                                  # local; reads ./lorrax.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax bands # Perlmutter
```

```toml
[bands]
kpath        = ["G", "M", "K", "G"] # or [[0.5,0.5,0.5,"L"], [0,0,0,"G"], [0,0.5,0.5,"X"]]
kpath_points = 30
# kgrid_fine = [16, 16, 1]; kshift_fine = [0.0, 0.0, 0.0]  # standalone fine grid
```

<span id="keywords"></span>

### `[bands] kpath`, `kpath_points` {: .kw data-type="list | table, int" data-default="required*, 30" #k-points }
Hexagonal labels (`G`/`GAMMA`/`Γ`, `M`, `K`, `A`, `H`, `L`) or inline fractional `[kx, ky, kz, "Label", n_pts]` vertices (`*` optional when only `kgrid_fine` or `--moments-grid` is set).

### `[bands] eqp_corrections` {: .kw data-type='"auto" | "dft" | path' data-default='"auto"' #eqp_corrections }
Auto-selects `sigma_mnk.h5` (`/qp_rotations`) on QSGW or `eqp1.dat` on $G_0W_0$ (falling back to DFT); `"dft"` plots bare DFT bands.

### `[bands] number_bands`, `color` {: .kw data-type="int, str | list" data-default="[gw], none" #ht_nbnd }
Output bands from band 1, plus optional spin/orbital coloring (repeatable via `--color`).

### `[bands] kgrid_fine`, `kshift_fine` {: .kw data-type="int[3], float[3]" data-default="unset, [0, 0, 0]" #ht_fine }
Standalone fine mesh written to `<stem>_fine.h5` (BSE uses `[bse] kgrid_fine`; nonzero shifts are forbidden in [exciton bands](../drivers/exciton-bands/keywords.md)).

### `--guard-bands`, `--a-band` {: .kw data-type="int, int" data-default="4, top" #-guard-bands }
Protecting conduction guards above the target window; 0-based band $b_a$ setting shoulder width $a$.

### `--eqp-file`, `--qp-rotations` {: .kw data-type="path, path" data-default="auto" #-eqp-file }
Diagonal QP table (rigid scissor on guards) or QSGW rotation file. Other CLI flags: `-o`, `--report-file`, `--plot`, `--velocity <path>` (`onebody.h5` or `dipole_qsgw.h5`), `--moments-grid NX NY NZ`.

### `[expert] htransform_qr_eps` {: .kw data-type="float" data-default="1e-3" #htransform_qr_eps }
Full-grid refit pseudoinverse cutoff (does not set basis rank).

## Band character {: #character }

For `nspinor = 2`, `[bands] color` / `--color` projects operators along the path:

| `color` | Quantity | Extra input |
|---|---|---|
| `"spin"` | $\langle\boldsymbol{\sigma}\cdot\hat{\mathbf n}\rangle$ along QE's magnetization axis | None |
| `"orbital:d"`, `"orbital:Fe:d"` | Löwdin `s`/`p`/`d`/`f` atomic weight | `*.upf` (`PP_PSWFC`) |
| `"orbital"` | Orbital moment $\hat{\mathbf n}\cdot\mathbf{m}_{n\bk}$ ([Orbital magnetization](../theory/orbital-magnetization.md)) | `onebody.h5` (`/dipole`) or `dipole_qsgw.h5` |

## Outputs and checks {: #output }

- <span id="bandstructure-dat"></span>**`bandstructure.dat`** — Columns: 0-based `idx_k`, `idx_b`, fractional `kx ky kz`, arc length `s` (bohr⁻¹), and `energy_eV` relative to VBM (insulators) or DFT $E_F$ (metals), in $\bk$-major order so `reshape(nk, nb)` works (no `# nodes:` line):

    ```text
    # LORRAX 1.0 | bands | QSGW | 21 bands x 91 k-points | rel. VBM
    # idx_k idx_b kx ky kz s energy_eV
    # energy_zero=VBM
    # absolute_band_window=[0,21) fit_bands=25 guard_bands=4
       0    0  0.00000000  0.00000000  0.00000000  0.00000000 -11.94512031
    ```

- **`band_operators_path.npz` and plots** — Written when `[bands] color` / `--color` is set. Keys: `operator_names`, `kpath_frac (nq, 3)`, `x_path (nq,)` (bohr⁻¹), `energies_ev (nq, nb)` (eV), `energy_reference_ev` (eV), `spin_axis (3,)`, and `path_operators (nq, n_op, nb, nb)` (diagonal `.real` = expectation value); `"orbital"` adds `orbital_moment_path (nq, 3, nb)` ($\mu_B$) and `orbital_color (nq, nb)` ($\mu_B$). `--color` saves `bands_<color>.png` (`:` → `_`), whereas `--plot` opens interactive `plt.show()`.
- **`<stem>_fine.h5`** (default `bandstructure_fine.h5`, when `[bands] kgrid_fine` is set) — Datasets `kpoints (nk_fine, 3)` (crystal), `energies_ev (nk_fine, nb_fine)` (eV), `bands (nb_fine,)` (1-based absolute indices); attrs `kgrid`, `kgrid_shift`, `units`.
- **`moments.txt`** (`--moments-grid NX NY NZ`) — Spin (and, with `--velocity <onebody.h5|dipole_qsgw.h5>` in `bands.out`, orbital) magnetic moments integrated at `[gw] smearing`.
- **`bands.out`** — Basis fidelity, real-space hopping decay $\|f(H)_\bR\|$ (large boundary hoppings signal an under-converged coarse $\bk$-grid), and gap summary.
- <span id="galerkin"></span>**`interp_basis_<N>.h5`** — **Automatic internal cache** (reused on exact match; users do not open it manually).

<span id="refusals"></span>Startup halts if band 1 is dropped without a $\ge 3.0\;\text{eV}$ gap, guards exceed `WFN.h5`, a target band hits $f(E)=0$, points break orbit closure, Bravais labels (`X`, `W`) omit coordinates, a metal lacks `data-file-schema.xml`, `--color`/`--velocity`/`--moments-grid` runs on scalar `WFN.h5`, orbital coloring lacks UPFs or velocity data, `--moments-grid` occupies the top band, or `kshift_fine` is nonzero in `exciton-bands`.

## References {: #refs }

1. K. Wu *et al.*, *npj Comput. Mater.* **11**, 217 (2025); [arXiv:2211.02846](https://arxiv.org/abs/2211.02846).
