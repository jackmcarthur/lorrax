# H-transform utility

`lorrax bands` (`bandstructure.htransform`) Interpolates eigenvalues and eigenvectors to arbitrary $\bk$-points via Wu *et al.* ([1](#refs)).
{: .page-summary }

<div class="workflow-map" data-driver="htransform" data-page="files"></div>

The H-transform interpolates both quasiparticle energies and wavefunctions directly from a coarse `WFN.h5`, propagating rotated QSGW orbitals onto Brillouin-zone paths ([Band structures](htransform-bands.md)) or BSE fine grids ([Fine grids](htransform-fine-grid.md)) without `WFN_fi` runs, initial projections, or Wannier disentanglement.
{: .lead }

!!! warning "Mandatory band window: band 1 + protecting conduction bands"
    Unlike `inteqp.x` or Wannier90, the H-transform **strictly requires starting at band 1 (all valence bands, `nval` $=n_{\mathrm{occ}}$)** so the occupied-subspace projector stays analytic across $\bk$; drop deep semicore states only across a verified $\ge 3.0\text{ eV}$ gap. You must also retain **at least 4 protecting conduction guard bands** above your target window to absorb the smooth upper shoulder where $f'(E)\to 0$. `lorrax bands` appends 4 automatically ([`--guard-bands`](#-guard-bands)); fine-grid BSE adds none, so keep `[bse] number_cond_bands_coarse` $\ge$ `[bse] ncond + 4`.

## How it works {: #how }

Truncating $H_\bk$ sharply at an upper band cutoff kinks the subspace projector at band crossings and spoils real-space decay. Four stages cure that kink:

<figure class="flowchart" markdown>
[![H-transform band interpolation](../assets/figures/h1.png)](../assets/figures/h1.png)
<figcaption markdown="span"><strong>Fig. H1.</strong> H-transform of Wu *et al.* (2025): compressed $\bk$-independent basis (1), smooth filter $f(H)$ (2), Fourier interpolation of $f(H)_\bR$ (3), eigensolve and Newton inversion (4).</figcaption>
</figure>

1. **Nodal basis:** Orbit-closed ISDF (or k-means) nodes with NNLS weights $W$ and Löwdin orthonormalization $C_\bk=W^{1/2}\Phi_\bk G_\bk^{-1/2}$ define a $\bk$-independent representation, cached in `interp_basis_<N>.h5`.
2. **Smooth filter $f(H)$:** The spectral map stays linear ($f'=1$) across the target bands and vanishes smoothly over an error-function shoulder ($a=4W(b_a)$) absorbed by the guard bands; gauge invariance removes disentanglement altogether:

    $$
    f(H_{\bk_{\mathrm{co}}})=C_{\bk_{\mathrm{co}}}\,f(E_{\bk_{\mathrm{co}}})\,C_{\bk_{\mathrm{co}}}^\dagger.
    $$

3. **Fourier interpolation:** Real-space hoppings $f(H)_\bR$ evaluate onto target points via minimum-image Wigner–Seitz shifts (paths) or box-pruned FFT (fine grids), while bit-exact **1-$\bR$ streaming** keeps GPU memory independent of the fine-grid size.
4. **Eigensolve:** Subspace iteration diagonalizes $f(H_{\bk_{\mathrm{fi}}})$, Newton inversion recovers $E_{n\bk_{\mathrm{fi}}}$, and the eigenvectors supply $\psi_{n\bk_{\mathrm{fi}}}(\br_\mu)$.

## Running and keywords {: #run }

<span id="keywords"></span>Run **`lorrax bands`** (reading `./lorrax.in`); `lorrax bse` and `lorrax exciton-bands` invoke the same engine in memory.

### `[bands] kpath`, `kpath_points` {: .kw data-type="list | table, int" data-default="required, 30" #ht_kpath }
High-symmetry path labels (`["G", "M", "K", "G"]`) or inline `[kx, ky, kz, "Label"]` vertices ([Band structures](htransform-bands.md#k-points)).

### `[bands] eqp_corrections` {: .kw data-type='"auto" | "dft" | path' data-default='"auto"' #ht_eqp }
Uses `sigma_mnk.h5` (`/qp_rotations`) on QSGW or `eqp1.dat` on $G_0W_0$; `"dft"` plots bare DFT bands.

### `[bands] number_bands`, `color` {: .kw data-type="int, str" data-default="[gw], none" #ht_nbnd }
Output bands counted from band 1, plus optional spin or orbital coloring along the path.

### `[bands] kgrid_fine`, `kshift_fine` {: .kw data-type="int[3], float[3]" data-default="unset, [0, 0, 0]" #ht_fine }
Dump standalone fine-grid eigenvalues to `<stem>_fine.h5` ([Fine grids](htransform-fine-grid.md)).

### `--guard-bands`, `--a-band` {: .kw data-type="int, int" data-default="4, top" #-guard-bands }
Protecting conduction guard bands above the target window and band $b_a$ setting the shoulder width $a$.

### `--eqp-file`, `--qp-rotations` {: .kw data-type="path, path" data-default="auto" #-eqp-file }
Explicit diagonal QP table (rigid scissor on guards) or full QSGW rotation file.

### `[expert] htransform_qr_eps` {: .kw data-type="float" data-default="1e-3" #htransform_qr_eps }
Full-grid refit pseudoinverse cutoff (does not control basis rank).

## Outputs and checks {: #output }

<span id="galerkin"></span><span id="refusals"></span>`lorrax bands` writes **`bands.out`** (fidelity and real-space $f(H)_\bR$ decay), **`bandstructure.dat`** (beneath a `# LORRAX 1.0` header), and **`interp_basis_<N>.h5`** (reused on exact parameter match). Large boundary hoppings $\|f(H)_\bR\|$ signal an under-converged coarse $\bk$-grid.

Startup halts if band 1 is dropped without a $\ge 3.0\text{ eV}$ gap, guard bands exceed `WFN.h5`, a target band hits $f(E)=0$, interpolation points break orbit closure, or a metal lacks `data-file-schema.xml` (see [Band structures](htransform-bands.md#refusals) and [Fine grids](htransform-fine-grid.md#refusals)).

## References {: #refs }

1. K. Wu *et al.*, *npj Comput. Mater.* **11**, 217 (2025); [arXiv:2211.02846](https://arxiv.org/abs/2211.02846).
