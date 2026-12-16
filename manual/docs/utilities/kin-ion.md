# One-body Hamiltonian (`onebody` / `kin-ion`)

`lorrax onebody` Single-pass `onebody.h5` builder (`/kin_ion`, `/dipole`, `/parallel_transport`); pass `--components kin_ion` (or legacy `lorrax kin-ion`) for $T+V^{\mathrm{ion}}$ alone.
{: .page-summary }

<div class="workflow-map" data-driver="kin-ion" data-page="files"></div>

Setting **`[gw] restart = "do_preprocessing"`**—or invoking **`lorrax onebody`** directly—reads `WFN.h5` and `*.upf` **once** to write `onebody.h5`: `/kin_ion` ($\langle m\bk|T+V^{\mathrm{loc}}+V^{\mathrm{NL}}|n\bk\rangle$), `/dipole` ($\hat{v}_\alpha=\hat{p}_\alpha-i[\hat{r}_\alpha,V^{\mathrm{NL}}]$), and for QSGW `/parallel_transport` (the Berry curvature connection $\mathbf{A}_\bk$ for $[\mathbf{A}_\bk,\Sigma_\bk]$).
{: .lead }

## What it computes {: #what }

$$
H^{\mathrm{DFT}}=T+V^{\mathrm{ion}}+V^{\mathrm H}+V^{xc},\qquad H^{\mathrm{QP}}(\omega)=T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{xc}(\omega).
$$

Because $V^{\mathrm H}$ evolves during self-consistent QSGW while the ionic skeleton remains fixed, LORRAX recomputes $V^{\mathrm H}$ live and stores only $T+V^{\mathrm{ion}}$.

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> Single-pass <code>onebody.h5</code> stages: $T+V^{\mathrm{ion}}$ on the star wedge (1), analytic velocity $\hat{\mathbf{v}}$ (2), and Berry curvature connection $\mathbf{A}_\bk$ (3; [Dipole](dipole.md)).</figcaption>
</figure>

On each $\bk$-sphere, $T=|\bk+\bG|^2$ (Ry), $V^{\mathrm{loc}}$ acts on the FFT box (with slab truncation when `coulomb_truncation = "slab"`), and $V^{\mathrm{NL}}_\bk$ applies separable UPF projectors—$j$-resolved whenever QE's `<spinorbit>` flag is true. Because no electron density enters, $T+V^{\mathrm{ion}}$ commutes with every crystal and time-reversal symmetry. LORRAX evaluates `/kin_ion` on the star wedge over the active QP manifold $[1,n_{\mathrm{occ}}+n_{\mathrm{cond}}]$ (or `number_bands_protected`) and unfolds on read ([Velocity operator](../theory/velocity-operator.md)).

## Running and flags {: #run }

<span id="keywords"></span>In GW decks, `[gw] restart = "do_preprocessing"` builds missing `onebody.h5` groups automatically. To run standalone:

```bash
lorrax onebody                                  # local (or --components kin_ion)
srun -N 1 -n 4 --gpus-per-node=4 lorrax onebody # Perlmutter
```

Physics settings inherit from `lorrax.in` `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `pseudo_dir`) and `[gw]` (`nval`, `ncond`, or <span id="number_bands_protected"></span>`number_bands_protected`). Legacy `lorrax kin-ion` remains available to write standalone `kin_ion.h5`.

### `-i`, `-o` {: .kw data-type="path, path" data-default="./lorrax.in, onebody.h5" #ki_io }
Input deck and output HDF5 container.

### `--components` {: .kw data-type="csv" data-default="kin_ion,dipole,parallel_transport" #ki_comp }
Comma-separated subset of `kin_ion`, `dipole`, `parallel_transport`, and `hall`.

### `--pseudo-dir` {: .kw data-type="path" data-default="[system] pseudo_dir" #ki_psp }
Directory holding `*.upf` files (falls back to deck dir, `../qe/scf`, `../qe/nscf`).

### `--sys-dim`, `--report-file` {: .kw data-type="0 | 2 | 3, path" data-default="inherited, onebody.out" #ki_misc }
Confirm boundary dimensionality and override the text report path.

## Outputs and checks {: #output }

<span id="refusals"></span>`/kin_ion/kin_ion` (`complex128[n_rk,nb,nb]`, Ry) sits beside star-wedge unfold tables (`irr_idx_k`, `sym_idx_k`), `kpoints_stored_crys`, and a `WFN.h5` SHA-256 fingerprint; `onebody.out` audits degenerate-manifold identity and Hermiticity. Always match rows by `kpoints_stored_crys` modulo $\bG$, never by raw row index.

Startup halts on missing `coulomb_truncation` or band windows, `kgrid`/`kshift` or QE XML mismatches, insufficient bands in `WFN.h5`, missing `*.upf` files, or contradictions between `<spinorbit>` and `nspinor`.
