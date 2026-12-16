# Velocity dipoles & Berry curvature (`onebody` / `dipole`)

`lorrax onebody` (`psp.get_onebody_mtxels`) Single-pass builder for `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`), and the `lorrax dipole` (`psp.get_dipole_mtxels`) wrapper for velocity matrix elements $\langle m\bk|\hat v_a|n\bk\rangle$ and Berry curvature links for $[\mathbf{A}_\bk, \Sigma_\bk]$.
{: .page-summary }

<div class="workflow-map" data-driver="dipole" data-page="files"></div>

Velocity matrix elements fix the $\bq \to 0$ head of $W$, which a finite $\bk$-grid cannot sample directly, and supply the optical transition dipoles for BSE. LORRAX evaluates them analytically from the commutator of the Hamiltonian with position, including the nonlocal pseudopotential, so the full anisotropic head tensor comes out right without a shifted-$\bq$ `WFNq` run. In LORRAX 1.0, `lorrax onebody` builds `/kin_ion`, `/dipole`, and `/parallel_transport` (plus optional `/hall`) in **one shared `WFN.h5` and UPF pass** into `onebody.h5`, writing `onebody.out`. Setting `restart = "do_preprocessing"` in `[gw]` runs missing `onebody.h5` groups automatically before Stage 1; the single-group wrapper `lorrax dipole` (`psp.get_dipole_mtxels`) remains available for standalone `dipole.h5` and `parallel_transport.h5`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `lorrax onebody -i lorrax.toml` (`lorrax-onebody` / `python -m psp.get_onebody_mtxels`; wrapper: `lorrax dipole -i lorrax.toml`)

Reads
:   `lorrax.toml` (`[system]` and `[gw]`; defaults to `./lorrax.toml`), `WFN.h5`, `*.upf` pseudopotentials

Writes
:   `onebody.h5` (`/kin_ion`, `/dipole`, `/parallel_transport`, optional `/hall`), `onebody.out` (wrapper: `dipole.h5`, `parallel_transport.h5`, `dipole.out`)

Operator
:   $\hat v_a = \partial H_\bk/\partial k_a = \hat p_a + i[V^{\mathrm{NL}}, \hat r_a]$ (`--skip-vnl` writes $\hat p_a$ only)

</div>

## What it computes {: #commutator }

<span id="what"></span>

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The one-body operators built from the lattice, atomic positions, and pseudopotentials. `lorrax onebody` runs all three stages ($T + V^{\mathrm{ion}}$, analytic velocity $\hat{\mathbf v}$, and Berry curvature links for $[\mathbf{A}_\bk, \Sigma_\bk]$) in one pass into `onebody.h5`; see [Kin-ion](kin-ion.md) for stage 1.</figcaption>
</figure>

Position is not a well-defined operator in a periodic solid, but its interband matrix elements follow directly from the velocity $\hat{\mathbf v} = i[H, \hat{\mathbf r}]$, which governs the singular $\bq \to 0$ head of $W$ in GW and the optical transition dipoles in BSE:

$$
\hat{\mathbf v}_\bk = \frac{\partial H_\bk}{\partial \bk} = \hat{\mathbf p} + i[V^{\mathrm{NL}}, \hat{\mathbf r}], \qquad [\hat{\mathbf r}, O]_{mn\bk} = i\,\partial_\bk O_{mn} + [\mathbf{A}_\bk, O]_{mn}.
$$

For the DFT Hamiltonian, LORRAX evaluates `/dipole` analytically on the WFN wedge by differentiating $T_\bk = |\bk+\bG|^2$ and the separable UPF projectors $V^{\mathrm{NL}}_\bk$ ($V^{\mathrm{loc}}$ commutes with $\hat{\mathbf r}$ and drops out), then unfolds the Cartesian velocities to the full Brillouin zone. Under QSGW, the self-energy correction $\Sigma_\bk$ is known only in the band basis on the $\bk$-grid, so LORRAX evaluates its position commutator via the second relation above using `/parallel_transport`—built from Marzari–Vanderbilt neighbor overlaps and polar-factor links—to supply the Berry connection $\mathbf{A}_\bk$ for $[\mathbf{A}_\bk, \Sigma_\bk]$. The build validates the connection against $\mathbf{v} = D_\bk\,\mathrm{diag}(E)$ and logs the link error $\epsilon_{\mathrm{link}}$ ([Velocity operator](../theory/velocity-operator.md)).

!!! note "Two-spinor Pauli carrier on four-component (`4c`) decks"
    Even when `[gw] relativity = "4c"`, both `/dipole` and `/parallel_transport` use the two-spinor Pauli carrier, because `/dipole` represents a scalar charge-head vertex and a four-component charge would double-count relativistic pseudopotential spin–orbit and Darwin terms. Only `/hall` (`lorrax onebody --with-hall`, or `lorrax dipole --static-gauge-hall-only`) loads the four-component kinetic-balance current carrier to compute the static-gauge Hall pseudovector.

## Running {: #run }

=== "Local"
    ```bash
    lorrax onebody -i lorrax.toml
    # or single-group wrapper:
    lorrax dipole -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run lorrax onebody -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m psp.get_onebody_mtxels -i lorrax.toml
    ```

When `lorrax.toml` sits in the working directory, `-i lorrax.toml` may be omitted. Both `lorrax onebody` and `lorrax dipole` read `[system]` and `[gw]` directly from your GW deck and require both the QP band window (`nval`/`ncond`) and `number_bands`, writing $n_b = \min(N_{\mathrm{WFN}}, \max(n_{\mathrm{occ}} + n_{\mathrm{cond}}, \texttt{number\_bands}))$ bands so the head and BSE see every band included in $\chi^0$. `lorrax onebody` writes `<input_dir>/onebody.h5` by default; the standalone `lorrax dipole` wrapper defaults `--out` to `./dipole.h5` in the working directory, so pass `-o` explicitly if launching `lorrax dipole` from outside the deck directory.

```toml
[system]
coulomb_truncation = "none"
kgrid              = [4, 4, 4]
pseudo_dir         = "../pseudo"

[gw]
calculation          = "qsgw"
frequency_dependence = "tangential"
number_bands         = 200        # sets dipole band extent
nval                 = 8          # explicit valence subset (skip deep semicore!)
ncond                = 24
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25
```

| Invocation | Velocity (`/dipole` or `dipole.h5`) | Berry curvature (`/parallel_transport` or `parallel_transport.h5`) |
|---|---|---|
| `lorrax onebody` (default) | Written to `<input_dir>/onebody.h5` (`/dipole`, alongside `/kin_ion`) | Written to `/parallel_transport`; if the $\bk$-grid has a 2-point axis or an incomplete stencil, rolls back cleanly with a report note while keeping `/kin_ion` and `/dipole` committed. |
| `lorrax onebody --with-hall` | Written | Written, plus 4c static-gauge Hall pseudovector under `/hall` (requires `relativity = "4c"`). |
| `lorrax dipole` (wrapper default) | Written to `./dipole.h5` | Written to `<out_dir>/parallel_transport.h5`; skipped with a report note on 2-point or incomplete stencils (fatal if `--parallel-transport-out FILE` is explicit). |
| `--skip-vnl`, `--with-finite-q`, or (`lorrax dipole`) `--no-parallel-transport` / `--vnl-mode numeric` | Written | Not written by default (`--skip-vnl` drops defaulted Berry links and disallows explicit `--parallel-transport-out`). |

## Flags and inherited keys {: #keywords }

| Flag | Default | Purpose |
|---|---|---|
| `-i`, `--input` | `./lorrax.toml` via `lorrax` | Path to `lorrax.toml` or a legacy `[cohsex]` INI deck. |
| `-o`, `--output`, `--out`, `--report-file` | `<input_dir>/onebody.h5`, `<out_dir>/onebody.out` (wrapper: `./dipole.h5`, `<out_dir>/dipole.out`) | Output HDF5 and report paths. |
| `--components`, `--with-hall` | `kin_ion,dipole,parallel_transport`, off | `lorrax onebody` only: select a subset of `{kin_ion,dipole,parallel_transport,hall}` or include 4c `/hall`. |
| `--pseudo-dir`, `--pseudo_dir` | inherited | Directory scanned for `*.upf` files. Precedence: CLI flag, then `[system] pseudo_dir`, then `<input_dir>`, `../qe/scf`, and `../qe/nscf`. |
| `--dipole-band-rows` | `0` (full square) | Optional cap on leading band rows written to `dipole_cart`, producing a rectangular `(3, nk, N, nb)` dataset and stamping `@dipole_band_rows = N`. On large band counts (10k–20k bands) for one-shot GW DFT heads, setting `N >= n_occ_hi` (e.g. `n_occ + ncond`) skips unused empty–empty blocks and caps the default parallel-transport sweep unless `--parallel-transport-bands` is given; consumers requiring rows beyond `N` (QP-rotated BSE or full-square QSGW heads) refuse by naming `--dipole-band-rows`. |
| <span id="-skip-vnl"></span><span id="skip-vnl"></span>`--skip-vnl` | off | Write $\hat p_a = 2(\bk+\bG)_a$ alone without the nonlocal commutator for BerkeleyGW `use_momentum` comparisons. Disallowed with the GW $\bq \to 0$ head, DFT+U, or Berry curvature links. |
| `--parallel-transport-bands`, `--with-finite-q` | auto, off | Override the Berry-curvature band count or include finite-$\bq$ SOS matrix elements. |
| `--verbose` | off | Adds detailed kernel, memory, and routing sections to the report (same as `[system] verbose = true`). |

Wrapper-specific diagnostic options—`--parallel-transport-out`, `--no-parallel-transport`, `--vnl-mode numeric`, `--static-gauge-hall-only`, and validation tolerances—are listed in `lorrax onebody --help` and `lorrax dipole --help`.

All physical settings come from `[system]` and `[gw]` in `lorrax.toml` (`number_bands`, `nval`, `ncond`, `coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`, and `relativity`), and dense linear algebra routing for Berry-curvature polar factors is always automatic. For DFT+U wavefunctions, include $\partial_{k_a} V^{\mathrm U}$ by setting `[gw]` <span id="other-features"></span>`hubbard_input` to the Quantum ESPRESSO `pw.x` input containing the `HUBBARD` card and `hubbard_occupations` to `prefix.save/occup.txt`. This mode requires noncollinear `nspinor = 2`, `ortho-atomic` projectors, norm-conserving UPFs, and analytic $V^{\mathrm{NL}}$.

## Outputs {: #output }

`onebody.h5` is written through collective parallel HDF5 with named top-level groups `/kin_ion`, `/dipole`, `/parallel_transport`, and optional `/hall`. Under `/dipole` (or at root in legacy standalone `dipole.h5`), LORRAX stores `dipole_cart` of shape `complex128[3, nk, nb_rows, nb]` in Ry·bohr on the full Brillouin zone—where `nb_rows = nb` by default or `N` when `--dipole-band-rows N` is set—together with `band_energies` of shape `float64[nk, nb]` in Ry and provenance for the basis (DFT or QP), wavefunction SHA-256, band window, spinor carrier, and velocity operator. When GW evaluates the full $\bq \to 0$ head it verifies the WFN hash, band window, spinor carrier, and operator; BSE checks the basis and, for `exciton-bands`, the $\bk$-point count.

Under `/parallel_transport` (or at root in legacy standalone `parallel_transport.h5`), LORRAX stores the Berry curvature data on the outer band set $n_b'$: Cartesian and reduced Berry connections in `berry_connection_cart`, overlap links in `links_ibz`, Marzari–Vanderbilt stencil metadata, the `connection_complete` flag, and the link validation error $\epsilon_{\mathrm{link}}$ in `velocity_validation_head_set_relative_l2`. Downstream GW, BSE, and H-transform drivers read `onebody.h5` groups and legacy standalone `kin_ion.h5`, `dipole.h5`, and `parallel_transport.h5` files interchangeably.

`onebody.out` (or `dipole.out` from the wrapper) is a compact 92-column run report summarizing resources, velocity operator, UPF projectors, the memory plan, stage timings, Berry curvature validation status and $\epsilon_{\mathrm{link}}$ under `RESULTS`, warnings, and written files.

## Common startup checks {: #refusals }

Startup stops if `number_bands`, `nval`/`ncond`, or `coulomb_truncation` is missing, if `kgrid` or `kshift` disagrees with `WFN.h5`, if the dimensionality is not `0`, `2`, or `3`, or if required `*.upf` files are missing (unless `--skip-vnl` is passed). When `WFN.h5` binds a DFT+U QE XML schema, omitting `hubbard_input` or `hubbard_occupations`, or pairing DFT+U with `--skip-vnl` or numeric $V^{\mathrm{NL}}$, raises an error. On a $\bk$-grid with a 2-point axis or an incomplete stencil shell, Berry curvature links are skipped cleanly with a report note under default settings, whereas an explicit `--parallel-transport-out` (on `lorrax dipole`) or combining it with `--skip-vnl` stops the run.
