# Dipole utility

`psp.get_dipole_mtxels` Velocity matrix elements $\langle m\bk|\hat v_a|n\bk\rangle$ and Berry curvature data for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$.
{: .page-summary }

<div class="workflow-map" data-driver="dipole" data-page="files"></div>

Dipole matrix elements fix the $\bq \to 0$ head of $W$, an element of the screened interaction that a finite $\bk$-grid cannot sample directly. This utility computes them analytically from the commutator of the Hamiltonian with position, including the nonlocal pseudopotential, so the full anisotropic head tensor comes out right, whereas BerkeleyGW evaluates the head at one small shifted $\bq$ along a single direction. By default it writes Cartesian velocities to `dipole.h5` and builds the Berry curvature file `parallel_transport.h5` needed for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$, inheriting `[system]` and `[gw]` directly from your GW `lorrax.toml`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -m psp.get_dipole_mtxels -i lorrax.toml` (or `lorrax-dipole -i lorrax.toml`)

Reads
:   `lorrax.toml` (`[system]` and `[gw]`), `WFN.h5`, `*.upf` pseudopotentials

Writes
:   `dipole.h5`, `parallel_transport.h5` (Berry curvature), `dipole.out`

Operator
:   $\hat v_a = \partial H_\bk/\partial k_a = \hat p_a + i[V^{\mathrm{NL}}, \hat r_a]$ (`--skip-vnl` writes $\hat p_a$ only)

</div>

## What it computes {: #commutator }

<span id="what"></span>

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The one-body operators built from the lattice, atomic positions, and pseudopotentials. This utility runs stages 2 and 3 (analytic velocity $\hat{\mathbf v}$ and Berry curvature data for $[\mathbf{A}_\bk, \Sigma_\bk]$); stage 1 belongs to the [kin-ion utility](kin-ion.md).</figcaption>
</figure>

Position is not a well-defined operator in a periodic solid, but its interband matrix elements follow directly from the velocity $\hat{\mathbf v} = i[H, \hat{\mathbf r}]$, which determines the singular $\bq \to 0$ head of $W$ in GW and the optical transition dipoles in BSE:

$$
\hat{\mathbf v}_\bk = \frac{\partial H_\bk}{\partial \bk} = \hat{\mathbf p} + i[V^{\mathrm{NL}}, \hat{\mathbf r}], \qquad [\hat{\mathbf r}, O]_{mn\bk} = i\,\partial_\bk O_{mn} + [\mathbf{A}_\bk, O]_{mn}.
$$

For the DFT Hamiltonian, the utility evaluates `dipole.h5` analytically on the WFN wedge by differentiating $T_\bk = |\bk+\bG|^2$ and the separable UPF projectors $V^{\mathrm{NL}}_\bk$ ($V^{\mathrm{loc}}$ commutes with $\hat{\mathbf r}$ and drops out), then unfolds the Cartesian velocities to the full Brillouin zone. Under QSGW, however, the self-energy correction $\Sigma_\bk$ is known only in the band basis on the $\bk$-grid. LORRAX therefore computes its position commutator through the second relation above, using the Berry curvature file `parallel_transport.h5`, built from Marzari–Vanderbilt neighbor overlaps and polar-factor links, to supply the Berry connection $\mathbf{A}_\bk$ for $[\mathbf{A}_\bk, \Sigma_\bk]$. The utility validates the resulting connection against $\mathbf{v} = D_\bk\,\mathrm{diag}(E)$ and reports the link error $\epsilon_{\mathrm{link}}$ ([Velocity operator](../theory/velocity-operator.md)).

!!! note "Two-spinor Pauli carrier on four-component (`4c`) decks"
    Even when `[gw] relativity = "4c"`, both `dipole.h5` and `parallel_transport.h5` use the two-spinor Pauli carrier. Because `dipole.h5` represents a scalar charge-head vertex, using a four-component charge would double-count relativistic pseudopotential spin–orbit and Darwin terms. Only `--static-gauge-hall-only` loads the four-component kinetic-balance current carrier to compute `static_gauge_hall.h5`.

## Running {: #run }

=== "Local"
    ```bash
    uv run python -m psp.get_dipole_mtxels -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m psp.get_dipole_mtxels -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m psp.get_dipole_mtxels -i lorrax.toml
    ```

`psp.get_dipole_mtxels` reads your GW `lorrax.toml` directly, inheriting `[system]` and `[gw]` without a separate section. Unlike `kin-ion`, it requires both the QP band window (`nval`/`ncond`) and `number_bands`, writing $n_b = \min(N_{\mathrm{WFN}}, \max(n_{\mathrm{occ}} + n_{\mathrm{cond}}, \texttt{number\_bands}))$ bands so the head and BSE see every band included in $\chi^0$. Because `--out` defaults to `./dipole.h5` in the working directory while `gw.gw_jax` always reads `<input_dir>/dipole.h5`, pass `--out` explicitly if you launch from outside the deck directory.

```toml
[system]
coulomb_truncation = "none"
kgrid              = [4, 4, 4]
pseudo_dir         = "../pseudo"

[gw]
calculation          = "qsgw"
frequency_dependence = "tangential"
number_bands         = 200        # required here (sets dipole band extent)
nval                 = 8          # explicit valence subset (skip deep semicore!)
ncond                = 24
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25
```

| Invocation | `dipole.h5` | `parallel_transport.h5` (Berry curvature) |
|---|---|---|
| Default | Written to `./dipole.h5` in the working directory | Written to `<out_dir>/parallel_transport.h5`; skipped with a report note if the $\bk$-grid has a 2-point axis or an incomplete stencil. |
| `--parallel-transport-out FILE` | Written | Written to `FILE`; any Berry curvature build error stops the run. |
| `--no-parallel-transport`, `--skip-vnl`, `--with-finite-q`, or `--vnl-mode numeric` | Written | Not written by default; `--parallel-transport-out` is disallowed with `--skip-vnl` or `--vnl-mode numeric`. |
| `--static-gauge-hall-only` | Not written | Not written; prints 4c $\sigma_H$ and writes HDF5 if `--static-gauge-hall-out FILE` is passed. |

## Flags and inherited keys {: #keywords }

| Flag | Default | Purpose |
|---|---|---|
| `-i`, `--input` | required | Path to `lorrax.toml` or a legacy `[cohsex]` INI deck. |
| `-o`, `--output`, `--out`, `--report-file` | `./dipole.h5`, `<out_dir>/dipole.out` | Output HDF5 and report paths (`gw.gw_jax` always reads `<input_dir>/dipole.h5`). |
| `--pseudo-dir`, `--pseudo_dir` | inherited | Directory scanned for `*.upf` files. Precedence: CLI flag, then `[system] pseudo_dir`, then `<input_dir>`, `../qe/scf`, and `../qe/nscf`. |
| `--dipole-band-rows` | `0` (full square) | Optional cap on the leading band rows written to `dipole_cart`, producing a rectangular `(3, nk, N, nb)` dataset and stamping `@dipole_band_rows = N`. On large band counts (10k–20k bands) for one-shot GW DFT heads, setting `N >= n_occ_hi` (e.g. `n_occ + ncond`) skips unused empty–empty blocks and caps the default parallel-transport sweep unless `--parallel-transport-bands` is given; consumers requiring rows beyond `N` (such as QP-rotated BSE or full-square QSGW heads) refuse with a message naming `--dipole-band-rows`. |
| <span id="-skip-vnl"></span><span id="skip-vnl"></span>`--skip-vnl` | off | Write $\hat p_a = 2(\bk+\bG)_a$ alone without the nonlocal commutator for BerkeleyGW `use_momentum` comparisons. Disallowed with the GW $\bq \to 0$ head, DFT+U, or `parallel_transport.h5`. |
| `--parallel-transport-out`, `--no-parallel-transport` | `<out_dir>/parallel_transport.h5` | Override the Berry curvature output path (making build errors fatal) or disable writing it. |
| `--verbose` | off | Adds detailed kernel, memory, and routing sections to `dipole.out` (same as `[system] verbose = true`). |

Diagnostic and comparison options, including `--vnl-mode numeric`, `--with-finite-q`, `--static-gauge-hall-only`, `--parallel-transport-bands`, and validation tolerances, are documented in `python -m psp.get_dipole_mtxels --help`.

All physical settings come from `[system]` and `[gw]` in `lorrax.toml` (`number_bands`, `nval`, `ncond`, `coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`, and `relativity`), while `[expert] linalg` selects how Berry-curvature polar factors are solved. For DFT+U wavefunctions, include $\partial_{k_a} V^{\mathrm U}$ by setting `[gw]` <span id="other-features"></span>`hubbard_input` to the Quantum ESPRESSO `pw.x` input containing the `HUBBARD` card and `hubbard_occupations` to `prefix.save/occup.txt`. This mode requires noncollinear `nspinor = 2`, `ortho-atomic` projectors, norm-conserving UPFs, and analytic $V^{\mathrm{NL}}$.

## Outputs {: #output }

`dipole.h5` is written through collective parallel HDF5 and stores `dipole_cart` of shape `complex128[3, nk, nb_rows, nb]` in Ry·bohr on the full Brillouin zone—where `nb_rows = nb` by default or `N` when `--dipole-band-rows N` is set (stamping `@dipole_band_rows`)—together with `band_energies` of shape `float64[nk, nb]` in Ry. Metadata records the DFT or QP basis alongside provenance for the wavefunction SHA-256, band window, spinor model, and velocity operator. When GW evaluates the full $\bq \to 0$ head it verifies the WFN hash, band window, spinor carrier, and operator. BSE checks the basis and, for `exciton_bands`, the $\bk$-point count.

`parallel_transport.h5` stores the Berry curvature data on the outer band set $n_b'$. Its datasets include the Cartesian and reduced Berry connections in `berry_connection_cart`, overlap links in `links_ibz`, Marzari–Vanderbilt stencil metadata, the `connection_complete` flag, and the link validation error $\epsilon_{\mathrm{link}}$ in `velocity_validation_head_set_relative_l2`.

`dipole.out` is a compact 92-column run report (in decimal GB) summarizing resources, velocity operator, UPF projectors, the memory plan, stage timings, the Berry curvature validation status and $\epsilon_{\mathrm{link}}$ under `RESULTS`, warnings, and the written file inventory.

## Common startup checks {: #refusals }

- Startup stops if `-i` is omitted, if `number_bands`, `nval`/`ncond`, or `coulomb_truncation` is missing, or if `kgrid` or `kshift` disagrees with `WFN.h5`.
- An unsupported dimensionality (only `0`, `2`, and `3` are accepted) or missing `*.upf` files halt the run unless `--skip-vnl` is passed.
- When `WFN.h5` binds a DFT+U QE XML schema, omitting either `hubbard_input` or `hubbard_occupations`, or pairing DFT+U with `--skip-vnl` or numeric $V^{\mathrm{NL}}$, raises an error.
- Passing `--parallel-transport-out` equal to `--out`, combining it with `--skip-vnl`, or invoking it on a $\bk$-grid with a 2-point axis or an incomplete stencil shell stops the run. When `--parallel-transport-out` is not given explicitly, `parallel_transport.h5` is skipped with a note and `dipole.h5` still succeeds.
