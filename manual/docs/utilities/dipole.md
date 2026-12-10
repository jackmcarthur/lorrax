# Dipole utility

`psp.get_dipole_mtxels` Velocity matrix elements $\langle m\bk|\hat v_a|n\bk\rangle$ and Berry curvature data for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$.
{: .page-summary }

<div class="workflow-map" data-driver="dipole" data-page="files"></div>

Computes analytic Cartesian velocity matrix elements $\langle m\bk|\hat v_a|n\bk\rangle$ (including the nonlocal pseudopotential commutator) to `dipole.h5` across the full BZ, and by default builds the Berry curvature artifact `parallel_transport.h5` needed for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$. It has no separate input section—pass your GW `lorrax.toml` directly via `-i`.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -m psp.get_dipole_mtxels -i lorrax.toml`

Reads
:   `lorrax.toml` (`[system]` + `[gw]`), `WFN.h5`, `*.upf` pseudopotentials

Writes
:   `dipole.h5`, `parallel_transport.h5` (Berry curvature), `dipole.out`

Operator
:   $\hat v_a = \partial H_\bk/\partial k_a = \hat p_a + i[V^{\mathrm{NL}}, \hat r_a]$ (`--skip-vnl`: $\hat p_a$ only)

</div>

## What it computes {: #commutator }

<span id="what"></span>

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The one-body operators built from the lattice, atomic positions, and pseudopotentials. This utility runs stages 2 and 3 (analytic velocity $\hat{\mathbf v}$ and Berry curvature data for $[\mathbf{A}_\bk, \Sigma_\bk]$); stage 1 belongs to the [kin-ion utility](kin-ion.md).</figcaption>
</figure>

The velocity matrix fixes the singular $\bq \to 0$ head of $W$ in GW and supplies optical transition dipoles in BSE. In a periodic solid, $\hat{\mathbf v} = i[H, \hat{\mathbf r}]$ gives:

$$
\hat{\mathbf v}_\bk = \frac{\partial H_\bk}{\partial \bk} = \hat{\mathbf p} + i[V^{\mathrm{NL}}, \hat{\mathbf r}], \qquad [\hat{\mathbf r}, O]_{mn\bk} = i\,\partial_\bk O_{mn} + [\mathbf{A}_\bk, O]_{mn}
$$

- **DFT velocity (`dipole.h5`):** Differentiates $T_\bk = |\bk+\bG|^2$ and the separable UPF projectors $V^{\mathrm{NL}}_\bk$ analytically ($V^{\mathrm{loc}}$ commutes with $\hat{\mathbf r}$) on the WFN wedge and unfolds to the full BZ.
- **Berry curvature (`parallel_transport.h5`):** Under QSGW, $\Delta H$ contains $\Sigma_\bk$ in the band basis only. Overlapping neighboring $\bk$-points on a Marzari–Vanderbilt shell extracts the Berry connection $\mathbf{A}_\bk$ needed for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$, validated against $\mathbf{v} = D_\bk\,\mathrm{diag}(E)$ to report the link error $\epsilon_{\mathrm{link}}$ ([Velocity operator](../theory/velocity-operator.md)).

!!! note "Two-spinor Pauli carrier on four-component (`4c`) decks"
    Even when `[gw] relativity = "4c"` (`bispinor = true`), both `dipole.h5` (`@prov_bispinor = False`) and `parallel_transport.h5` (`effective_nspinor = 2`) use the **two-spinor Pauli carrier**. Because `dipole.h5` represents a scalar charge-head vertex, a four-component charge would double-count relativistic pseudopotential spin–orbit and Darwin terms. Only `--static-gauge-hall-only` loads the four-component kinetic-balance current carrier to compute `static_gauge_hall.h5`.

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

`psp.get_dipole_mtxels` reads your GW `lorrax.toml` directly—inheriting `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`, `pseudo_dir`, `verbose`) and `[gw]` (`number_bands`, `nval`, `ncond`, `relativity`, `bispinor_route`, `hubbard_input`, `hubbard_occupations`). Unlike `kin-ion`, it requires **both** the QP band request (`nval`/`ncond`) and `number_bands`, writing $n_b = \min(N_{\mathrm{WFN}}, \max(n_{\mathrm{occ}} + n_{\mathrm{cond}}, \texttt{number\_bands}))$ bands so the head and BSE see every band in $\chi^0$.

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
| Default | Written to `./dipole.h5` (working directory; pass `--out` if invoked outside `<input_dir>`) | Written to `<out_dir>/parallel_transport.h5`; skipped with a report line if the $\bk$-grid has a 2-point axis or an incomplete stencil. |
| `--parallel-transport-out FILE` | Written | Written to `FILE`; any Berry curvature build error stops the run. |
| `--no-parallel-transport`, `--skip-vnl`, `--with-finite-q`, or `--vnl-mode numeric` | Written | Not written by default (`--parallel-transport-out` is disallowed with `--skip-vnl` or `--vnl-mode numeric`). |
| `--static-gauge-hall-only` | Not written | Not written; prints 4c $\sigma_H$ (and writes HDF5 when `--static-gauge-hall-out FILE` is also passed). |

## CLI flags & inherited keys {: #keywords }

Command line
{: .kw-group }

### `-i`, `--input` {: .kw data-type="path" data-default="required" }
Path to `lorrax.toml` (or legacy `[cohsex]` INI).

### `--out`, `--report-file` {: .kw data-type="path" data-default="dipole.h5, dipole.out" }
Output paths (`--out` defaults to `./dipole.h5` in the working directory, and `--report-file` defaults to `dipole.out` in the `--out` directory; `gw.gw_jax` always reads `<input_dir>/dipole.h5`).

### `--pseudo-dir`, `--pseudo_dir` {: .kw data-type="path" data-default="inherited" }
Directory scanned for `*.upf` files. Precedence: CLI flag > `[system] pseudo_dir` > `<input_dir>`, `../qe/scf`, `../qe/nscf`.

### `--skip-vnl` {: #-skip-vnl .kw data-type="flag" data-default="off" }
<span id="skip-vnl"></span>Write $\hat p_a = 2(\bk+\bG)_a$ alone without the nonlocal commutator (BerkeleyGW `use_momentum`). For comparison only: GW raises an error if this file is used with the $\bq \to 0$ head, and it writes no `parallel_transport.h5` (not allowed under DFT+U).

### `--parallel-transport-out`, `--no-parallel-transport` {: .kw data-type="path / flag" data-default="parallel_transport.h5" }
Override the Berry curvature output path (turning build errors fatal) or disable writing it.

### Advanced CLI flags

| Flag | Default | Role |
|---|---|---|
| `--vnl-mode`, `--vnl-h`, `--vnl-h-rel`, `--vnl-num-scheme` | `analytic` | Switch $V^{\mathrm{NL}}$ derivative between `analytic` and finite-difference `numeric` (`naive`/`richardson`). |
| `--dipole-band-rows` | all $n_b$ | Limit output row count of `dipole.h5`. |
| `--parallel-transport-bands`, `--parallel-transport-velocity-only` | $\min(N_{\mathrm{WFN}}, \lceil 1.25\,n_b\rceil)$, off | Outer band count for Berry curvature links, or write velocity block only (requires `--parallel-transport-out`). |
| `--parallel-transport-rcond`, `--parallel-transport-validation-atol`, `--parallel-transport-validation-rtol` | `1e-10`, `5e-4`, `5e-3` | Polar-factor singular-value cutoff and tolerances for the $\mathbf{v} = D_\bk\mathrm{diag}(E)$ check (warnings only above tolerance). |
| `--with-finite-q`, `--iq-list` | off | Also evaluate finite-$\bq$ overlap matrix elements (optional subset of $\bq$-indices). |
| `--static-gauge-hall-only`, `--static-gauge-hall-out` | off, unset | Compute 4-spinor anomalous Hall pseudovector $\sigma_H$ on four-current decks (optional output HDF5 path). |
| `--verbose` | off | Adds detailed kernel/memory/routing sections to `dipole.out`. |

Inherited from `lorrax.toml`
{: .kw-group }

### `number_bands`, `nval`, `ncond`, `coulomb_truncation`, `kgrid`, `wfn_file`, `relativity` {: .kw data-type="inherited" data-default="from [system] & [gw]" }
All physical parameters come from `lorrax.toml`. `[expert] linalg` (`local` | `distributed` | `auto`) selects how Berry-curvature polar factors are solved. Under DFT+U, set `[gw]` <span id="other-features"></span>`hubbard_input` (QE `pw.x` input with `HUBBARD` card) and `hubbard_occupations` (`prefix.save/occup.txt`) to include $\partial_{k_a} V^{\mathrm U}$ (requires noncollinear `nspinor = 2`, `ortho-atomic`, norm-conserving UPFs, and analytic $V^{\mathrm{NL}}$).

## Outputs {: #output }

- **`dipole.h5`**: Collective HDF5 storing `dipole_cart` (`complex128[3, nk, nb, nb]` in Ry·bohr on the full BZ) and `band_energies` (`float64[nk, nb]` in Ry), with attributes `@dipole_format_version`, `@basis` (`"dft"` or `"qp"`), `@band_min`/`@band_max`, `@prov_wfn_sha256`, `@prov_wfn_file`, `@prov_nval`, `@prov_ncond`, `@prov_nband`, `@prov_bispinor` (`False`), `@prov_vnl_mode` (`analytic` | `numeric` | `skipped`), `@prov_hubbard`, `@prov_nspinor`, and `@prov_soc`. GW full head verifies WFN hash, band window, spinor model, and operator; BSE checks `basis` (and $\bk$-count for `exciton_bands`).
- **`parallel_transport.h5`**: Berry curvature artifact (`schema_version = 5`) on outer band set $n_b'$ storing DFT/kinetic velocities, symmetry-reduced or full-BZ overlap links `links_ibz` and singular values, Cartesian and reduced Berry connections `berry_connection_cart`/`berry_connection_reduced`, Marzari–Vanderbilt stencil metadata, `connection_complete`, and link validation metrics (`velocity_validation_head_set_relative_l2` $= \epsilon_{\mathrm{link}}$).
- **`dipole.out`**: Compact 92-column report (decimal GB) with `RESOURCES`, `METHOD` (`p + i[V_NL, r]`, `bands`, `Berry curvature  enabled (for QSGW commutator [A_k, Sigma_k])`), `INPUT FILES` (UPF `Z_val`, `SOC = True/False`, `NLCC`), `WAVEFUNCTIONS`, `MEMORY PLAN`, stages (`[1/2] q = 0 velocity matrix`, `[2/2] Artifact write`; 3 stages with `--with-finite-q`), `RESULTS` (operator, `V_NL` projectors, Berry curvature `PASS`, $\epsilon_{\mathrm{link}}$, $\min s$), `TIMING`, `WARNINGS`, and `OUTPUT FILES AND INPUTS`.

## Common startup checks {: #refusals }

- Missing `-i`, missing `number_bands` or band request (`nval`/`ncond`), missing `coulomb_truncation`/`sys_dim`, or `kgrid`/`kshift` disagreeing with `WFN.h5`.
- Unsupported `sys_dim` (must be `0`, `2`, or `3`) or missing `*.upf` files (unless `--skip-vnl`).
- DFT+U declared in QE XML without both `hubbard_input` and `hubbard_occupations`, or combined with `--skip-vnl` / numeric `V_NL`.
- `--parallel-transport-out` equal to `--out`, combined with `--skip-vnl`, or given on a $\bk$-grid with a 2-point axis or incomplete stencil shell (without `--parallel-transport-out`, `parallel_transport.h5` is skipped and `dipole.h5` still succeeds).
