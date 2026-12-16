# Velocity dipoles & Berry curvature (`onebody` / `dipole`)

`lorrax onebody` Single-pass `onebody.h5` builder (`/kin_ion`, `/dipole`, `/parallel_transport`); pass `--components dipole,parallel_transport` (or legacy `lorrax dipole`) for velocity and Berry connection alone.
{: .page-summary }

<div class="workflow-map" data-driver="dipole" data-page="files"></div>

Setting **`[gw] restart = "do_preprocessing"`**—or invoking **`lorrax onebody`** directly—reads `WFN.h5` and `*.upf` **once** to write `onebody.h5`: `/kin_ion`, `/dipole` ($\hat{v}_\alpha=\hat{p}_\alpha-i[\hat{r}_\alpha,V^{\mathrm{NL}}]$), and for QSGW `/parallel_transport` (the Berry curvature connection $\mathbf{A}_\bk$ for $[\mathbf{A}_\bk,\Sigma_\bk]$). Analytic velocities fix the anisotropic $\bq\to 0$ head of $W$ and BSE optical dipoles without `WFNq`.
{: .lead }

## What it computes {: #commutator }

<span id="what"></span>

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> Single-pass <code>onebody.h5</code> stages: $T+V^{\mathrm{ion}}$ (1; [Kin-ion](kin-ion.md)), analytic velocity $\hat{\mathbf{v}}$ (2), and Berry curvature connection $\mathbf{A}_\bk$ (3).</figcaption>
</figure>

$$
\hat{v}_\alpha=\frac{\partial H_\bk}{\partial k_\alpha}=\hat{p}_\alpha-i[\hat{r}_\alpha,V^{\mathrm{NL}}],\qquad (D_\bk\Sigma)_{mn}=\partial_\bk\Sigma_{mn}-i[\mathbf{A}_\bk,\Sigma]_{mn}.
$$

Local potentials commute with $\hat{\mathbf{r}}$ and drop out. Differentiating $T_\bk=|\bk+\bG|^2$ and the separable UPF projectors $V^{\mathrm{NL}}_\bk$ analytically on the wedge yields full-BZ velocities across $n_b=\min(N_{\mathrm{WFN}},\max(n_{\mathrm{occ}}+n_{\mathrm{cond}},\texttt{number\_bands}))$ bands. For QSGW, `/parallel_transport` builds the Berry curvature connection $\mathbf{A}_\bk$ and unitary polar links from Marzari–Vanderbilt overlaps so $[\mathbf{A}_\bk,\Sigma_\bk]$ evaluates gauge-covariantly, auditing the covariant derivative $D_\bk\mathrm{diag}(E)$ against the analytic velocity via $\epsilon_{\mathrm{link}}$ ([Velocity operator](../theory/velocity-operator.md)). Two-point $\bk$-axes skip `/parallel_transport` cleanly. Even under `[gw] relativity = "4c"`, `/dipole` and `/parallel_transport` use the two-spinor Pauli carrier; only `--with-hall` writes the 4c `/hall` pseudovector.

## Running and flags {: #run }

<span id="keywords"></span>In GW decks, `[gw] restart = "do_preprocessing"` builds missing `onebody.h5` groups automatically. To run standalone:

```bash
lorrax onebody                                  # local (or --components dipole,parallel_transport)
srun -N 1 -n 4 --gpus-per-node=4 lorrax onebody # Perlmutter
```

Physics settings inherit from `lorrax.in` `[system]` and `[gw]` (`number_bands`, `nval`, `ncond`, `coulomb_truncation`, `pseudo_dir`). For DFT+$U$ (`nspinor = 2`, `ortho-atomic` UPFs), set `[gw]` <span id="other-features"></span>`hubbard_input` and `hubbard_occupations` so $\partial_\bk V^{\mathrm U}$ enters `/dipole`. Legacy `lorrax dipole` remains available for standalone `dipole.h5`.

### `-i`, `-o` {: .kw data-type="path, path" data-default="./lorrax.in, onebody.h5" #dip_io }
Input deck and output HDF5 container (`onebody.out` written beside it).

### `--components`, `--with-hall` {: .kw data-type="csv, flag" data-default="all three, off" #dip_comp }
Select groups from `kin_ion`, `dipole`, `parallel_transport`, `hall`; `--with-hall` appends the 4c `/hall` pseudovector.

### `--pseudo-dir`, `--parallel-transport-bands` {: .kw data-type="path, int" data-default="inherited, 0 (auto)" #dip_psp }
Directory holding `*.upf` files; explicit band count for `/parallel_transport`.

### `--dipole-band-rows` {: .kw data-type="int" data-default="0 (square)" #dip_rows }
Cap rows to `(3, nk, N, nb)` for large $G_0W_0$ heads ($N \ge n_{\mathrm{occ}}$; refused by QSGW and BSE).

### `--skip-vnl` {: .kw data-type="flag" data-default="off" #-skip-vnl }
<span id="skip-vnl"></span>Bare $\hat{p}_\alpha$ for BerkeleyGW `use_momentum` tests; forbidden for the GW head, DFT+$U$, or Berry connection.

## Outputs and checks {: #output }

<span id="refusals"></span>`/dipole` stores `dipole_cart` (`complex128[3,nk,nb_rows,nb]`, Ry·bohr) and `band_energies` (Ry). `/parallel_transport` stores `berry_connection_cart`, `links_ibz`, and the link-audit residual $\epsilon_{\mathrm{link}}$, stamped with the `WFN.h5` SHA-256 (`onebody.out` logs $\epsilon_{\mathrm{link}}$).

Startup halts on missing `number_bands`, `nval`/`ncond`, or `coulomb_truncation`, `kgrid`/`kshift` mismatches, absent UPFs, or DFT+$U$ runs lacking `hubbard_input`/`hubbard_occupations` or paired with `--skip-vnl`.
