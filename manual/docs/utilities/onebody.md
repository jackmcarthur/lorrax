# One-body preprocessing (`onebody`)

`lorrax onebody` Single-pass `onebody.h5` builder for $T + V^{\mathrm{ion}}$, analytic velocities $\hat{\mathbf{v}}$, and Berry curvature connection $\mathbf{A}_\bk$.
{: .page-summary }

<div class="workflow-map" data-driver="onebody" data-page="files"></div>

!!! note "Most users never run this manually"
    Setting **`[gw] restart = "do_preprocessing"`** builds `onebody.h5` (and `interp_points.dat`) automatically in one pass before Stage 1 of `lorrax gw`. Run `lorrax onebody` standalone only if you want to inspect `onebody.out` beforehand or customize flags. One pass over `WFN.h5`, `data-file-schema.xml`, and your norm-conserving `*.upf` files builds all groups without `WFNq` or `vxc.dat`.

## What it computes {: #what }

<span id="commutator"></span>

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry curvature](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> Single-pass <code>onebody.h5</code> stages: $T+V^{\mathrm{ion}}$ on the star wedge (1), analytic velocity $\hat{\mathbf{v}}$ (2), and Berry curvature connection $\mathbf{A}_\bk$ (3).</figcaption>
</figure>

$$
\begin{aligned}
H^{\mathrm{QP}}(\omega) &= T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{xc}(\omega), \\
\hat{v}_\alpha &= \hat{p}_\alpha - i[\hat{r}_\alpha, V^{\mathrm{NL}}], \qquad
(D_\bk\Sigma)_{mn} = \partial_\bk\Sigma_{mn} - i[\mathbf{A}_\bk, \Sigma]_{mn}.
\end{aligned}
$$

Because $V^{\mathrm H}$ updates during QSGW while $T + V^{\mathrm{ion}}$ stays fixed, LORRAX recomputes $V^{\mathrm H}$ live and stores only $T + V^{\mathrm{ion}}$, for pseudopotentials with a core charge together with $V^{xc}[\rho_{\mathrm{val}}+\rho_{\mathrm{core}}]-V^{xc}[\rho_{\mathrm{val}}]$ ([`nlcc`](../drivers/gw/keywords.md#nlcc)). On each $\bk$-sphere, $T = |\bk+\bG|^2$ (Ry), $V^{\mathrm{loc}}$ acts on the FFT box (slab-truncated for `"slab"`), and $V^{\mathrm{NL}}_\bk$ applies separable UPF projectors ($j$-resolved under `<spinorbit>`). `/kin_ion` evaluates on the star wedge over $[1, n_{\mathrm{occ}} + n_{\mathrm{cond}}]$ (or `number_bands_protected`) and unfolds on read.

Differentiating $T_\bk$ and $V^{\mathrm{NL}}_\bk$ on the wedge gives full-BZ velocities across $n_b = \min(N_{\mathrm{WFN}}, \max(n_{\mathrm{occ}} + n_{\mathrm{cond}}, \texttt{number\_bands}))$ bands. For QSGW, `/parallel_transport` forms $\mathbf{A}_\bk$ and polar links from Marzari–Vanderbilt overlaps and audits $D_\bk\mathrm{diag}(E)$ against $\hat{\mathbf{v}}$ via $\epsilon_{\mathrm{link}}$ ([Velocity operator](../theory/velocity-operator.md)); two-point $\bk$-axes skip it cleanly. Under `[gw] relativity = "4c"`, `/dipole` and `/parallel_transport` keep the two-spinor carrier, while `--with-hall` adds `/hall`.

## Running and flags {: #run }

```bash
lorrax onebody                                  # local
srun -N 1 -n 4 --gpus-per-node=4 lorrax onebody # Perlmutter
```

<span id="keywords"></span>Settings inherit from `lorrax.in` `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `pseudo_dir`) and `[gw]` (`number_bands`, `nval`, `ncond`, or <span id="number_bands_protected"></span>`number_bands_protected`). For DFT+$U$ (`nspinor = 2`, `ortho-atomic` UPFs), set `[gw]` <span id="other-features"></span>`hubbard_input` and `hubbard_occupations` so $\partial_\bk V^{\mathrm U}$ enters `/dipole`.

### `-i`, `-o` {: .kw data-type="path, path" data-default="./lorrax.in, onebody.h5" #ob_io }
Input deck and output HDF5 container (`onebody.out` written beside it).

### `--components`, `--with-hall` {: .kw data-type="csv, flag" data-default="kin_ion,dipole,parallel_transport, off" #ob_comp }
Subset of `kin_ion`, `dipole`, `parallel_transport`, `hall`; `--with-hall` appends 4c `/hall`.

### `--pseudo-dir`, `--parallel-transport-bands` {: .kw data-type="path, int" data-default="inherited, 0 (auto)" #ob_psp }
`*.upf` directory (falls back to deck dir, `../qe/scf`, `../qe/nscf`); explicit `/parallel_transport` band count.

### `--dipole-band-rows` {: .kw data-type="int" data-default="0 (square)" #ob_rows }
Cap velocity rows to `(3, nk_full, N, nb)` for large $G_0W_0$ heads ($N \ge n_{\mathrm{occ}}$; refused by QSGW and BSE).

### `--sys-dim`, `--report-file` {: .kw data-type="0 | 2 | 3, path" data-default="inherited, onebody.out" #ob_misc }
Confirm DFT boundary dimensionality and override the text report path.

### `--skip-vnl` {: .kw data-type="flag" data-default="off" #-skip-vnl }
<span id="skip-vnl"></span>Bare $\hat{p}_\alpha$ for BerkeleyGW `use_momentum` tests; forbidden for the GW head, DFT+$U$, `/parallel_transport`, or `/hall`.

## Outputs and checks {: #output }

`onebody.h5` is an **internal preprocessing container** stamped with the `WFN.h5` SHA-256 fingerprint; `onebody.out` logs degenerate-manifold identity, Hermiticity, and $\epsilon_{\mathrm{link}}$.

| Group | Contents, shape, units, domain | Used by |
|---|---|---|
| `/kin_ion` | $\langle m\bk \vert T + V^{\mathrm{loc}} + V^{\mathrm{NL}} \vert n\bk \rangle$ (`complex128[n_rk, nb, nb]`, Ry, **star wedge** — match rows by `kpoints_stored_crys`) | `lorrax gw` for $H^{\mathrm{QP}}$ without forming $V^{xc}$ (and live $V^{\mathrm H}$ in QSGW) |
| `/dipole` | Analytic velocity $\hat{\mathbf{v}} = \hat{\mathbf{p}} - i[\hat{\mathbf{r}}, V^{\mathrm{NL}}]$ (`complex128[3, nk_full, nb_rows, nb]`, Ry·bohr, **full BZ**) | `lorrax gw` ($\bq \to 0$ head without `WFNq`), `lorrax bse` (dipoles & Haydock seeds), `lorrax bands --color orbital` |
| `/parallel_transport` | Berry curvature connection $\mathbf{A}_\bk$ and gauge-covariant link audit (**full BZ**) | QSGW for the velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$ |
| `/hall` | Optional (`--with-hall`) 3-component Hall pseudovector `sigma_H_cart` | 4c relativistic GW static-gauge head completion |

<span id="refusals"></span>Startup halts on missing `coulomb_truncation`, `number_bands`, or band windows, `kgrid`/`kshift` or XML mismatches, insufficient `WFN.h5` bands, missing `*.upf` files, `<spinorbit>`/`nspinor` contradictions, `--with-hall` without `relativity = "4c"`, or DFT+$U$ lacking `hubbard_input`/`hubbard_occupations` or paired with `--skip-vnl`.
