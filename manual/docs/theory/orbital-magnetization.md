# Orbital magnetization

`psp.orbital_response.orbital_magnetization` Modern-theory orbital magnetic moment per band and per unit cell from the velocity matrix of a two-component spinor wavefunction.
{: .page-summary }

<div class="section-cards"></div>

!!! warning "Under development"
    Under active development; validate outputs independently before publication.

## <span class="n">1</span> The modern theory {: #om-theory }

Because $\hat{\mathbf r}\times\hat{\mathbf p}$ is ill-defined between Bloch states, the modern theory writes orbital magnetization through $\bk$-derivatives of $u_{n\bk}$, evaluated in LORRAX via a velocity sum over states.
{: .intro }

### <span class="n">1.1</span> Bulk formula {: #om-bulk }

For electrons of charge $-e$ with $H_\bk = e^{-i\bk\cdot\br} H e^{i\bk\cdot\br}$ and chemical potential $\mu$ [1–5]:

$$ \mathbf M=\frac{e}{2\hbar}\,\mathrm{Im}\sum_n\int\!\frac{d^dk}{(2\pi)^d}\,f_{n\bk}\,\langle\nabla_\bk u_{n\bk}|\times\big(H_\bk+E_{n\bk}-2\mu\big)|\nabla_\bk u_{n\bk}\rangle \tag{1.1} $$

Splitting $H_\bk + E_{n\bk} - 2\mu = (H_\bk - E_{n\bk}) + 2(E_{n\bk} - \mu)$ separates the intrinsic band orbital moment $\mathbf m_{n\bk}$ from the Berry curvature $\boldsymbol\Omega_{n\bk}$:

$$ \mathbf m_{n\bk}=\frac{e}{2\hbar}\,\mathrm{Im}\,\langle\nabla_\bk u_{n\bk}|\times\big(H_\bk-E_{n\bk}\big)|\nabla_\bk u_{n\bk}\rangle,\qquad \boldsymbol\Omega_{n\bk}=-\mathrm{Im}\,\langle\nabla_\bk u_{n\bk}|\times|\nabla_\bk u_{n\bk}\rangle \tag{1.2} $$

At $T = 0$, $\mathbf M = \sum_n\int\!\frac{d^dk}{(2\pi)^d} f_{n\bk}[\mathbf m_{n\bk} + \frac{e}{\hbar}\boldsymbol\Omega_{n\bk}(\mu - E_{n\bk})]$. Band plots color by $\mathbf m_{n\bk}$; only the full sum (1.1) is the thermodynamic magnetization. Without SOC, $\mathbf m_{n\bk}$ and $\boldsymbol\Omega_{n\bk}$ are odd in $\bk$ per spin channel and $\mathbf M = 0$, so a two-component spinor WFN is required.

### <span class="n">1.2</span> Sum over states {: #om-sos }

From $\mathbf v_{mn} = \langle m\bk|\partial H_\bk/\partial\bk|n\bk\rangle$ ([Velocity operator](velocity-operator.md)), first-order perturbation theory gives the interband Berry connection without $\bk$-grid finite differences:

$$ \langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle=\frac{\mathbf v_{mn}}{E_{n\bk}-E_{m\bk}},\qquad A_{mn}=i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle=\frac{i\,\mathbf v_{mn}}{E_{n\bk}-E_{m\bk}},\qquad m\neq n \tag{1.3} $$

Inserting a complete set into (1.2) in Rydberg atomic units ($\mathbf v$ in Ry·bohr, $E$ in Ry, $\boldsymbol\Omega$ in bohr$^2$) yields:

$$ \frac{\mathbf m_{n\bk}}{\mu_B}=-\frac12\,\mathrm{Im}\sum_{m\neq n}\frac{\mathbf v_{nm}\times\mathbf v_{mn}}{E_{n\bk}-E_{m\bk}},\qquad \boldsymbol\Omega_{n\bk}=-\mathrm{Im}\sum_{m\neq n}\frac{\mathbf v_{nm}\times\mathbf v_{mn}}{(E_{n\bk}-E_{m\bk})^2} \tag{1.4} $$

The $\tfrac12$ prefactor reproduces $\mathbf m = -\mu_B \mathbf L/\hbar$ in the atomic limit, and the relative spin–orbital orientation follows directly.

### <span class="n">1.3</span> Moment per unit cell {: #om-cell }

On a uniform $\bk$-grid ($\sum_\bk w_\bk = 1$), the cell volume cancels in $\mathbf m^{\mathrm{orb}} = \Omega_{\mathrm{cell}}\mathbf M$. At Fermi–Dirac temperature $T$:

$$ \frac{\mathbf m^{\mathrm{orb}}}{\mu_B}=\sum_\bk w_\bk\sum_n\Big[f_{n\bk}\,\frac{\mathbf m_{n\bk}}{\mu_B}+\boldsymbol\Omega_{n\bk}\,g(E_{n\bk})\Big],\qquad g(E)=k_BT\ln\!\big(1+e^{(\mu-E)/k_BT}\big) \tag{1.5} $$

As $T \to 0$, $g(E) \to (\mu - E)\theta(\mu - E)$, combining (1.4) and (1.5) into:

$$ \frac{\mathbf m^{\mathrm{orb}}}{\mu_B}=\frac12\sum_\bk w_\bk\,\mathrm{Im}\sum_{n\,\in\,\mathrm{occ}}\;\sum_{m\neq n}\frac{(\mathbf v_{nm}\times\mathbf v_{mn})\,(E_{n\bk}+E_{m\bk}-2\mu)}{(E_{n\bk}-E_{m\bk})^2} \tag{1.6} $$

For Chern insulators $\mathbf m^{\mathrm{orb}}$ varies linearly with $\mu$ in the gap (`--mu-scan` in the [standalone CLI](#om-cli) checks VBM, midgap, and CBM).

### <span class="n">1.4</span> Band ceiling and degeneracies {: #om-bands }

The inner sum runs over all bands stored in the velocity file (terms decay as $1/|E_{n\bk}-E_{m\bk}|$). Pairs with $|E_{n\bk}-E_{m\bk}| \le \delta = 1.4\text{ meV}$ are excluded—they cancel inside complete multiplets so per-cell totals remain gauge-invariant, and path colors $\hat{\mathbf n}\cdot\mathbf m_{n\bk}$ are averaged over each degenerate multiplet.

## <span class="n">2</span> Operators in the H-transform basis {: #om-basis }

Coarse-grid band operators interpolate to arbitrary $\bk$-points using the same H-transform basis as $f(H)$.
{: .intro }

### <span class="n">2.1</span> Orthonormal real-space basis {: #om-galerkin }

The H-transform method of Wu *et al.* [6] compresses fitted-window states into a $\bk$-independent orthonormal nodal basis $\{Q_\alpha\}$ via orbit-closed real-space nodes, NNLS quadrature weights, and per-$\bk$ Löwdin orthonormalization (cached in `galerkin_dft.h5`; see [H-transform overview](../utilities/htransform.md#how)).

### <span class="n">2.2</span> Operator interpolation {: #om-operators }

Each coarse-grid operator $\hat O$ ($\sigma_a$, Löwdin atomic projectors, or Cartesian velocity) is projected into the basis, Fourier-interpolated identically to $f(H)$, and rotated into the interpolated eigenstates:

$$ O_{\bk_{\mathrm{co}}}(\alpha,\beta)=\sum_{n,m\in S}\langle Q_\alpha|n\bk_{\mathrm{co}}\rangle\,\langle n\bk_{\mathrm{co}}|\hat O|m\bk_{\mathrm{co}}\rangle\,\langle m\bk_{\mathrm{co}}|Q_\beta\rangle \tag{2.1} $$

Paths plug interpolated velocity and energies into (1.4); `--moments-grid` interpolates $H$ and $\sigma_a$. Per-cell orbital totals (§1.3) bypass basis interpolation and sum directly on the coarse IBZ star wedge with the axial, time-odd point-group action.

## <span class="n">3</span> Running {: #om-run }

### <span class="n">3.1</span> With `bandstructure.htransform` {: #om-htransform }

Generate the velocity matrix, then run `htransform` with `[bands] color = ["orbital", "spin"]` (auto-discovering `dipole_qsgw.h5` or `dipole.h5` from the deck directory; see [Band structures](../utilities/htransform-bands.md#character)):

```bash
uv run python -u -m psp.get_dipole_mtxels -i lorrax.toml
uv run python -u -m bandstructure.htransform -i lorrax.toml --color orbital --color spin
```

- **Controls:** `--velocity` overrides auto-discovery and enables per-cell totals; `--moments-grid NX NY NZ` interpolates $H$ and $\sigma_a$ to a uniform grid (`moments.txt`); `[gw] smearing` sets Fermi–Dirac $k_B T$ in eV (`occ_smearing_width_ry` in INI; unset uses $T=0$ midgap for orbital total and $10^{-4}\text{ Ry}$ step for spin).
- **QSGW:** Pass `-wfn WFN_qp.h5 --velocity dipole_qsgw.h5`, whose velocity $U^\dagger(\mathbf v^{\mathrm{DFT}} + D_\bk\Delta H)U$ includes the Berry-curvature / self-energy commutator $[\mathbf A_\bk, \Sigma_\bk]$ ([Velocity operator §2.3](velocity-operator.md#forms-qp)). Pairing `--velocity` with `--qp-rotations` or `--eqp-file` raises an error.
- **Outputs & axis:** Quantization axis $\hat{\mathbf n}$ comes from the authenticating QE schema (default $z$). `htransform.out` prints spin moment ($g_e = 2.00232$), orbital moment, and their sum; `bands_orbital.png` clips $\hat{\mathbf n}\cdot\mathbf m_{n\bk}$ at the 95th percentile with energies relative to path VBM (insulators) or QE DFT $E_F$ (metals); `band_operators_path.npz` saves raw arrays.

### <span class="n">3.2</span> Standalone command {: #om-cli }

`uv run python -u -m psp.orbital_magnetization --wfn WFN.h5` evaluates (1.6) for a spinor DFT insulator at $T = 0$ on the IBZ star wedge (matching the full-BZ sum at $1/r_k$ cost). It reads `velocity_only.h5` from the WFN directory if present—produced by `psp.get_dipole_mtxels -i lorrax.toml --parallel-transport-out velocity_only.h5 --parallel-transport-velocity-only`—or evaluates velocity directly from `*.upf` files (DFT+U requires `velocity_only.h5`). Stdout reports band edges, indirect gap, Hellmann–Feynman slope check, spin moment ($g = 2$), and orbital moment vector plus parallel/antiparallel projection.

| Flag | Default | Meaning |
|---|---|---|
| `--wfn`, `--nbnd`, `--nocc` | required, WFN bands, `nelec` | Spinor DFT `WFN.h5` (QP WFNs stop with an error), inner-sum band ceiling ($\le$ `velocity_only.h5`), occupied count |
| `--mu`, `--mu-scan`, `--deps-tol` | midgap, off, `1.4e-3` eV | Chemical potential (eV); VBM/midgap/CBM scan; degeneracy cutoff $\delta$ |
| `--pseudo-dir` | WFN dir, `../qe/{scf,nscf}` | UPF directory when `velocity_only.h5` is absent |
| `--convergence`, `--per-band`, `--out` | off, off, none | 50/70/85/100% band-ceiling table; top 12 occupied-band terms; `.npz` output |

## <span class="n">4</span> Input checks and errors {: #om-refusals }

!!! warning "When the calculation stops"
    - Non-spinor WFN (`nspinor != 2`), `--color orbital` without velocity, or `--velocity` with `--qp-rotations`/`--eqp-file`.
    - Velocity file mismatching WFN basis, format version, band window, $\bk$-grid, or fingerprint, or a QP velocity missing its self-energy commutator term.
    - $T = 0$ total without integer electrons below a gap (set `[gw] smearing`), no band wholly above $\mu + 10 k_B T$, or `--moments-grid` top band occupied $> 10^{-6}$.
    - Standalone CLI given a QP WFN, `--nbnd` past `velocity_only.h5`, missing UPFs, or DFT+U without `velocity_only.h5`.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $u_{n\bk}, E_{n\bk}, f_{n\bk}, \mathbf v_{mn}, A_{mn}$ | Cell-periodic state, energy (Ry), occupation, velocity (Ry·bohr), Berry connection |
| $\mathbf m_{n\bk}, \boldsymbol\Omega_{n\bk}, \mathbf M, \mathbf m^{\mathrm{orb}}, g(E)$ | Band orbital moment ($\mu_B$), Berry curvature (bohr$^2$), bulk/cell moments, finite-$T$ weight |
| $\delta, \hat{\mathbf n}, g_e, Q_\alpha, S, U, \Delta H$ | Degeneracy cutoff ($1.4\text{ meV}$), axis, $g_e = 2.00232$, H-transform basis, window, QP rotation, $\Delta H$ |

## References {: #refs }

1. T. Thonhauser, D. Ceresoli, D. Vanderbilt & R. Resta, *Phys. Rev. Lett.* **95**, 137205 (2005).
2. D. Xiao, J. Shi & Q. Niu, *Phys. Rev. Lett.* **95**, 137204 (2005).
3. D. Ceresoli, T. Thonhauser, D. Vanderbilt & R. Resta, *Phys. Rev. B* **74**, 024408 (2006).
4. J. Shi, G. Vignale, D. Xiao & Q. Niu, *Phys. Rev. Lett.* **99**, 197202 (2007).
5. D. Xiao, M.-C. Chang & Q. Niu, *Rev. Mod. Phys.* **82**, 1959 (2010).
6. K. Wu, Y. Li, W. Wu, L. Lin, W. Hu & J. Yang, *npj Computational Materials* **11**, 217 (2025); [arXiv:2211.02846](https://arxiv.org/abs/2211.02846).
