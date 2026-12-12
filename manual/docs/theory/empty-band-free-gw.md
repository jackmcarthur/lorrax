# Empty-band-free GW

`screening_high_band` The response and the correlation self-energy completed over every empty band of the plane-wave basis, through the DFT Hamiltonian, with the ISDF basis fitted to the occupied and a few protected bands only.
{: .page-summary }

<div class="section-cards"></div>

!!! warning "Proof of concept"
    This route is a proof of concept (December 2026): one device, time-reversal-symmetric insulators, one-shot GN-PPM or static COHSEX screening. The algebra below is implemented and checked against explicit band sums, and the completed static screening reproduces an all-band run on Si to 0.2 meV in the gap; the GN-PPM comparisons are still running and are marked <span class="status in-progress">Pending</span> where they appear. Interfaces and keys may change.

<!-- Sources (maintainers' audit trail, stripped from the rendered page):
     campaign ~/projects/sternheimer_gw_20261211 (WSL): theory/THEORY_ADDENDUM.md §0–6,
     theory/lorrax_rectangular_gnppm_handoff.md §4–9, §12; oracle/SIGMA_HIGH_RESULTS.md;
     REFERENCES.md; reports/{B,K,S,X,H,R}_progress.md.
     Code: feat/sternheimer-gnppm-20261211 @ f813de69f (solvers/high_band_resolvent.py,
     gw/high_band_response.py, gw/high_band_head.py); sgw/S @ 8b1eb1a05 (gw/screening_sternheimer.py);
     sgw/X @ 0f1194bfd + working copy (gw/sigma_high_band.py); sgw/K2 @ 7c0e9ae73
     (chebyshev_moments); sgw/P @ 6b7b374b4 (gw/ppm_modes.py, ppm_fit = modes); sgw/H @ bfaf76a05.
     Sigma sign pinned by tests/unit/test_unit_sigma_high_band.py::test_remove_k_bands_parity (sgw/X).
     COHSEX end-to-end: Perlmutter JID 63047637, $C/runs/S/si_cx/{chi16_cg,chi16_cg_H,chi16_off} vs
     $C/runs/R/lx1072_cx (S_progress 2026-12-11). Validation numbers as of the refresh of 2026-12-11 ~17:50. -->

## <span class="n">1</span> The truncation and the goal {: #problem }

A GW calculation sums over empty bands twice: in $\chi^0$, which sets $W$, and in the Green's function of $\Sigma^c$. Both sums converge slowly, and both force the ISDF basis to represent the pair densities of every band they reach. This page completes both sums over the whole plane-wave basis through the mean-field Hamiltonian, and leaves the ISDF basis the size the occupied bands need.
{: .intro }

### <span class="n">1.1</span> Two band sums {: #pr-sums }

For an insulator with time reversal, the independent-particle response at transfer $\bq$ is a sum over occupied bands $v$ and empty bands $c$ ([Tangential W model §2.2](tangential-w.md#model-structure)),

$$
\chi^0_\bq(\br,\br';z)=\frac{n_{\mathrm{deg}}}{N_k}\sum_\bk\sum_v\sum_{c}^{N_b}M_{vc\bk\bq}(\br)\left[\frac{1}{z-\Delta_{vc\bk\bq}}-\frac{1}{z+\Delta_{vc\bk\bq}}\right]M^*_{vc\bk\bq}(\br') \tag{1.1}
$$

with the pair densities $M_{vc\bk\bq}(\br)=\psi^*_{v\bk}(\br)\,\psi_{c\bk+\bq}(\br)$, the transition energies $\Delta_{vc\bk\bq}=E_{c\bk+\bq}-E_{v\bk}$, and $n_{\mathrm{deg}}=2$ for scalar and 1 for spinor wavefunctions. The empty branch of $\Sigma^c$ ([Frequency treatments (1.2)](frequency-treatments.md#frame-poles)) sums its intermediate band $n'$ over the same kind of range. The two cutoffs are `number_bands_chi` and `number_bands_sigma`.

Both sums reach far. On two-atom Si (spin–orbit, $4^3$, 25 Ry) the LORRAX COHSEX gap moves from 1.290 eV at 100 bands to 1.757 eV at 1072 bands, the complete basis at Γ, and the GN-PPM gap from 1.155 to 1.265 eV. On the model of §5.2 the exact tail of $\Sigma^c$ keeps changing until the orbital basis covers the density sphere: bands up to the energy of the density cutoff contribute.

### <span class="n">1.2</span> What the ISDF basis must represent {: #pr-isdf }

The ζ fit trains on every pair the two sums consume ([ISDF §1.2](isdf.md#isdf-windows)), and its size $N_\mu$ grows with the band window ([ISDF §4.1](isdf.md#isdf-budget)). At the complete basis it reaches the number of plane waves in the density sphere ([ISDF §4.3](isdf.md#isdf-complete)): ISDF compresses a truncated band sum, not the complete one. Pair densities of bands above the fit window are not in the span of ζ, which is why [band extrapolation](band-extrapolation.md#trunc-scope) never extends $\chi^0$.

On the Si example the 1072-band reference uses $N_\mu=2190$. The $N_\mu$ that a window of 16 or 24 bands needs is being measured: <span class="status in-progress">Pending</span>.

### <span class="n">1.3</span> The goal {: #pr-goal }

Keep the retained set $L$ small: every occupied band and a protected buffer of the lowest empty ones. Fit ζ on $L$ only. Complete $\chi$ and $\Sigma^c$ over the excluded set $\mathcal H$, every other eigenvector of the Hamiltonian on the orbital plane-wave sphere, by applying that Hamiltonian instead of computing its eigenvectors.

| | Retained bands $L$ | Excluded bands $\mathcal H$ |
|---|---|---|
| $\chi$ | the finite-band ISDF $\chi^0$, $C_L$ (§2.2) | $\chi_H$, applied through $H$ (§2.2, §4) |
| $W$ | one closure of both (§3) | |
| $\Sigma^c$ | the existing executor on the completed $W$ | the band-free tail $\Sigma^H$ (§5) |
| $\bq\to0$ head | the existing dipole sum | a $k\cdot p$ Sternheimer complement (§7) |

"Complete" means complete within the orbital cutoff `ecutwfc` and the density cutoff of ζ. It is not convergence in either cutoff.

Sternheimer GW [1], occupied-states-only GW [2] and WEST [3] avoid empty bands for the whole of $\chi$ and $\Sigma$. Here the retained bands keep the existing ISDF route, and only their complement goes through $H$; with an empty complement the result is the finite-band run.

## <span class="n">2</span> Retained and excluded states {: #split }

Every occupied band is retained, so the transitions of (1.1) split by their empty end. The retained ones keep the ISDF response; the excluded ones become an operator applied to fields.
{: .intro }

### <span class="n">2.1</span> The projector and the Hamiltonian {: #sp-states }

`gw.high_band_response.build_high_band_context`
{: .in-code }

$H_\bk$ is the mean-field Hamiltonian of the NSCF driver on the sphere $|\bk+\bG|^2\le E_{\mathrm{wfc}}$: kinetic energy, the local potential rebuilt from the SCF density of the QE `.save` named by `high_band_qe_save`, and the Kleinman–Bylander nonlocal part with spin–orbit coupling ([NSCF theory](../drivers/nscf/theory.md)). The retained states $\Psi_{L\bk}$ are the bands $[0,$ `number_bands_chi`$)$ of `WFN.h5` at every $\bk$ of the full zone, rotated by a Rayleigh–Ritz step in their own span. The excluded space is their complement:

$$
Q_\bk=1-\Psi_{L\bk}\Psi_{L\bk}^\dagger,\qquad Q_\bk X=X-\Psi_{L\bk}\big(\Psi_{L\bk}^\dagger X\big) \tag{2.1}
$$

$Q_\bk$ is applied to blocks of vectors and never formed. The split is exact only if $\Psi_{L\bk}$ spans an invariant subspace of the same $H_\bk$, so the context measures $\|H\Psi_L-\Psi_LE_L\|$ and $\|\Psi_L^\dagger\Psi_L-I\|$ and logs them (on the Si example, $2.3\times10^{-8}$ Ry and $7\times10^{-15}$). The retained set must be the complete lowest block: it starts at band 0 and ends at a multiplet edge.

### <span class="n">2.2</span> The split of χ {: #sp-chi }

`gw.high_band_response.apply_chi_high`
{: .in-code }

For a field $\phi(\br)=\sum_\bG\phi(\bG)\,e^{i(\bq+\bG)\cdot\br}$ on the density sphere of $\bq$,

$$
\chi_\bq(z)=\chi_H(\bq;z)+Z\,C_L(z)\,Z^\dagger \tag{2.2}
$$

$Z$ is the $D\times N_\mu$ matrix $Z_{\bG\mu}=\zeta_{\bq\mu}(\bG)$ on the $D$ plane waves of the ζ sphere ([ISDF §3.1](isdf.md#isdf-vq)). $C_L(z)$ is the finite-band $\chi^0$ in the ζ basis over the transitions $v\to c\in L$, the matrix the existing Dyson solve consumes (the stored $\chi^0$ times the prefactor `w_isdf._w_solve_pref_scalar`). $\chi_H$ holds the transitions $v\to h\in\mathcal H$:

$$
\chi_H(\bq;z)\,\phi=-\frac{n_{\mathrm{deg}}}{N_k}\sum_{\bk v}D^\dagger_{v\bk\bq}\Big[\big(\Delta_{v\bk\bq}-z\big)^{-1}+\big(\Delta_{v\bk\bq}+z\big)^{-1}\Big]D_{v\bk\bq}\,\phi \tag{2.3}
$$

$$
D_{v\bk\bq}\,\phi=Q_{\bk+\bq}\big[\psi_{v\bk}\,\phi\big],\qquad \Delta_{v\bk\bq}=Q_{\bk+\bq}\big(H_{\bk+\bq}-E_{v\bk}\big)Q_{\bk+\bq}
$$

$D_{v\bk\bq}$ multiplies the field by an occupied orbital and keeps the excluded part on the orbital sphere of $\bk+\bq$; its adjoint multiplies by $\psi^*_{v\bk}$ and returns a density. Inserting the eigenvectors $h$ of $H_{\bk+\bq}$ in $Q_{\bk+\bq}$ turns (2.3) into the excluded part of (1.1):

$$
\chi_H(\bq;\br,\br';z)=\frac{n_{\mathrm{deg}}}{N_k}\sum_{\bk v}\sum_{h\in\mathcal H_{\bk+\bq}}M_{vh\bk\bq}(\br)\left[\frac{1}{z-\Delta_{vh}}-\frac{1}{z+\Delta_{vh}}\right]M^*_{vh\bk\bq}(\br') \tag{2.4}
$$

(2.3) is the time-reversal-paired form of the two ordered branches; without time reversal they differ and the route refuses (§8.3). $\chi_H$ is in the same plane-wave convention as $ZC_LZ^\dagger$, the one in which $W=(1-v\chi)^{-1}v$ with the $v$ of [ISDF (3.1)](isdf.md#isdf-vq); the explicit-band checks of §8.2 test the two together, factor for factor.

### <span class="n">2.3</span> Why χ_H needs no ISDF fit {: #sp-nofit }

Nothing in (2.3) is expanded in ζ. The excluded pair densities $M_{vh}$ never have to lie in the span of $Z$: $\chi_H$ reaches them through products with occupied orbitals on the real-space grid and the resolvent of $H$. ζ enters only as the set of fields whose screened interaction is wanted (§3), and $C_L$ keeps the fit it has in a finite-band run with `number_bands_chi` bands.

The ISDF error of the completed response is therefore that of the retained transitions alone; the excluded ones are exact to the solver tolerance. Two limits are exact. With every band retained, $\mathcal H$ is empty and the route is the finite-band one. With $\chi_H=0$ the operand of §3 is $V$ bit for bit. Moving a band from $L$ to $\mathcal H$ changes only the fitting error of its retained products.

## <span class="n">3</span> The screened interaction in the ζ basis {: #screen }

GN-PPM and COHSEX read $W$ only through $B(z)=Z^\dagger W(z)Z$ at $z=0$ and $i\omega_p$. That $N_\mu\times N_\mu$ matrix comes from linear solves with $N_\mu$ right-hand sides on the density sphere, with no plane-wave $W$ formed.
{: .intro }

### <span class="n">3.1</span> The rectangular solve {: #sc-rect }

`gw.screening_sternheimer.bare_operand`
{: .in-code }

With $v$ the diagonal Coulomb kernel that $V$ carries (same cutoff, head slots and truncation as [ISDF (3.1)](isdf.md#isdf-vq)), define

$$
F=v^{1/2}Z,\qquad C_H(z)=-v^{1/2}\chi_H(z)\,v^{1/2},\qquad A_H(z)=I+C_H(z) \tag{3.1}
$$

The interaction screened by the excluded transitions alone is $W_H=(1-v\chi_H)^{-1}v=v^{1/2}A_H^{-1}v^{1/2}$. Its projection onto the ζ basis is one solve with the $N_\mu$ columns of $F$. Writing $A_H^{-1}F=F+\Delta Y$ and using $F^\dagger F=V$:

$$
B_H=Z^\dagger W_HZ=F^\dagger A_H^{-1}F=V+F^\dagger\Delta Y,\qquad A_H\,\Delta Y=-C_H\,F \tag{3.2}
$$

The correction form keeps weak screening from hiding under the identity, and it is what the residual measures. `GATE high_band_v_identity` refuses the run unless $F^\dagger F$ equals the run's $V_\bq$ to $10^{-9}$ on every irreducible $\bq$, after the same fixed-$\bq$ projection.

### <span class="n">3.2</span> The low closure is the existing Dyson solve {: #sc-closure }

`gw.w_isdf.solve_w`
{: .in-code }

Adding the retained response on top of $W_H$ is a Dyson equation with $W_H$ as the bare interaction, $W=(1-W_HZC_LZ^\dagger)^{-1}W_H$. Moving the inverse through, $(1-W_HZC_LZ^\dagger)^{-1}W_HZ=W_HZ\,(I-C_LZ^\dagger W_HZ)^{-1}$, and projecting:

$$
B=Z^\dagger WZ=\big(I-B_H\,C_L\big)^{-1}B_H \tag{3.3}
$$

This is the finite-band Dyson solve $W=(I-VC_L)^{-1}V$ with $V$ replaced by $B_H$. The code hands $B_H$ to the unchanged `solve_w` in $V$'s place, and everything downstream runs unchanged: the q-wedge tables, the fixed-$\bq$ projection, the gates on $W$, the GN fit, the Σ executor. The fit still subtracts the bare $V$, $W^c=B-V$, which in correction form is

$$
B-V=F^\dagger\Delta Y+B_H\,C_L\,B \tag{3.4}
$$

### <span class="n">3.3</span> What is exact {: #sc-exact }

(3.2)–(3.3) are exact for the model (2.2). They need no orthogonality of $Z$, no inverse of $B_H$ and no augmented system of dimension $D+N_\mu$, and they include every coupling between retained and excluded transitions. The approximations left are those of a finite-band run with $L$ bands — the ISDF fit of $C_L$, the two cutoffs and the plasmon-pole model — plus the solver tolerance.

The limits hold exactly in the code: $\chi_H=0$ gives $B_H=V$ and the finite-band $W$ bit for bit, and $C_L=0$ gives $W=B_H$. At $\bq=0$ the $\bG=0$ slot of $v$ is zero, so $F$ carries no head; the head is a separate channel (§7).

### <span class="n">3.4</span> Block CG on the ζ columns {: #sc-cg }

`gw.screening_sternheimer.block_cg_correction`
{: .in-code }

On a gapped time-reversal-symmetric system both kernels of (2.3) are positive on $\mathcal H$ (§4.2), so $\chi_H(0)$ and $\chi_H(i\omega_p)$ are negative semidefinite, $C_H\succeq0$ and $A_H\succeq I$. The solve is conjugate gradients, and $\|A_H^{-1}\|\le1$ means errors do not grow. With the true residual of the correction equation,

$$
R=-\Delta Y-C_H\big(F+\Delta Y\big),\qquad \|\delta Y\|\le\|R\|,\qquad \|\delta B_H\|\le\|F\|\,\|R\| \tag{3.5}
$$

and the closure passes an error in $B_H$ on as

$$
\widetilde B-B=\big(I-\widetilde B_HC_L\big)^{-1}\big(\widetilde B_H-B_H\big)\big(I-C_LB_H\big)^{-1} \tag{3.6}
$$

The solve, per irreducible $\bq$ and frequency:

- **Range compression.** A thin SVD $F=Q_F\,(SV_h)$ keeps the $r=\mathrm{rank}\,F\le\min(D,N_\mu)$ directions above $10^{-13}$ of the largest. The solve runs on $Q_F$, and $F^\dagger\Delta Y=(SV_h)^\dagger\,Q_F^\dagger\Delta Y_Q\,(SV_h)$. On Si at 25 Ry, $D\approx540$ against $N_\mu=2190$ for the 1072-band basis.
- **One block.** All $r$ columns iterate together, so each block-CG step is one $\chi_H$ action on $r$ fields, batched through one application of $H$ (§4.1). Search directions below $10^{-12}$ of the largest singular value are dropped, which keeps the block iteration from breaking down.
- **Stopping.** Each column stops at $\|(I+C_H)\Delta Y_j+C_HF_j\|\le\epsilon\,\|C_HF_j\|$, with $\epsilon=$ `high_band_tol` (default $10^{-8}$). Reaching `high_band_outer_max_iter` refuses.
- **Receipt.** The true residual (3.5) is recomputed and logged with $\|F^\dagger\Delta Y\|/\|V\|$. $F^\dagger\Delta Y$ is made Hermitian and projected at time-reversal-fixed $\bq$ like $V$.

The workspace is a few $D\times r$ arrays per $\bq$, beside $Z$, $V$ and $B$. When $N_\mu\ge D$, as on small cells, the range of $F$ is the whole density sphere: the first block of search directions spans it, the block iteration converges in one step, and the work is that of $D$ field actions, the cost of building $\chi_H$ in plane waves. On the Si example ($N_\mu=2190$, $D$ = 536–588 per $\bq$) the static solve took one iteration per $\bq$ with a true residual of at most $7.7\times10^{-11}$, and $\|F^\dagger\Delta Y\|/\|V\|$ = 0.11–0.21. With $r<D$ (eight fields on Si at 12 Ry) it took 7–9 iterations.

!!! note
    The residual (3.5) is measured with the same action that the solve uses. With the `sternheimer` backend that action is itself converged only to `high_band_tol`, so (3.5) bounds the outer error for that action, not the action's own error; Herbst and Sun analyse the nesting [4]. The `chebyshev` backend has a certified uniform error and is the cross-check.

## <span class="n">4</span> Applying χ_H without empty bands {: #action }

One action of (2.3) on a block of fields costs, per degree of a polynomial or per Krylov iteration, one application of $H$ to every (field, occupied band, $\bk$) source. No empty band and no response matrix is formed.
{: .intro }

### <span class="n">4.1</span> Sources and densities {: #ac-sources }

`gw.high_band_response.source_map`, `density_map`
{: .in-code }

1. Transform the fields $\phi(\bG)$ of the density sphere to the real-space grid.
2. For every $\bk$ and occupied $v$, multiply by the periodic part $u_{v\bk}(\br)$ and by the umklapp phase $e^{i\bG_0\cdot\br}$ where $\bk+\bq=\bk'+\bG_0$ leaves the grid, gather onto the orbital sphere of $\bk'$ and project with $Q_{\bk'}$.
3. Apply the kernel of §4.2 to all sources at once.
4. Multiply by $u^*_{v\bk}$, transform back onto the density sphere, and sum over $\bk$ and $v$ with $-n_{\mathrm{deg}}/N_k$.

Steps 2 and 4 are an adjoint pair in one Fourier convention, $\langle D\phi,x\rangle=\langle\phi,D^\dagger x\rangle$, so $\chi_H$ is Hermitian where it should be. Every source of a block goes through one application of $H$, vectorized over $\bk$.

### <span class="n">4.2</span> The kernels at 0 and iω_p {: #ac-kernels }

GN-PPM samples at $z=0$ and $z=i\omega_p$, with $\omega_p=$ `ppm_omega_p`. The paired kernel of (2.3) is then

$$
\big(\Delta-z\big)^{-1}+\big(\Delta+z\big)^{-1}=\begin{cases}2\,\Delta^{-1}, & z=0\\[2pt] 2\,\Delta\big(\Delta^2+u^2\big)^{-1}, & z=iu\end{cases} \tag{4.1}
$$

a real, positive function of $\Delta$ on a gapped spectrum. It is applied to the full complex source vector. Taking the real part of a solution vector instead would make $\chi_H$ antilinear, so the action is checked to be complex-linear, $\chi_H(i\phi)=i\,\chi_H(\phi)$.

### <span class="n">4.3</span> The spectral interval and the lifted Hamiltonian {: #ac-interval }

The kernels only need to be accurate on the spectrum of $H_\bk$ on $Q_\bk$, enclosed in $[a_\bk,b_\bk]$ (Ry):

- $a_\bk$ is the last retained eigenvalue less its eigen-residual. Because $L$ is the complete lowest block, the first excluded eigenvalue lies above it. This is what the protected buffer is for: with only occupied bands retained, $a_\bk$ would be the valence maximum and certify no gap, so the route requires at least one retained empty band.
- $b_\bk=T_{\max}(\bk)+\max_\br V_{\mathrm{scf}}(\br)+\lambda_{\max}(V^{\mathrm{NL}}_\bk)^+$, an upper bound with the nonlocal term computed exactly from a problem of the projector dimension. It is loose: about 9 Ry above $\lambda_{\max}(H)$ on Si at 12 Ry.

Polynomials act on the lifted Hamiltonian

$$
H^{\mathrm{lift}}_\bk=H_\bk+\Psi_{L\bk}\big(a_\bk-E_{L\bk}\big)\Psi^\dagger_{L\bk} \tag{4.2}
$$

which equals $H_\bk$ on $Q_\bk$, commutes with $Q_\bk$, and moves every retained eigenvalue to $a_\bk$, inside the interval. A polynomial in $H^{\mathrm{lift}}$ therefore stays bounded on the whole space, and round-off that leaks into the retained span is not amplified. Inputs and outputs are projected with $Q$.

### <span class="n">4.4</span> Chebyshev resolvent {: #ac-cheb }

`solvers.high_band_resolvent.resolvent_chebyshev_coefficients`
{: .in-code }

With $c=(a+b)/2$, $s=(b-a)/2$ and $\hat H=(H^{\mathrm{lift}}-c)/s$, a resolvent with its pole $\sigma$ outside $[a,b]$ has the closed-form Chebyshev expansion

$$
\frac{1}{\lambda-\sigma}=\sum_{\ell\ge0}c_\ell(\sigma)\,T_\ell\Big(\frac{\lambda-c}{s}\Big),\qquad c_\ell(\sigma)=-\frac{(2-\delta_{\ell0})\,w^\ell}{s\,h},\qquad t=\frac{\sigma-c}{s},\quad h=\sqrt{t-1}\,\sqrt{t+1},\quad w=\frac{1}{t+h} \tag{4.3}
$$

on the branch $|w|<1$, with the uniform truncation bound

$$
\max_{\lambda\in[a,b]}\Big|\frac{1}{\lambda-\sigma}-\sum_{\ell\le p}c_\ell(\sigma)\,T_\ell\Big|\le\frac{2|w|^{p+1}}{s\,|h|\,(1-|w|)} \tag{4.4}
$$

The paired kernel (4.1) is the sum of the rows for $\sigma=E_{v\bk}+z$ and $\sigma=E_{v\bk}-z$, real for $z=iu$. Each source carries its own row (its own $E_{v\bk}$) and its target's interval, and all rows share one three-term recurrence $T_{\ell+1}=2\hat HT_\ell-T_{\ell-1}$. The degree $p$ is the smallest whose bound (4.4) is below `high_band_tol` times the smallest value of the kernel on the interval. That relative bound $\epsilon_f$ brackets the response, $(1-\epsilon_f)\,C_H\preceq\widetilde C_H\preceq(1+\epsilon_f)\,C_H$, so $A_H$ stays positive definite and $\widetilde B_H$ lies between $(1\pm\epsilon_f)^{-1}B_H$. The degree grows as $\tfrac12\sqrt\kappa\,\ln(2/\epsilon)$ with $\kappa=(b-E_v)/(a-E_v)$. A plan above the degree limit refuses; the degree is never lowered to fit.

### <span class="n">4.5</span> Sternheimer solves {: #ac-cg }

`solvers.high_band_resolvent.projected_pcg`, `multishift_cg`
{: .in-code }

The `sternheimer` backend solves the linear systems behind (4.1) instead:

- **Static.** $\Delta\,x=\xi$ for each source $\xi=D_{v\bk\bq}\phi$, by conjugate gradients on the lifted, shifted operator $H^{\mathrm{lift}}-E_{v\bk}$, preconditioned by the Teter–Payne–Allan factor of the source's kinetic energy [5]; the kernel is $2x$.
- **Probe.** Both $(\Delta\pm iu)\,x_\pm=\xi$ from one Krylov space of $\Delta$ (multi-shift CG [6]), unpreconditioned, since a shift-dependent preconditioner would break the shared space; the kernel is $x_++x_-$.

Each solve stops at relative residual `high_band_tol` or at `high_band_inner_max_iter` iterations and reports its true residual, recomputed. A preconditioner is never substituted into the argument of the Chebyshev polynomial: $f(M^{-1}H)$ is not $f(H)$.

!!! note
    In the current tree only the head complement (§7) refuses an unconverged inner solve (`GATE high_band_head_unconverged`). The screening path does not yet check the inner convergence flag, and it plans the Chebyshev degree against a fixed limit of 5000; `high_band_max_degree` is parsed but not read.

### <span class="n">4.6</span> Which backend {: #ac-choose }

Applications of $H$ per source vector for one action at relative tolerance $10^{-10}$, on one A100 ($z=2i$ Ry):

| System | Static, Chebyshev | Static, TPA-CG | $i\omega_p$, Chebyshev | $i\omega_p$, multi-shift CG |
|---|---|---|---|---|
| Si, 12 Ry, $3^3$ | 76 | 22 | 48 | 31 |
| Si, 30 Ry, $3^3$ | 111 | 23 | 70 | 51 |
| MoS₂, SOC, 15 Ry, $3\times3\times1$ | 206 | 55 | 90 | 58 |

The two backends agree to $1.3\times10^{-11}$ or better. The Chebyshev degree depends on $\sqrt{b/a}$ and pays for the loose $b$; the Krylov iteration count does not. `screening_high_band = sternheimer` is the production backend, and `chebyshev` is the certified reference.

## <span class="n">5</span> The band tail of Σᶜ {: #tail }

The completed $W$ makes the executor's $\Sigma^c$ correct for the intermediate bands it holds. The bands above remain, and with a small retained set they are the largest part of $\Sigma^c$, not a correction: 220–263 meV per $\bq$ on the model of §5.2 with four protected bands.
{: .intro }

### <span class="n">5.1</span> The excluded-band sum {: #ta-sum }

`gw.sigma_high_band.explicit_sigma_high`
{: .in-code }

Split $\Sigma^c=\Sigma^L+\Sigma^H$ by the intermediate band. $\Sigma^L$ is the executor's sum over the retained bands, now on the completed $W$. The occupied branch is entirely retained and has no tail; the $\bq\to0$ head of Σ is band-diagonal and has none either. For the diagonal element of a state $a$ at $\bk$, at an absolute energy $E$ (Ry), the excluded bands $h$ at $\bk-\bq$ would add

$$
\Sigma^H_a(E)=\frac{1}{N_k}\sum_\bq\sum_{h\in\mathcal H_{\bk-\bq}}\sum_{\mu\nu}\overline{\rho_{ah}(\br_\mu)}\left[\frac{R_\bq(\mu,\nu)}{E-E_{h\bk-\bq}-\Omega_\bq(\mu,\nu)+i\eta}+\tfrac12\,W^{c,\mathrm{inv}}_\bq(\mu,\nu;0)\right]\rho_{ah}(\br_\nu) \tag{5.1}
$$

with $\rho_{ah}(\br)=\psi_{a\bk}(\br)\,\psi^*_{h\bk-\bq}(\br)$. This is the empty branch of [Frequency treatments (1.2)](frequency-treatments.md#frame-poles) and the invalid-element static term of [(4.3)](frequency-treatments.md#ppm-invalid), restricted to $h\in\mathcal H$. $R$ is the empty-branch residue $R_+$, which with time reversal is the $R$ of [(4.1)](frequency-treatments.md#ppm-fit) there. The overall sign and the conjugated slot are pinned by a parity test: the executor run with $N$ and with $N-K$ bands differs by (5.1) over the $K$ removed bands to $3.9\times10^{-14}$.

Written with the centroid samples $\rho_{ah}(\br_\mu)$, (5.1) is what the executor would compute if it held the excluded bands. §5.2 shows why it must not.

### <span class="n">5.2</span> Why centroid interpolation diverges {: #ta-diverge }

A high band is close to a plane wave, so $|\psi_h(\br_\mu)|^2$ is about $1/V_{\mathrm{cell}}$ at every point, whatever its energy. The diagonal $\mu=\nu$ terms of (5.1) then sum, with $g(\varepsilon)\propto\sqrt\varepsilon$ the free-electron density of states, to

$$
\sum_\mu|\psi_a(\br_\mu)|^2R(\mu,\mu)\sum_{h}\frac{|\psi_h(\br_\mu)|^2}{E-E_h-\Omega(\mu,\mu)}\ \approx\ -\sum_\mu|\psi_a(\br_\mu)|^2R(\mu,\mu)\int^{E_{\mathrm{wfc}}}\frac{g(\varepsilon)}{\varepsilon}\,d\varepsilon\ \propto\ -\sqrt{E_{\mathrm{wfc}}} \tag{5.2}
$$

the local Green's function $G(\br_\mu,\br_\mu)$ of three dimensions, carried by a fixed residue. The true matrix element $\langle\rho_{ah}|W^c|\rho_{ah}\rangle$ falls as the energy of $h$ grows: $\rho_{ah}$ oscillates on the length scale of $\psi_h$, where $v(\bq+\bG)\propto1/|\bq+\bG|^2$ suppresses it. The centroid samples carry no such decay. Interpolating an excluded pair density aliases it into the smooth span of ζ instead of attenuating it.

!!! note "Measured"
    Cohen–Bergstresser Si, $2\times2\times2$, in an independent NumPy oracle. $W$, ζ and the GN model are held fixed and the orbital cutoff is raised from 3 to 24 Ha. The interpolated $\Sigma^H$ of the conduction state at Γ goes $-361\to-700\to-1219\to-1955$ meV per $\bq$, with slope $-513$ meV/$\sqrt{\mathrm{Ha}}$ against the predicted $-506$ ($-492$ against $-480$ for the valence maximum). Over the same ladder the exact sum and the projected form of §5.3 converge, to 0.003 meV, once the orbital sphere covers the density sphere.

At a fixed cutoff the interpolation error shrinks with $N_\mu$ ($-629$ to $-14$ meV from $N_\mu=64$ to 192), because $R(\mu,\mu)$ shrinks with the volume per centroid. A test at one cutoff with a large $N_\mu$ can therefore pass; the falsifying test is a cutoff ladder at fixed $N_\mu$. The static term of (5.1) has a second divergent piece: its band sum is the projector kernel $Q(\br_\mu,\br_\nu)$ at the centroids.

### <span class="n">5.3</span> Projecting the pair density {: #ta-galerkin }

`gw.sigma_high_band.dual_basis`
{: .in-code }

$B$ represents $W$ on the span of $Z$. Instead of sampling $\rho_{ah}$ at the centroids, project it onto that span:

$$
\rho_{ah}(\bq+\bG)\approx\sum_\beta Z_{\bG\beta}\,c_{ah,\beta},\qquad c_{ah}=\hat Z^\dagger\rho_{ah},\qquad
\hat Z=\begin{cases}Z\,(Z^\dagger Z)^{-1} & \text{L2 fit (default)}\\ v\,Z\,V^{-1} & \text{Coulomb fit}\end{cases} \tag{5.3}
$$

$\rho_{ah}(\bq+\bG)$ are the plane-wave coefficients of $\psi_{a\bk}\psi^*_{h\bk-\bq}$, a density of momentum $\bq$ on the ζ sphere of $\bq$. $\Sigma^H$ is (5.1) with the coefficients in place of the samples:

$$
\Sigma^H_a(E)=\frac{1}{N_k}\sum_\bq\sum_{h\in\mathcal H_{\bk-\bq}}\sum_{\beta\gamma}\overline{c_{ah,\beta}}\left[\frac{R_\bq(\beta,\gamma)}{E-E_{h\bk-\bq}-\Omega_\bq(\beta,\gamma)+i\eta}+\tfrac12\,W^{c,\mathrm{inv}}_\bq(\beta,\gamma;0)\right]c_{ah,\gamma} \tag{5.4}
$$

- **One model for every band.** For a pair density the ISDF fit represents, the coefficients are its centroid values, and (5.4) is the executor's formula. $\Sigma^L$ and $\Sigma^H$ then use the same model.
- **Convergent.** $c^\dagger B^c c=\langle P\rho|W^c|P\rho\rangle$, with $P$ the projection onto the span. Its model-free static analogue converges with the projection (4 % at $N_\mu=64$, 0.2–0.5 % at 192 on the model), and on the cutoff ladder it converges at the plane-wave reference's rate.
- **The slot.** The fit is of $\psi_a\psi^*_h$, the density of momentum $\bq$. Fitting $\psi^*_a\psi_h$ against $\zeta_\bq$ would mix $\bq$ and $-\bq$.
- **The metric.** The L2 fit is better than or equal to the Coulomb fit at every $N_\mu\ge48$ tested; both reach the same floor from $N_\mu=128$.

Errors per $\bq$ against a plane-wave reference with the same $W$ (the model of §5.2, eight retained bands):

| $N_\mu$ | Interpolated (5.1) | Projected, Coulomb fit | Projected, L2 fit |
|---|---|---|---|
| 64 | −436 to −720 meV (2.0–2.8 × $\Sigma^H$) | +7.6 to +14.4 meV (2.9–6.5 %) | +2.4 to +6.8 meV |
| 192 | −14 to −18 meV | +3.1 to +5.6 meV (1.2–2.1 %) | +3.1 to +4.8 meV |

The projected error does not fall below 1.3–2 % of $\Sigma^H$: more points (to 384) and a wider training window move it by at most 0.7 meV. §6.1 identifies the cause.

`sigma_high_band = planewave` is the reference arm of the same formula: $\hat Z=I$ on the density sphere, so $c_{ah}=\rho_{ah}(\bq+\bG)$ exactly, with the GN model fitted element by element in plane waves. It needs $W^c(\bG,\bG')$ and is for small systems only.

### <span class="n">5.4</span> Band-free evaluation {: #ta-bandfree }

`gw.sigma_high_band.pair_sources`, `chebyshev_node_amplitudes`, `evaluate_on_shell`
{: .in-code }

Each coefficient is an overlap with one source vector per basis function:

$$
c_{ah,\beta}=\big\langle\psi_{h\bk-\bq}\big|s_{a\beta}\big\rangle,\qquad s_{a\beta}=Q_{\bk-\bq}\big[\psi_{a\bk}\,\hat\zeta^*_\beta\big],\qquad \hat\zeta_\beta(\br)=\sum_\bG\hat Z_{\bG\beta}\,e^{i(\bq+\bG)\cdot\br} \tag{5.5}
$$

(the inner product on the FFT box, with the umklapp phase of §4.1). The band sum of (5.4) is then a matrix function of $H$ between sources, $\sum_h\overline{c_{ah,\beta}}\,f(E_h)\,c_{ah,\gamma}=\langle s_{a\beta}|Q\,f(H)\,Q|s_{a\gamma}\rangle$. Every element has its own shift $\Omega_\bq(\beta,\gamma)$, so no single resolvent serves them. A Laplace rule separates the band, the element and the energy. It needs $x=E_h+\Omega-E>0$ for every excluded band and live pole, that is, every evaluation energy below $a+\Omega_{\min}$ (`GATE sigma_high_band_noncrossing`). Then

$$
\frac{1}{E+i\eta-E_h-\Omega}\approx-\sum_j\alpha_j\,e^{\tau_j(E+i\eta-E_0)}\,e^{-\tau_j(E_h-E_0)}\,e^{-\tau_j\Omega},\qquad \frac1x\approx\sum_j\alpha_je^{-\tau_jx},\quad x\in[x_{\min},x_{\max}] \tag{5.6}
$$

with the minimax planner of $\chi^0$ ([Time–frequency transforms §3.4](time-frequency.md#exp-minimax)) and $[x_{\min},x_{\max}]$ built from the valid poles only. On the Si example, with the Σ window at bands 1–16 (the smallest that holds the conduction minimum without cutting a multiplet), 24 retained bands put the bottom of the excluded spectrum 1.15 eV above the highest Σ state; with 16 retained bands the Σ states lie up to 3.6 eV above it, and only the pole energy keeps $x$ positive. Then

$$
\Sigma^H_a(E)=\frac{1}{N_k}\Big[-\sum_j\alpha_j\,e^{\tau_j(E+i\eta-E_0)}A_{a,j}+C_a\Big],\qquad A_{a,j}=\sum_\bq\sum_{\beta\gamma}R_\bq(\beta,\gamma)\,e^{-\tau_j\Omega_\bq(\beta,\gamma)}\,\Gamma^j_{a,\beta\gamma},\qquad \Gamma^j_a=S_a^\dagger\,Q\,e^{-\tau_j(H-E_0)}\,Q\,S_a \tag{5.7}
$$

with $S_a$ the sources of $a$ as columns and $C_a$ the static term of §5.5. The energy enters only through one scalar per node, so every evaluation energy and $d\Sigma^H/dE$ come at no extra cost.

The exponential has a Chebyshev series on $[a,b]$ with scaled Bessel coefficients, $\tilde I_\ell(x)=e^{-x}I_\ell(x)$:

$$
e^{-\tau(\lambda-E_0)}=\sum_{\ell\ge0}(2-\delta_{\ell0})\,(-1)^\ell\,e^{-\tau(a-E_0)}\,\tilde I_\ell(\tau s)\,T_\ell\Big(\frac{\lambda-c}{s}\Big) \tag{5.8}
$$

with $e_\ell(\tau)$ its coefficients. All nodes share the moments $\mathcal M_\ell=S_a^\dagger T_\ell(\hat H)S_a$, and $\Gamma^j_a=\sum_\ell e_\ell(\tau_j)\,\mathcal M_\ell$. With $V_\ell=T_\ell(\hat H)S_a$, the identities $T_{2\ell}=2T_\ell^2-1$ and $T_{2\ell+1}=2T_{\ell+1}T_\ell-T_1$ give

$$
\mathcal M_{2\ell}=2V_\ell^\dagger V_\ell-\mathcal M_0,\qquad \mathcal M_{2\ell+1}=2V_{\ell+1}^\dagger V_\ell-\mathcal M_1 \tag{5.9}
$$

so degree $p$ costs about $p/2$ applications of $H$ per source, half the count of accumulating each node's vector. Each $\mathcal M_\ell$ is contracted as it is formed with the node factors $R\circ e^{-\tau_j(\Omega+E_0-E_{\mathrm{ref}})}$, so $\Gamma^j$ is never stored; the memory is $n_\tau N_\mu^2$ plus three source blocks.

### <span class="n">5.5</span> The static-limit term {: #ta-static }

Under `ppm_invalid_mode = static_limit` (the default), an invalid element adds $+\tfrac12W^c(0)$ for every empty band. Over the excluded bands it closes with $Q$ alone, with no resolvent:

$$
C_a=\frac12\sum_\bq\sum_{\beta\gamma}W^{c,\mathrm{inv}}_\bq(\beta,\gamma;0)\,\big\langle s_{a\beta}\big|Q\big|s_{a\gamma}\big\rangle \tag{5.10}
$$

It is 0.1–3 meV per $\bq$ on the model, up to 1.4 % of $\Sigma^H$, the size of the floor in §5.3, so it is not optional. Its sign and size depend on the basis: 4–6 % of the ζ-basis elements are invalid, against 44–46 % in plane waves.

## <span class="n">6</span> A basis-independent plasmon pole {: #modes }

With $W$ and both band sums complete, what remains is the plasmon-pole model. The elementwise Godby–Needs fit [10] depends on the basis it is done in. Fitting in the eigenbasis of the screening removes that dependence.
{: .intro }

### <span class="n">6.1</span> The elementwise fit depends on the basis {: #mo-basis }

A change of basis within the same span, $Z\to ZT$ with $T$ invertible, transforms both samples by congruence, $B^c\to T^\dagger B^cT$. A model that depends only on $W$ restricted to the span must transform the same way. The elementwise fit of [Frequency treatments (4.1)](frequency-treatments.md#ppm-fit) applies a nonlinear function entry by entry. That commutes with permutations and diagonal rescalings of the basis, not with rotations, so two bases of one span give two different models.

On the model of §5.2, with the same span and the same projected densities, redoing the fit in the Coulomb-orthonormal basis $ZV^{-1/2}$ moves $\Sigma^H$ by up to 3.6 meV per $\bq$, the whole of the floor of §5.3. At $N_\mu=192$ it cuts the error against the plane-wave reference from 3.1–5.6 meV to 1.2–2.0 meV (0.5–0.8 %).

The production comparison on the Si example points the same way. The indirect-gap differences, LORRAX − BerkeleyGW at eqp0, in meV:

| Bands | COHSEX (static $W$) | GN-PPM | Full frequency |
|---|---|---|---|
| 100 | −0.8 | −2.1 | −3.1 |
| 204 | — | +4.8 | −1.7 |
| 396 | — | −12.7 | −5.9 |
| 632 | +2.2 | −17.0 | −6.5 |
| 1072 | +2.3 | **−44.8** | −2.3 |

LORRAX's GN fit is elementwise in $(\mu,\nu)$ and BerkeleyGW's in $(\bG,\bG')$, both at $\omega_p=2$ Ry. The full-frequency column compares BerkeleyGW's contour-deformation $\Sigma$ with LORRAX's [tangential model](tangential-w.md). The static $W$ agree, the full-frequency $\Sigma$ agree, and evaluating LORRAX's $\Sigma$ on BerkeleyGW's own $W$ moves it by at most 0.8 meV at 396 bands. Only the plasmon-pole models differ, and their difference grows with the band count. The basis dependence of the elementwise fit is the leading explanation; it is not yet shown to be the whole of it.

### <span class="n">6.2</span> Mode-resolved GN {: #mo-pencil }

`gw.ppm_modes`
{: .in-code }

`ppm_fit = modes` <span class="status in-progress">In progress</span>. With $B^c(z)=B(z)-V=Z^\dagger W^c(z)Z$, time reversal and the RPA, $-W^c(iu)=\sum_S2\Omega_Sb_Sb_S^\dagger/(\Omega_S^2+u^2)$ ([Analytic structure of W §3](w-structure.md#positivity)) is positive semidefinite and decreases with $u$. The two samples therefore form a Loewner chain, which every congruence preserves:

$$
-B^c(0)\ \succeq\ -B^c(i\omega_p)\ \succeq\ 0 \tag{6.1}
$$

Solve the generalized Hermitian eigenproblem of the pair on the range of $-B^c(0)$,

$$
-B^c(i\omega_p)\,x_j=\lambda_j\,\big(-B^c(0)\big)\,x_j,\qquad x_j^\dagger\big(-B^c(0)\big)\,x_k=\delta_{jk},\qquad 0\le\lambda_j\le1 \tag{6.2}
$$

and set

$$
\Omega_j^2=\omega_p^2\,\frac{\lambda_j}{1-\lambda_j},\qquad u_j=-B^c(0)\,x_j,\qquad
B^c(z)\approx\sum_j\frac{\Omega_j^2\,u_ju_j^\dagger}{z^2-\Omega_j^2}=\sum_j\frac{\Omega_j}{2}\,u_ju_j^\dagger\left[\frac{1}{z-\Omega_j}-\frac{1}{z+\Omega_j}\right] \tag{6.3}
$$

### <span class="n">6.3</span> Properties {: #mo-props }

- **Both samples are reproduced.** $\sum_ju_ju_j^\dagger=-B^c(0)$ by completeness of the $x_j$ in the metric $-B^c(0)$, and at $z=i\omega_p$ each mode carries $\Omega_j^2/(\omega_p^2+\Omega_j^2)=\lambda_j$, so the sum is $-B^c(i\omega_p)$.
- **It is GN in the right basis.** For one element, $\lambda=B^c(i\omega_p)/B^c(0)$ and (6.3) gives $\Omega^2=\omega_p^2W^c(i\omega_p)/[W^c(0)-W^c(i\omega_p)]$, the Godby–Needs formula. The mode model is the elementwise fit done in the basis that diagonalizes both samples at once.
- **Physical residues.** Each residue $(\Omega_j/2)\,u_ju_j^\dagger$ is positive semidefinite, and when (6.1) holds there are no invalid modes, so there is no static-limit term. Near the ends of $[0,1]$ the fit follows a fixed policy and counts every mode it changes. $\lambda_j>1-\delta$, with $\delta=10^{-4}$ and including violations $\lambda_j>1$, is a static mode: its pole is capped at $\Omega_{\mathrm{cap}}=\omega_p\sqrt{(1-\delta)/\delta}$ (200 Ry at $\omega_p=2$ Ry) and its static value is kept exactly. A mode with $\Omega_j<10^{-3}$ Ry, including $\lambda_j<0$, is dropped.
- **Basis independent.** Under $Z\to ZT$ the $\lambda_j$ are unchanged, $x_j\to T^{-1}x_j$ and $u_j\to T^\dagger u_j$, while the coefficients of (5.3) go to $T^{-1}c$. Every $u_j^\dagger c$, and so $\Sigma$, is invariant within the span. The one basis-dependent step is the cut of the numerical null space of $-B^c(0)$ (padding, the head direction at $\bq=0$): $-B^c(0)$ is equilibrated by its diagonal, and directions below $10^{-10}$ of the largest eigenvalue are dropped with their weight reported. In a unit test that rotates the basis by random $T$ of condition number below 20, the mode $\Sigma$ moves by at most $7\times10^{-16}$ relative and the elementwise $\Sigma$ by 0.9–87 %.
- **A shared-pole model.** (6.3) is the form of the [tangential model (2.1)](tangential-w.md#model-form) with $b_j=(\Omega_j/2)^{1/2}u_j$ and at most $N_\mu$ poles; the store `file_io.tangential_store` holds it as $\sum_jb_jb_j^\dagger/(z^2-\Omega_j^2)$ with $b_j=\Omega_ju_j$. The retained-band $\Sigma^L$ therefore runs on the existing tangential executor, with the GN route's frame and band plan, and no new Σ kernel. The model is the two-sample member of the shared-pole family, from one $N_\mu\times N_\mu$ generalized eigenproblem per $\bq$. Like the models of von der Linden and Horsch [7] and Engel and Farid [8], it takes the poles from eigenmodes of the screening rather than from each matrix element.

### <span class="n">6.4</span> The tail with modes {: #mo-tail }

`gw.sigma_high_band.chebyshev_diagonal_moments`, `solvers.high_band_resolvent.chebyshev_moments`
{: .in-code }

Every residue of (6.3) has rank one and a single shift, so (5.4) becomes a sum of diagonal resolvent elements with one source per mode:

$$
\Sigma^H_a(E)=\frac{1}{N_k}\sum_\bq\sum_j\frac{\Omega_j}{2}\,\Big\langle s_{aj}\Big|\,Q\,\big(E+i\eta-\Omega_j-H\big)^{-1}Q\,\Big|s_{aj}\Big\rangle,\qquad s_{aj}=\sum_\beta\overline{u_{\beta j}}\,s_{a\beta} \tag{6.4}
$$

since $\langle\psi_h|s_{aj}\rangle=u_j^\dagger c_{ah}$. With (4.3) at $\sigma_j=E+i\eta-\Omega_j$,

$$
\Sigma^H_a(E)=-\frac{1}{N_k}\sum_\bq\sum_j\frac{\Omega_j}{2}\sum_\ell c_\ell\big(E+i\eta-\Omega_j\big)\,m_{aj,\ell},\qquad m_{aj,\ell}=\big\langle s_{aj}\big|T_\ell(\hat H)\big|s_{aj}\big\rangle \tag{6.5}
$$

The moments do not depend on $E$; they are diagonal, as in the kernel polynomial method [9], and (5.9) gives them at about $p/2$ applications of $H$ per source. No Gram matrix of $N_\mu^2$ elements and no Laplace rule are needed; each energy costs a few scalars per mode and degree. The band-free (6.5) equals the explicit sum over every excluded band of a model Si to $4.6\times10^{-15}$.

!!! note "Pending"
    The mode fit (6.2)–(6.3) and its retained-band $\Sigma$ are implemented and unit-tested; the tail (6.5) is implemented and checked against the explicit sum. Their measurement on the Si example, from 100 to 1072 bands, against LORRAX's elementwise GN and the BerkeleyGW GN-PPM and full-frequency anchors of §6.1, is <span class="status in-progress">Pending</span>.

## <span class="n">7</span> The q → 0 head and wings {: #head }

`gw.high_band_head`
{: .in-code }

The head and wings of $\chi$ at $\bq\to0$ are a separate channel: the tensor $S_{ab}(z)$ and the wings $Y$, $Z$ of [The q → 0 head §1.2–1.3](q0-head.md#s-tensor), summed over the $\chi$ band window and then folded through the Γ body of this run's $W$. With `screening_high_band` on, the complement of every band above the window is added to $S$, $Y$ and $Z$ before that fold, so the fold sees window and complement once. The source is a $k\cdot p$ Sternheimer tangent $d_{v,a}=-\Delta_v^{-1}Q\,(\partial_{k_a}H)\,u_v$, with the nonlocal part of $\partial_kH$, solved by the backends of §4 at $0$ and $i\omega_p$. On the Si example it is 1.07 % of $\mathrm{tr}\,S$ at $z=0$ and 7.9 % at $z=2i$ Ry with 16 retained bands, 0.07 % and 1.9 % with 24, and it moves the gap by +0.4 meV. The head of $\Sigma$ is band-diagonal and has no tail.

## <span class="n">8</span> Cost, validation and scope {: #status }

The route trades floating-point work for memory and disk: no file of empty bands, a ζ basis fitted on the retained set, and no plane-wave matrix of $W$, $\chi$ or $G$.
{: .intro }

### <span class="n">8.1</span> Cost and memory {: #st-cost }

With $p$ the polynomial degree or Krylov iteration count, $n_{\mathrm{out}}$ the block-CG iterations, $r=\mathrm{rank}\,F\le N_\mu$, $N_v$ occupied bands, $S$ the orbital-sphere size, $N_a$ the requested states and $K$ the mode count:

| Stage | Applications of $H$ | Workspace |
|---|---|---|
| Screening, per irreducible $\bq$ and frequency | $N_kN_v\,r\,p\,n_{\mathrm{out}}$ | a few $D\times r$ arrays; one block of $N_kN_v r$ orbital vectors |
| $\Sigma^H$, elementwise model, per QP $\bk$ | $N_aN_q\,N_\mu\,p/2$, and a Gram of $N_\mu^2S$ per moment | $n_\tau N_\mu^2$ and three source blocks |
| $\Sigma^H$, mode model, per QP $\bk$ | $N_aN_q\,K\,p/2$ | $K(p+1)$ moments and three source blocks |

One application of $H$ costs $\mathcal O(N_r\log N_r)$ for the local part and $\mathcal O\big(S(N_{\mathrm{proj}}+|L|)\big)$ for the nonlocal part and the projector. Since $N_kN_v$, $r$ and $N_r$ all grow with the system, the screening is $\mathcal O(N^4)$, like other Sternheimer and density-matrix GW methods, and not cubic. No $S\times S$ array and no plane-wave matrix of $\chi$, $\varepsilon$ or $W$ is formed; $W^c(\bG,\bG')$ appears only in the `planewave` reference arm and in tests. The field block is $D\times D$ only when $N_\mu\ge D$ (§3.4).

Measured on one A100, whole $H$ vectorized over $\bk$: Si at 30 Ry applies 385 000 vectors per second and MoS₂ with SOC at 15 Ry 96 000. The FFTs are 71–73 % of an application, the nonlocal part 6–7 % and the projector 5–11 %; the application is bound by memory bandwidth (about 70 % of the HBM peak), and the GPU is busy 94–100 % of the time inside the $\chi_H$ loops.

In the proof of concept every operand is resident on one device, including $u_{v\bk}(\br)$ on the full grid ($N_kN_vn_sN_r$ complex numbers; 0.35 GB for MoS₂ $3\times3\times1$). The largest array is the source block of one $\chi_H$ action, $N_kN_v$ orbital vectors per field. With every field in one pass it can exceed a GPU: on Si with spin–orbit coupling and 24 retained bands the compiled action asked for 163 GB. `high_band_field_block` bounds the fields per pass.

On the Si example the static screening of the COHSEX run of §8.2 took 603 s for 8 irreducible $\bq$ on one A100 (73–78 s per $\bq$, after a 22 s setup), and the whole run 828 s, against 91 s for the same run without the completion. Wall time and $N_\mu$ against a finite-band run with about ten times as many empty as occupied bands: <span class="status in-progress">Pending</span>.

### <span class="n">8.2</span> Validation {: #st-valid }

Each check compares against an explicit sum over every excluded band of a dense diagonalization of the same Hamiltonian, or against an all-band run.

| Check | Reference | Result |
|---|---|---|
| $\chi_H$ action, Chebyshev | explicit excluded-band sum, Si 12 Ry $3^3$, two $\bq$ (one wrapping), $z=0$, $2i$ Ry | $5.2\times10^{-14}$ to $6.4\times10^{-14}$ relative (CPU and A100) |
| $\chi_H$ action, Sternheimer, tolerance $10^{-8}$ | same | $\le9.6\times10^{-10}$ |
| Linearity, adjointness, Hermiticity | — | $1.3\times10^{-16}$, $1.5\times10^{-15}$, $3\times10^{-17}$ |
| Real WFN, Si SOC 25 Ry, 64 $\bk$ | retained eigen-residual in LORRAX's $H$; the two backends against each other | $2.3\times10^{-8}$ Ry; $9.6\times10^{-12}$ ($z=0$), $6.1\times10^{-12}$ ($2i$ Ry) |
| Closure (3.3) | dense $Z^\dagger[(1-v\chi_{\mathrm{model}})^{-1}v]Z$, synthetic | $2.3\times10^{-15}$ ($z=0$), $1.7\times10^{-15}$ ($z=0.73i$) |
| Closure on LORRAX's $\chi_H$ (Sternheimer backend) | all-band ordered sum, Si 12 Ry, $\bq=0$ and two $\bq$ (one wrapping), $z=0$, $2i$ Ry | $\le3.3\times10^{-13}$; finite-band $W$ 0.12–0.31 away |
| Head complement $S$, $Y$, $Z$ | all-band sum over a dense $H$, Si $4^3$ 25 Ry | $8.2\times10^{-14}$ (scalar), $4.9\times10^{-14}$ (SOC) |
| $\Sigma^H$ band-free (5.7), L2 / Coulomb / plane-wave | explicit excluded-band sum, model Si | $4.3\times10^{-12}$ / $4.3\times10^{-12}$ / $7.7\times10^{-13}$ |
| $\Sigma^H$ band-free with modes (6.5) | same | $4.6\times10^{-15}$ |
| Cutoff ladder at fixed $N_\mu$ and ζ (§5.2), model Si | ratio of successive increments of $\Sigma^H$ | 0.93 interpolated (no convergence); 0.43 projected |
| $\Sigma^H$ convention (5.1) | executor with $N$ and $N-K$ bands | $3.9\times10^{-14}$ |
| Projected against plane-wave GN | model Si, §5.3 | 2.9–6.5 % at $N_\mu=64$; floor 1.3–2 % |
| Mode fit (6.3) | both samples; basis rotation | $<10^{-12}$; $\le7\times10^{-16}$ (elementwise: 0.9–87 %) |
| COHSEX, $\chi$ window 16 + completion, Σ window 1072, $N_\mu=2190$ | all-band LORRAX COHSEX, gap 1.7573 eV, 192 states | gap −0.2 meV (+0.2 meV with the head complement); states −0.94 meV mean, 0.08 std, 1.09 max (finite-band 16: gap −309 meV) |
| GN-PPM, 16 and 24 retained bands, screening and tail | all-band LORRAX GN-PPM gap, 1.2651 eV (eqp1 1.1371) | <span class="status in-progress">Pending</span> |
| Mode-resolved GN | BerkeleyGW GN-PPM 1.3099 eV; full frequency 1.3702 / 1.3679 eV | <span class="status in-progress">Pending</span> |

An all-band LORRAX run is the reference for the completion; BerkeleyGW also tests the plasmon-pole model (§6.1). The 1072-band reference is complete only at Γ: elsewhere its top 66–102 states are cropped, worth about 1 meV in the gap; the uniform −0.9 meV of the COHSEX row is within it. LORRAX's COHSEX Coulomb hole is a band sum over the Σ window ([Frequency treatments (3.2)](frequency-treatments.md#static-cohsex)), not a closure, so a COHSEX run that shrinks both windows cannot isolate the screening: the clean test shrinks the $\chi$ window and keeps the Σ window at the complete basis.

<!-- PENDING (refresh when R/S/X/P report): N_mu scans for the 16/24-band windows (R; the first s16/s24 scans
     with left window 0:12 are void), GN legs (R: prep_s16/prep_s24, Sigma window 1-16, vs lx1072_gn; H's e2e3 run
     stopped at GATE xla_rematerialization, 163 GB), mode-GN 100->1072 (P), wall time vs the 100-band baseline (R). -->

### <span class="n">8.3</span> Scope and refusals {: #st-scope }

`gw_config.refuse_unsupported_high_band`
{: .in-code }

!!! refuses
    - `compute_mode` other than `gn_ppm` or `cohsex`; `sigma_high_band` with anything but `gn_ppm` (`GATE high_band_mode`, `GATE high_band_sigma_mode`).
    - `screening_diagrams` other than `w_rpa`, or `screening_source = bgw_epsmat` (`GATE high_band_diagrams`, `GATE high_band_source`).
    - `qp_solver = self_consistent`: QP-rotated orbitals are not eigenvectors of $H$ (`GATE high_band_sc`).
    - Metals and fractional occupations (`GATE high_band_metal`), and a retained set with no empty band, which certifies no gap.
    - `bispinor = true` (`GATE high_band_bispinor`), a magnetic $V_{\mathrm{scf}}$, or a WFN whose measured time reversal is broken (`GATE high_band_trs`): the ordered branches are not implemented.
    - `mc_average_placement` other than `off`, and `use_bgw_vcoul = true` (`GATE high_band_mc_average_placement`, `GATE high_band_bgw_vcoul`).
    - The host-staged screening route, or a solve without an irreducible $\bq$ wedge (`GATE high_band_host_staged`, `GATE high_band_wedge`).
    - `high_band_qe_save` unset (`GATE high_band_qe_save`).
    - A $\chi$ window that does not start at band 0 or ends inside a degenerate multiplet (`GATE high_band_retained`).
    - `sigma_high_band` without `screening_high_band`, or with `use_band_extrapolation = true`, its default: the spectral-shell tail models the same $\Sigma^c$. Set it to `false`.
    - An evaluation energy at or above the bottom of the excluded spectrum plus the smallest pole (`GATE sigma_high_band_noncrossing`). Retain more bands.
    - For the head complement: `head_dense_file`, or `nspin` ≠ 1 (`GATE high_band_head_scope`).
    - `ppm_fit = modes` outside `compute_mode = gn_ppm`, on a host-staged fused fit, with time-domain observers, or on a WFN whose measured time reversal is broken.

Not covered: DFT+U (the Hamiltonian has no $U$ term), quasiparticle self-consistency, metals, the ordered response of a magnet, off-diagonal $\Sigma^H$, and distribution over several devices. The elementwise plasmon-pole floor of §6.1 remains unless the mode model is used.

## <span class="n">9</span> Keys {: #keys }

The keys below change what this page computes. Full entries are on the [GW input keywords](../drivers/gw/keywords.md) page.
{: .intro }

| Key | Default | Role here |
|---|---|---|
| [`screening_high_band`](../drivers/gw/keywords.md#screening_high_band) | `off` | `chebyshev` or `sternheimer`: the backend of §4; turns on §2–§4 and §7. |
| [`sigma_high_band`](../drivers/gw/keywords.md#sigma_high_band) | `off` | `zeta`: the projected tail of §5; `planewave`: its reference arm. |
| [`high_band_tol`](../drivers/gw/keywords.md#high_band_tol) | `1e-8` | Relative tolerance of the block CG (§3.4) and of the $\chi_H$ action (§4.4–4.5). |
| [`high_band_qe_save`](../drivers/gw/keywords.md#high_band_qe_save) | — | The QE `.save` whose SCF density built the WFN; with `high_band_pseudo_dir`, the Hamiltonian of §2.1. |
| [`high_band_field_block`](../drivers/gw/keywords.md#high_band_field_block) | `0` | Fields per batched $\chi_H$ action (a memory knob); `0` takes all columns at once. |
| [`high_band_outer_max_iter`](../drivers/gw/keywords.md#high_band_outer_max_iter) | `200` | Cap on block-CG iterations; reaching it refuses. `high_band_inner_max_iter` (2000) caps the inner Krylov solves; `high_band_max_degree` (20000) is parsed but not yet read (§4.5). |
| [`number_bands_chi`](../drivers/gw/keywords.md#number_bands_chi) | `number_bands` | The retained set $L=[0,$ `number_bands_chi`$)$. |
| [`use_band_extrapolation`](../drivers/gw/keywords.md#use_band_extrapolation) | unset → `true` | Must be `false` with `sigma_high_band`. |
| [`ppm_omega_p`](../drivers/gw/keywords.md#ppm_omega_p) | `2.0` Ry | The probe $i\omega_p$ of §4.2 and §6. |
| [`ppm_invalid_mode`](../drivers/gw/keywords.md#ppm_invalid_mode) | `static_limit` | Whether the static term of §5.5 is present. |
| `ppm_fit` | `elementwise` | `modes`: the mode-resolved fit of §6.2, evaluated by the tangential executor. |

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $L$, $\mathcal H$ | retained bands $[0,$ `number_bands_chi`$)$; excluded bands, every other eigenvector of $H$ on the orbital sphere |
| $H_\bk$, $H^{\mathrm{lift}}_\bk$ | mean-field Hamiltonian (Ry); with the retained eigenvalues moved to $a_\bk$ (4.2) |
| $\Psi_{L\bk}$, $E_{L\bk}$, $Q_\bk$ | retained eigenvectors and energies; projector onto the excluded space |
| $[a_\bk,b_\bk]$, $c$, $s$, $\hat H$ | enclosure of the excluded spectrum; its centre and half-width; $(H^{\mathrm{lift}}-c)/s$ |
| $Z$, $D$ | $D\times N_\mu$ matrix of $\zeta_{\bq\mu}(\bG)$; plane waves of the ζ sphere |
| $v$, $V$, $F$ | diagonal Coulomb kernel; $Z^\dagger vZ$; $v^{1/2}Z$ |
| $C_L$, $\chi_H$ | retained response in the ζ basis; excluded response, applied as an operator |
| $D_{v\bk\bq}$, $\Delta_{v\bk\bq}$ | source map $Q[\psi_{v\bk}\,\cdot\,]$; $Q(H-E_{v\bk})Q$ |
| $C_H$, $A_H$, $\Delta Y$, $R$ | $-v^{1/2}\chi_Hv^{1/2}$; $I+C_H$; correction $A_H^{-1}F-F$; its true residual |
| $W_H$, $B_H$, $B$, $B^c$ | $W$ screened by $\chi_H$ only; $Z^\dagger W_HZ$; $Z^\dagger WZ$; $B-V$ |
| $n_{\mathrm{deg}}$ | 2 for scalar, 1 for spinor wavefunctions |
| $c_\ell(\sigma)$, $w$, $h$, $p$ | Chebyshev coefficients of $1/(\lambda-\sigma)$ and their parameters; degree |
| $\rho_{ah}$, $c_{ah}$, $\hat Z$, $s_{a\beta}$ | pair density $\psi_a\psi^*_h$; its coefficients in the ζ basis; dual basis; source vectors |
| $\alpha_j$, $\tau_j$, $E_0$ | Laplace weights, times and energy reference |
| $e_\ell(\tau)$, $\mathcal M_\ell$, $m_{aj,\ell}$ | Chebyshev coefficients of the exponential (5.8); Gram and diagonal Chebyshev moments |
| $\lambda_j$, $x_j$, $u_j$, $\Omega_j$ | eigenvalues and eigenvectors of the pair (6.2); mode vectors; mode frequencies |
| $\Sigma^L$, $\Sigma^H$ | $\Sigma^c$ over retained and over excluded intermediate bands |

## References {: #refs }

1. F. Giustino, M. L. Cohen and S. G. Louie, Phys. Rev. B 81, 115105 (2010).
2. P. Umari, G. Stenuit and S. Baroni, Phys. Rev. B 81, 115104 (2010).
3. M. Govoni and G. Galli, J. Chem. Theory Comput. 11, 2680 (2015).
4. M. F. Herbst and B. Sun, SIAM J. Sci. Comput. 48, B571 (2026). arXiv:2505.02319
5. M. P. Teter, M. C. Payne and D. C. Allan, Phys. Rev. B 40, 12255 (1989).
6. B. Jegerlehner, arXiv:hep-lat/9612014 (1996).
7. W. von der Linden and P. Horsch, Phys. Rev. B 37, 8351 (1988).
8. G. E. Engel and B. Farid, Phys. Rev. B 47, 15931 (1993).
9. A. Weiße, G. Wellein, A. Alvermann and H. Fehske, Rev. Mod. Phys. 78, 275 (2006).
10. R. W. Godby and R. J. Needs, Phys. Rev. Lett. 62, 1169 (1989).
