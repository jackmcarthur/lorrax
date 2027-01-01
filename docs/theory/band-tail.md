# Bands above `number_bands` {#band-tail}

`w_band_tail = true` completes the screened interaction with the transitions into the
bands that are not stored. `sigma_band_tail = true` completes the sum over internal
states $j$ in Σ_c as well, in place of its [extrapolation](band-extrapolation.md). Neither
needs empty states, a second ISDF fit or extra poles in the W model.

Code: `gw.band_tail` (the two stages around the W model), `gw.band_tail_crystal` (potential,
projectors, orbital tables), `gw.band_tail_moments` and `gw.band_tail_fields` (closure
moments), `gw.band_tail_algebra` and `solvers.moment_tail` (matrix algebra),
`gw.band_tail_electrons` (Σ_c from the bands $j>P$), `gw._bank_moments.stored_band_moments`
(the subtraction). Optional: `gw.band_tail_outside` ([5a](#outside)), `gw.band_tail_fifth` ([5b](#bounds)),
`gw.band_tail_exact` ([5c](#exact)). Deck keys and refusals: [input reference](../input_reference.md).

Notation, one meaning each:

| symbol | meaning |
|---|---|
| $i$; $a$ | occupied state (band and k), occupation $f_i$; any final band |
| $n$; $j$ | external state with energy $E$; internal state in the sum for Σ_c |
| $P$, $\Delta$ | number of stored bands; edge: lowest energy of a transition into a band above $P$ |
| $x$ | transition energy $\varepsilon_a-\varepsilon_i$ |
| $H_q=V_q^{1/2}$ | Coulomb root, $V_q=\zeta^\dagger v\zeta$ between interpolation vectors (Ry) |
| $F_\nu$ | potential $\sum_\mu v\zeta_\mu\,(H^{-1})_{\mu\nu}$: Coulomb-orthonormal, $\langle F_\mu\vert v^{-1}\vert F_\nu\rangle=\delta_{\mu\nu}$ |
| $M_\kappa$ | moments of the tail between the $F$'s, $\kappa=0\ldots3$ |
| $K_t(z)$ | response of the tail between the $F$'s, positive at $z=0$ |
| $g_s$ | 2 for scalar orbitals, 1 for two-component ones |

## 1 What is missing

With $K=-H\chi_0H$ and $W=H(1+K)^{-1}H$, the omitted part of the response is

$$
K_t(z)=2g_s\int_\Delta^\infty\! d\mu(x)\,\frac{x}{x^2-z^2},\qquad
d\mu(x)=\frac1{N_k}\sum_{i,\,a>P}f_i\,b_{ai}^\dagger b_{ai}\,\delta(x-\varepsilon_a+\varepsilon_i)\,dx,\qquad
b_{ai,\nu}=\langle\psi_a\vert F_\nu\vert\psi_i\rangle .
\tag{BT 1}
$$

$d\mu$ is a positive matrix measure that starts tens of eV up. It is represented by four of its moments
$M_\kappa=\int x^\kappa d\mu$. With $M_0$ and $M_1$ alone the static response is too small by about the relative variance $s^2$ of the transition energies, with four moments
the error is of order $s^4$: in silicon with 34 bands 6 to 11 % and 1.5 to 2 %.

## 2 Moments without empty states {#moments}

Summed over **all** $a$, completeness removes the empty states:

$$
M^{\rm all}_\kappa=\frac1{N_k}\sum_i f_i\,\langle F_\mu\psi_i\vert(H_{\rm KS}-\varepsilon_i)^\kappa\vert F_\nu\psi_i\rangle .
\tag{BT 2}
$$

$M^{\rm all}_0$ is the density between two fields and $M^{\rm all}_1$ the f-sum rule. A plane
wave shifts the momentum and nothing else,
$(p^2+V-\varepsilon)\,e^{iQr}\psi=e^{iQr}(h+2Q\!\cdot\!p+Q^2)\psi$, so for the local potential
every power is a polynomial in $Q$ times derivatives of the orbital. The orbital sum goes
into 80 real tables on the FFT grid that do not depend on q. The nonlocal potential acts
inside spheres around the atoms; with $N_m=H_0^m-h_0^m$ (energies measured from the
band edge)

$$
(H-\varepsilon)^\kappa-(h-\varepsilon)^\kappa=\sum_{m=1}^{\kappa}\binom\kappa m(-\varepsilon)^{\kappa-m}N_m ,
\tag{BT 3}
$$

which leaves one small real matrix per atom and power, also independent of q. The k sum is
done once, in the tables and in these matrices: nothing is summed over pairs (k, q). On
symmetry-closed unshifted k grids, the orbital sweep runs over the IBZ k-star wedge and
symmetrizes the local tables and Wyckoff atom orbits rather than summing every full-zone k point.

**Functions on the atoms** {#atomic-functions}. The orbitals on the sphere of an atom are expanded in local
functions, as many as leave out at most $10^{-5}$ of their weight, and the matrices of (BT 3) in as many
functions as keep them to $10^{-5}$ of their size (`band_tail_crystal._KERNEL_TOL`). With $10^{-3}$ the levels of
GaAs move by 0.7 meV (rms) and by 3 meV at most, those of a cell of 368 atoms by 1.0 and 3.2 meV, and two
choices of the local functions agree above the semicore states only from $10^{-5}$ on. The atom that needs
most decides for all: in that cell aluminium needs 480 local functions and silicon 552 for its matrices, which
together take 20 GB per GPU on four GPUs.

The projectors are the DFT ones up to the wavefunction cutoff and fade out from there to
the density cutoff. An earlier or sharper end rings in real space, outside the spheres, and
the error lands in $M_3$ of the long waves.

**Stored orbitals count as eigenstates** {#eigenstates}. In a finite plane-wave sphere they are not quite:
$(H_{\rm KS}-\varepsilon_i)\psi_i=r_i$ is zero inside the sphere and not beyond it (2 Ry for a Ga 3d
orbital at 40 Ry). $r_i$ is no transition. It is left out, that is $(H_{\rm KS}-\varepsilon_i)F\psi_i$ becomes
the commutator $c_i=[H_{\rm KS},F]\,\psi_i=(H_{\rm KS}-\varepsilon_i)F\psi_i-Fr_i$:

$$
M_1=\langle F\psi\vert c\rangle,\qquad M_2=\langle c\vert c\rangle,\qquad M_3=\langle c\vert H_{\rm KS}-\varepsilon\vert c\rangle .
\tag{BT 2a}
$$

$M_2$ is then positive by construction, and a constant potential does nothing: $c=0$. In the
tables this puts $-V_{\rm NL}\psi$ for $h\psi$; in the atomic matrices it adds products with $r$. With
$r$ kept, GaAs has 16 negative directions in $M_2$ and the corrected Coulomb matrix is not
positive.

**Sum rule.** The cut spheres leave a small violation, and at small q the field with $G=0$ is
nearly constant and of size $1/q$. What the tables give for $F=1$ is a function $c_\kappa(r)$,
computed once per orbital set. Its long waves ($\vert G\vert$ below half the cutoff momentum) are
taken out as $\int F_\mu^*F_\nu\,c_\kappa$.

**Subtraction.** The stored bands are taken out at the interpolation points,
$M_\kappa=M^{\rm all}_\kappa-H X_\kappa H$ with
$X_\kappa=\frac1{N_k}\sum_i f_i\sum_{a\le P}(\varepsilon_a-\varepsilon_i)^\kappa\,\rho_{ai}\rho_{ai}^\dagger$.
The occupied bands are among the $a$: (BT 2) has no Pauli factor. This is the
exact-moment kernel of the [response bank](tangential-w-model.md#3-high-frequency-moments)
with weight 1 on every stored band. The fit error of the pairs of two occupied bands stays in
$M_0$ in first order; `band_tail_exact` removes it ([5c](#filled)).

**Weak directions** {#regular}. In a long wave the stored pairs weigh hundreds of times more
than the omitted ones, and the difference is mostly error. Solving with it gives arbitrary
numbers, because $M_1M_3-M_2^2$ can vanish. Three steps make every direction safe:

1. *A regular part.* One per cent of what was subtracted, $0.01\,HX_0H$, and an isotropic part of $10^{-4}$ of the size of that
   matrix are added as a known measure at $x=\Delta$ (share 0.85) and $7\Delta$ (0.15), spread like the tail of a long wave.
   The size is the unitarily- and pad-invariant Rayleigh spectral scale $\mathrm{Tr}(A^2)/\mathrm{Tr}(A)$ (capped at $\|A\|_F$).
   The resolvent sum of this measure is known and is taken out of (BT 5) again. What stays is of second
   order, because these lines share the two trial functions with the tail: $K_t(0)$ comes out
   about 1 % too small, 0.5 meV in silicon. The isotropic part is for fields in a vacuum. They hardly couple to the electrons at all, and what is left of them
   can be smaller than the error of the subtraction, $10^{-5}$ to $10^{-4}$ of that size: without it some 15 directions per q of a CO molecule or of a hBN sheet belong to
   no positive measure. Where nothing needs it, it changes nothing: with $10^{-6}$ instead, $E_c$ per cell differs by 0.07 meV in Si, 0.5 in GaAs and 0.1 in hBN. So it is always there, and no energy depends on whether
   a direction asked for it. Only if the moments of a q still give no finite, positive response are $10^{-3}$ and $10^{-2}$ tried.
   Above nearly complete stored bands the remainder is all error; then no tail is added at
   that q, and the log says so. The same happens where the interpolation points are poor: the
   closure is exact and the stored bands go through the fit, so the difference contains the
   fit error of the stored pairs. Points from the weighted k-means alone, not refined in the
   Coulomb metric, can lose the tail even in large numbers.
2. *A consistent* $M_3$ {#consistent}. A positive measure has $t=1-M_3^{-1}S\ge0$, $S=M_2M_1^{-1}M_2$ (the relative
   spread of its energies). Orbitals that are far from eigenstates break it: with Ga 3d at 40 Ry
   one direction per q has $t=-0.06$, and (BT 5) gives it a response of the wrong sign. There
   $M_3$ is raised, by $\tfrac12c\,[c/(c+t)]^8$ of itself with $c=0.05$: 0.01 % at $t=0.05$, 2.5 % at
   $t=0$, 15 % at $-0.01$ and six times $M_3$ at $-0.025$. That takes the second trial function out, and
   (BT 5) falls back to $M_0M_1^{-1}M_0$, a lower bound for any measure. A direction that lies lower still counts as if it were at $-0.025$: the eigenvalues of $M_3-S$ in the metric $S$ are raised to
   $-0.025/1.025$. This is done for each direction by itself, so that one that is far off leaves the others as they are, and the energies are continuous functions of the geometry.
   Until the end of 2026 stronger repairs of all directions together were tried in turn instead, and the first that worked was taken. In CO with bands to 35 eV the choice changed at a bond length of 1.39 Å, and $E_c$
   jumped by 45 meV. GaAs with 39 bands in W and 77 in
   G, in that earlier form: $-1.8\pm1.1$ meV with this step, $-2.8\pm1.8$ without; silicon does not change.
3. *Confinement of* $M_0$. The error of the pairs with $x\approx0$, the largest ones, enters
   $M_0$ undamped and $M_1\ldots M_3$ with powers of $x/\Delta$. In units of the edge these confine
   $M_0$ to

$$
M_1M_2^{-1}M_1\;\preceq\;M_0\;\preceq\;M_1-(M_2-M_1)(M_3-M_2)^{-1}(M_2-M_1)
\tag{BT 4}
$$

(truncated Stieltjes problem), and $M_0$ is clipped into that interval $[L,U]$. With $w=U-L$ and
the distance from the centre $s=(2M_0-L-U)\,w^{-1}$, the clipped moment is
$\tfrac12(L+U+f(s)\,w)$: $f(s)=s$ inside, bounded by 1 outside. $f$ is one inverse,
$s_1=s/(1+0.24\,s^2)$, and an odd polynomial of degree 9 in $s_1$ (within 0.003 of $s$ for
$\vert s\vert\le0.9$). Errors of the higher moments that put $U$ below $L$ (or leave $\mathrm{top}(M_0)>2\,\mathrm{top}(M_1)$) are refused strictly at the exact support $(0, 1)$ via NaN propagation rather than silently relaxing the support edge. Silicon does not need the clip; localized
shells do (MgO with 1 % error in the stored pairs: 115 meV without, 1 meV with).

## 3 The tail's response {#response}

The Rayleigh–Ritz value in the trial space $\{F_\nu\psi_i,\,(H-\varepsilon_i)F_\nu\psi_i\}$ is

$$
A(X)=\begin{pmatrix}M_0&M_1\end{pmatrix}
\begin{pmatrix}M_1+XM_0&M_2+XM_1\\M_2+XM_1&M_3+XM_2\end{pmatrix}^{-1}
\begin{pmatrix}M_0\\M_1\end{pmatrix}\;\preceq\;\int\!\frac{d\mu(x)}{x+X},
\tag{BT 5}
$$

exact in the four moments: a matrix Gauss quadrature with two energies per field, $2N_\mu$ in total. It is a lower bound for $X\ge0$ as long as the moments are not
modified by the steps above. The resolvent sum of the [regular part](#regular) is taken off. On the imaginary axis $x/(x^2+\nu^2)=1/(x+\nu^2/x)$ is again a
resolvent, and with $A(0)$ for the one moment more that it needs, $\int d\mu/x$,

$$
{\rm Re}\,A(i\nu)=\begin{pmatrix}M_0&M_1\end{pmatrix}
\begin{pmatrix}M_1+\nu^2A(0)&M_2+\nu^2M_0\\M_2+\nu^2M_0&M_3+\nu^2M_1\end{pmatrix}^{-1}
\begin{pmatrix}M_0\\M_1\end{pmatrix}
\tag{BT 5a}
$$

is the value of the same two-point quadrature. Then $K_t(0)=2g_sA(0)$ and
$K_t(i\nu)=2g_s\,{\rm Re}\,A(i\nu)$: every matrix is Hermitian, and real where $q=-q$.

## 4 Into W: static part and three common poles {#w}

$K_t(0)$ is a constant matrix, so it can be grouped with $V^{-1}$:

$$
\tilde V=H\,C\,H,\qquad C=[1+K_t(0)]^{-1},\qquad W_A(z)=\big[\tilde V^{-1}-\chi_0^{\le P}(z)\big]^{-1}.
\tag{BT 6}
$$

The tangential model is built for $W_A-\tilde V$: same samples, same number of poles, only
the Coulomb matrix differs. The rest is the function

$$
T(i\nu)=(V-\tilde V)-\big(W(i\nu)-W_A(i\nu)\big),\qquad T(0)=V-\tilde V,\quad T(i\infty)=0 ,
\tag{BT 7}
$$

smooth on the scale of $\Delta$. It is written with poles at energies shared by all matrix
elements,

$$
T(z)=\sum_{k=1}^{3}D_k\,\frac{\gamma_k^2}{\gamma_k^2-z^2},\qquad
\gamma_k/\Delta=1.09,\;2.465,\;6.939,
\tag{BT 8}
$$

and the $D_k$ follow from $T$ at $\nu/\Delta=0,\;0.62,\;2.675$: two Dyson inverses per q, with
$W_A(i\nu)$ evaluated from its poles. These numbers are universal. They were chosen for the
self-energy integral of one tail transition at $x$ with an internal state at
$\varepsilon_j-E=X$, $-0.25\le X/\Delta\le1.3$: the error is at most 0.7 % of the tail's own contribution
for $x\le3\Delta$ and 1.2 % up to $9\Delta$, rms 0.2 and 0.3 %. For the omitted internal electrons of
[section 5](#electrons), $X\approx3\Delta$, single transitions are off by up to 4 %; in silicon that adds up to
less than 1 meV.

So $W-V=[W_A-\tilde V]-T$, exact at the three frequencies. The $D_k$ are Hermitian
but not positive (they interpolate), so they are never factored into $bb^\dagger$. In Σ_c they
are residues $B_k=D_k\gamma_k/2$ of a shared-pole source. Their energies are far above every
band, so this second sweep needs a handful of time nodes.

## 5 Internal electrons above `number_bands_sigma` {#electrons}

The bands $j>P$ in the sum over G give

$$
\Sigma^{>P}_n(E)=-\frac1{N_k}\sum_{q,\,j>P}b_{jn}\,B(\varepsilon_j-E)\,b_{jn}^\dagger,\qquad
B(X)=\int_0^\infty\!\frac{d\nu}{\pi}\,\frac{X}{X^2+\nu^2}\,S(i\nu),\qquad
S=1-H^{-1}WH^{-1},
\tag{BT 9}
$$

with $b_{jn,\nu}=\langle\psi_j\vert F_\nu\vert\psi_n\rangle$. Section 4 gives $S$ as poles, so $B$ is a sum of
resolvents: $S(i\nu)=\sum_p s_ps_p^\dagger/(\omega_p^2+\nu^2)+\sum_kD_k\gamma_k^2/(\gamma_k^2+\nu^2)$ gives
$B(X)=\sum_p s_ps_p^\dagger/[2\omega_p(X+\omega_p)]+\sum_kD_k\gamma_k/[2(X+\gamma_k)]$.

For one state this is the problem of section 3 with $\psi_n$ in place of the occupied sum,
but one linear solve of size $N_\mu$ per state and q is out of the question. Only traces
against $\psi_n$ are affordable. The stationary functional of a resolvent needs no more:

$$
v\,\frac1{X+\omega}\,v^\dagger\;\ge\;2\,{\rm Re}\,u\,v^\dagger-u\,(X+\omega)\,u^\dagger,
\qquad u=b\,(T_0+X\,T_1)\,s,\quad v=b\,s ,
\tag{BT 10}
$$

with an error of second order in the error of $u$. The matrices $T_0,T_1$ are the Ritz vectors
of (BT 5), $K(\omega)\binom{T_0}{T_1}=\binom{M_0}{M_1}$, for the **average external state** (all states
within 10 eV of the gap), at $\omega=\gamma_1,\gamma_2,\gamma_3$ and interpolated in $\omega/(\omega+\Delta)$ for the
other poles. Collecting powers of $X$ leaves four matrices per q for all states:

$$
\Sigma^{>P}_n(E)=-\frac1{N_k}\sum_q\sum_{l=0}^{3}{\rm Tr}\big[S_l(q)\,M^{n}_l(q;E)\big],\qquad
M^n_l=\langle F\psi_n\vert(H_{\rm KS}-E)^l\vert F\psi_n\rangle-\sum_{j\le P}b_{jn}^\dagger(\varepsilon_j-E)^l\,b_{jn}.
\tag{BT 11}
$$

- **Closure.** The first term is (BT 2) with one orbital. Contracted with $S_l$ first, it leaves
  80 tables on the FFT grid and one matrix per atom, summed over q once; every state then
  reads its number from them. The program is the transpose of the one in section 2.
- **Stored bands.** The second term is the bare exchange with $HS_lH$ for the Coulomb matrix
  and $(\varepsilon_j-E_F)^m$, $m\le l$, for the occupations: ten calls of `compute_sigma_x`.
- **Trial.** The moments of the average state are made safe like those for W, with the lowest
  excitation of the window as the edge. Here the regular part stays in: it acts on the trial
  only, that is to second order.

The result is band diagonal and linear in $E$ around each state's own energy.

**Measured** (Si $4^3$, 25 Ry, scalar, 1612 interpolation vectors, W and G against sums over all
536 bands; states within 5 eV of midgap; meV):

| Σ_c, mean ± std / gap | 64 bands (edge 64 eV) | 34 bands (edge 37 eV) |
|---|---|---|
| sums cut at the stored bands | +313 ± 37 / −144 | +611 ± 59 / −223 |
| extrapolated G | +115 ± 16 / −58 | +244 ± 28 / −109 |
| W tail, extrapolated G | −36 ± 4.9 / +6.6 | +8 ± 20 / −56 |
| W tail, internal electrons | −11.3 ± 0.6 / +1.8 | −9.9 ± 1.0 / +2.6 |

The closure also counts what the reference leaves out, the states above its 25 Ry basis. The
test that needs no reference is the cut itself: with W from 34 bands and its tail, and the
explicit sum over G carried to 536 bands, the closure of the rest gives −11.2 ± 0.7, gap +2.0.
Against that value the mean is right to 0.1 meV at 64 bands and 1.2 meV at 34, the gap to
0.3 and 0.6 meV.

The references for GaAs, MoS$_2$ and aluminium contain the closure above their last band, so these tables test that the result does not depend on the cut. Only silicon
has an independent sum over all bands. All runs use one set of interpolation vectors and one Coulomb cutoff, and charge outside of both is missing on either side.

GaAs $4^3$, 40 Ry, Ga 3d in the valence, 3057 interpolation vectors, states within 5 eV of
midgap; meV, against a run with all 1276 bands stored and closed:

| bands in W / in G | edges | Σ_c, mean ± std / gap |
|---|---|---|
| 39 / 39 | 34 / 34 eV | −4.6 ± 3.6 / −8.7 |
| 39 / 77 | 34 / 67 eV | −1.8 ± 1.1 / −1.8 |
| 39 / 1276 | 34 / 519 eV | −0.8 ± 0.9 / −0.6 |
| 113 / 113 | 87 / 87 eV | −6.0 ± 0.6 / −1.2 |

W needs fewer bands than G here. States of Ga 4s character are the hard ones: with 39 bands in
G those about 7 eV below the gap are off by 29 meV, with 77 all states within 10 eV are within
7 meV. Bands in G alone are cheap; `number_bands_sigma` may exceed `number_bands_chi`. The [settings](#settings) below use one number for both.

Monolayer MoS$_2$ with spin–orbit coupling, two-component orbitals, 50 Ry, $6\times6$, slab truncation,
1145 interpolation vectors, states within 5 eV of midgap; meV, against 600 bands and the
closure above them:

| bands in W and G | edge | Σ_c, mean ± std / gap |
|---|---|---|
| 600, sums cut there | 98 eV | +579 ± 135 / +131 |
| 300, extrapolated G | 62 eV | +541 ± 144 / +121 |
| 300, closed | 62 eV | −5.3 ± 1.8 / −0.4 |
| 160, closed | 39 eV | +1.8 ± 2.1 / −1.6 |

The same monolayer in a scalar run at 30 Ry, where Mo 4s and 4p are far from converged
($\vert r\vert=0.8$ Ry): closed at 64, 117 and 220 bands (31, 48, 77 eV) the means agree within 5 meV,
the gaps within 14. The sums over all 844 bands of that basis miss $-247\pm76$ meV, and $-60$ meV
in the gap: what they lack lies above the 30 Ry cutoff.

Aluminium, a metal, $4^3$ k points without symmetry, spinors, 80 Ry, 396 interpolation vectors; meV,
against 58 bands (edge 66 eV) and the closure above them, for the 72 states with
$\vert{\rm Im}\,\Sigma_c\vert<0.02$ eV: 40 bands (42 eV) −1.5 ± 1.2, 24 bands (25 eV) +5.2 ± 4.0; with the
sums cut at 58 bands +220. States with a larger imaginary part scatter by 5 to 27 meV between any
two of these runs, because on this coarse grid they sit on single poles of W.

### 5a Products outside of the interpolation space {#outside}

`band_tail_outside = true`. The closures of this page are taken between the interpolation vectors.
Products of two omitted states are not fitted, and part of their Coulomb interaction lies outside of
the space $\mathcal P$ of these vectors. Beyond it the screening is a few per cent, and second order in
$v$ is enough,

$$
\Sigma^{\rm out}_n=-\frac{g_s}{N_k^2}\sum_q\sum_{j,\,ia}
\frac{\vert\langle nj\vert v\vert ia\rangle\vert^2-\vert\langle nj\vert v^{1/2}\mathcal P v^{1/2}\vert ia\rangle\vert^2}
{s},\qquad s=(\varepsilon_j-E_n)+(\varepsilon_a-\varepsilon_i).
\tag{BT 12}
$$

The numerator is zero when $j$ or $a$ is stored and fitted, so both sums run over all states. Completeness
turns the moments of the pair energy into traces of closures, $A_l$ of the external state and $C_m$ of
the occupied ones,

$$
t_p(n)=\sum_q\sum_{l+m=p}\binom pl\big\{{\rm Tr}[A_lC_m]-{\rm Tr}[\mathcal PA_l\mathcal PC_m]\big\},\qquad p=0,1,2,
\tag{BT 13}
$$

which for the local part of the Hamiltonian contain only the density and the kinetic-energy density.
$\Sigma^{\rm out}_n=-g_s(c_0t_0+c_1t_1+c_2t_2)/(1+r)$, where $c_0+c_1s+c_2s^2$ has the mean of $1/s$ for the
distribution of nearly free electrons: mean energies $\propto q^{-3/2}$ between the boundary $a$ of the
space, taken from the traces themselves, and the largest wave vector of the fields, each broadened by the
momenta of the orbitals (variance $\tfrac23(T_n+T_{\rm occ})\,q$). $r$ is the ratio of the third to the
second order for the single-pole response. Nothing is fitted.

The term needs no loop of its own over the fields. ${\rm Tr}[A_lC_m]$ over all plane waves is a convolution on
the FFT grid and gives a local operator, read together with the tables of (BT 11). $A_l$ and $C_m$ between
the interpolation vectors are the closure moments $M_0\ldots M_2$ without the terms of the nonlocal potential.
The loop of the closures returns the $C_m$ with 6 more transforms per pair of fields, and
$-{\rm Tr}[\mathcal PA_l\mathcal PC_m]$ joins the pull of (BT 11) as a change of its matrices,

$$
S_0\to S_0-\sum_pk_pC_p,\qquad S_1\to S_1-k_1C_0-2k_2C_1,\qquad S_2\to S_2-k_2C_0,\qquad k_p=g_sc_p/(1+r),
$$

which is read with the local terms only (6 more transforms).

### 5b A fifth moment: two bounds {#bounds}

`band_tail_moments = 5`. (BT 10) is a lower bound for every state, and with one trial for all states its
error is the largest one of the closure: 3 to 9 meV per level at 20 to 34 bands per two atoms. States differ
in the directions of $b_{jn}$, not in their energies; a trial that depends on $E_n$ removes less than a
third of it.

With the lowest omitted energy $a$,

$$
\frac1{X+\omega}=\frac1{a+\omega}\Big[1-\frac{X-a}{X+\omega}\Big],
\tag{BT 14}
$$

and $(X-a)\,d\mu$ is again a positive measure. Its lower bound (BT 10), from the moments $M_{l+1}-aM_l$, gives
an **upper bound** for the original sum. It needs $M_0\ldots M_4$, one more than before,

$$
M_4=\langle c\vert(H-\varepsilon)^2\vert c\rangle,\qquad c=[H,F]\psi ,
$$

105 more tables and a fourth kernel for every atom, in the same basis as the other three (`gw.band_tail_fifth`). The
14 derivatives of a field that $M_3$ needs serve $M_4$ as well, so all moments come out of one loop. Both bounds hold state by state, their
errors are of the same size and nearly cancel, and the mean of the two is used. Half their distance bounds
the error that is left.

The response of section 3 gets the same treatment. Its two bounds are formed at six real shifts $z\ge0$, and
their mean is carried to the imaginary frequencies of the common poles. With
$r=(\sqrt{z+a}-\sqrt{z+b})/(\sqrt{z+a}+\sqrt{z+b})$ and the Chebyshev polynomials $T_k$ on $[a,b]$,

$$
\frac1{x+z}=\frac{1+2\sum_kr^k\,T_k(x)}{\sqrt{(z+a)(z+b)}} ,
$$

so $M_0\ldots M_3$ give the terms up to $r^3$, and only the rest is interpolated between the shifts
(`band_tail_algebra.response_mean`). The error is below 0.3 % of the static contribution of a transition up to
12 edges.

With few bands both partners of an omitted pair reach 5 to 15 edges, where the three common poles of section 3
are off by $+5$ to $-28$ %. Five moments therefore use four poles, at 1.116, 2.117, 4.442 and 10.049 edges, from
the frequencies 0, 0.733, 2.509 and 12.321. They were chosen for the smallest error of $\Sigma_c$ against the
frequency integral in SiC, Si, C and MgO with omitted bands from 21 to 63 eV on: 0.08 meV rms, 0.3 meV in crystals
that were left out of the fit, against 4.2 meV for the three poles.

The limit $a$ of the internal electrons is counted from the lowest empty level. Counted from the highest state for
which $\Sigma$ is wanted, it is up to 10 eV too low for the states near the gap; their upper bound is then loose and
the mean 2 to 5 meV too low.

Both limits, of the internal electrons and of the response, end at the mean energy over $\mathbf k$ of the first omitted band. The
two bounds err by 5 to 18 meV each with 3.5 bands per occupied band, and they cancel if the node of the second one lies at
$a^*=(\langle x\rangle-\omega)/2$, where $\langle x\rangle$ is the mean energy of what the first rule misses. This is a few eV above the
lowest omitted energy, which only a few $\mathbf k$ points reach. The lowest energy of the highest *stored* band, used before, lies up to
9 eV below it and makes the levels too low and the gap too small: Si with 14 bands is then off by 7.8 meV instead of 1.0, MgO with
14 by 5.4 instead of 0.6, SiC with 14 by 2.4 instead of 0.8 meV. The file with the orbitals should therefore hold at least
one band more than `number_bands`; if it does not, the mean energy of the highest stored band is used. With six bands per occupied
band the change is below 0.3 meV, and in a large cell the energies coincide.

The average over the external states has to include all states within 10 eV of the gap. With 4 eV hackmanite (450 bands, 4000 points) is
off by 13 instead of 1.3 meV. The window shrinks by itself only where the omitted bands begin less than 5 eV above its end.

One rule for all occupied levels describes transitions that begin at the gap and others that begin 20 to 50 eV below it less well: with
semicore electrons NaCl with 27 bands is off by 6.6 meV and TiO$_2$ with 48 bands by 6.3 meV. A closure of its own for each occupied shell
gives 2.6 and 2.9 meV in a prototype, but it shifts the levels of MgO, GaAs and hackmanite by 4 to 5 meV and is not built in.

For the response the mean of the two bounds is good as long as the omitted bands resemble plane waves. With $d$
electrons it needs more stored bands: in rutile TiO$_2$ with bands up to 23 eV above the gap in $W$ the response is
3 % too large and the gap 13 meV too small; with bands up to 60 eV the levels near the gap are within 1 to 3 meV.

Both bounds need accurate moments. For long waves $M_3$ and $M_4$ are small differences of large terms, so
the atomic matrices of section 2 are built more carefully than for four moments: with the same tolerance of their basis,
$10^{-5}$, the basis always contains the polynomials up to degree 6, which represent long waves
inside a sphere, and the projector spheres reach 5 instead of 8/3 wavelengths beyond the core. A sphere that is
wider than the cell is built in a multiple of it and then holds grid points more than once.

### 5c One exact product {#exact}

`band_tail_exact = true`. The stored bands enter $\Sigma_x$, $\Sigma_c$ and the subtraction in (BT 11) through
fitted charges $\tilde c$. For any interaction $K$ between the interpolation vectors

$$
\langle c\vert K\vert c\rangle=2\,{\rm Re}\langle c\vert K\vert\tilde c\rangle-\langle\tilde c\vert K\vert\tilde c\rangle
+\langle c-\tilde c\vert K\vert c-\tilde c\rangle ,
$$

and without the last term the error of the fit enters squared. The mixed product costs no second fit,

$$
\sum_jw_j\langle c_{nj}\vert K\vert\tilde c_{nj}\rangle=\sum_\mu\psi_n^*(r_\mu)\int\!dr\,\psi_n(r)\sum_q\Xi^q_\mu(r)\,D_{k+q}(r_\mu,r),
\quad \Xi_\mu=\sum_\nu F_\nu\,(KH)_{\nu\mu},\quad D(r_\mu,r)=\sum_jw_j\psi_j(r_\mu)\psi_j^*(r),
$$

matrix products on the plane-wave spheres and one transform per point, matrix and k (`gw.band_tail_exact`).
The transforms use a grid that is just large enough for the projection on $\psi_n$, three quarters of the FFT
grid in each direction. $K$ is $-V$ for exchange; for $\Sigma_c$ the energy dependence $B(\varepsilon_j-E_n)$ is replaced
by a parabola in $\varepsilon_j-E_n$, separately for filled and empty $j$, which is accurate enough for the small
difference between the two products. The mixed products are formed in single precision: their rounding errors
have random signs and add up to about $10^{-6}$ eV.

**Pairs of two filled bands in the closure of W** {#filled}. The [subtraction](#moments) of section 2 takes the stored bands out of
$M^{\rm all}_\kappa$ with fitted charges as well, $\tilde c_{ia}=h^\dagger\rho_{ia}$ in place of $c_{ia,\nu}=\langle F_\nu\vert\psi_i^*\psi_a\rangle$.
A pair of a filled and an empty stored band comes back with the same fitted weight in the response of the stored bands, so
its fit error $\delta=c-\tilde c$ only moves weight from one energy to others. A pair of two filled bands comes back nowhere,
and its fit error stays in the moments of the omitted bands in first order,

$$
\delta M_\kappa=-\frac1{N_k}\sum_{i,a}f_if_a\,(\varepsilon_a-\varepsilon_i)^\kappa\,
\big(\tilde c\,\delta^\dagger+\delta\,\tilde c^\dagger\big)_{ia} .
\tag{BT 17}
$$

The fit is orthogonal to its error only in the sum over all pairs of its two windows. For odd $\kappa$ the pairs $(i,a)$ and
$(a,i)$ cancel. For $\kappa=0$ and $q=0$ the pairs $i=a$ are the densities of the bands, whose weight between two fields is of
order one per band, while the weight of the omitted bands vanishes for long waves: the error can exceed what is left. It
changes with the set of interpolation points and does not fall with their number. With one exact charge it enters squared:

$$
M^{\rm all}_\kappa\;\to\;M^{\rm all}_\kappa-\big(Y_\kappa h+h^\dagger Y_\kappa^\dagger-2\,h^\dagger X^{ff}_\kappa h\big),\qquad
Y_{\kappa,\nu\mu}=\sum_GF^*_\nu(G)\,\Pi_{\kappa,\mu}(G),
\tag{BT 18}
$$

$$
\Pi_{\kappa,\mu}(r)=\frac1{N_k}\sum_k\sum_{i,a}f_if_a\,(\varepsilon_a-\varepsilon_i)^\kappa\,\rho_{ia}(r)\,\rho^*_{ia}(r_\mu)
=\frac1{N_k}\sum_k\sum_m\binom\kappa m(-1)^{\kappa-m}\,D^{k\,*}_{\kappa-m,\mu}(r)\,D^{k+q}_{m,\mu}(r),\qquad
D^k_{m,\mu}(r)=\sum_if_i\varepsilon_i^m\,\psi_i^*(r_\mu)\,\psi_i(r),
$$

and $X^{ff}_{\kappa,\mu'\mu}=\Pi_{\kappa,\mu}(r_{\mu'})$ is the part of $X_\kappa$ from filled final states. $\Pi$ is a right-hand side of
the ISDF fit whose two windows are the filled bands: one density matrix per point and k, one product and one transform per
point and q, and one more overlap with the fields (`gw.band_tail_filled`). No sum runs over pairs of bands, and the density
matrices of a tile of points serve all q. The stored moments $hX_\kappa h$ are left as they are, because one per cent of them is
also the [regular part](#regular) of the omitted measure.

**Measured.** Exact levels: contour deformation with every final state of a sphere of 160 Ry (hBN) or 200 Ry (MgO), the same
broadening, fields to 25 Ry. Mean absolute error of $\Sigma_x+{\rm Re}\,\Sigma_c$ over the states within 2.5 eV of the band edges and
distance between the levels of different point sets (largest minus smallest, averaged over the levels), in meV, without → with the
product of the filled pairs:

| | point sets | filled levels apart | empty levels apart | mean error of the sets | largest error |
|---|---|---|---|---|---|
| hBN sheet, 60 Ry, $3\times3$ k, 23 bands | 6 (226 to 1,100 points) | 4.7 → 0.43 | 1.4 → 0.25 | 0.6 to 2.5 → 1.28 to 1.39 | 5.2 → 2.3 |
| MgO, 80 Ry, $2^3$ k, 14 bands | 5 | 1.3 → 0.46 | 2.0 → 1.3 | 0.6 to 1.5 → 0.7 to 0.8 | 3.3 → 3.4 |
| MgO, 24 bands | 6 | 1.3 → 0.32 | 1.3 → 1.0 | 0.4 to 1.4 → 0.6 to 0.9 | 2.1 → 1.9 |
| MgO, 32 bands | 5 | 1.2 → 0.30 | 2.7 → 1.5 | 0.2 to 0.7 → 0.04 to 0.3 | 2.5 → 1.5 |

In Si, SiC, NaCl and GaAs at 3.5 and 6 bands per occupied band the filled levels of different point sets are 0.1 to 3.4 meV apart without
the product and 0.03 to 0.35 meV with it (NaCl, 27 bands: 3.4 → 0.35), and their mean errors against the bands of the 80 Ry sphere change
by $-0.26$ to $+0.09$ meV. What is left in the sheet is the error of the two closures themselves, the same for every point set: 3.7 to 4.0,
2.2, 1.3 to 1.4 and 0.4 to 0.9 meV with 12, 16, 23 and 32 bands (3, 4, 5.75 and 8 per occupied band; nine point sets at 32 bands, which
give 0.4 to 3.1 meV without the product), against 0.1 to 0.9 meV at 6 bands per occupied band in six bulk crystals. The MoS$_2$ sheet gives 1.2 to 1.3 meV at 6.1 and 0.7 to 0.9 meV at 8.1 bands per occupied band. In
hBN the omitted bands begin 30 eV above the occupied ones with 23 bands, where the bulk crystals with 6 bands per occupied band reach 33
to 55 eV: at equal energy the hBN sheet is as accurate as they are from 30 eV on. With 23 bands in $W$ alone or in $\Sigma$ alone, and 53 in the other sum, the filled levels lie $+2.5$
and $-2.1$ meV from those with 53 in both: the two closures cancel in part. In an hBN cell with 31.5 instead of 21 bohr between the sheets
(80 Ry, reference in the sphere of the run) 23 bands give 1.8 meV with the product and 6.3 without. The scatter of the one empty level of
MgO within the window has another cause.

The product in $M_0$ alone is the default: with $M_2$ and $M_4$ as well no level of hBN, MgO, NaCl (Na 2s 2p), GaAs (Ga 3d) or
TiO$_2$ (Ti 3s 3p) moves by more than 0.014 meV, because the densities of the bands, the pairs $i=a$ at $q=0$, have no weight there.
The exact product for all stored pairs in the moments alone does not help (hBN, 32 bands: 0.9 → 1.6 meV): the fitted weight of a filled
and an empty stored band has to match the response of the stored bands. Rutile TiO$_2$ (24 filled of 146 bands, 1,168 points,
$2\times2\times3$ k, one A100): 1.0 s more in a run of 62 s and 0.05 GB more on the device; four GPUs and one agree within 0.006 meV, as
they do without the product.

### 5d Settings for errors of about 1 meV {#settings}

One number of bands for $W$ and $\Sigma$, about six per occupied band\*, the three options of sections 5a to 5c, and
`sigma_w_accuracy = fine` for the pole model of $W$ ([sampling](tangential-w-model.md#small-sets)):

```toml
[gw]
number_bands = 59              # GaAs: 9 occupied bands with Ga 3d
w_band_tail = true
sigma_band_tail = true
band_tail_outside = true
band_tail_moments = 5
band_tail_exact = true

[expert]
sigma_w_accuracy = "fine"
sigma_w_qp_window_ev = "-2.5:2.5"
```

The single key `band_tail = true` under `[gw]` stands for these seven settings below `number_bands`. A key that the deck names itself keeps its value, and the log lists the others.
A deck that asks for forces, or for the exciton weights that they need, gets four moments without the outside term and the exact product instead, because the forces do not contain them;
its levels are then those of the default closure, which are less accurate.

Every occupied band counts, semicore bands too. The volume of the cell cancels: for free electrons six bands per occupied band end at
$6^{2/3}=3.3$ Fermi energies of the electrons in the calculation, wherever that is in eV. A cutoff in eV instead gives a number of bands
proportional to the volume, twice as many in Si as in SiC.

Interpolation points come from `python -m centroid.kmeans_cli auto --tolerance 5`, or 10. Scalar PBE starts at 80 Ry; diagonal
quasiparticle energies within 2.5 eV of the gap or the Fermi level against runs with 1.6 to 6 times as many bands and 2 to 6 times
as many points; meV:

| | occupied | bands | per occupied band | points | mean / largest | gap |
|---|---:|---:|---:|---:|---:|---:|
| Si | 4 | 34 | 8.5 | 324 | 0.6 / 1.0 | −0.9 |
| SiC | 4 | 23 | 5.8 | 258 | 0.6 / 0.8 | +1.5 |
| MgO | 4 | 24 | 6.0 | 318 | 1.2 / 2.0 | +0.8 |
| NaCl, Na 2s 2p | 8 | 49 | 6.1 | 441 | 1.1 / 1.5 | −1.7 |
| GaAs, Ga 3d | 9 | 59 | 6.6 | 489 | 0.8 / 1.3 | −0.6 |
| MoS$_2$ monolayer, Mo 4s 4p | 13 | 89 | 6.8 | 642 | 1.4 / 3.6 | −0.8 |
| TiO$_2$ rutile, Ti 3s 3p | 24 | 146 | 6.1 | 1168 | 0.6 / 0.9 | 0.0 |
| Na, $4^3$ k, 2s 2p | 4.5 | 23 | 5.1 | 520 | 0.2 / 0.5 | |

Silicon has no gap in the bands at all k points between 20 and 34. The average over the seven crystals with a gap is 4.3 meV with 3 to 3.5 bands
per occupied band, 1.7 with 4.5 to 5.6, 0.9 with the numbers in the table, and 0.9 with 8. The four moments alone, without the options, are
off by 35 to 78 meV with bands to 40 or 50 eV, mostly from [products outside the interpolation space](#outside).

Hackmanite, 46 atoms on four k points: 907 bands (6.7 per occupied band) and 6304 points (for 10 meV) agree with 7213 points within 0.4 meV
near the gap, in 5 min on four A100 with `sigma_w_qp_window_ev = -2.5:2.5`. States more than 10 eV below the gap then scatter by 28 meV. With samples for
all states they agree within 4 meV, in 8 min. With 450 bands (3.3 per occupied band) and 4748 points the levels near the gap are off by 3 meV, the deep ones by 30.

\* The number of bands in $W$ alone can be lowered (`number_bands_chi`) where the states near the gap have s and p character: with bands up to
40 eV in $W$ the errors do not grow in Si, SiC, GaAs, MgO and NaCl. They roughly double in MoS$_2$ and TiO$_2$, and in hackmanite 450 bands
(31 eV) in $W$ shift the filled states by 6 meV.

### 5e Two numbers that a run prints about its own settings {#indicators}

`band_tail_indicators = true` (off by default, because of its cost). With the keys of [5d](#settings) two settings are left, the number of stored bands and the tolerance of the
interpolation points. The closure has one number for each, and the second stage evaluates both for every state of the Σ table, after all results, into
`band_tail_indicators.dat` beside `sigma_diag.dat` (eV); the log names them for the highest filled and the lowest empty state:

- `half_distance`, $\tfrac12(\Sigma^{>P}_{5}-\Sigma^{>P}_{4})$: half the difference of the two estimates of [5b](#bounds), from five and from four moments, whose mean
  `sigC_omitted` the run uses. The traces of (BT 11) are linear in the matrices $S_l$, so this is the same pull with $\tfrac12(S_l^{\rm upper}-S_l^{\rm lower})$ in place of the mean.
- `outside`, $\Sigma^{\rm out}$ of [5a](#outside) alone: the pull of its part inside the space without the matrices of the closure, and its local operator.

Both belong to the state's own energy and use fitted products of the stored bands. For a state that the frequency grid of Σ covers they equal the differences of complete runs
(upper against lower estimate; with against without the outside term) to 0.001 meV in MgO, GaAs and hBN; the exact product of [5c](#exact) adds up to 0.1 meV to the first of these differences.

**What they are worth**, measured against sums over all bands for the states within 2.5 eV of the band edges: 83 runs with a Coulomb cutoff of 25 Ry (Si, SiC, MgO, NaCl, GaAs,
TiO$_2$ and a hBN sheet; 838 states; 2 to 13.5 stored bands per occupied band; up to six point sets at fixed bands) and 38 runs with the default cutoff (the five two-atom
crystals; 349 states; 2 to 13.5 bands per occupied band; references with the final states above the plane-wave sphere).

- `half_distance` follows the bands and nothing else: it falls by a factor of 3 to 21 along a band series, changes by 0 to 6 % between point sets at 25 Ry (up to 14 % at the default
  cutoff) and hardly with the Coulomb cutoff. It is not an estimate of the error but a ceiling for the part that the band sum of $\Sigma$ causes; the two estimates are placed so that their
  errors cancel in the mean, and the median state is off by a tenth of it at 25 Ry and by a quarter at the default cutoff. At 25 Ry, where the interpolation space nearly fills the Coulomb sphere, the whole error of
  $\Sigma_x+{\rm Re}\,\Sigma_c$ stayed below 1.4 times its size in every state (0.7 times from 3.4 bands per occupied band on), and every run whose largest `half_distance` was below 6 meV
  (15 runs) had a mean error below 1 meV. At the default cutoff this fails: single states of NaCl with 108, GaAs with 114 and GaAs with 56 bands have errors of 1.9, 1.9 and 1.6 times `half_distance`, and
  12 of the 15 runs below 6 meV are off by more than 1 meV in the mean.
- `outside` follows the point set (it changes by factors of 1.2 to 140 between sets at 25 Ry and by 1.3 to 1.4 between tolerances of 10 and 2 meV at the default cutoff) and the Coulomb
  cutoff (0 to 40 meV in the mean of a run at 25 Ry, 22 to 140 meV at the default). At 25 Ry the error does not follow it. At the default cutoff a tenth of its size was a ceiling: the error was below
  0.1 times `outside` for 96 % of the states and below 0.13 times for every state from 3.4 bands per occupied band on (0.35 times with 2.25), and in Si, SiC, NaCl and GaAs the error of
  three point sets at six bands per occupied band fell in the order of `outside`, which is also the order of their tolerances (in MgO it did not).
- Together: the error was below $0.9\,(\vert$`half_distance`$\vert+0.1\,\vert$`outside`$\vert)$ for all 1,187 states of the 121 runs, below 0.64 times from 3.4 bands per occupied band on,
  and 0.09 (25 Ry) and 0.14 times (default cutoff) at the median; the mean error of a run was at most 0.38 times the largest value of that sum among its states. This is a ceiling seven to
  ten times above the error, and it certifies no more than these factors say: at 25 Ry all 15 runs in which the sum stayed below 6 meV had a mean error below 1 meV, but at the default
  cutoff three of the four such runs (12.5 and more bands per occupied band) are at 1.1 to 1.4 meV.
- As a ranking neither number adds to what is known without it: along a band series `half_distance` ranks the runs exactly as the number of bands does, and across crystals at equal
  bands per occupied band the rank correlation with the error is between $-1.0$ and $+0.8$.
- Neither number contains the closure of the response in $W$ (section 3), nor the error of the fitted pairs of two filled bands in it, which is what separates point sets from six bands
  per occupied band on at 25 Ry and dominates in sheets. Half the difference of two complete runs with the upper and the lower estimate of that response was 0.8 to 24 meV, a third to two thirds of
  `half_distance` (24 runs at 25 Ry).

**Cost.** One further pull per number (all transforms of the second stage once more), and the evaluation per state. One A100, programs in the compile cache: MgO with 24 bands and
268 interpolation points 0.55 s of 39 s; rutile TiO$_2$ with 146 bands and 1,168 points 7.7 s of 62 s, 13 % of the run (its self-energy stage grows from 17 to 25 s, the device memory
of that stage from 2.5 to 3.5 GB). The memory plan does not price the two further accumulators.

### 5f $W$ from samples on the imaginary axis {#samples}

`w_imaginary_samples = true`, with both closures (`gw.band_tail_samples`); what follows is for five moments, with four the lower bounds of sections 3 and 5 take the place of the means. The response of all
transitions is formed at $N_u=8$ imaginary frequencies $iu_a$ and factorized once at each. $\Sigma_c$ of states in a
window around the gap is linear in these samples. The static part in the Coulomb matrix, the common poles with their
three inversions and the pole model of section 4 are not needed, except for the excitations that a wanted state can reach.

**Samples.** In the notation of section 1,

$$
K(iu_a)=2g_s\,H\,X(iu_a)\,H+K_t(iu_a),\qquad
S_a=[1+K(iu_a)]^{-1}K(iu_a)=1-H^{-1}W(iu_a)H^{-1},\qquad
X(iu)=\frac1{N_k}\sum_{i,\,a\le P}f_i(1-f_a)\,\rho_{ai}\rho_{ai}^\dagger\,\frac{x}{x^2+u^2},
\tag{BT 19}
$$

with $\rho_{ai}$ the product of the two orbitals at the interpolation points, in the orientation and normalization of the
stored moments of section 2. Since $e^{-x\tau}$ separates the two states of a pair, $x/(x^2+u_a^2)=\sum_lc_{al}e^{-x\tau_l}$
makes every time $\tau_l$ one sum with the cost of a stored moment (`gw._bank_moments.stored_band_products`, four times per
call). The times are LorraX's minimax times of $1/x$ for transition energies between the lowest one and 30 times the
highest one, and $\tau=0$; the $c_{al}$ come from a least-squares fit of the relative error, which is below $10^{-6}$ for
every stored transition with 17 to 32 times. $K_t(iu_a)$ is the mean of the two bounds of [section 5b](#bounds) at $u_a$,
made positive and decreasing along the axis as in section 3. $1+K$ is positive definite, and $S_a$ follows from one
Cholesky factorization per frequency and q.

**Representation between the samples.** With eight fixed energies $g_p$,

$$
S(iu)=\sum_pD_p\,\frac{g_p^2}{g_p^2+u^2},\qquad D_p=\sum_aC_{pa}S_a,\qquad C=R^{-1},\quad R_{ap}=\frac{g_p^2}{g_p^2+u_a^2}.
\tag{BT 20}
$$

The frequencies are $u_1=0$ and a geometric series from 4 eV to $0.4\,E_{\rm cut}$. The energies are the zeros of the
Chebyshev–Markov function on $[X+2.5\ {\rm eV},\,1.08\,E_{\rm cut}]$ with poles at $\omega^2=-u_a^2$: for these the error of
(BT 20) is smallest, uniformly for an excitation anywhere in that interval. $E_{\rm cut}$ is the plane-wave cutoff of the
orbitals, above which no omitted state lies much higher, and $X$ the half width of the window of the wanted states around
the gap (`sigma_w_qp_window_ev`; 2.5 eV if it is not given). At 80 Ry and $X=2.5$ eV: $u_a$ = 0, 4.00, 8.74, 19.1, 41.7,
91.2, 199, 435 eV and $g_p$ = 5.21, 7.05, 11.8, 22.5, 46.5, 102, 246, 743 eV. Nothing depends on the material. The
$D_p$ are formed in the first stage, so that eight matrices per q wait for the second one whatever $N_u$ is. They are
Hermitian, not positive, and their coefficients $C_{pa}$ add up to 6 to 180 in magnitude: they are never integrated
over time.

*Conditioning.* The number of energies is fixed by the range of the spectrum; the number of samples may be raised
(`gw.band_tail_samples.N_SAMPLES`), and $C$ is then the least-squares fit $R^+$ of the same eight energies. Its norm
does not grow (largest row sum of $|C|$: 180 with 8 samples, 220 with 10 to 16), whereas the inverse for as many
energies as samples does (950 with 10, 5,400 with 12; condition number of $R$ 620, 4,000, 28,000), and with it the
closure errors of runs with few bands. An error of one sample enters $\Sigma_c$ of a stored internal state at the
distance $y$ from the external energy with the weight $c_a(y)=\sum_pC_{pa}w_p(y)$, $w_p$ the factor of $D_p$ in (BT 21).
The amplification $\sum_a|c_a|/|\sum_ac_a|$ is 1.0 to 1.1 for every internal state that cannot be reached (all
$c_a\ge0$: a positive quadrature of the Lorentzian that gives $B$), and 2.8, 8.1 and 17 for a state that lies 1.0, 2.0 and
2.63 eV inside, the last being the outermost energy of the fit for $X=2.5$ eV. The log of a run names the condition
number and these two ends.

**$\Sigma_c$.** A stored internal state $j$ of energy $\varepsilon_j$ contributes, with its fitted charge $\tilde c_{nj}$,

$$
\Sigma^{\le P}_{c,n}(E)=\frac1{N_k}\sum_q\sum_{j\le P}\sum_a c^\pm_a(E-\varepsilon_j)\,\langle\tilde c_{nj}\vert HS_aH\vert\tilde c_{nj}\rangle,\qquad
c^\pm_a(y)=\sum_pC_{pa}\,\frac{g_p}2\,{\rm Re}\,\frac1{y\mp g_p\pm i\eta},
\tag{BT 21}
$$

upper signs for an empty $j$, lower ones for a filled $j$; $\eta$ is `sigma_regularization_ev`. For every sample this is a
bare exchange with $HS_aH$ for the Coulomb matrix and $c_a^\pm$ for the occupations (`cohsex_sigma.compute_sigma_x_stored_tail`).
It is evaluated at five Chebyshev energies $E$ between $\varepsilon_v-X-0.2$ eV and the highest filled level $\varepsilon_v$ and
at five between the lowest empty level $\varepsilon_c$ and $\varepsilon_c+X+0.2$ eV (seven for $X$ up to 5 eV), and a polynomial
through them gives value and slope at the energy of every level. These join the band-diagonal term of section 5. A level
outside of the two ranges gets the value at the nearer end. The omitted internal states ((BT 9) to (BT 11), mean of two
bounds), the products outside of the interpolation space ((BT 12), (BT 13)) and the exact product (section 5c) read
$B(X)=\sum_pD_p\,g_p/[2(X+g_p)]$: the $D_p$ at the $g_p$ take the place of the common poles, and no pole of a W model enters.

**Single poles.** A state farther from its band edge than the lowest excitation of $W$ can emit it, and that needs the
excitation itself; a state that comes close to it needs it too, because the $g_p$ begin at $X+2.5$ eV and do not resolve
what lies below them. If the lowest transition energy of the stored bands, below which $W$ has no excitation, is less
than $X+2.5$ eV, the pole model of section 4 is therefore built as without the key, on
$\tilde V=V-H\,K_t(0)[1+K_t(0)]^{-1}H$, and its poles $\omega_j<X+2.5$ eV with vectors $s_j$ are taken out of the samples,

$$
S_a\;\to\;S_a-\sum_{\omega_j<X+2.5\ {\rm eV}}\frac{s_js_j^\dagger}{\omega_j^2+u_a^2}.
\tag{BT 22}
$$

The stored internal states read these poles from the model, by the time integration of the existing sweep restricted
to them (the poles of a q are stored in rising order; `pole_ceiling_ry`); the omitted internal states and the exact
product keep them as single poles in $B$. All other excitations stay in the samples. `w_samples_without_poles = true`
leaves this step out, for comparisons. In (BT 10) the trial functions of these poles are interpolated between
$\omega=0$ and the lowest three energies $g_1,g_2,g_3$ only, between which they lie. A polynomial in
$\omega/(\omega+\Delta)$ through all eight energies, which crowd at 1 in this variable, has weights that add up to
300 for a pole at 1.5 eV and an edge $\Delta$ of 11 eV (to $10^5$ with twelve energies), and errors of the trial
functions at high energies would then decide; between the lowest three they add up to 6.

How much may stay unresolved was measured in silicon (26 bands) and GaAs (19 bands) with $X=2.5$ eV, $g_1=5.21$ eV, by
taking single poles below a lower ceiling $c$ only. Against $c=5.0$ eV the levels within 2.5 eV of the band edges move by
at most 0.10 and 0.00 meV for $c=4.6$ eV, 0.13 and 0.04 for 4.2, 0.33 and 0.27 for 3.8, 0.73 and 0.32 for 3.4, and
1.9 and 2.0 meV for 2.6 eV: excitations up to 0.6 eV below the first energy are harmless at 0.1 meV, and the code
leaves none (0.2 eV). With no single poles at all, silicon's highest filled level is off by 7 to 10 meV whatever the
window, also for $X=0.1$ and 0.5 eV, which lie below the lowest transition energy of 0.6 eV. In MgO, NaCl and hBN
(lowest transitions 4.50, 5.03 and 4.65 eV) the single poles change no level by more than 0.03 meV, with $X$ up to
0.1 eV below the lowest transition and levels 0.2 to 0.3 eV from it; their excitations below 7 eV carry too
little weight. The rule does not use that: the weight is not known before the model is built.

**What was measured.** Silicon, SiC, MgO, NaCl and GaAs at 80 Ry on 2×2×2 k points, points at a tolerance of 5 meV,
options of sections 5a to 5c, $\eta=0.25$ eV, no $q+G=0$ term; $\Sigma_x+{\rm Re}\,\Sigma_c$ at the DFT energy and the
linearized energy $E_1=\varepsilon+Z(\Sigma-V_{xc})$ against contour-deformation references with every band of the
plane-wave sphere and the same fields (Coulomb cutoff 25 Ry, where the states above the sphere, which the closures
count and the reference lacks, matter least); mean (largest) absolute difference over the levels within 2.5 eV of the
band edges, meV:

| | stored bands | single poles | $\Sigma$, this form | $\Sigma$, pole model (sections 4, 5) | $E_1$, this form | $E_1$, pole model |
|---|---:|---|---:|---:|---:|---:|
| Si | 14 | below 5 eV | 1.54 (2.71) | 2.00 (3.28) | 1.26 (2.42) | 1.72 (2.75) |
| Si | 26 | below 5 eV | 0.36 (0.57) | 0.44 (0.68) | 0.28 (0.45) | 0.40 (1.06) |
| SiC | 14 | below 5 eV | 1.67 (3.11) | 1.39 (2.87) | 1.61 (3.51) | 1.22 (3.91) |
| GaAs | 19 | below 5 eV | 2.01 (4.04) | 2.00 (3.44) | 1.50 (2.32) | 1.69 (4.41) |
| MgO | 14 | below 5 eV | 0.93 (2.64) | 1.12 (2.86) | 0.76 (2.57) | 1.49 (3.93) |
| NaCl | 27 | none | 1.16 (3.17) | 1.35 (3.35) | 0.95 (2.46) | 1.37 (3.90) |

Over twenty cases with 2.0 to 6.5 bands per occupied band the mean error of $\Sigma$ is 3.15, 1.07 and 0.68 meV for
2 to 3, 3.4 to 4.5 and 5.8 to 6.5 bands per occupied band (pole model: 3.11, 1.13, 0.49), that of $E_1$ 2.70, 0.92
and 0.68 meV (2.67, 1.12, 0.41), and $Z$ differs from the reference by 0.0001 to 0.0006 on average (largest
0.0012). With $X=5$ eV (poles below
7.5 eV, seven energies) the levels within 5 eV of the band edges are off by 2.06 (3.47) in Si with 14 bands, 0.63 (1.08)
with 26, 2.12 (5.21) in GaAs, 1.23 (2.65) in MgO and 1.73 (6.05) in NaCl, against 2.36 (4.19), 0.65 (1.21), 2.13 (4.62),
1.29 (2.86) and 1.81 (5.50) with the pole model; there $Z$ of the states that can emit an excitation is off by up to
0.009 in silicon in both forms. With the Coulomb cutoff of the orbitals (80 Ry) and references on a larger sphere
(320 Ry, 200 Ry) MgO with 9, 11, 14 and 24 bands is off by 1.53, 0.25, 0.69 and 0.83 meV and SiC with 8, 14, 18 and
23 bands by 6.45, 2.22, 1.71 and 1.43 meV (pole model: 1.27, 0.58, not run, 0.63 and 5.94, 1.65, 1.26, 1.17). With
the stored bands alone ($K_t=0$, no closure of the internal states) $\Sigma_c$ differs from the exact sum over the same
14 bands of MgO by 0.26 meV on average (pole model: 0.32). The pole sum of the pole model at the eight frequencies and
the sampled response of the stored bands agree to $10^{-5}$ to $10^{-4}$ of their norm in silicon. On a denser mesh,
silicon at 60 Ry with 64 k points and 20 bands, the 14 levels within 2.5 eV are off by 0.86 (1.23) meV against
0.85 (1.28) meV for the pole model, and $E_1$ by 0.77 (1.35) against 0.84 (1.42) meV; at 100 Ry silicon with 26
bands is off by 0.54 (1.00) meV and MgO with 14 bands by 0.86 (2.46) meV (pole model: 0.73 and 1.10).

With four moments (`band_tail_moments = 4`) the response of the omitted bands is its lower bound at every frequency,
and both forms lose accuracy alike: MgO with 14 bands 16.1 (35.7) meV in this form and 14.6 (37.1) meV with the pole
model, silicon with 26 bands 6.2 (9.6) and 5.9 (9.4), NaCl with 27 bands 6.8 (14.3) and 5.5 (14.5). Five moments are
the setting to use.

**Pairs of two filled bands.** The samples are made of the closure moments of section 2 after the correction of
[5c](#filled) (`band_tail_exact`), which the first stage applies before it chooses between the two forms of $W$, so
this form holds the correction without a change of its own. Measured on the mean of the filled levels within 2.5 eV
of the gap: in a hBN sheet (60 Ry, 3×3 k points, 23 bands, Coulomb cutoff 25 Ry) the correction moves them by
+6.06 meV (points at a tolerance of 5 meV) and +1.66 meV (800 points) in this form and in the pole model alike
(single levels agree within 0.005 meV; four GPUs against one: 0.001 meV); in MgO with 14 bands by −0.57 meV in both. Against a reference with all final states the filled levels of
the sheet are then +1.56 and +1.66 meV off in this form and +0.95 and +1.13 meV with the pole model: the samples put
them 0.5 to 0.6 meV above the pole model, with and without the correction (0.75 meV in MgO with 14 bands).

**Limits.**

- *Band diagonal only.* (BT 21) is formed for $\langle\tilde c_{nj}\vert\cdot\vert\tilde c_{nj}\rangle$, not between two
  bands $n\ne n'$. $\Sigma_x$ and $V_H$ are matrices, so their sum with this $\Sigma_c$ is no Hamiltonian to
  diagonalize: the run takes the band diagonal as the quasiparticle energies, writes `eqp0.dat`, `eqp1.dat`,
  `sigma_diag.dat` and the on-shell diagonals of `sigma_mnk.h5`, and writes no `/qp_rotations` and no matrices of
  $\Sigma_c$ and of the total $\Sigma$ (they leave the file after the receipt of the eqp files has been written; the
  dataset `sigma_c_band_diagonal` says so). `write_wfn_h5` and `write_qsgw_datasets` are refused when the deck is read.
- *States outside of the window.* Their $\Sigma_c$ is the value at the end of the fitted range and $Z$ is 1. The error
  is tens of meV near the window (silicon 2.9 eV below the valence edge with $X=2.5$ eV: 32 meV against the exact
  reference) and 0.1 eV on average for the levels between 2.5 and 5 eV from the band edges (silicon with 64 k
  points, largest 0.36 eV; pole model: 1.3 meV); far from the gap the value differs from the pole model's by 0.7 to
  2.6 eV (MgO: 0.66 eV for the state 17 eV below the valence edge, 1.3 eV for one 15 eV above the conduction edge;
  silicon: up to 2.6 eV). A warning
  of the run names these states (`w_imaginary_samples_outside`); the eqp files hold them without a mark, because a
  band window (`nval`, `ncond`) cannot follow an energy window.
- *The window.* `sigma_w_qp_window_ev` is read relative to the Fermi energy by the pole model; the samples take the
  larger of its two ends as the distance from each band edge, so that an asymmetric window raises the fixed energies
  on both sides. The key is accepted with `sigma_w_accuracy = fine` or `optical` only.
- *Imaginary part.* ${\rm Im}\,\Sigma_c$ holds the single poles only; the tail that $\eta$ gives to excitations which
  a state cannot reach (0.02 eV in MgO at $\eta=0.25$ eV) is absent.
- *Refused.* A metal, `head_correction` other than `off`, `write_restart_tensors = true` (no static $W$ is written, so a
  BSE cannot follow), `band_tail_indicators` (the second stage does not form the two estimates of [5e](#indicators)
  apart), forces and the files they are made for, each when the deck or the WFN is read.
- *Time.* Where single poles are needed the complete pole model is still fitted, and the time of that run does not go
  down (MgO at the default window: 4.50 eV lies below 5.0 eV). $\Sigma_c$ of the stored internal states costs 80
  exchange sums (10 energies, 8 matrices; 112 for $X$ up to 5 eV). Measured on one GPU, second run of each: silicon
  at 60 Ry with 64 k points and 20 bands 36.9 s against 35.2 s for the pole model (the stored response at the
  frequencies 0.8 s); TiO$_2$ with 146 bands and 1,168 points on 2×2×3 k points 68.7 s against 62.3 s; NaCl with
  27 bands, where no model is fitted, 26.7 s against 32.9 s; silicon with 26 bands and 242 single poles 35.0 s against
  32.5 s.
- *Memory.* The eight $D_p$ of every q wait between the stages in the place of the pole model's matrices. In the
  TiO$_2$ run (6 q) the peak on the device is 12.4 GB against 10.3 GB for the pole model with whole matrices per
  device, and 9.3 against 8.3 GB on faces. The store of the stored response ($8N_qN_\mu^2$, 1.0 GB there) stays on the
  device where it fits; on faces the stage reads it one frequency at a time. With whole matrices the second stage
  holds about 76 complex matrices per q more than the pole stage (12.4 GB against 2.5 GB), just below the 80 that
  `band_tail_algebra.MATRICES_PER_Q` assumes when it sizes the groups of q; on faces it equals the pole stage (2.6 GB).
- Levels far from the gap, self-consistency, magnets and the $q\to0$ head keep the pole model.

## 6 Scaling and execution {#scaling}

| step | work | k grid |
|---|---|---|
| tables and atom matrices of the occupied (and external) orbitals | $N_{\rm occ}N_G\log N_G$ per k; per atom | once |
| 27 FFTs per interpolation vector, 66 with the internal electrons, 108 with five moments, 12 more for (BT 12) | $N_\mu N_G\log N_G$ | per q |
| four overlaps (BT 2), 12 with the internal electrons | $N_\mu^2N_G$ | per q |
| filled pairs (BT 18): one density matrix per interpolation vector and k, one transform per vector and q, one overlap | $N_kN_\mu(N_{\rm occ}N_G+N_r\log N_r)$, $N_\mu^2N_G$ | once; per q |
| stored bands | $N_\mu^2P$ per k, then k-FFT | $N_k\log N_k$ |
| frame, (BT 4)–(BT 7) | $N_\mu^3$ | per q |
| common poles in Σ_c | a few time nodes of the existing sweep | $N_k\log N_k$ |
| internal electrons: trial, four $S_l$ | $N_\mu^3$ | per q |
| internal electrons: stored bands | ten bare-exchange calls | $N_k\log N_k$ |
| samples of $W$ ([5f](#samples)): stored bands at the frequencies | one sum of the stored bands per four times (17 to 32 times), all q at a call | $N_k\log N_k$ |
| samples of $W$: eight factorizations, eight $D_p$ | $N_\mu^3$ | per q |
| samples of $W$: $\Sigma_c$ of the stored internal states | 80 bare-exchange calls (112 for a window up to 5 eV) | $N_k\log N_k$ |

No matrix in $G,G'$ or $r,r'$ is formed, and nothing is stored for pairs $(k,q)$.

**What each rank holds** {#memory}. Under Arch P-G, orbitals execute directly on their native
band-sharded layout `band_sphere_spec()` (`P(None, ('x', 'y'), None, None)`) with zero host repack
or full-band `all_gather`. The Stage-1 orbital sweep accumulates its 42 or 65 channels per orbital set
on the real-space grid (`8 * channels * n_sets * N_r` bytes/rank) as long as they take at most an
eighth of the free memory, and reduces them once into $O(N_{2\zeta}/P)$ sharded G-space tables (for
both non-symmetrized and spatially symmetrized runs, with zero whole-grid symmetrization detour).
Beyond that every orbital's channels are transformed and exchanged at once, with far more transforms
and communication. All retained tables and atomic structures scale as $1/P$:

- **G-sharded $S_{2\zeta}$ tables:** the compressed orbital tables (42 real-equivalent channels on
  alias-free grids, 65 general) and the 101-channel Stage-2 electron pull accumulator are
  column-pair-sharded across all $P$ ranks on the $2G_\zeta$ sphere ($O(N_{2\zeta}/P)$) and
  streamed through bounded 256–512 MiB plane-block slabs.
- **Sharded atoms & projectors:** nonlocal projectors, sphere bases, and per-atom kernels are
  atom-sharded ($O(N_{\rm at}/P)$), with Wyckoff-orbit basis reuse on symmetry-reduced grids.
- **Orbitals on the atoms:** $\psi$ and $(H-\varepsilon)\psi$ of all orbitals on the projector spheres
  are the largest object of the stage (137 GB for 368 atoms with 1,447 real orbitals at Γ). They are never
  kept. `AtomValues.sweep` makes them for all atoms of a rank and a few hundred orbitals at a time, twice
  (`orbitals_by_few`): from random sums of the first sweep come local functions for every atom, 5 GB, and the second
  one gives the components of all orbitals along them. An atom keeps as many functions as leave out $10^{-5}$
  of its orbitals' weight. Atoms done by symmetry orbits go in groups (`AtomValues.read`), whose size the free memory sets.
- **Rows over plane waves:** zeta becomes $F$ part by part. Where $q=-q$ only the real rows of its
  even part are kept, half as large, and $F$ is one real product, so at most two such sets of rows
  are live. The right factors of (BT 2) and the products $S_\kappa F$ of the electron pull are made
  for a tile of rows at a time (4 GB each on an 80 GB device). Every tile needs the rows of a
  whole mesh column. They come in panels of 256 MB: one is multiplied while the next one crosses to
  the transpose partner and the one after is gathered.
- **Products with the tables:** the 24 products per pair of fields and the 101 channels of the pull
  are limited by memory bandwidth, not by arithmetic. Arrays are ordered (plane, field, channel,
  row, column): all channels of one plane fit in the GPU's cache, and a 2D transform takes any order
  of its batch. Channel by channel over all planes the same products take 6 and 3 times as long. The
  tables are transformed a few channels at a time and kept for all tiles of rows where they take
  less than a tenth of the device budget; the boxes of the fields are made anew for every block of
  planes.
- **Dense faces:** the matrix stages keep at most `FACES_PER_Q = 18` $(N_\mu, N_\mu)$ faces live
  per q.
- **Between the two stages:** $F$ waits in host memory beside the matrices, `float64` on real
  grids. Hermitian faces (`weak`, `change`, and `window`) are mirror-half packed on square meshes
  ($P_x = P_y$), and the frame $(h, h^{-1})$ is recomputed from the live $V_q$. All of it may take
  0.375 of the free host memory, where a host copy of zeta counts as free because it goes with the
  first stage. If $F$ does not fit and zeta is in a file, stage 2 reads it and makes $F$ again; else
  everything goes to rank-local disk scratch.

**Frame.** Any factor $V=hh^\dagger$ serves in place of $H$ above, with $F=v\zeta\,h^{-\dagger}$,
$X_\kappa\to h^\dagger X_\kappa h$ and $\tilde V=h\,C\,h^\dagger$. The code takes a Cholesky factor.

**Products and inverses only.** Every matrix that is inverted is positive definite, or close to 1
(the Dyson factor), so no pivoting is needed: solves and inverses use fused 2D block Cholesky+TRSM
(`block_potrs` / 2×2 block recursion in [`distrib_la.block_inverse`](../services/distrib_la.md)),
with 4-solve QDWH for positive-part projections. Directions without weight
(padding; centroids in excess of the plane waves of $v$) are lifted by $10^{-6}$ of the matrix's
unitarily- and pad-invariant Rayleigh spectral scale $\mathrm{Tr}(A^2)/\mathrm{Tr}(A)$ (and the
Coulomb floor uses $2\cdot 10^{-9}$ of the same scale), ensuring exact gauge invariance under
unitary frame rotations and mesh padding; the recursion fails at about $10^{-9}$. In silicon this
changes $A(0)$ by $2\cdot10^{-7}$, against $10^{-2}$ for the tail itself.

**IBZ k-star, Wyckoff, and sharded G-space $S_{2\zeta}$ symmetrization** {#g-symmetrization}.
On symmetry-closed unshifted k grids, `build_crystal` evaluates orbitals only on the IBZ k-star
representatives (and Wyckoff atom-orbit representatives for the sphere kernels), then applies
crystal symmetrization directly on the column-pair-sharded $S_{2\zeta}$ G-space tables
(`P(('x', 'y'), ...)`), eliminating the $O(N_r)$ whole-grid symmetrization detour in both Stage 1
and Stage 2. When spatial symmetrization is active (`need_spatial_sym`),
`S2ZetaGrid.from_cutoff(..., sym=k_star.sym)` closes the integer mode set $S_{2\zeta}$ under
every spatial rotation $S_s$ and $S_s^{-1}$ modulo the FFT grid $N=(N_x,N_y,N_z)$ (excluding Nyquist planes on pruned grids) so every rotated
mode stays inside the sharded support, and each spatial operation $s\in\{0,\ldots,n_{\rm spatial}-1\}$
uses snapped integer grid steps $\boldsymbol{\tau}_s^{\rm exact}=\boldsymbol{\tau}_s^{\rm grid}/N$
(`_band_tail_spatial_grid_action`), eliminating floating-point phase drift and matching real-space
FFT permutations algebraically.

In Hermitian real-row packing with Cartesian point-group action $O_s$ and representation matrices
$M_L(O_s)$, $M(O_s)$, the Stage-1 primal symmetrizer (`symmetry_maps.symmetrize_band_tail_theta_g`,
supporting `full80`, `ch65`, and alias-free `ch42` layouts) averages

$$
F_s(\mathbf{G})=e^{-2\pi i\,\mathbf{G}\cdot\boldsymbol{\tau}_s^{\rm exact}}\,
M_L(O_s)\,F\big((\mathbf{G}\,R_{\rm inv}[s])\bmod N\big)\,M(O_s)^T
\tag{BT 15}
$$

over $s=0,\ldots,n_{\rm spatial}-1$. Its exact Frobenius adjoint under the Euclidean real-row inner
product is the Stage-2 electron-pull symmetrizer (`symmetry_maps.symmetrize_band_tail_pull_g`),

$$
F_s^{\rm dual}(\mathbf{G})=e^{+2\pi i\,\mathbf{G}'\cdot\boldsymbol{\tau}_s^{\rm exact}}\,
M_L(O_s)^T\,F(\mathbf{G}')\,M(O_s),\qquad \mathbf{G}'=(\mathbf{G}\,S_s)\bmod N,
\tag{BT 16}
$$

averaged over $s=0,\ldots,n_{\rm spatial}-1$, allowing `gw.band_tail_electrons._closure_part` to
stream `blocks.values_from_g` directly even with crystal symmetry enabled. Channels decompose into
disjoint $O(3)$ multiplets (`scalar`, `vec3`, `d2`, `mat3x3`, `mat3x6`, with $C\le 9$ for `ch42`
and $C\le 18$ for `ch65`/`full80`): multiplets with $16\,N_{2\zeta}^{\rm pad}\,C\le 128\ {\rm MiB}$
run a single `all_gather` + `lax.scan`, while larger multiplets switch automatically to an
$O(N_{2\zeta}/P)$ $P$-step `lax.ppermute` ring.

**Real arithmetic at** $q=-q$. There $F_\mu e^{iqr}$ is real, so all matrices are real: a quarter of the
flops, and two fields share one FFT. In a supercell at Γ that is everything.

**Many q or large matrices.** With at least half as many q as ranks, each device takes whole
matrices of its own q; else every product runs on the mesh, one q at a time.

**Measured**. Silicon supercells at Γ, 17 stored bands and 182 interpolation vectors per atom,
Perlmutter A100, wall seconds, both closures; second runs except at 64 atoms, a first one
compiles for 5 to 15 s more:

| atoms | $N_\mu$ | GPUs | LorraX itself | closures | on top |
|---|---|---|---|---|---|
| 16 | 2912 | 4 | 42 | 8 | 19 % |
| 32 | 5824 | 4 | 87 | 15 | 17 % |
| 64 | 11648 | 4 | 453 | 54 | 12 % |
| 128 | 23296 | 16 | 1101 | 70 | 6 % |

At 128 atoms: tables 9, stored bands 4, fields 3, closures 12, matrix algebra 28, Σ_c of the
common poles 3, files and host copies 11 (6 of them the checksum of the W model, which Σ_c would
compute otherwise). Rates per GPU: products 14 TF/s, inverses 3.6, FFTs with their tables 1.4.
The first stage peaks at 16 GB per GPU, the χ₀ sweep of the same run at 71 GB.

Small cells with a k grid pay more, because matrices are complex at a general q and the tables
do not get cheaper. Second runs on 4 GPUs: GaAs $4^3$ 27 s on top of 105, silicon $4^3$ 13 on 47,
MoS$_2$ $6\times6$ with spin–orbit coupling 15 on 33.

**The additions of 5a to 5c.** Hackmanite with 46 atoms, $2\times2\times1$ k, four 40 GB A100, complete
run without compilation. The error is the largest mean deviation of $\Sigma_x+\Sigma_c$ among four groups
of states (upper 10 eV of the valence bands, S$_2$ level, cage state, lowest 8 eV of the empty bands):

| bands | $N_\mu$ | additions | wall (s) | GB per GPU | error (meV) |
|---|---|---|---|---|---|
| 450 | 4000 | none | 96 | 12 | 114 |
| 450 | 4000 | outside | 99 | 12 | 32 |
| 450 | 2700 | all | 101 | 16 | 14 |
| 450 | 4000 | all | 138 | 23 | 5 |
| 907 | 7213 | none | 276 | 22 | 56 |
| 907 | 7213 | all | 356 | 22 | reference |

## 7 Limits

- One-shot, scalar charge RPA, time reversal, nonmagnetic PBE start. QSGW needs the
  stored bands subtracted as eigenstates of the DFT Hamiltonian; not implemented. IBZ k-star and
  Wyckoff symmetry reduction are automatic on symmetry-closed unshifted k grids and fall back
  transparently to full-BZ otherwise.
- Artifact provenance binds `BAND_TAIL_SCHEME` (currently scheme 5: the closure [without choices](#consistent), and with five moments the omitted bands counted from the mean energy of the first one; scheme 4 came with the Rayleigh spectral-scale
  gauge fix) together with `w_band_tail` and `sigma_band_tail`, so cached models and checkpoints
  never mix across incompatible numerical schemes.
- The Stage-1 orbital-sweep accumulator holds an unsharded real-space carry of 42 or 65 float64
  channels per set where that fits (see [above](#memory)) before reducing directly to G-sharded
  $S_{2\zeta}$ tables; `MEMORY PLAN` prices neither this choice nor the groups of atoms, which both
  adapt to the free memory. Spatial symmetrization runs in G-space
  on $S_{2\zeta}$ ([above](#g-symmetrization)) with zero whole-grid R-box doubling or Stage-2
  full-box detour.
- The stored bands should reach about 40 eV above the occupied states in W, and 60 to 70 eV in
  G when semicore d shells are in the valence. Vacuum lowers the edge at a fixed band count.
- With `sigma_band_tail`, states with Sigma should lie in the lower half of the way from the
  occupied states to the first omitted band; the log warns otherwise. In a silicon model with
  every band known (34 stored, edge 37 eV) the term of [section 5](#electrons) is off by 3 meV for states
  25 to 30 eV below that band, 13 meV at 15 to 20 eV, 100 meV right below it, and it is not usable
  above it.
- Stored semicore orbitals far from plane-wave convergence limit the accuracy (the log prints
  $\vert r\vert$ of [section 2](#eigenstates)).
- The moments are complete in the plane-wave sense. A reference that sums all bands of a finite
  basis lacks the states above its cutoff.
- The q → 0 head and wings use the stored bands. The tail's share there is of order
  $\vert p\vert^2/\Delta^3$.
- The persisted static `W0_qmunu` is $\tilde V+W_c[\tilde V]$, the full static W with the tail; the
  bare `V_qmunu` beside it is unchanged. Its long-range channels `W0_lr` are not written: they
  are split off with the response of the stored bands, which is not the one in this W. A
  fine-grid BSE that needs them refuses; one on the same grid does not.
