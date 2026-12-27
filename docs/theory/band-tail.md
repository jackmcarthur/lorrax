# Bands above `number_bands` {#band-tail}

`w_band_tail = true` completes the screened interaction with the transitions into the
bands that are not stored. `sigma_band_tail = true` completes the sum over internal
states $j$ in Σ_c as well, in place of its [extrapolation](band-extrapolation.md). Neither
needs empty states, a second ISDF fit or extra poles in the W model.

Code: `gw.band_tail` (the two stages around the W model), `gw.band_tail_electrons` (Σ_c from
the bands $j>P$), `gw.band_tail_moments` (closure moments), `solvers.moment_tail` (matrix
algebra), `gw._bank_moments.stored_band_moments` (the subtraction). Deck keys and refusals:
[input reference](../input_reference.md).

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

$d\mu$ is a positive matrix measure that starts tens of eV up. Four of its moments
$M_\kappa=\int x^\kappa d\mu$ are enough.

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
done once, in the tables and in these matrices: nothing is summed over pairs (k, q).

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
with weight 1 on every stored band.

**Weak directions** {#regular}. In a long wave the stored pairs weigh hundreds of times more
than the omitted ones, and the difference is mostly error. Solving with it gives arbitrary
numbers, because $M_1M_3-M_2^2$ can vanish. Two steps make every direction safe:

1. *A regular part.* One per cent of what was subtracted, $0.01\,HX_0H$, is added as a known
   measure at $x=\Delta$ (share 0.85) and $7\Delta$ (0.15), spread like the tail of a long wave.
   Its own resolvent sum is known and is taken out of (BT 5) again, so exact data are left
   without bias.
2. *Confinement of* $M_0$. The error of the pairs with $x\approx0$, the largest ones, enters
   $M_0$ undamped and $M_1\ldots M_3$ with powers of $x/\Delta$. In units of the edge these confine
   $M_0$ to

$$
M_1M_2^{-1}M_1\;\preceq\;M_0\;\preceq\;M_1-(M_2-M_1)(M_3-M_2)^{-1}(M_2-M_1)
\tag{BT 4}
$$

(truncated Stieltjes problem), and $M_0$ is clipped into that interval. The clip is a matrix
function, $\tfrac12(1+\vert t\vert-\vert t-1\vert)$, evaluated with a few Newton steps for the matrix
sign: linear solves, no eigenproblem. Silicon does not need it; localized shells do (MgO with
1 % error in the stored pairs: 115 meV without, 1 meV with).

## 3 The tail's response {#response}

The Rayleigh–Ritz value in the trial space $\{F_\nu\psi_i,\,(H-\varepsilon_i)F_\nu\psi_i\}$ is

$$
A(X)=\begin{pmatrix}M_0&M_1\end{pmatrix}
\begin{pmatrix}M_1+XM_0&M_2+XM_1\\M_2+XM_1&M_3+XM_2\end{pmatrix}^{-1}
\begin{pmatrix}M_0\\M_1\end{pmatrix}\;\preceq\;\int\!\frac{d\mu(x)}{x+X},
\tag{BT 5}
$$

exact in the four moments and variational for $X\ge0$, less the resolvent sum of the
[regular part](#regular). Then $K_t(0)=2g_sA(0)$ and
$K_t(i\nu)=g_s[A(i\nu)+A(i\nu)^\dagger]$.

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

and the $D_k$ follow from $T$ at $\nu/\Delta=0,\;0.62,\;2.675$: two Dyson solves per q, with
$W_A(i\nu)$ evaluated from its poles. These numbers are universal. They minimize the error of
the self-energy integral for one tail transition at any $x\in[\Delta,9\Delta]$ beside a low
pole; the worst error is 0.6 % of the tail's own contribution, the rms error 0.16 %.

So $W-V=[W_A-\tilde V]-T$, all orders in the tail's time dependence. The $D_k$ are Hermitian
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
| W tail, extrapolated G | −37 ± 4.8 / +6.7 | +8 ± 20 / −59 |
| W tail, internal electrons | −11.1 ± 0.6 / +2.0 | −9.8 ± 1.1 / +2.9 |

The closure also counts what the reference leaves out, the states above its 25 Ry basis. The
test that needs no reference is the cut itself: with W from 34 bands and its tail, and the
explicit sum over G carried to 536 bands, the closure of the rest gives −11.1 ± 0.7, gap +2.3.
Against that value the mean is right to 0.1 meV at 64 bands and 1.3 meV at 34, the gap to
0.7 meV in both.

GaAs $4^3$, 40 Ry, Ga 3d in the valence, 3057 interpolation vectors, states within 5 eV of
midgap; meV, against a run with all 1276 bands stored and closed:

| bands in W / in G | edges | Σ_c, mean ± std / gap |
|---|---|---|
| 39 / 39 | 34 / 34 eV | −2.6 ± 3.4 / −6.5 |
| 39 / 77 | 34 / 67 eV | −1.8 ± 1.7 / −1.6 |
| 39 / 1276 | 34 / 519 eV | −1.0 ± 1.5 / −0.3 |
| 113 / 113 | 87 / 87 eV | −5.1 ± 0.4 / −0.1 |

W needs fewer bands than G here. States of Ga 4s character are the hard ones: with 39 bands in
G those about 7 eV below the gap are off by 20 meV, with 77 all states within 10 eV are within
6 meV. Bands in G alone are cheap; set `number_bands_sigma` above `number_bands_chi`.

## 6 Scaling {#scaling}

| step | work | k grid |
|---|---|---|
| occupied tables, atom matrices | $N_{\rm occ}N_G\log N_G$ per k; per atom | once |
| about 35 FFTs per interpolation vector, 50 with the internal electrons | $N_\mu N_G\log N_G$ | per q |
| four overlaps (BT 2) | $N_\mu^2N_G$ | per q |
| stored bands | $N_\mu^2P$ per k, then k-FFT | $N_k\log N_k$ |
| (BT 4)–(BT 7) | $N_\mu^3$ | per q |
| common poles in Σ_c | a few time nodes of the existing sweep | $N_k\log N_k$ |
| internal electrons: trial, four $S_l$ | $N_\mu^3$ | per q |
| internal electrons: closure | eight overlaps $N_\mu^2N_G$ | per q |
| internal electrons: stored bands | ten bare-exchange calls | $N_k\log N_k$ |

No matrix in $G,G'$ or $r,r'$ is formed. Every $N_\mu^2$ object is a face on the process mesh;
the fields $N_\mu\times N_G$ are split over the interpolation vectors, one q in memory.

## 7 Limits

- One-shot, scalar charge RPA, time reversal, nonmagnetic semilocal DFT start. QSGW needs the
  stored bands subtracted as eigenstates of the DFT Hamiltonian; not implemented.
- The stored bands should reach about 40 eV above the occupied states in W, and 60 to 70 eV in
  G when semicore d shells are in the valence. Vacuum lowers the edge at a fixed band count.
- Stored semicore orbitals far from plane-wave convergence limit the accuracy (the log prints
  $\vert r\vert$ of [section 2](#eigenstates)).
- The moments are complete in the plane-wave sense. A reference that sums all bands of a finite
  basis lacks the states above its cutoff.
- The q → 0 head and wings use the stored bands. The tail's share there is of order
  $\vert p\vert^2/\Delta^3$.
- The persisted static `W0_qmunu` is $\tilde V+W_c[\tilde V]$, the full static W with the tail; the
  bare `V_qmunu` beside it is unchanged.
