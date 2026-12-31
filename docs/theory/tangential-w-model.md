# The tangential screened interaction {#tangential-theory}

`compute_mode = tangential` represents the correlation part of the screened
interaction, $W_c=W-v$, in the ISDF centroid basis by **one set of real poles
per parent $q$, shared by every matrix element, with one factor vector per
pole**. The poles and factors are the Ritz pairs of a Hermitian pencil
assembled from samples of $W_c$ and $\partial_sW_c$ at a few complex
frequencies plus the exact high-frequency moments. Nothing is fitted: the
pencil *is* the tangential Hermite interpolation condition, so real poles,
positive residues and particle–hole pairing hold by construction, and the
number of frequency samples grows only logarithmically with the accuracy
target.

This page owns the model and its derivation. How the samples are streamed,
reduced, sharded, stored and consumed, the gate rows and the byte model are
[the tangential implementation page](../architecture/tangential_model.md),
and for the bispinor sectors [their implementation page](../architecture/bispinor_tangential_w.md);
deck keys are in the [input reference](../input_reference.md); the $\Sigma$
frequency quadrature is [the Sigma quadrature problem](sigma-quadrature-problem.md);
rebuilding the model inside a QSGW loop, and the magnetic little-group
realization of the stored model, are in
[self-consistency](../self_consistency.md#tangential-w-with-retained-quadrature).

Notation: $n=N_\mu$ is the packed centroid count; a response at momentum $q$
is an $n\times n$ matrix acting with the Coulomb congruence $v_q$. Frequencies
are in Ry unless given in eV; $z$ lies in the upper half plane and $s=z^2$.

## 1 The exact object

The RPA response dressed by $v$ has the Lehmann form

$$
W_q(z) - v_q
  \;=\; \sum_{n\in q}\frac{R_{+,n}(q)}{z - E_n}
      \;-\; \sum_{m\in -q}\frac{R_{-,m}(q)}{z + E_m},
\qquad R_{\pm}\succeq 0,\qquad E_n>0,
\tag{W 1}
$$

with $E_n$ the particle–hole excitation energies of the deck and $R_{\pm,n}$
positive semidefinite $n\times n$ residues built from pair densities and
$v_q$. Everything below follows from this analytic structure.

**Particle–hole pairing is exact and needs no time reversal:**

$$
R_-(q) \;=\; R_+(-q)^{\mathsf T}
\qquad\Longleftrightarrow\qquad
W_q(z) \;=\; W_{-q}(-z)^{\mathsf T}.
\tag{W 2}
$$

The negative-frequency side of $W_q$ is the transposed positive side of the
**partner parent** $-q$. A store therefore keeps only positive poles per parent,
and $-q$ must be a declared parent (or a realized mirror of one).

**Reality in time** gives, with or without time reversal,

$$
W_q(\bar z) = W_q(z)^\dagger,\qquad
W_q(-\bar z) = \overline{W_{-q}(z)},\qquad
W_{-q}(iu) = \overline{W_q(iu)}\quad(u\in\mathbb R).
\tag{W 3}
$$

**Time-reversal symmetry (TRS)** adds $W_{-q}=W_q^{\mathsf T}$, which with
(W 2) makes $W_q$ even in $z$, $W_q(z)=F_q(z^2)$. Without it (W 1) has an odd
part:

$$
W^{\rm even}_q(z) \equiv \tfrac12\big[W_q(z)+W_{-q}(z)^{\mathsf T}\big],\qquad
W^{\rm odd}_q(z) \equiv \tfrac12\big[W_q(z)-W_{-q}(z)^{\mathsf T}\big].
\tag{W 4}
$$

With the negative branch written by its own energies $\tilde E_k$ and residues
$\tilde R_k$,

$$
W^{\rm even}_q(z)-v_q
 =\sum_n\frac{E_nR_{+,n}}{z^2-E_n^2}+\sum_k\frac{\tilde E_k\tilde R_k}{z^2-\tilde E_k^2},
\qquad
W^{\rm odd}_q(z)
 =z\Big[\sum_n\frac{R_{+,n}}{z^2-E_n^2}-\sum_k\frac{\tilde R_k}{z^2-\tilde E_k^2}\Big].
\tag{W 5}
$$

At a time-reversal-invariant momentum ($q\equiv-q$, $\tilde R=R^{\mathsf T}=\bar R$),

$$
W^{\rm odd}(z)\;=\;2iz\sum_n\frac{\operatorname{Im}R_{+,n}}{z^2-E_n^2}:
\tag{W 6}
$$

**the odd channel is the imaginary part of the same Hermitian residues**, which
is why the time-reversal-broken model costs the same storage as the TRS one
(§4.2).

| quantity | object | unit |
|---|---|---|
| $W_c$, $v$ | $\mu\times\mu$ response matrices | Ry |
| $z$, $\Omega_j$, $E_n$ | frequencies | Ry |
| $s=z^2$, $\Lambda_j=\Omega_j^2$ | squared frequency | Ry² |
| $b_j$ (stored factor) | vector per pole | Ry$^{3/2}$ |
| $R_{+,j}=b_jb_j^\dagger/(2\Omega_j)$ | positive residue | Ry² |
| $M_k$ | high-frequency moments of $W_c$ | Ry$^{k+2}$ |

The poles are real. The retarded $\pm i\eta$ is applied once, by the consumer,
from `sigma_regularization_ev`: a fitted width $\kappa$ would enter every
$\Sigma$ denominator as $\eta+\kappa$ and is indistinguishable from a real
node after the consumer's own smoothing.

## 2 The latent particle–hole pencil and passivity

In RPA the same object is the resolvent of a linear pencil,

$$
W_c(z)\;=\;C\,(z\sigma_3-M)^{-1}C^\dagger,\qquad
\sigma_3=\begin{pmatrix}I&0\\0&-I\end{pmatrix},\quad
M=\begin{pmatrix}A_1&B\\B^\dagger&A_2\end{pmatrix}=M^\dagger,\quad
C=v\big[\rho_q,\ \bar\rho_{-q}\big],
\tag{W 7}
$$

with $M\succeq\operatorname{diag}(\Delta E)\succ0$ for a stable RPA. The
involution $\mathcal P=\tau_x\circ\mathrm{conj}$ obeys
$\tau_x\sigma_3\tau_x=-\sigma_3$; $\tau_x\bar M\tau_x=M$ and $C\tau_x=\bar C$
hold only at $q\equiv-q$ and otherwise map the pencil at $q$ to the pencil at
$-q$, which is (W 2) again. Under TRS the pencil reduces to a Hermitian problem
in $s$,

$$
W_c(z)=2\Phi\,(z^2 I-S)^{-1}\Phi^\dagger,\qquad
S=\Delta^{1/2}\big(\Delta+2P^\dagger vP\big)\Delta^{1/2},\quad
\Phi=vP\Delta^{1/2},
\tag{W 8}
$$

with $\Delta$ the transition energies and $P$ the pair-density matrix in a real,
TR-adapted transition basis. $W_c$ is then a matrix Stieltjes function,
$W_c(s)=\int_E d\mu(t)/(s-t)$ with $\mu\succeq0$ on
$E\subset[\Omega_{\min}^2,\Omega_{\max}^2]$.

**Passivity.** Let $K=v^{1/2}\chi_0v^{1/2}$ with $\operatorname{Herm}K\preceq0$
on the imaginary axis and $T=I-K$. Then
$\operatorname{Herm}T^{-1}=T^{-1}(\operatorname{Herm}T)T^{-\dagger}\succeq0$, and
$TT^\dagger-\operatorname{Herm}T=-\operatorname{Herm}K+KK^\dagger\succeq0$ gives
the upper bound:

$$
0\;\preceq\;\operatorname{Herm}\!\big[-v^{-1/2}W_c(i\eta)v^{-1/2}\big]\;\preceq\;I .
\tag{W 9}
$$

(W 9) holds **with broken time reversal**; the anti-Hermitian part is the odd
channel and has no pointwise sign. It is a necessary condition, checked on the
model and never imposed on it.

## 3 High-frequency moments

The large-$z$ expansion of (W 1) defines the moments the model must carry:

$$
W_c(z)=\sum_{k\ge0}\frac{2M_k}{z^{k+1}},\qquad
\begin{aligned}
M_0&=\tfrac12\Big(\sum R_+-\sum\tilde R\Big),&
M_1&=\tfrac12\Big(\sum ER_++\sum\tilde E\tilde R\Big),\\
M_2&=\tfrac12\Big(\sum E^2R_+-\sum\tilde E^2\tilde R\Big),&
M_3&=\tfrac12\Big(\sum E^3R_++\sum\tilde E^3\tilde R\Big).
\end{aligned}
\tag{W 10}
$$

$M_1,M_3$ are even under $q\to-q$ and $M_0,M_2$ odd; under TRS
$M_0=M_2=0$. In pencil language $m_k=C(\sigma_3M)^k\sigma_3C^\dagger=2M_k$. For
the model of §4,

$$
M_1=\tfrac12\,b\,b^\dagger,\qquad
M_3=\tfrac12\,b\,\Lambda\,b^\dagger,\qquad
\Lambda=\operatorname{diag}(\Omega_j^2),
\tag{W 11}
$$

so $M_1$ and $M_3$ fix the model's high-frequency behaviour — the "infinity
block" of the construction, which carries the **rigid shift** of $\Sigma$.

**From band sums.** With $\chi_0(z)=\sum_{p\ge1}X_p/z^p$ from band-summed pair
densities ($X_1,X_3$ odd), the Dyson series gives $W_c=\sum_pC_p/z^p$ with
every cross term:

$$
\begin{aligned}
C_1&=vX_1v,\qquad
C_2=vX_2v+vX_1vX_1v,\\
C_3&=vX_3v+v\big(X_1vX_2+X_2vX_1\big)v+v(X_1v)^3,\\
C_4&=vX_4v+v\big(X_1vX_3+X_3vX_1+X_2vX_2\big)v
    +v\big(X_1vX_1vX_2+X_1vX_2vX_1+X_2vX_1vX_1\big)v+v(X_1v)^4,
\end{aligned}
\tag{W 12}
$$

and $M_{p-1}=C_p/2$. Under TRS $C_2=vX_2v$ is the $f$-sum rule and
$C_4=vX_4v+vX_2vX_2v$. On a finite band set $X_1\neq0$ even for the charge
density, because densities commute only in the complete basis, so

$$
\frac{\lVert m_0\rVert}{\lVert M_1\rVert}
=\frac{2\lVert M_0\rVert}{\lVert M_1\rVert}
\qquad(\text{Ry}^{-1})
\tag{W 13}
$$

is a band-truncation diagnostic, reported in the bank receipt and never used
to refuse a deck.

## 4 The model

### 4.1 Stored form

$$
W_c(q,z)=\sum_{j=1}^{K_q}\frac{b_j(q)\,b_j(q)^\dagger}{s-\Omega_j(q)^2},
\qquad \Omega_j>0,\ b_j\in\mathbb C^{n},
\tag{W 14}
$$

stored as $16\,nK_q$ bytes per parent. In pole-sum form,

$$
W_c(q,z)=\sum_j\frac{R_{+,j}(q)}{z-\Omega_j(q)}-\sum_j\frac{R_{+,j}(q)}{z+\Omega_j(q)},
\qquad
R_{+,j}=\frac{b_jb_j^\dagger}{2\Omega_j}\ \succeq 0 .
\tag{W 15}
$$

The consumer never forms (W 15): it synthesizes the time-domain kernel
$W_c(\tau)=-i\,b\,\operatorname{diag}\!\big(e^{-i(\Omega_j-E_{\rm ref})\tau}/2\Omega_j\big)b^\dagger$,
one diagonal phase per pole per $\tau$ node, and reads the hole branch from the
partner parent (§7).

### 4.2 Ordered (time-reversal-broken) form

Each parent stores positive poles only; its negative side is the partner's
positive side, transposed:

$$
W_q(z)-v_q
=\sum_{j\in q}\frac{b_jb_j^\dagger}{2\Omega_j\,(z-\Omega_j)}
-\sum_{k\in -q}\frac{\bar b_k\,b_k^{\mathsf T}}{2\Omega_k\,(z+\Omega_k)} .
\tag{W 16}
$$

(W 2) therefore holds **exactly by storage**, including on a magnet. At
$q\equiv-q$,

$$
W_q(z)-v_q
=\sum_j\frac{\operatorname{Re}(b_jb_j^\dagger)}{z^2-\Omega_j^2}
+i\sum_j\frac{\operatorname{Im}(b_jb_j^\dagger)\,z}{\Omega_j\,(z^2-\Omega_j^2)},
\tag{W 17}
$$

even and odd channels on the same vector and pole set: (W 6) in the model's
variables. Under TRS the partner's factors are $\bar b$ and (W 16) reduces to
(W 14). The number of stored parents is the magnetic irreducible wedge.

### 4.3 What the model guarantees

| property | mechanism |
|---|---|
| real poles | Hermitian Ritz problem after whitening (§5.3); for the ordered route $\mathcal H\succ0$ on the retained span (§6.2) |
| residues $\operatorname{sign}(\Omega)\times$PSD | by construction, (W 15), (W 27) |
| particle–hole pairing | storage, (W 16) |
| odd channel at no storage | $\operatorname{Im}(bb^\dagger)$ on the same $b$, (W 17) |
| ordered model = even model on TRS data at equal retained span | paired basis and $v$-block cut, Appendix B |
| moments $M_0\ldots M_3$ | infinity rows of the pencil, (W 19), (W 26) |
| passivity | (W 9), checked on the whitened model |

The static value is measured, not guaranteed: the bank carries no $\omega=0$
sample. On the CrI₃ SOC ferromagnet (8×8×1, $N_\mu=1446$, 10 IBZ $q$) the
restart's $W_0=v+W_c(0)$ matches the GN-PPM Dyson $W(0)$ to $1.47\times10^{-5}$
max-relative and $1.99\times10^{-5}$ Frobenius, and $W_c$ to $2.3\times10^{-5}$
Frobenius ($4\times10^{-6}$ at Γ), with identical $v$ and heads; the BSE
$E_1\ldots E_5$ on the two restarts agree within 0.07 meV (claim 2856,
`runs/CrI3/504_w0persist_20260926`).

## 5 Construction: tangential interpolation as rational Gauss quadrature

### 5.1 Supports and directions

One real-time $\chi_0$ stream per parent evaluates $W_c$ and $\partial_sW_c$ at
a fixed set of **supports** $z_a$: points on the damped line $z=\omega+ih$ and
on the imaginary axis $z=iu$. $W$ is never formed at a real frequency; one
occupation-weighted time rule covers the whole active transition interval
([the bank](../architecture/tangential_model.md#2-the-response-bank)), and the
moments are exact band sums. Production uses at least 18 fitted supports and at
most 40 bank samples including the held diagnostic supports; the $M_1/M_3$ block
is additional.

Placement is a condenser problem, not a choice of interesting frequencies:

* **Imaginary ladder.** Log-spaced on $[u_{\min},u_{\max}]$ with
  $u_{\min}=\max(4\eta,E_g)$, $u_{\max}=\max(16\ \mathrm{eV},L)$,
  $L=\omega_p+3.5\ \mathrm{eV}$ ($\omega_p$ from the active electron density),
  $\kappa=L/u_{\min}$, and the count of (W 23).
* **Line ladder.** Height $h=\max(2.6\ \mathrm{eV},4\eta)$. The sites are
  equal quantiles of $\rho^{1/2}$ on
  $[\max(h,\text{first spacing}),\,\omega_{\rm reach}]$, where $\rho$ is the
  $\eta$-broadened density of the crossings $|E-\epsilon_{mk}|$ that contour
  deformation actually meets for the **reads**: every requested state's input
  energy $\pm 5$ eV on the $\Sigma$ step (`gw.qp_support.requested_reads_ev` with
  `tangential_recipe.SUPPORT_READ_PAD_EV`; the $\Sigma$ plan itself pads 2 eV),
  so the line reaches every state the run asks for. Their count is the strip law
  $n=\lceil(\Omega_R-h)\ln(4/\epsilon)/(\pi h)\rceil$, $\Omega_R=\max|E_{\rm read}-\mu|$,
  $\epsilon=10^{-3}$: $W(x+ih)$ is analytic in a strip of half-width $h$, so a
  spacing $\pi h/\ln(4/\epsilon)$ aliases at most $\epsilon/4$. It is held between
  $18-m$ and the 40-sample cap less the held supports. The rule reads band
  energies, the reads, $\mu$ and $\eta$ only; it is not fitted to $W$. The model
  header records the top site (`support_top_ev`) and the reads' extent
  (`support_reads_ev`); the $\Sigma$ planner warns when a sample group reads
  outside it (the coarse semicore windows do, by design). Placing the sites for a
  fixed $\pm5$ eV window instead left states beyond it $0.1$–$0.9$ eV off on Fe,
  Ni and Si (claims 2868, 3268, 3282).

At each fitted support a narrow direction set $Q_a\in\mathbb C^{n\times r_a}$
is selected from the sample itself:

* line: right singular vectors of $W_c(z_a)$ above a relative cutoff $10^{-3}$,
  at most $\lceil n/16\rceil$, whole multiplets;
* imaginary: the leading $\lceil n/4\rceil$ eigenvectors of
  $-\operatorname{Herm}W_c(iu)$;
* infinity: the leading $\lceil n/8\rceil$ eigenvectors of $M_1$.

Directions below the dense eigensolver's $n\epsilon_{64}$ relative resolution
are excluded: a numerical null direction carries no resolved response and must
not be amplified by Gram equilibration. Only the actions
$O_a=W_c(z_a)Q_a$ and $D_a=\partial_sW_c(z_a)Q_a$ reach the pencil. A line
support's conjugate partner is not a new sample: $W(\bar s)=W(s)^\dagger$ gives
its action from $O_a$.

### 5.2 The Hermite pencil

Write the model as $F(s)=B^\dagger(sI-S)^{-1}B$ with $B=b^\dagger$, and take
rational Krylov states $X_a=(s_aI-S)^{-1}BQ_a$. The resolvent identity
gives every pencil entry from sample actions alone (Appendix A):

$$
G_{ab}=X_a^\dagger X_b=\frac{O_a^\dagger Q_b-Q_a^\dagger O_b}{s_b-\bar s_a},
\qquad
H_{ab}=X_a^\dagger SX_b=s_b\,G_{ab}-O_a^\dagger Q_b,
\tag{W 18}
$$

with the confluent limit $G_{aa'}=-Q_a^\dagger\,\partial_sW(\bar s_a)Q_{a'}$.
The infinity state $X_\infty=BQ_\infty$ closes the pencil with the moments:

$$
G_{\infty b}=Q_\infty^\dagger O_b,\qquad
H_{\infty b}=s_bG_{\infty b}-2\,(M_1Q_\infty)^\dagger Q_b,\qquad
G_{\infty\infty}=2Q_\infty^\dagger M_1Q_\infty,\qquad
H_{\infty\infty}=2Q_\infty^\dagger M_3Q_\infty .
\tag{W 19}
$$

(W 18) *is* the tangential Hermite interpolation condition at the supports,
three matrix products per block; $\partial_sW$ enters only the confluent block.
$(G,H)$ is Hermitian by construction, not a least-squares normal matrix.

### 5.3 Reduction

Equilibrate $G$ by $1/\sqrt{\operatorname{diag}G}$, keep eigenvalues
$\gamma>10^{-8}\gamma_{\max}$ truncated to the pole budget, correct the
retained metric to $Z^\dagger GZ=I$ by coupled Newton–Schulz, and diagonalize

$$
\operatorname{Herm}(Z^\dagger HZ)\;=\;U\Lambda U^\dagger,\qquad
\Omega_j=\sqrt{\lambda_j},\qquad
b=OZU .
\tag{W 20}
$$

Every Ritz value is real and non-negative and every residue
$b_jb_j^\dagger/(2\Omega_j)$ is positive semidefinite **with no constraint
imposed**. Poles at $\lambda\le10^{-6}$ Ry² are dropped only within a
factor-weight budget of $10^{-6}$, so a model never silently discards mass.

Only the span of the kept directions enters (W 20), not the single eigenvectors
of $G$. From side 12,288 on, where the budget keeps a small enough part of the
directions, the span comes from subspace iteration: five products of $G$ with a
block of $1.4K$ columns, orthonormalized in between, and the eigenproblem of
$G$ projected on that block. To second order a Ritz value lies
$\|r\|^2/(\theta-\theta_{\rm out})$ below its eigenvalue, with $r$ the residual
of its vector and $\theta_{\rm out}$ the largest eigenvalue the block does not
hold, estimated from the lowest Ritz values. The subspace is accepted when this
error is at most $10^{-7}$ of every kept value, so that a multiplet across the
cut is still recognised.

Otherwise the check gives the number of products that are missing. The first is a
product with $G$, the other $k$ are products with $G-\sigma_j$, where the
$\sigma_j$ are the roots of the Chebyshev polynomial $T_k$ on
$[0,\theta_{\rm out}]$. These $k$ shrink the error of the last kept value
$\theta_K$ by $T_k(2\theta_K/\theta_{\rm out}-1)^2$, where $k$ products with $G$
would shrink it by $(\theta_K/\theta_{\rm out})^{2k}$. If more than 16 products
are missing, or after three checks, the whole eigenproblem is solved.

The wide direction selections of §5.1 (imaginary axis and infinity) use the same
iteration on $-W$ and $M_1$, with eight products before the first check: a check
costs as much as five products there.

### 5.4 Why this works, and what sets the sampling

Rayleigh–Ritz on the rational Krylov space of the samples is a **rational Gauss
quadrature** of the spectral measure $\mu$: poles and weights are exact on
$\operatorname{span}\{1/(\sigma_k-t)\}$ at the supports, so for a linear
consumer $f$

$$
\Big|\int f\,d(\mu-\mu_K)\Big|
\;\le\;2\lVert\mu\rVert\;
\operatorname{dist}_E\!\big(f,\ \operatorname{span}\{1/(\sigma_k-t)\}\big),
\tag{W 21}
$$

and for a Cauchy kernel at $\zeta$ the error is exactly $F(\zeta)-F_K(\zeta)$.
With shifts $\sigma_a$, Ritz values $\lambda_j$, $q(x)=\prod_j(x-\lambda_j)$ and
$w(x)=\prod_a(x-\sigma_a)$, the Galerkin error is
$q(s)^{-1}\int_E q\,d\mu/(s-t)$ with $\int_E q\,t^k\,d\mu/w=0$, so

$$
\sup_F\lVert W-W_K\rVert
\;\le\;\frac{\max_E|R|}{\min_F|R|}\;\sup_F\int_E\frac{d\mu(t)}{|s-t|},
\qquad R=\frac{q^2}{w}.
\tag{W 22}
$$

Minimizing the ratio is Zolotarev's third problem,
$\min_R\max_E|R|/\min_F|R|\sim4\exp(-\pi^2n/\ln4\kappa)$:

$$
n(\epsilon)=\frac{\ln(4\kappa)\ln(4/\epsilon)}{\pi^2}
\tag{W 23}
$$

distinct shifts for relative accuracy $\epsilon$ on a condenser of ratio
$\kappa$ (Beckermann–Reichel; Druskin–Knizhnerman–Zaslavsky). The imaginary
count $m=\max\!\big(2,\operatorname{round}[\ln(16\kappa^2)\ln(4/\epsilon)/2\pi^2]\big)$
at $\epsilon=10^{-3}$ is (W 23), since $\ln(16\kappa^2)/2=\ln(4\kappa)$.

**The laws place the supports; they do not count the poles.** $n(\epsilon)$
counts shifts. The pole count $K_q$ is the retained rank of the matrix-valued
pencil, which the ISDF port count caps (§8): frequency resolution is
logarithmic in the accuracy target, port coverage is not.

**Why the acceptance norm is a sup-norm on $\Sigma$'s evaluation set.** $\Sigma$
is linear in $W$, so on $F=F_{\rm line}\cup F_{\rm im}$

$$
\lVert\delta\Sigma\rVert\;\le\;\lVert\rho\rVert_1\,
\sup_{\zeta\in F}\lVert\delta W(\zeta)\rVert,
\tag{W 24}
$$

with $\rho$ the near-flat delivery density of the quadrature. An $L^2$ norm
weighted by $|W|^2$ controls nothing where $|W|$ is small, and an $H^2$ norm on
the damped line cannot control the quasiparticle energies: $z=0$ lies outside
its Hardy domain, so no bound $|E(0)|\le C\lVert E\rVert_{H^2}$ exists, and
$H^2$ controls neither the inverse moments nor the low-frequency band that sets
the QP energies. This is why the model is interpolatory at prescribed supports
rather than an IRKA-type $H^2$ reduction. The rigid shift of $\Sigma$ follows
$M_1,M_3$; the QP energies follow the low-energy (0–2.5 eV) part of the line
error. The prescribed supports cover both by construction.

## 6 The time-reversal-broken construction

### 6.1 The projected particle–hole pencil

Take $X_a=(z_a\sigma_3-M)^{-1}C^\dagger Q_a$ with outputs $O_a=W_c(z_a)Q_a$. The
same resolvent identity, now with $\sigma_3$, gives

$$
\mathcal G_{ab}=X_a^\dagger\sigma_3X_b
=\frac{(W_aQ_a)^\dagger Q_b-Q_a^\dagger W_bQ_b}{z_b-\bar z_a},
\qquad
\mathcal H_{ab}=X_a^\dagger MX_b=z_b\,\mathcal G_{ab}-(W_aQ_a)^\dagger Q_b,
\tag{W 25}
$$

with confluent block $\mathcal G_{aa'}=-Q_a^\dagger W'(\bar z_a)Q_{a'}$ and
$W'(z)=2z\,\partial_sW$. The nodes are $\{z,\bar z,-\bar z,-z\}$; each state
$X(z)$ is followed by its mirror $X(-z)$ on the same $Q$, and
$W_q(-\bar z)=\overline{W_{-q}(z)}$ supplies the mirror from parent $-q$.
**$\mathcal H$, not $\mathcal G$, is the definite member.** The infinity states
$k_0=\sigma_3C^\dagger Q_\infty$ and $k_1=\sigma_3M\sigma_3C^\dagger Q_\infty$
carry $m_k=2M_k$:

$$
\mathcal G[k_0,k_1]=m_0,m_1,m_2,\qquad
\mathcal H[k_0,k_1]=m_1,m_2,m_3,
\tag{W 26}
$$

so the ordered infinity block needs all four moments of (W 10); a bank with only
$M_1,M_3$ builds finite states and records the block `NOT_MEASURED`.

### 6.2 Reality of the poles

Factor $\mathcal H=Y^{-\dagger}Y^{-1}$ (equilibrate, eigendecompose, cut) and
diagonalize $Y^\dagger\mathcal GY=U\operatorname{diag}(\mu)U^\dagger$:

$$
F_r(z)=\sum_j\frac{c_jc_j^\dagger}{z\mu_j-1},\qquad
c=OYU,\qquad \Omega_j=\mu_j^{-1},\qquad
b_j=\sqrt2\,c_j/|\mu_j| .
\tag{W 27}
$$

Every pole is real and every residue $c_jc_j^\dagger/\mu_j$ is
$\operatorname{sign}(\Omega_j)\times$PSD. **$\mathcal H\succ0$ on the retained
span is sufficient**; a stable RPA ($M\succ0$) guarantees it for linearly
independent retained states, and the gate refuses rather than repairs. It is not
necessary for a real spectrum ($\mathcal G=I$, $\mathcal H=\operatorname{diag}(1,-1)$
has real eigenvalues), so a real spectrum does not certify stability. $\mu_j=0$
is a pole at infinity; its output weight is reported.

### 6.3 Paired basis, cut and deduplication

On TRS data the states at $\pm z$ share one direction set. In the basis

$$
w_b=\tfrac12\big[X(z_b)+X(-z_b)\big],\qquad
v_b=\frac{X(z_b)-X(-z_b)}{2z_b},\qquad
w_\infty=k_1,\quad v_\infty=k_0,
\tag{W 28}
$$

$\mathcal H'=\operatorname{diag}(H_s,G_s)$ and $\mathcal G'$ is off-diagonal,
$(G_s,H_s)$ being the even pencil (W 18); eliminating $v=zw$ gives
$(z^2G_s-H_s)w=0$, the even problem in $s$ (Appendix B). **The rule**: pair the
states, cut on the $v$-block, and apply that span to both halves. The ordered
Gram keep ratio is $10^{-7}$ (spans normalized separately for a charge–current
cross pencil use $10^{-5}$), because weak directions retained at $10^{-8}$ can
make the projected paired pencil indefinite. Cutting on
$\operatorname{diag}(H_s,G_s)$ keeps a different span and admits spurious poles
far above the spectrum.

At imaginary supports, and line supports with $\operatorname{Re}z=0$, a
conjugate partner brings no new tangent when $W$ is Hermitian there; only the
component of $O=WQ$ orthogonal to $Q$ survives,

$$
\lambda\big(O_\perp O_\perp^\dagger\big)>c_{\rm dir}^2\,
\lambda_{\max}\big(OO^\dagger\big),\qquad c_{\rm dir}=10^{-3},
\tag{W 29}
$$

so a TRS bank adds no partner columns and **the ordered model equals the even
model at equal retained span**.

## 7 How the self-energy consumes the model

### 7.1 Contour deformation without time reversal

With $\Sigma^c(\omega)=\frac{i}{2\pi}\int d\omega'\,G(\omega-\omega')W_c(\omega')$,
rotating onto the imaginary axis for a state at energy $E$ and intermediate
state $m$ with $x_m=E-\varepsilon_m$ gives

$$
\Sigma^c_n(E)=-\frac1{2\pi}\sum_m\int_0^\infty du\,
\Big[\frac{\langle W_q(iu)\rangle_{nm}}{x_m-iu}
     +\frac{\langle W_q(iu)^\dagger\rangle_{nm}}{x_m+iu}\Big]
\;+\;\sum_{m\in\mathcal X(E)}\pm\,
\big\langle W^{\rm res}_m\big\rangle_{nm},
\tag{W 30}
$$

$$
W^{\rm res}_m=
\begin{cases}
W_q(|x_m|+i\eta), & x_m\ge0\ \text{(unoccupied crossing)},\\[2pt]
W_{-q}(|x_m|+i\eta)^{\mathsf T}, & x_m<0\ \text{(occupied crossing)},
\end{cases}
\tag{W 31}
$$

with $\langle A\rangle_{nm}=p_{nm}^\dagger Ap_{nm}$ and $\mathcal X(E)$ the
Green's-function poles the rotation crosses. Under TRS the two terms of (W 30)
fold into $2x/(x^2+u^2)$ acting on $W_q(iu)$ and the occupied residue reads
$W_q(|x|+i\eta)$; those are exactly the two steps an integrator must undo on a
magnet. The imaginary-axis term integrates every pair; the line term is a point
value at crossings only, which is why the line supports follow the crossing
density (§5.1).

### 7.2 Pole-sum form and hole routing

$$
\Sigma^c_{nn}(\omega)=\sum_{q,m}\Big[
(1-f_m)\sum_j\frac{\langle R_{+,j}(q)\rangle_{nm}}
{\omega-\varepsilon_m-\Omega_j(q)+i\eta}
+f_m\sum_k\frac{\langle R_{+,k}(-q)^{\mathsf T}\rangle_{nm}}
{\omega-\varepsilon_m+\Omega_k(-q)-i\eta}\Big].
\tag{W 32}
$$

Unoccupied intermediate states couple to $W_q$'s positive-frequency weight,
occupied states to the transposed positive weight of the partner parent: the
occupied branch contracts $|p^{\mathsf T}b_k(-q)|^2$ where the unoccupied branch
contracts $|p^\dagger b_j(q)|^2$, so the hole branch costs a gather at $-q$ and a
transpose, no extra product.

### 7.3 The odd channel in the self-energy

$\Sigma^c$ is linear in $W_c$ and $v$ is even, so the odd channel lives in
$\Sigma^c$ alone:
$\Sigma^{\rm odd}_n=\Sigma^c_n[W]-\Sigma^c_n[W^{\rm even}]$, the particle–hole
asymmetry of $W$'s spectral weight seen through the pair densities. For a
remote intermediate state ($|D|=|\omega-\varepsilon_m|\gg\Omega$),

$$
\Sigma^{\rm odd}_{nn}(\omega)\simeq\sum_{q,m}\Big[
\frac{(1-2f_m)\langle M_0\rangle_{nm}}{D}
+\frac{\langle N_1\rangle_{nm}}{D^2}
+\frac{(1-2f_m)\langle M_2\rangle_{nm}}{D^3}+\cdots\Big],
\qquad
N_1\equiv\tfrac12\Big(\sum E\,R_+-\sum\tilde E\,\tilde R\Big),
\tag{W 33}
$$

with $|\langle N_1\rangle|\le\langle M_1\rangle$. $N_1$ is time-reversal-odd,
occupation-independent, and not among the stored moments, so the moments alone
do not fix the size of the odd channel. On the CrI₃ SOC ferromagnet it is
meV-scale — 1.68 meV RMS on the frontier bands, splitting spin–orbit partners
by up to 14 meV and closing the gap by 0.77 meV, with no head or small-$q$
origin (claim 2371) — and the full ordered model reproduces an exact
contour-deformation reference to 0.017 meV at the own energy (claim 2388).

## 8 The pole count {#tangential-pole-count}

### 8.1 Three sizes

| symbol | meaning | prices |
|---|---|---|
| $n=N_\mu$ | packed centroid count | matrix actions, dense spatial algebra |
| $J$ | distinct positive pole frequencies | denominator complexity |
| $K=\sum_j\operatorname{rank}(b_jb_j^\dagger)$ | total factor columns | residue storage, realization order in $s$ |

The constructed poles are generically distinct, so $J=K$. **$K$ is a
realization order, not a frequency-resolution count**: the supports number
$\mathcal O(10)$ and grow logarithmically with the accuracy target (W 23),
while the poles are Ritz values of the retained port-space directions and
their number is a rank.

### 8.2 What sets $K$

The retained rank is the smaller of

1. the **natural rank**: equilibrated-Gram directions with
   $\gamma>10^{-8}\gamma_{\max}$ at the recipe's direction widths; and
2. the **pole budget**, largest first, per parent. For production this is $N_\mu$.
   Compact uses $\lceil3N_\mu/4\rceil$ for short reciprocal lines and up to
   $15N_\mu/16$, rounded up to an even size and capped at $N_\mu$, for capped
   lines or ordered spectra. The relaxed tier has no explicit pole budget.

A multiplet crossing the cut is dropped when higher complete multiplets can
still be kept. If the entire leading budget is tied to the next state, the
index cut stays. A rank smaller than that multiplet cannot select an
invariant part of it. The retained projector can depend on the eigensolver
basis in this exceptional case.

Where the port-space spectrum is rich the budget binds; where it cuts first
the natural rank does. $K/N_\mu$ alone does not say which.

### 8.3 The heuristic, and why the cap is where it is

In the earlier rank-convergence sweep, the pole count that brings the self-energy at each
state's own energy to about 1 meV lies in $K\approx(1.4\text{–}2)\,N_\mu$.
The ISDF basis is an $N_\mu$-dimensional compression of the pair densities; a
fixed relative sup-norm accuracy on an $N_\mu$-dimensional matrix Stieltjes
function costs a fixed fraction of its port directions, because each retained
direction carries its own residue vector even though the pole frequencies are
shared. The fraction is set by the port-space spectrum on the consumer's
evaluation set; it is $O(1)$, not growing with system size. The model error
falls steeply until the port-rank knee and slowly after it, so poles are worth
buying up to the knee.

The cap is a cost decision. Storage is $16N_\mu K$ bytes per parent and one
synthesis of $W_c(\tau)$ costs $O(N_\mu^2K)$ per $\tau$ node, so
$K\propto N_\mu$ keeps the screened-interaction algebra cubic per parent. The
pencil side is bounded by the direction widths of §5.1,
$R\le\big[2(18-m)/16+m/4+1/8\big]N_\mu$ with conjugate line partners counted
($2.75N_\mu$ at $m=3$), and twice that for the ordered route; eight $[R,R]$
complex128 blocks plus the eigensolver workspace must fit one device. An even
parent on the whole mesh takes $3.6R^2/P$ entries per device, in float64 at $q=-q$.

The cap is a budget, not convergence. At the cap the Si QP-energy RMS against
a contour-deformation reference is 0.80 meV (claim 2431); the uncapped store at
$3.7N_\mu$ reaches 0.29 meV (claim 2074). The observable moves the crossing:
the gap converges at lower $K$ than individual QP energies, and a wide
($\pm5$ eV) window needs more. A pole count quoted without its observable is not
a convergence statement.

### 8.4 Sampling for a given error: `sigma_w_accuracy = fine` {#small-sets}

Between functions orthonormal with respect to the Coulomb interaction, $F(z)=\Phi(z^2-S)^{-1}\Phi^\dagger$, and the model $F_K$ is the
Galerkin approximation on the sampled states $(z_a^2-S)^{-1}\Phi^\dagger Q_a$. With the residual $R$ of the projected linear system

$$
F(z)-F_K(z)=R(\bar z)^\dagger\,(z^2-S)^{-1}R(z).
\tag{W 33a}
$$

**Imaginary axis.** $S+u^2$ is positive, so $p^\dagger(F_K-F)p\ge0$ is the distance of $(S+u^2)^{-1}\Phi^\dagger p$ from the space, squared.
More states always reduce it. A direction that is missing in all $Q_a$ loses its whole screening. One with excitation energies far above
$u$ needs a single frequency. The production widths are fractions of $N_\mu$: with about 100 points per atom they miss directions that
matter, and levels near the gap move by 1 to 6 meV. `fine` takes $N_\mu/2$ instead of $N_\mu/4$ directions per imaginary frequency, without
those whose response is below $10^{-6}$ of the largest one, and keeps up to $3N_\mu$ poles.

**Near the real axis.** A state sampled at $x_a+ih$ is $\int_0^\infty dt\,e^{ix_at-ht}e^{-iS^{1/2}t}\Phi^\dagger Q_a$. Samples at the spacing $d$ resolve
times up to $2\pi/d$. The Gram eigenvalues at the time $t$ are $e^{-2ht}$, and those below $\gamma=10^{-8}$ are dropped. A resonance that $\Sigma$
reads at the distance $\eta$ from the axis therefore has the relative error

$$
\delta\simeq e^{-2\eta T},\qquad T=\min\Big[\frac{2\pi}{d},\ \frac{\ln(1/\gamma)}{2h}\Big].
\tag{W 33b}
$$

More samples at the same height, or the same samples closer to the axis, do not help. Both terms are equal for

$$
d=\frac{4\pi\eta}{\ln(1/\delta)},\qquad h=\eta\,\frac{\ln(1/\gamma)}{\ln(1/\delta)} .
\tag{W 33c}
$$

`fine` uses $\delta=0.04$: $d=0.98$ and $h=1.43$ eV for $\eta=0.25$ eV, at $x=d/2,3d/2,\dots$ up to the largest energy difference at which $\Sigma$ reads $W$. There are at
most 18 samples; beyond 17 eV (7 eV for $\eta=0.1$) their spacing and height grow together with the energy. The production height, 2.6 eV, limits $\delta$ to 0.17 whatever the number of
samples, and its lowest sample is at 2.6 eV, above the transitions of a metal that matter most. Samples this close to the axis and to
each other need more digits: `fine` integrates $\chi_0$ over time with a tolerance of $10^{-10}$ instead of $10^{-8}$.
`sigma_w_qp_window_ev = -2.5:2.5` ends the samples at 2.5 eV: enough for states up to 2.5 eV from a band edge or the Fermi level, not for deep ones.

Mean and largest error against the exact $\Sigma_c$ of the RPA with the same orbitals, bands and points, levels within 2.5 eV of the gap or
the Fermi level, no band tail, in meV:

| | bands | $N_\mu$ | `production` | `fine` | `fine`, −2.5:2.5 |
|---|---:|---:|---:|---:|---:|
| Si | 34 | 282 | 1.55 / 2.9 | 0.03 / 0.05 | 0.03 / 0.03 |
| GaAs | 59 | 489 | 1.13 / 1.4 | 0.04 / 0.06 | 0.08 / 0.10 |
| NaCl | 49 | 441 | 0.50 / 0.7 | 0.02 / 0.04 | 0.06 / 0.10 |
| TiO$_2$ | 146 | 1168 | 1.33 / 1.7 | 0.09 / 0.14 | 0.16 / 0.25 |
| MoS$_2$ | 140 | 652 | 3.98 / 9.0 | 0.15 / 0.35 | 0.25 / 0.60 |
| Na, $4^3$ k | 38 | 636 | 5.84 / 9.9 | 0.01 / 0.01 | 0.03 / 0.07 |
| frequencies | | | 18 to 27 | 16 to 22 | 5 to 7 |

Over all 34 bands of silicon the mean error falls from 12.9 to 1.1 meV and the largest one from 130 to 5.5; with the window it stays at 12. The pole fit grows with the cube of
the number of sampled states, in silicon $4.4N_\mu$ with `fine`, $3N_\mu$ with `production` and $2.6N_\mu$ with the window.

## 9 Signed interactions: the photon sectors

The four-current route (`bispinor_gw = full_tangential`) builds the same model
per sector (CC, TT, and the joint CT span) from the paramagnetic response
$\chi_p(z)=C(zJ-H_0)^{-1}C^\dagger$, with particle/hole signature $J$,
positive transition energies in $H_0$, and the square roots of positive
occupation differences and the Cartesian current vertices in $C$. With the
diamagnetic contact $D$, $\chi=\chi_p-D$ and $W=(I-V\chi)^{-1}V$. The bare
photon $V$ is Hermitian but **signed**. If the contact solve exists,
$U=W_\infty=(I+VD)^{-1}V$ is Hermitian and

$$
W(z)-U = U C\,\big[zJ-(H_0+C^\dagger U C)\big]^{-1} C^\dagger U .
\tag{W 34}
$$

Positivity of $H_0+C^\dagger UC$ is therefore a sufficient stable-realization
condition even for indefinite $U$: the ordered residue at $\Omega$ is
$\operatorname{sign}(\Omega)$ times a PSD matrix. The scalar passivity bound
(W 9) does not apply to a signed $V$; positive retained $\mathcal H$ is the
stability gate. The constant $U-V$ enters $\Sigma$ separately from the pole
model of $W-U$. Because CC, TT and CT are reduced independently, positive
retained $\mathcal H$ certifies each projected sector, not positive residues of
the assembled photon matrix; the assembled model is judged by its integrated
$\Sigma$. Which channel carries which frequency model is
[four-current heads and frequency](four-current-head-corrections.md); how the
sectors are built and consumed is
[tangential W for bispinor sectors](../architecture/bispinor_tangential_w.md).

## Appendix A. The resolvent identity

For the even pencil, $X_a=(s_aI-S)^{-1}BQ_a$ with $F(s)=B^\dagger(sI-S)^{-1}B$.
Using
$(\bar s_aI-S)^{-1}-(s_bI-S)^{-1}=(s_b-\bar s_a)(\bar s_aI-S)^{-1}(s_bI-S)^{-1}$
and $F(\bar s_a)=F(s_a)^\dagger$:

$$
g_{ab}=X_a^\dagger X_b=\frac{Q_a^\dagger[F(\bar s_a)-F(s_b)]Q_b}{s_b-\bar s_a},
\qquad
h_{ab}=X_a^\dagger SX_b=s_bg_{ab}-Q_a^\dagger F(\bar s_a)Q_b ,
$$

which is (W 18) with $O_a=F(s_a)Q_a$. The confluent limit $s_b\to\bar s_a$ gives
$g_{aa'}=-Q_a^\dagger F'(\bar s_a)Q_{a'}$. For $X_\infty=BQ_\infty$,
$X_\infty^\dagger X_b=Q_\infty^\dagger F(s_b)Q_b$,
$X_\infty^\dagger X_\infty=Q_\infty^\dagger B^\dagger BQ_\infty=2Q_\infty^\dagger M_1Q_\infty$
and $X_\infty^\dagger SX_\infty=2Q_\infty^\dagger M_3Q_\infty$, which is (W 19).
For the linear pencil, with $\mathcal R(z)=(z\sigma_3-M)^{-1}$ and
$X_a=\mathcal R(z_a)C^\dagger Q_a$,
$\mathcal R(\bar z_a)-\mathcal R(z_b)=(z_b-\bar z_a)\mathcal R(\bar z_a)\sigma_3\mathcal R(z_b)$
gives $X_a^\dagger\sigma_3X_b=Q_a^\dagger[W(\bar z_a)-W(z_b)]Q_b/(z_b-\bar z_a)$,
and writing $M=z_b\sigma_3-(z_b\sigma_3-M)$ gives
$X_a^\dagger MX_b=z_b\mathcal G_{ab}-Q_a^\dagger W(\bar z_a)Q_b$, which is (W 25).

## Appendix B. The paired basis and deduplication

On TRS data $W_q(-z)=W_q(z)$, so $X(\pm z_b)$ share one direction set and have
equal outputs, $CX(-z_b)=W(z_b)Q_b$, while the $v$-outputs
$[X(z_b)-X(-z_b)]/(2z_b)$ vanish. In the $(w,v)$ basis with $s=z^2$:
$w^\dagger\sigma_3w=v^\dagger\sigma_3v=0$, $w^\dagger\sigma_3v=G_s$,
$w^\dagger Mw=H_s$, $v^\dagger Mv=G_s$ and $w^\dagger Mv=0$, hence

$$
\begin{pmatrix}-H_s & zG_s\\ zG_s & -G_s\end{pmatrix}
\begin{pmatrix}w\\ v\end{pmatrix}=0
\;\Rightarrow\;
v=zw,\quad (z^2G_s-H_s)w=0 .
$$

Any common span applied to both halves gives the even Galerkin model on that
span; choosing it on $G_s$ (the $v$-block) reproduces the even route's own span.
The partner direction $O=WQ$ adds no tangent exactly when
$O\in\operatorname{span}(Q)$, which is the test (W 29) on
$O_\perp=O-Q(Q^\dagger O)$.

## References

- L. Hedin, *Phys. Rev.* **139**, A796 (1965); M. S. Hybertsen and S. G. Louie,
  *Phys. Rev. B* **34**, 5390 (1986); G. Onida, L. Reining and A. Rubio,
  *Rev. Mod. Phys.* **74**, 601 (2002).
- J. Lu and L. Ying, *J. Chem. Phys.* **143**, 064110 (2015) (ISDF).
- V. Druskin, L. Knizhnerman and M. Zaslavsky, *SIAM J. Sci. Comput.* **31**,
  3766 (2009); B. Beckermann and S. Güttel, *Numer. Math.* **122**, 1 (2012);
  S. Güttel, *GAMM-Mitteilungen* **36**, 51 (2013) (rational Krylov, Zolotarev).
- W. Gautschi, *Orthogonal Polynomials: Computation and Approximation*
  (Oxford, 2004) (rational Gauss quadrature).
- C. Beattie and S. Gugercin, "Model reduction by rational interpolation", in
  *Model Reduction and Approximation* (SIAM, 2017), Theorem 3.1 and
  Algorithm 4.1 (tangential interpolation conditions).

### Compact frequency sampling

For an on-shell calculation, `sigma_w_accuracy = compact` extends the upper endpoint of the production frequency line when the accessible particle or hole transfers exceed it. It keeps the endpoints of this line, the imaginary-axis prescription, the per-frequency spatial limits and the high-frequency moments. Fewer full screening matrices and a smaller final Ritz problem reduce the construction cost.

The two endpoints are included first. Each subsequent site is the original trial frequency where the scalar resolvent is least well represented by the retained values and slopes. Write \(z_j=x_j+ih\) for a retained frequency and let

\[
b(z)=\prod_j\left(\frac{z-z_j}{z-\bar z_j}\right)^2 .
\]

For real excitation energy \(t\), the function \([1-b(z)/b(t)]/(z-t)\) has only simple and double poles at the retained \(z_j\) as a function of \(t\). The apparent pole at \(t=z\) cancels. Consequently it is a linear combination of the sampled resolvents and their derivatives. Its pointwise error divided by \(|1/(z-t)|\) is exactly \(|b(z)|\). Place the next site at the largest value of this product over the original trial line. Let $n$ denote the trial line count after covering the requested transfers and $n_0$ the ordinary line count before that extension. The nominal retained count is $\min(\lceil f n\rceil,\lceil 7n_0/8\rceil)$, with $f=3/4$ for a short line and $7/8$ for a line at its cap. Continue adding sites if the maximum product on the unused trial sites exceeds $10^{-3}$. At the cap the fitted and held line sites use heights $h(x)=\sqrt{h_0^2+(x/48)^2}$. Increasing the height shortens the real-time integrations at large transfer energies. A user-supplied list and height are honored exactly. The narrow reciprocal pole budget is $\lceil 3N_\mu/4\rceil$. Wide or time-reversal-broken spectra use $15N_\mu/16$, rounded up to an even integer and capped at $N_\mu$. These fractions set computational budgets. Held samples provide independent measurements of the resulting screening error.

The flat-line product is also a conservative upper bound on the curved line. Write $x=h_0\sinh u/\alpha$ and $h=h_0\cosh u$, with $\alpha=1/48$. For two sites, $\Delta h/\Delta x=\alpha\tanh[(u_i+u_j)/2]$, and $h_i h_j/h_0^2\ge 1+(\Delta h/\Delta x)^2$. Substitution in $|(z_i-z_j)/(z_i-\bar z_j)|^2$ bounds each curved factor by the flat one.

This argument controls the frequency dependence of a single resolvent on the sampling line. Projection onto a finite set of spatial directions, the pole budget, and evaluating a self-energy closer to the real axis introduce additional errors. In particular, a broad energy window in a metal and a small self-energy broadening both require separate convergence evidence.

For reciprocal charge screening at small self-energy broadening, `sigma_w_accuracy = compact_narrow` retains three quarters of the native line sites including both endpoints, both ends of the imaginary ladder, and the usual first and third moments. It uses the compact phase-based spatial selection and limits the positive poles to $\lceil 3N_\mu/4\rceil$ during the Ritz construction.

For a read at height $\eta$ midway between samples spaced by $d$, the scalar Hermite error factor from either sample is $[(d/2)^2+(h-\eta)^2]/[(d/2)^2+(h+\eta)^2]$. It is minimized at $h_*(d)=\sqrt{\eta^2+(d/2)^2}$. Use the root-mean-square spacing of the native line for the Hermite subset selection. On the retained row, use the geometric mean of its midpoint estimate and the native height. This choice moderates the extra Green-function work required closer to the real axis. Beyond the largest resonant transfer $L$, the line height rises to $\sqrt{h^2+(x-L)^2}$. A literal height supplied by the user applies at every line site.

The midpoint argument applies to each scalar resolvent. In a 100-band Si calculation at $\eta=0.05$ eV using this rule, the mean error of the 16-band quasiparticle Hamiltonian eigenvalues was 14.2 meV and the largest error was 266 meV. The means within 2 eV of the Fermi level and at least 10 eV below it were 0.33 and 33.9 meV, respectively.

For reciprocal screening, write the sampled states as \(X\), the squared excitation Hamiltonian as \(S\), and the outgoing charge as \(O=CX\). The Hermite pencil gives \(G=X^\dagger X\) and \(H=X^\dagger S X\). Two excitations can have cancelling instantaneous densities, although they respond differently at a later time. Each measured complex support \(a=z^2\), including its conjugate, supplies a phase that separates nearby excitation energies. Let \(P_a\) project onto the incident spatial directions retained at that site. Measure
\[
Z_a=(1-P_a)CX+P_a C U_a X,\qquad U_a=(S-a)(S-\bar a)^{-1}.
\]
The phase has unit modulus on every real eigenvalue of \(S\). For two excitations of squared energies \(t,u\) with cancelling charge contributions \(b,-b\), the norm after this read is
\[
 \|Z_a\|=2|\operatorname{Im}a|\,\|P_a b\|\,
 \left|\frac{1}{a-t}-\frac{1}{a-u}\right|.
\]
Their weight follows exactly the difference between the two scalar resolvents at the measured resolution. A single excitation retains its charge norm. For a superposition \(x\) with \(Cx=0\), write \(\widehat X_a=(a-S)^{-1}C^\dagger\widehat Q_a\), with \(\widehat Q_a\) an orthonormal basis of the incident directions. Its observed norm is \(2|\operatorname{Im}a|\,\|\widehat X_a^\dagger x\|\). Thus the measured phases can detect density cancellations between excitations even when the instantaneous charge vanishes.

For a measured singular multiplet \(I\) at one frequency, set
\[
s_I^2=|I|/\operatorname{tr}G_I,\qquad
p_I=\frac{\sum_a\|(Z_a)_I\|_F^2}{N_{\rm sites}\,\operatorname{tr}G_I},\qquad Y_I=s_I X_I .
\]
Each nonempty complex support enters once, independent of its number of columns. With no such support, use \(Z=CX\). The leading \(K\) eigenvectors of \(\sum_I p_I Y_IY_I^\dagger\) minimize \(\sum_I p_I\|(1-P)Y_I\|_F^2\) over rank-\(K\) orthogonal projections \(P\). The Hermite Gram supplies them after scaling each group of columns by \(s_I\sqrt{p_I}\) and normalizing its total trace. If every observed strength vanishes, the fit uses the unit-state scales \(s_I\).

The phase requires two row reductions of the existing pencil. For tangent row \(i\) at site \(a\), \(Q_i^\dagger CX_j=\bar a G_{ij}-H_{ij}\), while \(Q_i^\dagger C U_aX_j=aG_{ij}-H_{ij}\). The change in the squared output at this row is
\[
\frac{4\operatorname{Im}(a)\,\operatorname{Im}(G_{ij}\overline{H_{ij}})}{\|Q_i\|^2}.
\]
The positive line uses unit right singular vectors. The reflected line uses \(WQ_i\) as its incident port and retains its measured norm. For a finite multiplet at its own complex support, Cauchy–Schwarz on \(\operatorname{tr}(Q_I^\dagger CU_aX_I)= (a-\operatorname{tr}H_I/\operatorname{tr}G_I)\operatorname{tr}G_I\) gives the lower bound \(s_I^2 p_I\ge |I|\operatorname{dist}(a,[0,\infty))^2/(N_{\rm sites}\|Q_I\|_F^2)\).

Both traces are invariant under rotations within exactly degenerate measured subspaces. Independent identical copies repeat the covariance in direct sum. Repeating the sample and pole budgets therefore preserves each copy's fitted response when the cut retains complete multiplets. This objective measures a projection error on the sampled states. Quasiparticle errors depend additionally on the transfer energies and broadening.

For an ordered charge response the sampled state has two components, $v$ and $w=Tv$, where $T$ is the signed excitation operator. Let $g_v=\sum_I\|v\|^2$, $g_w=\sum_I\|w\|^2$, and $\nu_I^2=g_w/g_v$. The common output strength is $p_I=(\|B^\dagger w_I\|_F^2+\nu_I^2\|B^\dagger v_I\|_F^2)/g_v$. The factor $\nu_I^2$ gives both terms the same dimensions. The ordered Ritz pencil then uses its native paired positive- and negative-frequency construction.

### Optical quasiparticle window

The keyword `optical` refers to the band-energy window of interest for optical pumping. Every quasiparticle level in that window enters the accuracy comparison, including levels connected by dipole-forbidden transitions. The calculation uses all physical momentum transfers. For the complete preset, its error bounds and the dimensions that determine its cost, see [Shared-pole screening for a quasiparticle energy window](quasiparticle-window-screening.md).

For reciprocal scalar charge screening, `sigma_w_accuracy = optical` uses the band energies, occupations, broadening and requested quasiparticle window. Its default interval extends 2.5 eV on either side of the Fermi level. The acquisition uses the compact bulk sampling or the full slab sampling. It covers the resonant transfers of the requested window. The following reduction also accounts for couplings between that window and the other bands in the quasiparticle Hamiltonian.

Let \(L\) cover the resonant transfers of the requested bands for both the occupied and empty branches. Copy the positive poles through \(L+2\eta\). For each remaining pole write \(a_j=b_j/\sqrt{2\Omega_j}\). The positive covariance

\[
 O_{ij}=\frac{a_i^\dagger a_j}{\Omega_i+\Omega_j-2L}
\]

measures the integrated squared response to all spatial charges on the low-frequency side of the remaining poles. For each of the two occupation branches let \(T\) be its largest resonant transfer over the entire external Hamiltonian. Put \(g_j(x)=(x-\Omega_j+i\eta)^{-1}\). A second covariance measures the response at exterior transfers, giving more weight to frequencies close to the requested window,

\[
 E_{ij}=(a_i^\dagger a_j)\sum_{T>L}\int_L^T
 \frac{\eta^2\,\mathrm{Re}[g_i(x)g_j(x)^*]}{(x-L)^2+\eta^2}\,dx .
\]

Both drive matrices include every spatial charge. The scalar integrals use analytic endpoint logarithms of the known pole frequencies. They require no additional measurements of the screened interaction. Diagonalize the equal-weight sum of the two trace-normalized covariances. If the exterior interval is empty, the optical covariance alone supplies the directions. Find the first complete leading eigenspace that captures 99.9% of each available trace. This criterion minimizes the required width within that ordered basis. It measures charge amplitudes over the two regions. The quasiparticle energies also depend on the accuracy of the source fit and on the mixing of the electronic bands.

At a self-inverse momentum a measured real charge basis permits the real and imaginary parts of each factor to represent the transpose-averaged positive residue. The original fit may pass through intact when it already satisfies the held transpose check. Take the largest required width across momenta, cap it at the number of centroids, and use complete multiplets up to that common width. The code reports a failure if neither representation fits. Galerkin projection of the positive frequencies yields real poles and positive residues in the usual LorRAX file. The constructor uses two passes to determine the common array size without retaining all dense eigenspaces in memory.

A conservative uniform bound on the change of the separated positive branch for \(\mathrm{Re}(z)\le L\) is \(2\sum_j\|a_j\|^2/(\Omega_j-L)\). Each of the parent and reduced resolvents is bounded by the trace of the parent static response at \(L\). This estimate covers compression of the supplied parent. Accuracy relative to orbital RPA requires a separate comparison.

The table reports the mean absolute error of eigenvalues of the complete one-shot quasiparticle Hamiltonian over the physical k grid. Each input band within 2.5 eV of the Fermi energy contributes at 0.25 eV broadening. A contour-deformation calculation with the same electronic and spatial inputs provides the reference. Sodium uses its complete finite RPA spectrum. The screened head is off in these comparisons.

| Material | Physical momenta | Centroids | Screened frequencies | Largest active pole count | Optical states | Mean error (meV) |
|---|---:|---:|---:|---:|---:|---:|
| Si | 64 | 1,092 | 20 | 396 | 228 | 0.70 |
| GaAs | 512 | 800 | 36 | 589 | 1,752 | 2.27 |
| Monolayer MoS₂ | 9 | 640 | 40 | 559 | 70 | 3.98 |
| MgO | 64 | 1,168 | 36 | 776 | 8 | 2.15 |
| AgI | 216 | 1,398 | 26 | 969 | 822 | 4.00 |
| TlBr | 216 | 1,386 | 24 | 820 | 1,050 | 3.19 |
| Na | 27 | 671 | 36 | 199 | 42 | 0.06 |

AgI, TlBr and Na ran through ordinary frequency sampling, pole construction and self-energy evaluation. Si, GaAs, MoS₂ and MgO used previously measured frequency samples and pole parents and ran the new charge projection and native self-energy. These fixed orbital and momentum bases isolate the error introduced by modeling screening. The table does not establish convergence in the electronic bands, k grid or centroid count.

TlBr shows why the external Hamiltonian enters the reduction. At the same 24 frequencies, a fit retaining 99.9% of the optical trace alone used 277 poles and gave 9.22 meV. Including the exterior trace gave 3.19 meV, a 95th percentile of 10.83 meV and a maximum of 20.12 meV. Refining the independent contour changed the optical energies by less than 0.00005 meV on average. On AgI the original 31-frequency calculation used 1,398 poles and averaged 1.20 meV. The optical recipe uses 26 frequencies, 86 Green-function time evaluations and a largest Hermite Gram side of 4,752, compared with 92 evaluations and a side of 5,632 in the original calculation.

At fixed electronic inputs, looser charge tolerances can save poles at the expense of optical accuracy. Allowing 1% exterior trace loss with the same optical tolerance and eigenvector ordering reduced AgI from 969 to 892 poles and raised its mean from 4.00 to 8.21 meV. In the independent MgO test the 776-pole fit also gave 3.15 meV over the 224 states within 2 eV of the band edges.

For AgI at the same broadening, requesting ±5 eV used 974 poles and averaged 3.02 meV across 3,828 levels. Requesting −100 to +50 eV used 1,312 and averaged 24.56 meV across all 13,824 available levels (−91.31 to +19.93 eV). A full-head AgI calculation in the default window gave 4.003 meV with 969 poles against the independently evaluated orbital body and full static head. These comparisons use the finite screening and Green bands of each deck.

### Ordered optical screening on an explicit physical q grid

For broken time reversal, `sigma_w_accuracy = optical` retains the compact
acquisition over all electronic states that read Σ. The optional
`sigma_w_qp_window_ev = -2.5:2.5` gives the desired optical interval relative
to the Fermi reference. A two-eV incidence weight on the measured positive
imaginary support conditions the ordered Hermitian Gram before its capped
$2N_\mu$ parent solve. Each parent is then projected as it leaves the Ritz
stage. The optical space retains up to $N_\mu$ columns including unmodified
near poles. The projected equal retarded/advanced exterior Gram supplies the
orthogonal complement up to $\lfloor 3N_\mu/2\rfloor$ positive poles.
Every q has the same carrier width. A checked smaller parent or a downward whole-multiplet cut has fewer active poles, zero-padded factors and inactive unit squared frequencies.

Before the normal writer and restart registration, the constructor combines
each positive q branch with the conjugated positive branch at its physical
−q. It evaluates passivity and held W and its derivative. The delivered signed moments M0 through M3 are compared with the original bank both in the complete charge basis and on the original infinity directions. A zero reference norm has an absolute defect and an undefined relative error. The signed moment comparison after compression is diagnostic. Each receipt preserves the original parent
measurements. The ordinary RPA driver computes every physical q in the
centroid gauge. For a reduced magnetic input it unfolds the source wavefunctions
with their measured symmetry and selects the identity computational group
for screening and the self-energy. Wavefunction-indexed output files retain
the original input coordinates. Each physical q incurs a response solve.

At $\eta=0.25$ eV, the ordinary one-shot scalar RPA driver with
`head_correction = off` gave the following mean absolute errors against
independent orbital contour deformation at identical spatial inputs. All runs
used 64 q and diagonalized the complete quasiparticle Hamiltonian. Each
optical mask selects the sorted eigenvalue indices from DFT energies about
the Fermi level before the fit.

| Case | External bands | Active positive poles per q | MAE within ±2 eV (meV) | MAE within ±2.5 eV (meV) |
|---|---:|---:|---:|---:|
| Fe, 839 centroids | 35 | 1,251–1,258 | 4.284 (420 states) | 4.391 (484 states) |
| Ni, 1,188 centroids | 40 | 1,772–1,780 | 3.146 (335 states) | 3.152 (427 states) |
| Ni, 348 centroids | 40 | 520–522 | 12.976 (335 states) | 12.484 (427 states) |

The 5 eV total window has a 95th percentile / maximum error of 8.31 / 34.56
meV in Fe and 7.40 / 11.23 meV in the higher-spatial-resolution Ni fixture.
The mean over all 2,240 Fe levels is 106.72 meV. Reducing the Ni spatial
basis changes the accuracy even with the same W construction rule. The
distinct, freshly sampled 37-site Fe parent at $\eta=0.05$ eV gave 15.44 /
15.94 meV in these windows. The broadening is an input; these measurements
qualify only the indicated states, broadening and spatial inputs.

In the 5 eV window, native signed parents with up to 1,678 Fe and 2,376 Ni poles gave 4.38 and 3.08 meV, respectively. The optical preset gives 4.39 and 3.15 meV with at most 1,258 and 1,780 positive factors. A separate Ni test changed the band energies by up to 10 meV and the occupations by up to 0.005 while conserving charge and keeping the centroids and orbitals fixed. Both the pole model and orbital contour were rebuilt on all 64 q. Across the same 427 levels the contour mean absolute level change was 0.784 meV. The model reproduced those signed changes with a mean absolute discrepancy of 0.163 meV. Its absolute mean error was 3.184 meV. This checks one small passive perturbation.

With only the Fe broadening changed from 0.25 to 0.05 eV, the ordinary optical preset stopped before writing W. At the 0.200i eV sample it could not reach the time-integration tolerance of 10⁻⁸ within the 192-node limit. The 37-frequency result above used a separate acquisition. A user requiring 0.05 eV in magnetic Fe should converge contour deformation with the selected head treatment.

The version-2 ordered model requires passive occupations: across distinct
screening energies the occupation must be nonincreasing. Let $D$ be the largest
difference between screening-band energies on the full k mesh and $X_0,X_1$ the
first two bare susceptibility moments after Coulomb whitening. The same
matrices already appear in the native signed Dyson recurrence. For $x>D$,
each bare denominator gives
$\chi(\pm x)\preceq \pm X_0/x+X_1/[x(x-D)]$, since each transition
has nonnegative occupation difference times energy transfer. Set
$a=\min(\lVert X_0\rVert_F,\lVert X_0\rVert_\infty)$ and define
$b$ likewise from $X_1$. The largest physical frequency is bounded by
$U=(D+a+\sqrt{(D-a)^2+4b})/2$. The constructor records the parent and
projected counts above $U(1+10^{-8})$, removes those projected poles and
rechecks the delivered positive q and conjugated negative partner. The bound
costs two matrix norm measurements per q, with no new frequency or Green
function evaluations. The versioned recipe prevents reuse of unsupported
version-1 files. It removed 17 projected poles in Fe839, 441 in Ni1188 and 13 in Ni348.

The parent uses the bank's M0, M1, M2 and M3 constraints on its original infinity directions. Those projected identities hold for the full retained Galerkin span. Both rank reductions can move them. The returned model reports each order against its own independent reference on that subspace and on the full charge basis. The earlier unbounded Ni fit returned a 310,429 eV pole at q=(2,2,0) on its 4³ grid. Version 2 bounds the spectrum there at approximately 180 eV. Over all q, the largest returned full relative Frobenius defects for M0/M1/M2/M3 are 0.0829/0.00139/0.565/0.00776 in Fe839 and 0.0633/0.000248/0.529/0.00142 in Ni1188. Fe at q=0 has an M2 absolute defect of 1,534.07 against reference norm 2,713.34. Independent time-ordered Fe on-shell correlation diagonals at ±2 eV have mean real and imaginary errors of 4.24 and 7.51 meV across 420 states. The 4–5 eV optical quasiparticle measurements qualify the one-shot RPA readout. High-frequency screening and BSE require separate qualification.
