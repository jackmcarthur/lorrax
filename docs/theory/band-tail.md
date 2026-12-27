# Bands above `number_bands` in W {#band-tail}

`w_band_tail = true` completes the screened interaction with the transitions into the
bands that are not stored. It needs no empty states, no second ISDF fit and no extra
poles in the W model. Σ_c's own band sum is a separate matter and keeps its
[extrapolation](band-extrapolation.md).

Code: `gw.band_tail` (the two stages around the W model), `gw.band_tail_moments` (closure
moments), `solvers.moment_tail` (matrix algebra), `gw._bank_moments.stored_band_moments`
(the subtraction). Deck key and refusals: [input reference](../input_reference.md).

Notation, one meaning each:

| symbol | meaning |
|---|---|
| $i$; $a$ | occupied state (band and k), occupation $f_i$; any final band |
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
into 75 real tables on the FFT grid that do not depend on q. The nonlocal potential acts
inside spheres around the atoms; with $N_m=H_0^m-h_0^m$ (energies measured from the
band edge)

$$
(H-\varepsilon)^\kappa-(h-\varepsilon)^\kappa=\sum_{m=1}^{\kappa}\binom\kappa m(-\varepsilon)^{\kappa-m}N_m ,
\tag{BT 3}
$$

which leaves one small real matrix per atom and power, also independent of q. The k sum is
done once, in the tables and in these matrices: nothing is summed over pairs (k, q).

**Subtraction.** The stored bands are taken out at the interpolation points,
$M_\kappa=M^{\rm all}_\kappa-H X_\kappa H$ with
$X_\kappa=\frac1{N_k}\sum_i f_i\sum_{a\le P}(\varepsilon_a-\varepsilon_i)^\kappa\,\rho_{ai}\rho_{ai}^\dagger$.
The occupied bands are among the $a$: (BT 2) has no Pauli factor. This is the
exact-moment kernel of the [response bank](tangential-w-model.md#3-high-frequency-moments)
with weight 1 on every stored band.

**Repair.** The interpolation error of pairs with $x\approx0$ enters $M_0$ undamped and can
exceed the tail itself (small q, localized shells). $M_1\ldots M_3$ carry it with powers of
$x/\Delta$. In units of the edge they confine $M_0$ to

$$
M_1M_2^{-1}M_1\;\preceq\;M_0\;\preceq\;M_1-(M_2-M_1)(M_3-M_2)^{-1}(M_2-M_1),
\tag{BT 4}
$$

(truncated Stieltjes problem), and $M_0$ is clipped into that interval. Exact data are left
alone.

## 3 The tail's response {#response}

The Rayleigh–Ritz value in the trial space $\{F_\nu\psi_i,\,(H-\varepsilon_i)F_\nu\psi_i\}$ is

$$
A(X)=\begin{pmatrix}M_0&M_1\end{pmatrix}
\begin{pmatrix}M_1+XM_0&M_2+XM_1\\M_2+XM_1&M_3+XM_2\end{pmatrix}^{-1}
\begin{pmatrix}M_0\\M_1\end{pmatrix}\;\preceq\;\int\!\frac{d\mu(x)}{x+X},
\tag{BT 5}
$$

exact in the four moments and variational for $X\ge0$. Then $K_t(0)=2g_sA(0)$ and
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

## 5 Scaling {#scaling}

| step | work | k grid |
|---|---|---|
| occupied tables, atom matrices | $N_{\rm occ}N_G\log N_G$ per k; per atom | once |
| 27 FFTs per interpolation vector | $N_\mu N_G\log N_G$ | per q |
| four overlaps | $N_\mu^2N_G$ | per q |
| stored bands | $N_\mu^2P$ per k, then k-FFT | $N_k\log N_k$ |
| (BT 4)–(BT 7) | $N_\mu^3$ | per q |
| common poles in Σ_c | a few time nodes of the existing sweep | $N_k\log N_k$ |

No matrix in $G,G'$ or $r,r'$ is formed. Every $N_\mu^2$ object is a face on the process mesh;
the fields $N_\mu\times N_G$ are split over the interpolation vectors.

## 6 Limits

- One-shot, scalar charge RPA, time reversal, nonmagnetic semilocal DFT start. QSGW needs the
  stored bands subtracted as eigenstates of the DFT Hamiltonian; not implemented.
- The stored bands should reach about 40 eV above the occupied states. Vacuum lowers the edge
  at a fixed band count.
- The moments are complete in the plane-wave sense. A reference that sums all bands of a finite
  basis lacks the states above its cutoff.
- The q → 0 head and wings use the stored bands. The tail's share there is of order
  $\vert p\vert^2/\Delta^3$.
- The persisted static `W0_qmunu` is $\tilde V+W_c[\tilde V]$, the full static W with the tail; the
  bare `V_qmunu` beside it is unchanged.
