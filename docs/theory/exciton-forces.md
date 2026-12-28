# Forces of excitons made by light {#exciton-forces}

Theory, not coded yet except where a function is named. It continues
[Forces from one backward pass](rpa-forces.md), whose equations are cited as (RF n).

**The question.** Light of 4 to 5 eV on a cell of 100 atoms makes thousands of overlapping excitons, not
one. What force do they put on the atoms, and does that cost more than the force of a single exciton?

**The answer.** The atoms feel the excitons through two averages: the one-body density matrix $P$ and the
distribution $D$ of electron-hole pairs in space. Both are sums over the excitons. Once they are formed, the
backward pass costs the same for one exciton and for ten thousand. Forming them takes one Haydock run, as
for the absorption spectrum, and 10 to 20 more BSE matrix-vector products.

| symbol | meaning |
|---|---|
| $X_{cv\mathbf k}$ | amplitude of a pair: electron in $c$, hole in $v$ |
| $H$ | BSE Hamiltonian in the Tamm-Dancoff form, $H=E_c-E_v+K$, $K=w_xV-W$ ([BSE](../architecture/bse.md)) |
| $\vert S\rangle$, $\Omega_S$, $d_S$ | exciton, its energy, its dipole along the field |
| $\rho$ | density matrix of the pairs, trace 1; $\bar\Omega={\rm Tr}[\rho H]$ the mean exciton energy |
| $L$ | low block: all valence bands and the conduction bands in which $H_{\rm QP}$ is a full matrix |
| $H_{\rm QP}$, $\vert n\rangle$, $E_n$ | $H_{\rm KS}-V_{xc}+\Sigma_x+\Sigma_c$ in $L$; its eigenstates and energies |
| $\delta$; $\partial$ | whole change with the atoms; change at fixed states and fixed energies in $\Sigma_c$ |

## 1 The state that light makes {#state}

Weak light with the field $E(t)$ puts the amplitude $X(t)$ on the pairs,
$i\partial_tX=(H-i\gamma)X+E(t)\,d$, with $d$ the dipole vector and $2\gamma$ the rate at which excitons
disappear. At one frequency $X_\omega=(\omega+i\gamma-H)^{-1}d$. Averaged over an optical cycle the
force on the atoms is $-\langle X(t)\vert\,\delta H/\delta R\,\vert X(t)\rangle$.

**Coherences between light frequencies drop out.** By Parseval's theorem

$$
\int dt\,\vert X(t)\rangle\langle X(t)\vert=\int\frac{d\omega}{2\pi}\,\vert E_\omega\vert^2\,\vert X_\omega\rangle\langle X_\omega\vert .
\tag{EF 1}
$$

So the momentum that any weak pulse gives to the atoms is a sum over its frequencies, each on its own. For
linear absorption this is exact, and it assumes nothing about dephasing. For steady light the same holds for
the mean force, with its spectrum $I(\omega)$ for $\vert E_\omega\vert^2$. When $\gamma$ is small, every
exciton counts with what it absorbs,
$\rho\propto\sum_SI(\Omega_S)\vert d_S\vert^2\vert S\rangle\langle S\vert$.

**Slices instead of excitons.** Cut the spectrum into $M$ smooth overlapping windows with
$\sum_jg_j(\omega)^2=I(\omega)$ and take $X_j=g_j(H)\,d$, scaled so that $\sum_j\Vert X_j\Vert^2=1$:

$$
\rho_M=\sum_{j=1}^M\vert X_j\rangle\langle X_j\vert,\qquad
\langle S\vert\rho_M\vert S'\rangle=d_Sd_{S'}^*\sum_jg_j(\Omega_S)\,g_j(\Omega_{S'}).
\tag{EF 2}
$$

The populations are right for **every** $M$, even $M=1$. $M$ only decides which coherences are left: those
of excitons closer in energy than the width $\Delta$ of a window. A width $\Delta$ is an average over the
time $\hbar/\Delta$, 10 fs for 66 meV. The atoms follow nothing faster. So $M$ is the width of the light
over $\Delta$: about 15 for 1 eV, whatever the number of excitons in it.

**One Haydock run gives all slices.** With its vectors $q_n$ and the tridiagonal matrix $T$ of its $\alpha_n,\beta_n$,

$$
X_j=\Vert d\Vert\sum_nq_n\,[g_j(T)]_{n0}.
\tag{EF 3}
$$

The program keeps $T$ and drops the $q_n$ today. They are small: 200 by 200 bands, 9 k points and 300 steps
are 1.7 GB. Their lost orthogonality costs steps, not accuracy, as in conjugate gradients. Before the
scaling $\sum_j\Vert X_j\Vert^2=\Vert d\Vert^2[I(T)]_{00}$, the absorbed light, which checks the slices.
Unpolarized light takes the slices of all three dipoles.

**A one-body density matrix is not enough.** The matrix that [TD-aGW](td_agw.md) propagates holds the attraction of
a pair only in its interband part, and that part dephases. What is left has the right $P$ and no attraction,
although the excitons are still bound (Sangalli et al., Eur. Phys. J. B (2018),
doi:10.1140/epjb/e2018-90126-5). $\rho$ is a matrix between pairs, and the slices carry it.

## 2 The force {#force}

With $n_X$ excitons per cell the light adds $n_X\,f$, $f=-d\bar\Omega/dR$, to the ground-state force, which
drops out of light on minus light off. For fixed populations $d\bar\Omega={\rm Tr}[\rho\,\delta H]$, because
the excitons are eigenstates. The BSE is taken in the eigenbasis of $H_{\rm QP}$ (`qp_rotations_file`), not
with diagonal corrections to DFT states.

### Two averages

$$
P_{cc'}=\sum_{jv}X^j_{cv}X^{j*}_{c'v},\qquad P_{vv'}=-\sum_{jc}X^{j*}_{cv}X^j_{cv'},\qquad
D_{\mathbf R}(\mu,\nu)=\sum_j\vert T^j_{\mathbf R}(\mu,\nu)\vert^2,
\tag{EF 4}
$$

$T^j_{\mathbf k}(\mu,\nu)=\sum_{cv}\psi_{c\mathbf k}(\mu)X^j_{cv\mathbf k}\psi^*_{v\mathbf k}(\nu)$ the pair
amplitude at the interpolation points, $\mathbf R$ the lattice vector conjugate to $\mathbf k$. $D$ is the
probability to find the electron at $\mu$ and the hole at $\nu$, $\mathbf R$ apart. Then

$$
\bar\Omega={\rm Tr}[P\,H_{\rm QP}]-\sum_{\mathbf R\mu\nu}W_{\mathbf R}(\mu,\nu)\,D_{\mathbf R}(\mu,\nu)
+w_x\sum_j\langle X_j\vert V\vert X_j\rangle .
\tag{EF 5}
$$

Three things change when an atom moves: $H_{\rm QP}$, $W$, and the orbitals inside $K$. The bare $V$ does
not.

### Screening

$W=h(1+K_q)^{-1}h^+$ at $\nu=0$, with $K_q(i\nu)$ the response of (RF 1) and $h$ the square root of $v$
between the interpolation vectors. Hence
$-{\rm Tr}[D\,\delta W]={\rm Tr}[(1+K_q)^{-1}h^+Dh\,(1+K_q)^{-1}\delta K_q]$, which is the first term of (RF
6) with $L(0)\to L(0)+h^+D_qh$, the Hermitian part of $D_q$. The pass has one more frequency.

### Orbitals

The states of $L$ turn into each other,
$\vert\delta n\rangle=\sum_m\vert m\rangle\,\delta H_{mn}/(E_n-E_m)$. The one-body part does not notice,
because they are eigenstates of $H_{\rm QP}$. $K$ does. With
$Q_n=\partial\langle K\rangle/\partial\langle\psi_n\vert$ its change is once more a density matrix against
$\delta H_{\rm QP}$:

$$
\tilde P_{mn}=\frac{\langle m\vert Q_n\rangle-\langle n\vert Q_m\rangle^*}{E_n-E_m},\qquad
\langle m\vert Q_c\rangle=\sum_{jv}(KX_j)_{mv}X^{j*}_{cv},\qquad
\langle m\vert Q_v\rangle=\sum_{jc}(KX_j)^*_{cm}X^j_{cv}.
\tag{EF 6}
$$

Between two conduction or two valence states of the BSE window this is $P_{mn}$ itself, because $\rho$
commutes with $H$: take the trace of $[H,\rho]=0$ over the other particle. There, and for $m=n$,
$\tilde P=P$ is used, without a small denominator. All other pairs are new: valence with conduction, and
window states with the rest of $L$. They need $KX_j$ with one leg on all bands of $L$: **one BSE
matrix-vector product per slice**.

### The energy at which $\Sigma_c$ is read

$\Sigma_c$ in $H_{\rm QP}$ is read at $E_n$, and $E_n$ moves. For one state $\delta E_n=Z_n\,\partial E_n$,
$Z=1/(1-d\Sigma_c/dE)$ (Hedin and Lundqvist, Solid State Physics 23, 1 (1970), eq. 26.1). For the matrix,
with the mean slope between two energies and without slopes of off-diagonal elements,

$$
s_{mn}=\tfrac12\sum_{i=m,n}\frac{\Sigma_{c,ii}(E_n)-\Sigma_{c,ii}(E_m)}{E_n-E_m},\qquad
P^{\rm eff}_{mn}=\frac{\tilde P_{mn}}{1-s_{mn}},
\tag{EF 7}
$$

$s_{nn}=d\Sigma_c/dE$, so the diagonal is multiplied by $Z_n$. With $Z\simeq0.8$ the GW part of a force is a
fifth smaller than `gw_density_file` gives today, which holds the energies fixed. That is right for the
matrix elements of GW perturbation theory and not for a force. (EF 7) is for energies that solve the
quasiparticle equation: QSGW, or `eqp1`. The one-shot $H_{\rm QP}$ that LorraX writes reads $\Sigma_c$ at
DFT energies; then $P^{\rm eff}=\tilde P$, and in the DFT basis, with DFT energies in $s$, the matrix
$s_{mn}\tilde P_{mn}$ goes against $\delta H_{\rm KS}$. Both are one-body matrices of the same pass. A check
on either: a uniform shift of all levels must come out as that shift times ${\rm Tr}P$.

### The border of the block

$L$ moves with the atoms. That adds (RF 10) with $X=H_{\rm QP}-H_{\rm KS}$ and the weights $P^{\rm eff}$:
the part of $\sum_mP^{\rm eff}_{mn}X\vert m\rangle$ outside $L$, and one more set of right-hand sides.
`gw.sigma_density.density_action` gives that vector for $\Sigma_c$.

### Result

$$
d\bar\Omega={\rm Tr}[P^{\rm eff}\,\partial H_{\rm QP}]-{\rm Tr}[D\,\delta W(0)]+{\rm border}.
\tag{EF 8}
$$

The excitons enter as one matrix $P^{\rm eff}$ per k and one matrix $D_q$ per q. A single exciton is the
case $M=1$.

## 3 Cost {#cost}

| step | number of excitons | cost |
|---|---|---|
| Haydock run, vectors kept | one run for all | that of the absorption spectrum: about 300 products for 50 meV |
| $KX_j$ over $L$, $P$, $D$ | $M$ slices, 10 to 20 | $M$ BSE products |
| backward pass (RF 3 to 6) with $P^{\rm eff}$ and $D$ | does not enter | one pass, one more frequency |
| border | does not enter | one action and one set of linear solves |

The pass took 250 s for 64 silicon atoms at one k point on 4 A100. By $N^3$ and $N^2$ that is about 16
minutes on 4 for 100 atoms, or 5 on 12, and the memory asks for ten GPUs of 80 GB. These are extrapolations.

One pass gives the force of one light spectrum. The force as a function of frequency needs one pass per
point.

## 4 What it says about the physics {#physics}

* **Long waves do not matter.** At $q\to0$ screening sees the net charge, and a pair has none. In (RF 6)
  electron and hole each bring $-\tfrac12S$, in $D$ the pair brings $+S$: the sum is zero for every exciton, and
  likewise for the bare parts. The
  $q=0$ head must be in both the GW energies and the kernel or in neither. Leaving out both is exact.
* **The attraction picks the pairs, the bands push the atoms.** $\langle K\rangle=\bar\Omega-{\rm Tr}[PE]$ is some tenths of an eV for
  pairs in the continuum, and its change with the atoms a fraction of that per bohr. The bands move by 1 to
  2 eV/bohr. So $D$ and the new parts of $\tilde P$ should be below a tenth of the force at 4 to 5 eV, and more for
  strongly bound pairs in two dimensions. $\langle K\rangle$ is known after the Haydock run.
* **When the real axis is needed.** $\Sigma_c$ meets its poles when one carrier sits deeper in its band than the
  lowest excitation of the screening, the DFT gap. Light reaches that only above
  $E^{\rm QP}_{\rm gap}+E^{\rm DFT}_{\rm gap}$, the energy of two pairs: about 4.2 eV for gaps of 2.5 and 1.7 eV, but 1.7 eV in silicon. In
  a cell with a small gap this limits the accuracy, not the number of excitons: for states 1.8 eV deep in
  silicon the $\Sigma_c$ part is 5 to 22 % off (section 6 of the RPA page).
* **Fixed DFT states give no force.** For a band-edge pair in GaAs the GW part with fixed DFT states sums to 1.3 eV/bohr
  over the atoms, against 2.2 for their relative force. Newton's third law needs the
  eigenstates of $H_{\rm QP}$ and the border.
* **Size.** Light of 1 mJ/cm² at 4.5 eV and an absorption of $10^6$/cm make $1.4\cdot10^{21}$ pairs per cm³ at the
  surface, 0.03 per silicon atom.

## 5 Limits {#limits}

* **Cooling.** Pairs with 2 to 3 eV to spare typically lose it to phonons within a few hundred femtoseconds, and
  live far longer at the band edges. The mixture above belongs to pulses shorter than that. Under longer light most excitons are
  cold. The cost stays the same, $\rho$ does not: it needs a model of the cooling.
* Few excitons: no change of $W$ by the carriers, no exciton-exciton interaction. The number above is at the edge.
* The off-resonant force that exists only while the light is on is left out. It is smaller by $\gamma$ over the
  detuning.
* The force is the same in every cell. An exciton that localizes with its own distortion needs $q\ne0$.
* Tamm-Dancoff; and the limits of the RPA page: no spin-orbit coupling, no metals.

## 6 Predictions that a run can refute {#predictions}

1. $P$ in the eigenbasis of $H_{\rm QP}$ instead of DFT states cuts the net force of the GW part from 1.3 eV/bohr to the
   size of the border term, and with the border to some meV/bohr.
2. Differences of quasiparticle energies between displaced cells agree with $P^{\rm eff}$ and are about 20 % off for
   fixed energies.
3. Between 8 and 16 slices the force of a 1 eV window changes by less than 2 %.
4. In that window $D$ and the new parts of $\tilde P$ give less than a tenth of the force.

The second one needs no BSE and tests the largest correction.
