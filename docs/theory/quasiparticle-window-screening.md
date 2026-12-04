# Shared-pole screening for a quasiparticle energy window

The LorRAX keyword `sigma_w_accuracy = optical` names the original application, a few-eV band window relevant to optical pumping. The target is the **individual one-shot quasiparticle energies** of states in a specified interval, evaluated over the full momentum grid. Two bands connected by a dipole-forbidden transition both count. Photon energy labels a *difference* between levels, and absorption also depends on oscillator strengths and electron–hole interactions. The accuracy measurement compares the eigenvalues of two complete quasiparticle Hamiltonians. One uses the pole model and the other independently evaluated orbital screening, with identical bands, centroids, momenta and broadening.

```ini
compute_mode = tangential
sigma_w_accuracy = optical
sigma_w_qp_window_ev = -2.5:2.5
sigma_regularization_ev = 0.25
```

The last two values give the qualification window relative to the Fermi level and the broadening in eV. The window defaults to the value shown. The ordinary tangential model already fits the values, slopes and high-frequency moments of $W_c$ using pole energies shared by every matrix element at a given $q$. The window prescription changes three decisions. It spends fewer frequency samples where neighboring values and slopes predict the response, gives more weight to sampled states with appreciable charge response, and merges distant poles whose charges contribute similarly to the GW convolution.

The driver obtains time reversal from the wavefunction. Reciprocal bulk screening uses a compact frequency set, reciprocal 2D screening uses the full frequency set, and broken time reversal selects a signed model on the full physical $q$ grid. The signed route requires one-shot scalar RPA, passive occupations and `head_correction = off`. Sodium follows the reciprocal branch. Ferromagnetic Fe and Ni follow the signed branch. [Input selection][inputs]

## 1. Which part of $W$ does a quasiparticle see?

At one momentum $q$, let $n=N_\mu$ be the number of logical ISDF centroids and $W_c=W-v$ the correlation part of screening. The output is a set of positive energies $\Omega_j$ and $n$-component vectors $b_j$. Write $a_j=b_j/\sqrt{2\Omega_j}$ and $R_j=a_j a_j^\dagger$. For reciprocal screening the model is

$$
W_c(q,z)=\sum_j\frac{b_j(q)b_j(q)^\dagger}{z^2-\Omega_j(q)^2}.
$$

The full RPA eigenvectors enter $W_c$ only through the charge they induce. In a reciprocal transition basis let $P$ hold the pair densities, $\Delta$ the diagonal transition energies and $v$ the Coulomb matrix. Writing $C=\sqrt{2}\,vP\Delta^{1/2}$ gives the exact form $C(z^2I-S)^{-1}C^\dagger$, where $S$ has the squared RPA frequencies as eigenvalues. A mode $u$ contributes the residue factor $Cu$. A mode with $Cu=0$ is invisible to every external charge. A single spatial direction can still see several different energies. ISDF supplies the spatial basis for $P$. The algorithm below recovers the charge response directly from samples without diagonalizing $S$. [Finite RPA representation][rpa]

With broken time reversal its two branches are $\sum_{j\in q}R_j(q)/(z-\Omega_j(q))$ and $-\sum_{j\in -q}R_j(-q)^{\mathsf T}/(z+\Omega_j(-q))$. Each momentum stores its positive poles once. In the native file `poles2_ry2` holds $\Omega_j^2$ in Ry², $b_j$ has units of Ry$^{3/2}$ and $R_j$ has units of Ry². The input window and broadening are in eV. Folding with the Green function gives the two time-ordered denominators

$$
\frac{1-f_m}{E-\varepsilon_m-\Omega_j(q)+i\eta},
\qquad
\frac{f_m}{E-\varepsilon_m+\Omega_j(-q)-i\eta}.
$$

The pair density contracts the appropriate spatial residue in each numerator. A pole can therefore be resonant at a **positive** transfer $E-\varepsilon_m$ for an empty intermediate state or $\varepsilon_m-E$ for an occupied one. Fractionally occupied states can enter both branches. Above every such transfer, nearby poles have similar denominators. For two far poles separated by $\delta\Omega$, the difference of their scalar resolvents is proportional to $|\delta\Omega|/(|z-\Omega_i||z-\Omega_j|)$. This is the reason to spend separate poles on near resonances and combine high-energy poles with similar charge patterns. The near poles come from the fitted screening model. The construction operates in centroid space throughout. [GW pole sum, Eq. W32][convolution]

For a requested interval $I=[E_a,E_b]$, the two largest resonant transfers are

$$
r_+=[E_b-\min_{\rm empty}\varepsilon_m]_+,\qquad
r_-=[\max_{\rm occ}\varepsilon_m-E_a]_+,\qquad [x]_+=\max(x,0).
$$

An absent branch has zero reach. Energies share the driver's Fermi reference. The occupied and empty sets use the current occupations in the self-energy sum. The insulating step gives the usual partition. The live occupation predicate admits a branch weight of magnitude at least $10^{-5}$. The signed separation energy is $L=\max(r_+,r_-)$. The reciprocal rule also includes $|E_a|$ and $|E_b|$ in this maximum. Compute a second pair of endpoints $T_+,T_-$ by using the extrema of **all external bands in the quasiparticle Hamiltonian**. Only the portions above $L$ contribute to the exterior response. Off-diagonal self-energies can mix these bands into an eigenstate even when its eigenvalue lies inside $I$. [Energy windows][reads] · [Signed endpoint definitions][ordered-tail]

## 2. Choose the complex frequencies before sampling $W$

Let $E_g=\max(0,E_{\rm CBM}-E_{\rm VBM})$ and $P=E_p+3.5$ eV, where $E_p$ is the plasma energy from the occupied charge of bands whose maximum over $k$ reaches $E_F-15$ eV. Here and below, heights and coordinates in the placement formulas are in eV. Use $\epsilon_z=10^{-3}$.

| Frequency set | Placement and reason |
|---|---|
| Imaginary axis | Place $m=\max\{2,\operatorname{round}[\log(16(P/u_0)^2)\log(4/\epsilon_z)/(2\pi^2)]\}$ geometrically from $u_0=\max(4\eta,E_g)$ to $u_1=\max(16,P)$. The lowest frequency resolves the low-energy response. Log spacing covers the plasma scale economically. |
| Off-axis trial line | Start at height $h_0=\max(2.6,4\eta)$. Around each requested band's input energy use offsets through $\pm5$ eV on the self-energy energy step. Count positive crossings in 0.01 eV bins. Place sites at equal quantiles of the square root of their $\eta$-Lorentzian-smoothed density above $h_0$. The first abscissa is at least $h_0$ and one first spacing. Empty histograms use uniform density. |
| Extent and trial count | Extend the ordinary line if it misses a live transfer. Reciprocal screening tests $I$. Signed screening covers the explicit self-energy grid and the requested levels with the ordinary 2 eV self-energy pad. For design reach $R$ the trial count is $\lceil[R-h_0]_+\log(4/\epsilon_z)/(\pi h_0)\rceil$, clamped between $18-m$ and $40-m-n_{\rm held}$. The strip estimate sets the size of the trial frequency grid. |
| Compact line | Keep both ends. Add the omitted trial site with the largest Hermite factor below. The nominal count is $\min(\lceil fn_{\rm trial}\rceil,\lceil7n_0/8\rceil)$, with $n_0$ the unextended count. Use $f=3/4$, or $7/8$ when the trial line reaches its cap. Continue until the factor is at most $10^{-3}$ at every omitted trial site. On a capped compact line the actual height is $\sqrt{h_0^2+(x/48)^2}$. Short lines and the full reciprocal slab line use $h_0$. |
| Held samples | Measure $W_c$ and its slope at the adjacent line midpoints nearest 25% and 65% of the interval, and at the geometric means of the first and last imaginary pairs. Repeated coordinates count once. These points assess the fit and, where applicable, test transpose symmetry. They are excluded from the interpolation pencil. An explicit `sigma_w_support_sites_ev` replaces the two automatic lists and can specify a fixed height. |

**The frequency bound.** For a positive spectral measure on the real axis, consider approximating $1/(z-t)$ from its values and slopes at $z_j$. Define $B(z)=\prod_j[(z-z_j)/(z-\bar z_j)]^2$. The combination $[1-B(z)/B(t)]/(z-t)$ uses just those sampled kernels and their derivatives. Its pointwise relative error is $|B(z)|$ because $|B(t)|=1$ for real $t$. On the flat trial line this becomes

$$
|B(x+ih_0)|=\prod_j\frac{(x-x_j)^2}{(x-x_j)^2+4h_0^2}.
$$

At the adopted curvature, each factor on the flat line bounds its curved counterpart from above. For complete matrix samples of a positive branch with total mass of spectral norm at most $M$, a linear predictor exists with error at most $M|B(z)|/\operatorname{Im}z$. Two such models with identical full samples differ by at most twice that bound.

To demand $|B|\le\epsilon$ *everywhere* on an interval of width $\Delta$ at height $\eta$, a necessary condition is $2\pi\sum_j m_j\min(h_j,\eta)\ge\Delta\log(1/\epsilon)$. Here $m_j=2$ for a value and slope. This follows by integrating minus the logarithm of each factor along the whole real line. The production test evaluates the product **on the trial line**. Spatial truncation, extrapolation to $x+i\eta$, and band mixing also affect the quasiparticle error. At both $\eta=0.25$ and $0.05$ eV the base height is 2.6 eV. In a gapless metal the first imaginary sample moves from $1.00i$ to $0.20i$ eV. [Frequency resolver][recipe] · [Hermite construction and curvature bound][compact]

## 3. From Green-function times to a first pole model

1. **Build the response.** At the actual complex frequencies in each packet, fit the two causal kernels $(d\mp z)^{-1}$ and their $s=z^2$ derivatives by weighted exponentials on the active transition interval. One time node costs one occupied/empty Green pair and a convolution over $k$ that supplies all $q$. Frequency-dependent weights turn that same result into contributions to the values and slopes at every site in the packet. This is where fitting the actual sites saves Green evaluations. The scalar time-rule target is $10^{-8}$ with the occupation envelope included. The bank records each packet, its node visits, and whether the scalar error was sampled or bounded analytically. With $V=v^{1/2}$ and $D_z=(I-V\chi_0(z)V)^{-1}$, compute $W_c=V(D_z-I)V$ and $\partial_s W_c=VD_z(V\,\partial_s\chi_0\,V)D_zV$. In the implementation the slope is a product $W(\partial_s\chi_0)W$ using the already computed $W=W_c+v$. [Bank and memory layouts][bank] · [Rule execution][rules]
2. **Choose spatial directions.** The scalar RPA driver solves for a full centroid matrix at each measured frequency. A tangential sample retains its action on selected input charge patterns. At a line node take the right singular vectors of $W_c$ above $10^{-3}$ of its leading singular value, with nominal width $\lceil n/16\rceil$. On the imaginary axis use leading eigenvectors of $-\operatorname{Herm}W_c(iu)$ up to nominal $\lceil n/4\rceil$, and at infinity leading eigenvectors of $M_1$ up to nominal $\lceil n/8\rceil$. Group ties within relative $10^{-6}$ and exclude numerical null directions. At a complex reciprocal support the reflected directions are $W_cQ_a$. Their actions follow from $F(\bar s)=F(s)^\dagger$, so one matrix measurement constrains both sides. The high-frequency convention is $W_c(z)=\sum_{\ell\ge0}2M_\ell/z^{\ell+1}$. The exact finite-basis band sums supply $M_1,M_3$ in the reciprocal case and $M_0$ through $M_3$ in the signed case. These moments constrain the strength and energy of the high-frequency response even when few samples reach it. [Direction selection][directions] · [Moment definitions][moments]
3. **Assemble the Hermite pencil.** For reciprocal screening write $F(s)=C(sI-S)^{-1}C^\dagger$ with $S$ Hermitian positive. At node $s_a$ with directions $Q_a$, let $X_a=(s_a I-S)^{-1}C^\dagger Q_a$ and $Y_a=F(s_a)Q_a$. Only the measured actions are needed. The resolvent identity gives

$$
G_{ab}=X_a^\dagger X_b=\frac{Y_a^\dagger Q_b-Q_a^\dagger Y_b}{s_b-\bar s_a},
\qquad H_{ab}=s_bG_{ab}-Y_a^\dagger Q_b.
$$

   Coincident arguments use $-Q_a^\dagger F'(\bar s_a)Q_b$. Infinity rows insert the moments. After weighting the columns and whitening the retained Gram to $Z^\dagger GZ=I$, diagonalize $Z^\dagger HZ=U\Lambda U^\dagger$. The first fit has $\Omega_j=\sqrt{\Lambda_j}$ and columns $b=YZU$, with the corresponding infinity output included in $Y$. The full interpolation space matches $F(s_a)Q_a$ and the slope between the corresponding left and right directions at $s_a$. Discarding Gram directions and subsequently merging tail poles both relax those interpolation conditions. [Hermite and infinity blocks][pencil]

**Which directions get priority in this first fit?** For reciprocal bulk, an instantaneous charge $CX$ can cancel between states with different excitation energies. At a sampled complex $s_a$, the unitary phase $U_a=(S-s_a I)(S-\bar s_a I)^{-1}$ distinguishes them. If $\Pi_a$ projects onto the measured input charges, measure $Z_a=(I-\Pi_a)CX+\Pi_a C U_a X$. For each tangent multiplet $J$ of size $d_J$, use $c_J^2=d_J/\operatorname{tr}G_{JJ}$ and $p_J=\operatorname{mean}_a\Vert Z_{a,J}\Vert_F^2/\operatorname{tr}G_{JJ}$. Scale its columns by $c_J\sqrt{p_J}$ with a common normalization. The leading Gram directions minimize the weighted squared projection error of these sampled states. The phase strengths come from contractions of the existing $G,H$. In particular, an exactly cancelling charge acquires a finite weight when its two excitation energies respond differently at a measured frequency. The reciprocal slab uses the ordinary equilibrated pencil. [Charge weighting][charge]

The first reciprocal fit (the *parent*) keeps scaled Gram eigenvalues above $10^{-8}\lambda_{\max}$, subject to a cap of $\lceil3n/4\rceil$ on a short bulk line, $15n/16$ rounded up to even and capped at $n$ on a wide bulk line, or $n$ on a slab. The cut bounds the condition number of this retained Gram by $10^8$. The validity check also estimates roundoff in assembling divided differences. For a scaled Gram of side $R$, float64 unit roundoff $u$, and uncancelled entry magnitudes $S_{ab}$ after scaling, its absolute rounding allowance is $\gamma_n\Vert S\Vert_F+Ru\lambda_{\max}$, with $\gamma_n=nu/(1-nu)$. The gate takes the larger of that and $10^{-7}\lambda_{\max}$. Error already present in the sampled $W$ or its slopes is a separate source. [Gram conditioning][roundoff]

**Signed parent.** With $J=\operatorname{diag}(I,-I)$ and RPA energy metric $\mathcal M$, write $W_c=C(zJ-\mathcal M)^{-1}C^\dagger$. The same divided differences now use $z$, $\partial_z W=2z\,\partial_s W$, $\mathcal G=X^\dagger JX$ and $\mathcal H=X^\dagger\mathcal M X$. Pair the states at $z,-z$, retaining a common span in the paired columns $v=[X(z)-X(-z)]/(2z)$ and $w=[X(z)+X(-z)]/2$. Cut the positive $v$ metric at relative $10^{-7}$. Weight each multiplet by its outgoing charge and a low-energy resolvent estimate at a fixed **2 eV** scale. The estimate uses $H_{vv}+H_{ww}/(2\,\mathrm{eV})^2$ and the span at the lowest positive imaginary support for a variational lower bound on the filtered state's strength. Scale both halves together. Whiten $\mathcal H$ on the retained span, so $Y^\dagger\mathcal H Y=I$. If $Y^\dagger\mathcal GY u_j=\mu_j u_j$, the signed frequency is $1/\mu_j$ and its output is $c_j=CXYu_j$. A positive mode stores $b_j=\sqrt{2}\,c_j/\mu_j$. The positive parent budget is $2n$. [Paired pencil and moments][signed-pencil] · [Signed weighting][incident]

## 4. Compress the tail without measuring another frequency

At each $q$ keep the fitted poles through $L+2\eta$ at their original energies and with their original factors. The $2\eta$ buffer is a calibrated design choice. For the remaining poles write $A=[a_1,\ldots,a_F]$, $D=\operatorname{diag}(\Omega_j-L)>0$, and $g_j(x)=(x-\Omega_j+i\eta)^{-1}$. Two positive matrices in **pole-index space** answer different physical questions.

$$
\begin{aligned}
O_{ij} &= \frac{a_i^\dagger a_j}{\Omega_i+\Omega_j-2L},\\
E_{ij} &= (a_i^\dagger a_j)\sum_{T\in\{T_+,T_-\},\,T>L}
\int_L^T \frac{\eta^2}{(x-L)^2+\eta^2}\,
          \operatorname{Re}\!\big[g_i(x)\overline{g_j(x)}\big]\,dx .
\end{aligned}
$$

$O=\int_0^\infty e^{-Dt}A^\dagger A e^{-Dt}\,dt$ measures the strength and spatial overlap of the decays seen below the tail. $E$ measures how much charge response survives at resonant transfers of bands outside the requested window. Its weight is one at $L$ and falls on the broadening scale. Averaging retarded and advanced scalar products yields the real kernel while retaining the complex spatial overlaps $a_i^\dagger a_j$. For $g_L(x)=(x-L+i\eta)^{-1}$, the identity $g_i-g_L=(\Omega_i-L)g_i g_L$ reduces the weighted integral to unweighted products of two resolvents. Their integrals are endpoint logarithms. One spatial product $A^\dagger A$ supplies both covariances. [Reciprocal tail algebra][tail]

**Reciprocal width.** Normalize each nonempty covariance by its trace and diagonalize their equal-weight sum. Use $O$ alone for an empty exterior interval. Choose the smallest complete leading eigenspace $P_r$ for which $\operatorname{tr}[(I-P_r)O]\le10^{-3}\operatorname{tr}O$ and likewise for $E$ when present. This is the minimum width **in this eigenvector ordering** satisfying both inequalities. The leading eigenspace is also optimal for the average normalized trace at fixed rank. Add the copied poles. At a self-inverse $q$ with a measured real charge gauge, real and imaginary parts of a factor can supply the transpose-averaged residue at the same energy. A shorter original parent passing the held transpose check is eligible at zero change to that parent. Take the maximum required width over momenta, fill to complete multiplets and zero-pad to one file shape. A required width above $n$ raises an error. The first pass determines the required width at each momentum. The second constructs and writes the model at the common width. [Width selection][constructor]

**Signed width.** A parent already within $\lfloor3n/2\rfloor$ can pass through. Otherwise keep the low poles and the largest whole eigenspaces of $O$ that together fit in $n$ columns. In their orthogonal complement retain up to $\lfloor n/2\rfloor$ more directions from the exterior covariance. This branch uses a *uniform* exterior integral over the two intervals, averaging retarded and advanced kernels. Its overall scalar normalization is immaterial for this eigenspace. The signed recipe uses fixed budgets. The 99.9% two-trace stopping rule above belongs to the reciprocal path. For a projected parent the low poles must fit the first allocation. [Signed tail algebra][ordered-tail]

**Return to real poles.** In either branch let $U_r$ contain the selected orthonormal far directions. Diagonalize $U_r^\dagger\operatorname{diag}(\Omega)U_r=V_r\widehat\Omega V_r^\dagger$ and set $\widehat A=AU_rV_r$, $\widehat b_j=\sqrt{2\widehat\Omega_j}\,\widehat a_j$. This Ritz projection preserves positivity of the far energies and residues. On the signed branch the negative side is reconstructed from the positive model at physical $-q$. The delivered pair is checked together. [Signed delivery][delivery]

## 5. What the bounds establish

**Reciprocal far tail.** For $\operatorname{Re}z\le L$, let $F_{\rm far}(z)=A(zI-\operatorname{diag}\Omega)^{-1}A^\dagger$ denote the *positive branch of the fitted parent*. For a compressed model the implementation reports the bound

$$
\Vert F_{\rm far}(z)-\widehat F_{\rm far}(z)\Vert_2
\le 2\operatorname{tr}(AD^{-1}A^\dagger)
=2\sum_j\frac{\Vert a_j\Vert_2^2}{\Omega_j-L}.
$$

Each resolvent is bounded by its static mass at the separation point. For the reduced resolvent use $U_r(U_r^\dagger D U_r)^{-1}U_r^\dagger\preceq D^{-1}$. The bound can be loose even for an excellent fit. In the earlier $O$-only construction the shifted stable system has dynamics $-D$, inputs $A^\dagger$ and outputs $A$. Its controllability and observability Grams both equal $O$. Balanced truncation then gives the sharper $2\sum_{j>r}\lambda_j(O)$. That proof requires the balanced eigenbasis. The joint $O,E$ fit reports the static bound. In a reciprocal receipt, held-response, moment and passivity diagnostics refer to the first fit when it was subsequently compressed. The tail bound and the reciprocity check apply to the delivered model. The trace tolerances measure charge projection. The meV error also includes the first fit and mixing throughout the quasiparticle Hamiltonian.

**Signed spectral ceiling.** Write the first two coefficients of the *bare*, Coulomb-whitened susceptibility as $X_0/z+X_1/z^2$. Let $D_{\rm band}$ be the full screening-band energy span, $a=\min(\Vert X_0\Vert_F,\Vert X_0\Vert_\infty)$ and $b$ the same norm bound for $X_1$. Passivity means occupation is nonincreasing with energy. For $x>D_{\rm band}$ the maximal eigenvalue of either whitened susceptibility at $\pm x$ is at most $a/x+b/[x(x-D_{\rm band})]$. Once this is below one the Dyson denominator is invertible. Thus every physical pole of this finite RPA problem lies below or at

$$
\Omega_{\max}^{\rm bound}=
\frac{D_{\rm band}+a+\sqrt{(D_{\rm band}-a)^2+4b}}{2}.
$$

Remove projected positive poles above this ceiling times $1+10^{-8}$ and check both partners. The bound uses two norm measurements of matrices already present in Dyson. Delivered signed moments $M_0$ through $M_3$ are compared with the independent moment bank on the infinity directions and in the full charge basis. The passive imaginary-axis check uses $0\preceq\operatorname{Herm}[-v^{-1/2}W_c(i\eta)v^{-1/2}]\preceq I$ on the Coulomb support. [Support theorem and checks][support]

<details>
<summary>The one-frequency spatial bound used in earlier tail studies</summary>

This bound answers a different design question. Given an exact reciprocal response $F(s)=\sum_j B_j/(s-t_j)$ with $t_j=\Omega_j^2$, $B_j\succeq0$, can one complex sample rank spatial charge directions for the entire far tail? Let $s_0=L^2>0$, suppose the tail begins at $t_j\ge s_0+\delta$, and take $s_*=s_0+i\gamma$ with $\gamma^2=s_0\delta$. Then

$$
M_*=-\frac{\operatorname{Im}_{H}[s_*F(s_*)]}{\gamma}
=\sum_j\frac{t_j B_j}{(t_j-s_0)^2+\gamma^2}\succeq0,
\qquad \operatorname{Im}_{H}X=(X-X^\dagger)/(2i).
$$

The scalar coefficient majorizes $1/[2\sqrt{t_j}|z-\sqrt{t_j}|]$ on the tail for $\operatorname{Re}z\le L$. For the leading $r$ eigenvectors of $M_*$ with projector $P_r$, let $\alpha=\lambda_1(M_*)$ and $\beta=\lambda_{r+1}(M_*)$. Cauchy–Schwarz bounds each mixed block of the positive tail by $\sqrt{\alpha\beta}$ and the omitted block by $\beta$, giving $\Vert F_{\rm far}-P_rF_{\rm far}P_r\Vert_2\le\sqrt{\alpha\beta}+\beta$. This is a **spatial projection** of an exact tail. The released algorithm uses $O,E$ from an already fitted parent and reports the static parent-to-child bound above.

</details>

**From a fit to an energy.** At fixed $G$, the self-energy error is the convolution $iG\,\delta W$ with the same pair-density contractions. For a matched full Hermitian quasiparticle Hamiltonian, Weyl's inequality gives $|\delta E_{nk}|\le\Vert\delta H_k\Vert_2$. Turning a charge trace into a numerical meV guarantee would require bounds on the sampled parent, both convolution branches and the couplings throughout that Hamiltonian. The line-height floor, budget fractions, 2 eV incident weight, $2\eta$ buffer and 99.9% trace retention are calibrated design choices. The **5 meV mean** is established by direct comparison over states selected by their input energies. It is an empirical accuracy target at the tested broadening. An individual level, a linewidth, an optical transition or an exciton has its own error.

## 6. What to count when profiling

| Operation | Quantity that determines the work |
|---|---|
| Acquire $\chi_0$ and solve Dyson | Count actual Green-pair time visits $N_t$ and distinct frequencies $N_z$, including held points. Each time visit pays for band GEMMs and the $k$-space convolution. Each dense Dyson factorization is cubic in the spatial dimension per frequency and computed momentum. |
| Extract the parent poles | The Hermite Gram side is the sum of retained tangent widths, mirrors and moment columns. A dense eigensolve is cubic in that side. Reducing the exported pole count alone leaves this solve in the construction cost. |
| Compress and deliver | For $F$ far parent poles, forming $A^\dagger A$ costs $O(nF^2)$ and the dense tail eigenproblems cost $O(F^3)$. The common output width $K$ gives leading factor storage $16N_q nK$ bytes in complex128, plus pole energies and metadata. Dense synthesis of $W_c(t)$ costs $O(n^2K)$ per time and momentum. The admitted backends can use $q$-local matrices or distributed matrix faces. |

In AgI at 0.25 eV, the ordinary model used 31 frequencies, 92 Green-pair evaluations, a maximum Gram side of 5,632 and 1,398 poles for a mean energy error of 1.20 meV. The released window rule used **26 frequencies (22 fitted, 4 held), 86 evaluations, Gram side 4,752 and 969 poles**. Its mean error was 4.00 meV over 822 states. In a separate all-$q$ test, a frequency-grouped Gram of side 2,098 kept the count at 969 and moved each target quasiparticle energy by at most $1.91\times10^{-6}$ meV. The shipped path uses the dense Gram.

In TlBr at the same 24 frequencies, retaining only the in-window charge trace used 277 poles and gave 9.22 meV. Including the exterior trace used 820 and gave 3.19 meV over 1,050 states. Fe and Ni reached 4.39 and 3.15 meV with maximum positive widths 1,258 and 1,780 on the qualified spatial bases. Coarse 348-centroid Ni gave 12.48 meV. At $\eta=0.05$ eV the ordinary Fe rule reached its 192-node limit at $0.20i$ eV before producing $W$. The broad AgI request from −100 to +50 eV averaged 24.56 meV over the available states. These examples locate the boundaries of the optical-window calibration. [Physical comparisons][validation]

For a one-shot run, inspect `constructor_receipt.json` under `model_header.recipe` for the frequencies, held IDs, branch, parent budget and tail specification. Per-$q$ entries carry the Gram side, parent and delivered counts, and diagnostics with their scope. `bank_receipt.json` records time-node visits. The `K` dataset in `model.h5` gives the active positive factor columns. Repeated physical energies can have several independent residue vectors. [Execution and storage][implementation]

[inputs]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/gw_config.py#L2579
[reads]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/qp_support.py#L138
[rpa]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#2-the-latent-particlehole-pencil-and-passivity
[convolution]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#72-pole-sum-form-and-hole-routing
[recipe]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_recipe.py#L1411
[compact]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#compact-frequency-sampling
[bank]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/architecture/tangential_model.md#2-the-response-bank
[rules]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/response_bank.py#L2484
[moments]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#3-high-frequency-moments
[directions]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_directions.py#L251
[pencil]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#52-the-hermite-pencil
[charge]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_reduction.py#L213
[roundoff]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_reduction.py#L96
[signed-pencil]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#6-the-time-reversal-broken-construction
[incident]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_incident.py
[tail]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_tail.py#L30
[ordered-tail]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_ordered_tail.py
[constructor]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_constructor.py#L633
[delivery]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_ordered_delivery.py
[support]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/src/gw/tangential_ordered_support.py
[validation]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/theory/tangential-w-model.md#optical-quasiparticle-window
[implementation]: https://github.com/jackmcarthur/lorrax/blob/2ad8690ca45d9db550ef3079b0e9aad6fa2cedc7/docs/architecture/tangential_model.md#6-execution
