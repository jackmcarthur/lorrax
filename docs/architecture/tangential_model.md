# The tangential screened interaction: implementation

This page is how `sigma_w_model = tangential` is computed each map: the
response bank that samples $W_c$, the constructor that reduces the samples to
one real-pole model per parent $q$, the store, the Σ consumer, the gate rows and
the byte model. The model, its equations `(W n)` and why it is built this way
are [the tangential theory page](../theory/tangential-w-model.md); deck keys
are in the [input reference](../input_reference.md); rebuilding the model inside
a QSGW loop and retaining its quadrature are
[self-consistency](../self_consistency.md#tangential-w-with-retained-quadrature).

Notation: `q` is a raw parent (one irreducible $q$; `−q` is its own parent when
time reversal is broken); `n` is the packed centroid count
(`meta.mu_basis.n_packed`); `b` is the stored factor (dataset `factor`); faces
are `P(None,'x','y')` on the square X/Y mesh with `P = Px·Py`.

## 0 Where the code is

| stage | owner |
|---|---|
| deck surface (`sigma_w_model`, `sigma_w_accuracy`, `sigma_w_support_sites_ev`, `write_w`/`write_poles`) | `gw.gw_config._resolve_tangential_inputs` |
| recipe, support ladders, gate tables, capacity ledger, receipt | `gw.tangential_recipe` |
| per-map orchestration, bank residence | `gw.tangential_screening` |
| §2 response bank (samples, moments, Coulomb roots) | `gw.response_bank`; rules `minimax.response_group_rules` |
| §3 directions | `gw.tangential_directions` |
| §4 pencils | `gw.tangential_pencil` |
| §4 reduction, paired basis and cut | `gw.tangential_reduction` |
| §4 dedupe and measured model checks | `gw.tangential_gates` |
| constructor chain, route admission | `gw.tangential_constructor` |
| §6 parent rounds | `gw.tangential_local` |
| §6 whole-mesh (face) execution adapters | `gw.tangential_execution` |
| photon CC/TT/CT sectors ([bispinor sectors](bispinor_tangential_w.md)) | `gw.tangential_sectors` |
| §10 byte model | `gw.tangential_capacity` |
| §7 store | `file_io.tangential_store` |
| §8 Σ consumer | `gw.mpa.sigma` |
| §8 Γ head coupled to the current body | `gw.tangential_head` |

## 1 One map

1. **Recipe.** `resolve_tangential_recipe` reads the current census
   (occupations, $\mu$, gap, active charge, cell volume) and places the supports
   (theory §5.1). It fixes `direction_cutoff`, `imaginary_width`
   $=\lceil n/4\rceil$, `infinity_width` $=\lceil n/8\rceil$,
   `line_direction_cap` $=\lceil n/16\rceil$, `pole_budget`
   $=\lceil 1.0\,n\rceil$ (owner ruling 2026-10-22) and
   `bank_rule_tolerance` $10^{-8}$ for `production`;
   `relaxed` uses 8 uniform line sites, 2 imaginary sites, cutoff $10^{-2}$,
   no cap, no budget, and bank tolerance $10^{-7}$. The Σ quadrature reads
   `sigma_quadrature_eps` from the deck as every Σ route does; `relaxed` only
   defaults an omitted key to $5\cdot10^{-4}$.
2. **Bank** (§2): Coulomb roots, samples $W_c,\partial_sW_c$ at the supports
   on the imaginary axis and the held supports, the direction panels of every
   fitted line support (§3), moments $M_1,M_3$ (and $M_0,M_2$ when ordered)
   → `bank.h5`.
3. **Residence.** The bank is written frequency-major and read parent-major. It
   stays on the devices when the payload and one read copy fit half the device
   budget *and* the constructor route is unchanged with it live. Otherwise it
   goes to SlabIO's per-rank streamed tier ([SlabIO](slab_io.md#streamed-tier);
   q-major tiles, so one sample's q span is one contiguous run, and an
   unwritten tile reads as zeros): host memory if the payload fits half the
   host budget, else one file per rank. The tier is released once the
   constructor has committed. The shared scratch file `bank.h5` is used only
   for `write_w` (which re-reads the bank), a distributed `linalg`, and a
   per-rank store the disk or quota refuses at initialization
   (`gw.tangential_screening`). A field created later (line panels, photon
   contact fields) that the disk refuses is held in host memory, with one
   `RuntimeWarning` per bank (`ResidentBankPayload`); a scalar `bank.h5` is unlinked
   once the constructor has committed `model.h5` (kept for `write_w`; the
   photon Σ reads its constant), and the receipt records the bytes and the
   link count. Either way a run holds at most one bank. Its size is
   $N_q\,(2N_\text{dense}+N_\text{moments})\,N_\mu^2\cdot 16$ B plus the line
   panels (§10): 1.26e12 B at Fe 20³ (1062 parents, 1796 centroids, 8 dense
   samples), about 17× the model at $K_\max$ 2400.
4. **Constructor** (§3–§6) → `model.h5`, one parent round at a time. An SC
   map keeps the model on the devices instead (`ResidentSectorModel`, the
   photon sectors' carrier) when the model at its stored column bound and one
   copy fit half the device budget (`tangential_store.admit_resident_model`,
   the sectors' rule); the head, Σ and, on the accepted final map, the
   `W0_qmunu` persist read it there, and the next map's entry or the end of
   the loop releases it. Reads are the file's bytes; Σ and W0 match the file
   route bit for bit where their panel schedule is unchanged (the resident
   stage narrows their budget by the model's bytes). `write_w`, `write_poles`,
   a one-shot (restart member), a refused admission and an SC map whose bank
   is on the file tier write `model.h5`. A rerun of an interrupted SC map
   reuses a committed `model.h5` whose header binds the current identity
   (validated collectively, payload digest included) and rebuilds nothing
   upstream; with no committed model it resumes the constructor from a
   retained file bank, else rebuilds that map. An SC identity binds the source
   WFN's fingerprint (the dipole provenance's), since the SC state labels do
   not name it, so no reuse authenticates on energies alone. A committed
   `model.h5` of another identity, or at a one-shot label, still refuses. A photon
   map's published `sectors.json` is reused when it binds the current identity
   (recipe_hash included) and every model and constant it names is a file in
   that directory; sector models that were resident died with the run, so the
   map rebuilds, and the report names every removed file in one WARNING line;
   a manifest of another identity refuses (`GATE tangential_output`).
5. **Σ** (§8) synthesizes $W_c(\tau)$ from the factors.

Every map rebuilds samples, directions, poles and ranks from the current
state; quadrature rules, support geometry and the direct-stream executable
shapes are retained across SC maps, so QSGW reaches a zero-recompile steady
state (`real = 0`) from map 2 onward when band/node capacities stay inside
the map-0 buckets. No χ bank, W bank or streamed store survives its map.

## 2 The response bank

**Coulomb roots & `VSource`.** Bare Coulomb access wraps any residency tier
(GPU-resident, `QHostSpill`, `QDiskSpill`, or `DiskVStaticSource`) behind
`gw.v_source.VSource` (with dynamic traced `q0` preventing compile storms past
`nq > 16`). Roots `H[q,μ_X,ν_Y]` are solved once for irreducible parents
(batched or 1-$q$ when host/disk-backed) and shared across bank, moment, and
constructor calls.

**Shared-node rule & 2D sub-tile `χ₀`.** All samples (imaginary axis by $\operatorname{Im}z$, then
the line by $\operatorname{Re}z$) get one set of complex times $t$ from
`minimax.response_group_rules`, fitted on every sample at once. Every node is
**one Green-pair evaluation** $A(t)$ that serves every member's value and
$\partial_s$ derivative in both orientations:

$$
\frac1{d-z}\simeq\sum_j c^F_j e^{-(d-r)t_j},\qquad
\frac1{d+z}\simeq\sum_j c^B_j e^{-(d-r)\bar t_j},\qquad
\frac{\partial}{\partial s}\frac1{d\mp z}=\pm\frac1{2z(d\mp z)^2}.
\tag{SP 1}
$$

The forward product is $A(t)=G_u(t)\,\overline{G_f(\bar t)}$; the reverse is
$\overline{A(\bar t)}$ — the same damping with the orbital product reversed, not
$\overline{A(t)}$. On a raw-parent plan the charge stream forms $A(t)$ with
mathdx mode 11 from the two parent Greens, metals included
([fractional χ₀ response face](fractional_chi0_response_face.md)), and
`integrate_response_group` shares Class I's **2D $(\mu_b, \nu_c)$ sub-tile
`"axis"`** driver (`run_chi_subtile_2d_axis` over `1× psi_parent`, falling back
to `"face"` SUMMA only on indivisible orbits or CPU).
The nodes come from a stacked Hankel shift pencil; a sample set
whose shared fit fails takes the closed-form imaginary-axis set when it fits the
pencil's capacity, else is split in halves down to single samples, and one whose
pencil is wider than both halves' is split without a try. The rule never
depends on the memory budget: the evaluation runs in groups of at most the group
size, and each group streams its rule's whole node set for its own members. The
group-size bound is the largest whose donated carry `[2·members, q, μ_X, ν_Y]` and
compiled stream temporaries fit the map ledger and the device room. After the
fitted rule partitions the samples, every tier uses one uniform carry sized to
the largest actual group. When the samples do not fit one group, the stream runs
once with every sample and writes to SlabIO's per-rank tier
([memory model](memory-model.md#streamed-chi-bank)); groups remain only when the
disk refuses the bank or on the full-k Green route. Dense supports are consumed
before fitted line panels, and the chosen executable is checked before dispatch
([memory model](memory-model.md#the-compiled-check)).

**Where the pencils are computed.** Each proposal geometry's shift pencil
depends on geometry only and runs on the rank's GPU
(`gw.response_pencil.DEVICE_PENCILS`, matching `minimax.host_pencils`):
- QR uses `distrib_la.batched_chol_qr2` (two-pass CholQR2 with Householder
  fallback, $\lVert Q^\dagger Q - I\rVert \le 10^{-13}$); SVD uses Hermitian
  dilation via `distrib_la.eigh_local`; projected shift uses GEMMs.
- Next geometry dispatches ahead of reading `(s, shift)` ($\le 192 + 192^2$
  complex); all decisions stay in `minimax` on host.
- Shapes are exact (zero-padded buckets caused ROCm non-finite pencils); ranks
  precompile each round's shapes uniformly via `DevicePencils.prepare`
  (`compile_ahead`).
- Because dilation resolves small singular values to $\approx 8\varepsilon\sigma_1$
  (`DevicePencils.sigma_error`), acceptance requires
  $\texttt{sigma\_error}\cdot\sigma_1 \le 10^{-3}\,\sigma_n$; otherwise
  `minimax` re-evaluates that geometry with `host_pencils` so the rule matches
  host LAPACK.

**Domain and occupations.** The transition interval spans every nonzero
occupied/empty weight pair on the one branch support
(`gw.efermi.band_in_occupation_window`, $|w|\ge 10^{-5}$; samples only),
including negative transition energies and signed metallic weights; the exact
moments keep every weight. The occupation envelope
$|f_nu_m|\le A_fA_u\min(1,e^{\beta(E_m-E_n)})$, with $A=\max(1,\max|\cdot|)$ and
$\beta$ the minimum one-sided log slope of $|f|$ above $\mu$ and $|u|$ below,
bounds the fit: the tolerance is divided by $A_fA_u$ and nodes satisfy
$0\le\operatorname{Re}t\le\beta$. For $\beta>0$ the scalar reference is 0 and the
Green references are $\mu$; $\beta=0$ keeps the uniform fit with reference at the
interval bottom. No Fermi–Dirac form is assumed. In an SC session the interval
is padded by 4 eV (2 eV per one-particle endpoint) and a rule is reused while
the current interval, $\beta$ and amplitude stay inside the certified ones.

**Orientation.** Σ's $G_{k-q}W_q$ contraction needs

$$ \mathcal F_q[f](\mu,\nu) = \sum_R f(r_\mu,\, r_\nu + R)\, e^{i q\cdot R}, \qquad W_q = \mathcal F_q[W] . \tag{SP 2} $$

The TRS stream builds $\overline{G(w,t)}=G(\bar w,\bar t)^{\mathsf T}$ and
returns $\mathcal F_q[\chi^{\mathsf T}]$, equal to $\mathcal F_q[\chi]$ under
time reversal. An ordered bank (`ordered=True` in `response_bank.response_stream`)
builds $G(\bar w,\bar t)$ and gathers rows at $-q$, which is
$\mathcal F_q[\chi]$; the transposed orientation on a TR-broken deck would hand
each Green branch the other branch's residues,
$\Sigma[W^{\rm even}]-\Sigma^{\rm odd}$.

**Minus-q partner.** The ordered pencil's state $X(-z)$ acts with
$W_q(-\bar z)=\overline{W_{-q}(z)}$ on the directions of $X(z)$, and it must be
the same operator as $W_q(z)$. On an imaginary node $-\bar z=z$, so the sample
is its own partner. At each fitted line support off the imaginary axis the
producer solves it beside $W_q(z)$: the stream's output rows are the union of
the parent rows and their $-q$ rows in one panel, and the partner is formed
from the conjugated $-q$ rows with the **original parent's $V$** (and contact).
Where the plan holds a spatial inversion row that `SymMaps.active_symmetry_rows`
authorizes as unitary, with a complete centroid map, $\chi_{-q}$ comes from
that row and the $-q$ rows are not streamed (`response_bank._unitary_inversion`).
Where QE types inversion only with time reversal (a PT-symmetric
antiferromagnet), inversion alone is no symmetry and the $-q$ rows are
streamed. It is consumed by the line selection (§3) and never stored (rebuilding
from the $-q$ parent via symmetry tables loses $\sim 10^{-6}$ covariance that
the ordered Gram amplifies). Under broken TRS, `_MemberPair` is preserved before
`mirror()` so partner slots stay intact.

**Dyson and derivative.** Per sample and bounded $q$ span, $W_c$ is solved from
the roots and $\partial_sW=W(\partial_s\chi)W$ is formed from the committed $W$,
without a second solve. One collective writer transaction serves a group; the
per-field write masks let a value commit before its derivative, and a restart
skips committed fields. Charge stores $W-V$; photon stores $W-W_\infty$ with
the constant separate.

**Moments.** `exact_bare_moments` forms the band-sum coefficients from the
binomial expansions of $(E_u - E_f)^p$ ($p = 1, 3$ for even $A_0, A_1$, and
$p = 0, 2$ for odd $O_0, O_1$ on an ordered bank — 6 even or 10 ordered
correlations assembled from just 8 unique energy-weighted Green factors
$G^{(a)}_{\rm occ}$, $G^{(b)}_{\rm unocc}$ for $a, b \in \{0, 1, 2, 3\}$), and
`streamed_moment_totals` reuses the already-compiled direct-stream executable
(`node_poly=True`) when all parents fit in one device carry.
`response_algebra.moments` then applies (W 12): $M_1=C_2/2$, $M_3=C_4/2$, and
for an ordered bank $M_0,M_2$. The Coulomb prefactor and orthonormal FFT
together scale them by $1/N_k$.

**Cost.** Green-pair evaluations $\approx\sum_{\rm passes}(\text{rule nodes})$, each
one flat-k FFT convolution producing all members; Dyson is one batched solve per
sample and parent span.

## 3 Directions

`gw.tangential_directions` selects $Q_a$ per fitted support through
`distrib_la` (theory §5.1): right singular vectors of the line sample above
`direction_cutoff` (at most `line_direction_cap`, whole multiplets within
$10^{-6}$), leading eigenvectors of $-\operatorname{Herm}W_c(iu)$ to
`imaginary_width`, and of $M_1$ to `infinity_width`, with the rank floor at
$n\epsilon_{64}$. For large batch-layout stacks ($n \ge$ `_SUBSPACE_EIGH_MIN_N`
`= 4096`) whose leading cap is small relative to $n$, direction selection uses
`distrib_la.batched_gram_right_svd` / `distrib_la.batched_hermitian_subspace_eigh`
(backed by `batched_chol_qr2`) instead of a full $n\times n$ dense `eigh`;
below `4096` the dense `eigh` stays faster and is kept directly. Each state is
`(node, Q, O = W Q, D = W' Q)`. Direction ranks sit on the padded-extent ladder
(`runtime.padding.ladder_extent`) so selection and round programs repeat across
rounds and maps.

**Line supports are selected by the producer.** A fitted line support with
$\operatorname{Re}z\ne0$ reads nothing but its own sample: $Q$ is cut from the
singular spectrum of $W_q(z_a)$ alone (the multiplet closure included), and
every state the pencil takes from it acts on $Q$ or on $O=WQ$ of the same
sample,

$$
\begin{aligned}
&X(z):\ (Q,\ WQ,\ W'Q), &&X(\bar z):\ (O,\ W^\dagger O,\ W'^\dagger O),\\
&X(-z):\ (Q,\ W_m^\dagger Q,\ W_m'^\dagger Q), &&X(-\bar z):\ (O,\ W_mO,\ W_m'O),
\end{aligned}
\qquad W_m=W_q(-\bar z),
\tag{SP 7}
$$

(the mirrors on an ordered bank; derivatives in $z$ ordered, in $s$ TRS), and on
a photon bank the other family's rows of the same products, which are the
CT/TC actions. The Gram cut, the pole budget, the round extent and the CT
joint span act only on these panels. So the producer selects while
$W_q(z_a)$, $\partial_sW_q$ and $W_m$ are in hand (`LineSelection`, whole
parents per rank when their blocks and the $n\times n$ eigensystem fit, else the
face) and the bank stores the panels (§7). A probed ladder bank
(`screening_diagrams = w_bse`, see
[Direct tangential line-panel probing](bse.md#direct-tangential-line-panel-probing))
supplies those same line panels directly without materializing dense
$W_q(z_a)$ matrices, recording a per-parent `conjugate_direction`
(`"conj_q"` at TRIM $q$, `"output"` at non-TRIM $q$) via `conj_q_mask` so
`line_panel_states` applies the matching conjugate port. The constructor reads them
(`line_panel_states`) and selects the supports on the imaginary axis from their
dense samples per round. On the local route both sides run the same one-parent
eigensolve of $W^\dagger W$ on the same equations, so $Q$ and every count are the ones
the constructor would select, to round-off; the action GEMMs run at a different panel width
and agree to round-off.

## 4 Pencils and reduction

`gw.tangential_pencil` assembles (W 18)–(W 19) for a TRS bank and
(W 25)–(W 26) for an ordered bank, from `Q`, `O`, `D` and the moments only;
blocks come out `P(None,'x','y')` on either route.
`gw.tangential_reduction` applies
(W 20): diagonal equilibration, keep cut `normalized_gram_keep` and the pole
budget (the largest `pole_budget` directions, less an edge member tied to its
neighbour below the cut within `multiplet_relative_tolerance` or the eigh's
$R u \gamma_{\max}$, so a degenerate multiplet is never split), the coupled
Newton–Schulz inverse root (iteration count fixed from the initial
infinity-norm bound, never from an on-device residual), and one Hermitian
`eigh`. The ordered route applies the paired basis (W 28), the cut on the
$v$-block with keep $10^{-7}$, a second relative cut on the restricted pencil,
and the signed model (W 27); poles with $|\mu|\le$ keep$\cdot\max|\mu|$ are at
infinity and their output weight is reported (`infinite_weight_ok`). Dedupe
(W 29) is `gw.tangential_gates`.

## 5 Photon sectors

`bispinor_gw = full_tangential` builds CC, TT and CT models from one photon
bank. Their model, carrier, route, staged construction, store and Σ consumer
are [tangential W for bispinor sectors](bispinor_tangential_w.md).

## 6 Execution

**Route.** `constructor_route` admits one route before the first bank read.
The face batch search first tests the existing resident-only selection
quote. If that already exceeds room, it skips the native workspace query
and its otherwise unused compiled eigh stack. Every potentially fitting
width, and the final one-parent fallback, keeps the full original price;
the selected batch and executable admission are unchanged.
**Local parent rounds** — one whole parent per rank, batch layout
`P(('x','y'), ...)` — whenever the complete selection stack and the
conservative reduction pencil (`constructor_side_upper_bound`) fit the
device, whatever `linalg` names: `gw.tangential_local.round_program` packs each parent's
panels to the round extent (`round_tables`; ordered originals and mirrors as two
halves of one extent), assembles and reduces its pencil with local dense kernels
and sorts its poles; synthetic slots are skipped. Otherwise the **face route**
runs a parent batch on the complete mesh with `distrib_la` GEMM/`eigh`, both
matrix axes distributed and only spectra and masks replicated. An ordered
face reduction solves its kept span on `face_ritz_carrier` (the pole budget
with its per-rank tile on the extent ladder; the whole side on the `relaxed`
tier, which has no budget), as a local round does on its
Ritz carrier: the Schur and final eighs run at the carrier and twice it
(CrI3 24×24 on 4×4: 6144 and 12288 instead of 9152 and 18304). Its eigh stacks
(infinity, directions, partners, passivity, the Gram reduction, CT and the
Cauchy check) go to `distrib_la` with the room beside the admitted batch
(`face_eigh_room` of the selection admission row; a scalar reduction round
and a face model check beside its own whole-chain program, which is also its
retry); the service runs a stack one or more whole matrices per rank when its
shape price fits that room, else on the whole mesh
([eigh stacks](../services/distrib_la/api.md#eigh-stack)). The route is fixed
before any read and the report line `Tangential constructor:` names it and
its prices. A face program holds its eighs' first attempts; a failed check
reruns that round's whole-chain program on the whole mesh
(`distrib_la.checked_program`).

**Sectors.** The bispinor sectors take their own route, decided once per map
from the recipe shapes ([bispinor sectors §4–5](bispinor_tangential_w.md#sector-route)).

**Face products.** Every face GEMM of the constructor is `distrib_la.panel_matmul`
on the square mesh, every parent of
a program in one exchange per panel, transposed operands by one
grid-transpose exchange; face programs compile with XLA's latency-hiding
scheduler (`FACE_COMPILER_OPTIONS`).

**Reindexing.** Matrix selection, factor sorting and unequal CT block assembly
use `common.staged_reshard`: exchange to slabs split over all ranks, select or
concatenate locally, exchange back to the face. Constraining the result of a
global take or concatenate is not enough: GSPMD can gather a large operand onto
one mesh axis.

**Checks and output.** The model checks (passivity, held $W$ and
$\partial_sW$, moments) run on the same layout (`round_checks`); receipts
report each parent at its own extent, dropping round padding from the Gram
spectrum (`own_extent_receipts`). The store receives one write of every parent
in canonical order (`canonical_factors`).

**Strong-scaling limit.** Local rounds hold a whole parent's $[R,R]$ pencil
per rank, so the per-rank peak does not fall with $P$; the face route is the
path past that point (CrI3 24×24, $n = 3328$: the local pencil needs 64 GB per
rank, so 40 GB cards take the face route at any $P$).

**Infinity directions** come from the Hermitian part of the exact $M_1$
(`tangential_directions.infinity_directions`), as the imaginary supports read
$-\mathrm{Herm}\,W$: the Dyson chain forming $M_1$ from bare moments
Hermitian to $4\times10^{-16}$ leaves an anti-Hermitian part up to
$1.0\times10^{-12}$ of $\max|M_1|$ at $n = 3328$, at the checked eigh's
$10^{-12}$. The bare moments are checked where they are produced
(`GATE response_moment_hermiticity`).

## 7 Store schema

`model.h5` (`lorrax.tangential.v1`) and `bank.h5`
(`lorrax.tangential-bank.v3`) share one authenticated header
(`file_io.tangential_store`); bulk payloads cross SlabIO only.

| field | meaning |
|---|---|
| `identity` | current-map hamiltonian, energies, occupations, wavefunctions, centroids |
| `recipe`, `recipe_hash` | the resolved recipe (support override and sector treatment fold into the hash); restart and SC maps refuse a stale one |
| `representation` | model: `scalar-trs-even-s` (W 14) or `scalar-ordered-ph` (W 16); ordered bank: `charge-ordered-z` |
| `n_q_irr`, `q_irr_full_idx`, `qirr`, `operations` | raw parents and the authorized symmetry rows |
| `n_mu_logical`, `nspinor`, `centroid_digest` | basis identity; the operator is the spin-traced $\mu\times\mu$ charge response for `nspinor` 1, 2 and the four-component kinetic-balance carrier |
| model: `factor [q, μ, components, Kmax]` complex128, `poles2_ry2 [q, Kmax]` float64, `K [q]` int64 | (W 14) per parent, units Ry$^{3/2}$ and Ry²; inactive columns have $b=0$, $\Lambda=1$ Ry² |
| bank: `Wc`, `dWc_ds [q, a, μ, μ]` at the dense samples (every id outside the line span $[p_0,p_1)$, rows $a$ skipping it); `M1`, `M3` (+ `M0`, `M2` when ordered); `constant` for photon | dense samples and moments of §2 |
| bank: `line_<family>_<sid> [q, 1+2S, rows, r]`, photon `…_cross [q, 2S, other rows, r]`; header `line_panels` (span, rows, widths, counts, optional `conjugate_direction` / `conj_q_mask`), optional `held_samples_omitted`, mask `line_written [q, p₁−p₀]` | one line support's $Q$, then output and action per state of (SP 7), $S=2$ TRS, 4 ordered; `charge` rows in the canonical carrier, photon `C`/`T` rows in the packed sector order; $r$ is the carrier of the sample's widest count; `conjugate_direction` / `conj_q_mask` selects TRIM `"conj_q"` vs non-TRIM `"output"` conjugate ports on probed ladder banks, and `held_samples_omitted` marks banks whose redundant held-out solves were skipped |

A bank of a retired schema (v1, v2: dense line samples) is refused by name, and
constructor resume then rebuilds it. `write_poles = true` exports $(b,\Lambda)$.
A run with `write_restart_tensors = true` persists `W0_qmunu` $=V+W_c(0)$
for BSE: `gw.mpa.sigma.tangential_static_wc` runs the §8 synthesis with the
$\omega=0$ coefficient $-1/(2\Lambda)$ and adds the hole branch
$W_+(-q,0)^{\mathsf T}$ (ordered) or $W_+$ (TRS), i.e. $-b\Lambda^{-1}b^\dagger$
on a TRS store. A one-shot stores the resolver's $\omega=0$ head; a
self-consistent run evaluates the accepted final map's model once, after the
loop, from the devices (step 4) or that map's retained scratch generation, and
stores the map's iteration head at $\omega=0$. The four-current route stores
its CC sector's $V+W_{c,CC}(0)$ ([bispinor sectors §6](bispinor_tangential_w.md#sector-store)).
Both evaluators run at
the q parents of the run's V wedge, and the restart stores those parents with
their unfold tables: no full-q W is formed for the file, and BSE unfolds on
load ([BSE](bse.md)). Plain-MPA and metal restarts carry no `W0_qmunu`
([BSE](bse.md) says what a BSE on them does).

A one-shot Σ sweep keeps its checkpoint, `file_io.sigma_checkpoint`: on
shell the pair and slots (`tmp/sigma_checkpoint_oneshot_on_shell.h5`), under
`sigma_omega_grid_debug = true` the ω-grid cubes
(`tmp/sigma_checkpoint_oneshot.h5`); a rerun with `restart = true` whose
checkpoint authenticates skips the sweep ([on-shell Σ_c](../theory/sigma-on-shell.md#grid-debug)).

`write_w = true` dumps the bank as stored (line supports as panels) and is a
debug output.

## 8 The Σ consumer

Σ contracts $G$ with $W(\tau)$ synthesized from the factors inside the Σ
window executable (`gw.mpa.sigma._tangential_w_synthesis`, bound to the τ body
by `gw.mpa.sigma.SynthesisTau`, the same pair the photon sectors use):

$$ W_{c,+}(q,\tau) = b\,\mathrm{diag}\big(d_j(\tau)\big)\,b^{\dagger}, \qquad
d_j(\tau) = \frac{e^{-i(\Omega_j - E_{\rm ref})\tau}}{2\Omega_j} . \tag{SP 4} $$

Synthesis uses the Green-function GEMM (`build_G`) at the irreducible parents,
then the little-group realization and fixed-q projection on the parent rows,
producing $(W_p, W_p^{\mathsf T})$ $[n_{q,\rm irr},\mu,\mu]$ with no full-$q$
$W$ formed. On GPU, scalar tangential $\Sigma_c$ runs on Class I's shared
**2D $(\mu_b, \nu_c)$ sub-tile `"axis"`** engine (`SubTile2DGrid` /
`_tangential_subtile_realizer`, `1× psi_parent`, `< 1e-12` parity vs `1×1`),
cutting mode-9/mode-7 load tables per pass via `subtile_stream.window_load`
inside one `lax.scan` ([memory model](memory-model.md#the-green-side-stages));
an endpoint map crossing a mesh shard refuses (`GATE tangential_w_parent_local`).
*(Open large-$N_\mu$ seam: `model.h5:factor` `(b_X, b_Y)` still sits GPU-resident
rather than streaming per `(b, c)` slab from `QHostSpill`/disk; see
[GW/BSE pipeline Gantt](gw_pipeline_gantt.md#open-seams).)* Factors read once
per Σ call take $32\,n_{q,\rm irr}\,\mu\,\bar K/P$ face-sharded
`P(None,'x',None,'y')`, $16\,n_{q,\rm irr}\,\mu\,\bar K(1/P_x+1/P_y)$ on the
replicated-column route, or $16\lceil n_{q,\rm irr}/P\rceil\mu\bar K$ in whole-parent
batch layout (`distrib_la.batch_gram`). Remaining budget sizes parent panels ×
pole-column chunks; over-budget stores warn and run at minimum width. The photon
sectors share the same placement rule
([bispinor sectors §7](bispinor_tangential_w.md#sector-sigma)).

Unchunked distributed-face factors keep the same logical
`[q,mu,component,K]` indices and NamedSharding but are placed pole-major
(`major_to_minor=(3,0,1,2)`) when their resident parent panels are formed.
The scalar and photon consumers share this placement. The original read
faces are then released, so a window does not also retain their format
conversion. Axis, whole-parent and column-chunk placement are unchanged.
The window executable cache includes the concrete physical input format;
abstract placement operands retain their sharding-only signature.
After placement completes, both consumers refresh the ledger's agreed
current room before choosing the window's overlap. The room now includes
the resident factors; a pre-read room must not admit another copy of that
space through the ledger's live-row handback.

**Two τ nodes per loop trip.** On CUDA, scalar Σ pairs two τ nodes per loop
trip with `gw.ppm_accumulators.WINDOW_OVERLAP` (`xla_gpu_enable_latency_hiding_scheduler`,
never enabled on ROCm) whenever the paired executable fits the capacity ledger
(`SynthesisTau.fits`), overlapping one node's synthesis/exchanges with the
other's k-convolutions; otherwise it runs one node per trip. Counter-indexed
reads sit behind R82 optimization barriers with rematerialization disabled.

**Hole routing.** Conduction windows take $W_+(q)$; ordered stores route valence
windows to $W_-(q,\tau) = W_+(-q,\tau)^{\mathsf T}$ (SP 5) via q-negated load
tables (`sector_sigma.hole_tables`) without gathering or transposing $W$ (TRS
stores skip this branch). Little-group projection averages the swapped pair
locally so only one $W_p^{\mathsf T}$ tile exchange remains per τ node. Static
$W(0)$ unfolds only at $V$'s q parents and their $-q$ rows (`_tangential_at_rows`).

**Two-component decks.** $W$ is spin-scalar; $G$ carries the spinor axes and the
τ kernel broadcasts $W_q$ over both (`ppm_tau_kernel` `prep_w`).

**Band brackets.** With `use_band_extrapolation` (on by default) the scalar
consumer splits the Green band sum into the three brackets of
[band extrapolation](../theory/band-extrapolation.md) inside the same window
executable and applies the pooled fit. The sector consumer brackets the CC
class only ([four-current Σ](../theory/band-extrapolation.md#four-current)).

**Γ head** (`gw.tangential_head`). `head_correction = full` evaluates the
current body at Γ one frequency at a time, folds the common head wings
through total $W$ and fits the scalar head with the MPA head owner; its
vertices trace the spinor index and its capacity is $2/(n_{\rm spin}n_{\rm spinor})$
states per band. On an ordered store the body is the signed
$b D_+ b^\dagger - [b D_- b^\dagger]^T$, $D_\pm = 1/(2W(z\mp W))$, at $z$, and the
wings sum every ordered pair, split on a metal as $S$ is
([metal head §5](../theory/metal-q0-head.md#5-limits-of-the-model)). The
four-component charge store (`bare_transverse`) folds the same way: its body,
wing vertices and velocity are spin-traced on the one RKB carrier, with the
capacity counted on the source WFN ([four-current heads](../theory/four-current-head-corrections.md)). Metal head routes are
[self-consistency](../self_consistency.md#metals-direct-drude-head).

## 9 Gates and tests

Every construction receipt row carries version, value, threshold and
PASS/FAIL/WARN/NOT_MEASURED. The TRS table is `shared_real_pole_gates_v1_r3b`;
`shared_real_pole_gates_ordered_v1` replaces the rows marked "ordered"; the
four-component charge store has its own `representation` row
(`shared_real_pole_charge4_v1`).

| gate | certifies | refuses? |
|---|---|---|
| `representation` | TRS: `nspinor` 1/2 and TRS allowed; ordered: TRS broken and an ordered bank | yes |
| `normalized_gram_validity` | equilibrated Gram (or $\mathcal H'_{vv}$) spectrum $\gamma_{\min}/\gamma_{\max}\ge-10^{-7}$ | yes |
| `normalized_gram_keep` | retained rank at the cut ($10^{-8}$; ordered $10^{-7}$, sector spans $10^{-5}$) | diagnostic |
| `retained_subspace_moments` | TRS: projected $M_1,M_3$ identity to $10^{-10}$; ordered: $m_0..m_3$ on the infinity directions | TRS yes; ordered diagnostic |
| `zero_ritz_policy` | $\lambda\le10^{-6}$ Ry² dropped within $10^{-6}$ factor weight; ordered also `infinite_weight_ok` | yes |
| `finite_factors_poles` | finite `b`, positive finite active $\Lambda$, exact inert sentinels | yes |
| `passivity` | V-whitened $-\operatorname{Herm}W_c(i\eta)$ in $[0,I]$ (W 9); ordered reports the anti-Hermitian part | yes |
| `model_reciprocity` | TRS only: transpose symmetry at transpose-symmetric held samples (or against exact symmetric $M_1$ when `held_samples_omitted = true`) | yes (TRS) |
| `held_w` | held $W$, $\partial_sW$ relative errors (`NOT_MEASURED` when `held_samples_omitted = true`) | diagnostic |
| `full_m1_defect`, `full_m3_defect` | full-matrix moment defects | WARN only |
| `capacity` | aggregate live bytes within the device budget; WARN above the $3U$ scaling target, $U=16N_q(n_{\rm spinor}n_\mu)^2/P$ | above budget |
| `rule_validity`, `sc_rebuild` | bank and Σ certificates cover the current domains; SC rebuilds from current state | yes |

## 10 Byte model

Per rank, for parent batch $b$, sample batch $a$, pencil side $R$
(`tangential_capacity.tangential_byte_terms`; `ConstructorCapacity` turns the
terms into ledger rows):

$$
\text{bytes}\approx
\underbrace{16\,b\,s_f\,n^2/P}_{\text{sample/moment faces}}
+\underbrace{16\,b\,3nR/P}_{\text{narrow actions}}
+\underbrace{8b(12R+4n)}_{\text{replicated scalars}}
+\underbrace{16\,c_b\,D}_{\text{dense temporaries}}
+\text{native eigh workspace},
\tag{SP 6}
$$

with $c_b=\lceil b/P\rceil$ on local rounds ($b/P$ on the face route) and, by
phase: selection $D=24n^2$, $s_f=2a$ over the $a$ dense fitted samples plus the
moment faces and the line panels in face units,
$N_{\rm line}(1+2S)\,n\,r_{\rm cap}/n^2$ (`selection_face_count`);
reduction $D=14R^2+12nR$, $s_f=0$ (the face route quotes its parent program compiled at the conservative side and abstract operands, with an ordered round's kept span on `face_ritz_carrier`: `face_batch_width` starts at every parent and steps down in proportion to the room; the staged sector route bounds its stage programs by the same price, `stage_width`; a local paired, ordered round: $D=5R^2+3(2c)^2+12nR$ with $2c=2\min(R/2,K_{\rm budget})$, the kept-span carrier; compiled rounds hold 3.8-9.7 $R^2$ against 7.5-12 here); model
checks $D=8n^2+4nR$, $s_f=2a$; CT cross reduction (local) $D=CT+8R^2+4nR+\max(C,T)R$,
on the face the program price alone. A local round has $b=P$. Native cuSOLVERMp
`eigh` workspace is queried via `distrib_la.workspace_bytes_per_rank` (with
buffer donation + in-place square-tile transpose eliminating the former
`+1·M` `d_A_col` copy). The ledger (`CapacityLedger`) owns admission: over-budget
stages log `FAIL` and one warning, then proceed ([decisions](decisions.md#warn-not-refuse)).

Before a discarded face-batch program is compiled, its reduction row with
zero program bytes is a lower bound of the final price. If that row already
forces the existing proportional next width to one, the planner advances to
one directly: adding the nonnegative compiled increment cannot change that
step. The minimum-width program is still quoted, and its selected geometry,
room, receipt and gates are unchanged.

**Bank payload** (`tangential_bank_payload_bytes`, the residence admission):

$$
B=\frac{16\,N_q}{P}\Big[(2N_{\rm dense}+N_m)\,d^2
+N_{\rm line}\sum_f\big((1+2S)\,n_f+2S\,n_{f'}\big)\,r_f\Big],
\tag{SP 8}
$$

$n_{f'}$ the cross rows of a photon family (absent on a charge bank) and $r_f$
the carrier of the family's line cap. On Fe $8^3$ bispinor ($N_q=59$,
$d=3164$, 14 line and 8 dense samples) this is 28.5 face tiles per parent
against 77 with dense line samples. The producer's selection adds, beside one
group's carry, the endpoint blocks of $W$ and $\partial_sW$ and the
$n\times n$ normal matrix $W^\dagger W$ with its eigenvectors, $n$ the largest
family's rows (`line_selection_price`). On the local route that is
$16\cdot 2\lceil N_q/P\rceil (d^2 + n^2)$ B per rank, the rank's parents in one
batched eigh; on the face route $16\,(2N_q d^2 + 2N_q n^2)/P$, every parent
of the stack at once. The eigh service's workspace comes on top.
