# The Bethe–Salpeter equation

This page owns the BSE as it runs on `main`: its inputs, the screened
interaction it uses, the Hamiltonian and its matvec, the solvers, the dipoles,
the outputs and the refusals. Other owners: CLI flags and invocation,
[drivers](../drivers.md#bse-bsebse_jax); deck keys,
[input reference](../input_reference.md); the k-convolution kernels,
[the FFI layer](ffi_layout.md#kernel-operations); BerkeleyGW conventions,
[BerkeleyGW users](../how-to/berkeleygw-users.md#bse); finite-Q exciton
bands, [exciton bands](../how-to/htransform-and-exciton-bands.md#7-exciton-bands).

## Inputs

| input | producer | what the BSE reads |
|---|---|---|
| the deck (`-i`) | the GW deck | WFN path, centroid files, `nval`/`ncond`/`number_bands`, head settings, `kgrid_fine` |
| `isdf_tensors_<N_mu>.h5`, in the run directory or its `tmp/` | `gw.gw_jax` with `write_restart_tensors = true` (the default) | parent ψ faces at the centroids, `enk_full` (Ry), `V_qmunu`, `W0_qmunu` and its `W0_ready` flag, the head vector `G0_mu_nu`, `vhead`/`whead`; on a static-Dyson W0, the dressed long-range channels `W0_lr` |
| `WFN.h5` and the centroid table named in the deck | QE → pw2bgw; `centroid.kmeans_cli` | authentication of the bundle, and the static-screening rebuild |
| `eqp1.dat` (`eqp_corrections`, optional) | `gw.gw_jax`, or BerkeleyGW's `sigma` | diagonal QP energies: the WFN's file wedge, unfolded through the symmetry service, or a full-zone file (a block for every full-BZ k), where every k takes its own block as BerkeleyGW reads it (`restart_bundle._eqp_on_full_bz`) |
| `qp_wfn_rotations.h5` (`qp_rotations_file`, optional; exclusive with `eqp_corrections`) | `gw.gw_jax` (`file_io.qp_wfn.write_qp_rotations_h5`) | the GW run's $H_{QP} = U\,\mathrm{diag}(E_{QP})\,U^\dagger$ on its Σ window, unfolded to the full BZ by `restart_bundle.read_qp_rotations_artifact`: the BSE runs in its eigenbasis ([QP-rotated basis](#the-qp-rotated-basis)) |
| `dipole.h5` (`dipole_file`) | `psp.get_dipole_mtxels` | velocity matrix elements and `band_energies` for absorption and per-state dipoles; under `kgrid_fine`, the deck (coarse) WFN's file, which the densifier carries to the fine grid |
| `dipole_qsgw.h5` (`dipole_file`) | a QSGW run with a velocity head ([QSGW dipoles](../self_consistency.md#qsgw-dipoles)) | the same layout: $U^\dagger v\,U$ with the head's velocity $v$ (`qsgw_head.qp_velocity`) and `band_energies` = $E_{QP}$; stamped `basis = qp` and, when the run writes `WFN_qp.h5`, bound to that WFN's fingerprint. It pairs only with a restart built from `WFN_qp.h5` |

Exactly one `isdf_tensors_*.h5` may sit in the run directory and its `tmp/`
(`file_io.restart_bundle._find_restart_file`). Every read of the parent faces
authenticates the bundle against the deck (`restart_bundle.unfold_parent_faces`):
the WFN fingerprint, the centroid content hash, the stored band window and
$N_\mu$ (`assert_restart_window_matches`), and the parent rows.

**Band window.** The occupied-band count $n_{occ}$ is `highest_occupied_band`,
else the deck WFN's `ifmax` (`WfnLoader.nelec`,
`bse_window.resolve_n_occ`). The window is
$[n_{occ} - n_v,\; n_{occ} + n_c)$; a window that reaches beyond the stored bands
refuses (`GATE bse_band_count`). An edge inside
a multiplet follows `band_degeneracy` (`common.band_degeneracy`). Every band
of the window must lie in both legs of the ζ fit, because the direct term reads
$v\times v'$ and $c\times c'$ pair densities
(`bse_window.assert_bse_window_in_zeta_training`). $n_c$ and $n_v$ are padded to
the mesh with zero ψ and a signed ε sentinel (`PAD_EPS_GUARD_RY`), so pad
states decouple.

### The QP-rotated basis

`qp_rotations_file` (`bse.bse_qp_rotation`, native grid only) solves the BSE in the
eigenbasis of the GW run's effective Hamiltonian on its Σ window $[q_0, q_1)$,
$H_{QP}(k) = U(k)\,\mathrm{diag}(E_{QP}(k))\,U(k)^\dagger$ with
$U_{mn}(k) = \langle m_\mathrm{DFT}k | n_\mathrm{QP}k\rangle$. The centroid states are

$$\psi'_{nk}(\mu) = \sum_{m=q_0}^{q_1-1} \psi_{mk}(\mu)\,U_{mn}(k),$$

over the complete block, which must lie in both ζ-fit legs; ε are $E_{QP}$; V and
W0 are reused, because they live in the centroid basis. `number_val_bands_fine`/`number_cond_bands_fine`
count QP states of the ascending $E_{QP}$ ladder, and the degeneracy guard runs on
that ladder. A QP state of the window may be dominated by a DFT band outside the
DFT-index window of the same counts; the log prints that leakage,
$\max_{k,n}\,(1 - \sum_{m\in[lo,hi)} |U_{mn}|^2)$, and the cross-gap mixing
$\theta = \max_k \lVert U_{VC}\rVert_F$.

The artifact unfolds a wedge-stored $U$ as $U(gp) = U(p)$ for unitary $g$ and
$U(p)^*$ for antiunitary $g$ (`symmetry_maps.star_broadcast`, `ibz_slab`). That
is the restart's gauge only if its ψ obeys $\psi_{gp} = g\,\psi_p$, so the loader
certifies it on the restart's own ψ: the centroid band matrices of 1 and of
$\sigma_z$, $S_{k,mn} = \sum_{\mu,s} \sigma_s\,\psi^*_{mks}(\mu)\,\psi_{nks}(\mu)$,
must equal $S_p$ or $S_p^*$ by the same rule to $10^{-10}$, and the artifact's own
$H_{QP}(k)$ likewise; the log prints the opposite rule's residual as the check's
sensitivity.

The diagonal of a one-shot $H_{QP}$ is $\Sigma$ at $E_\mathrm{DFT}$ without the
linearization factor $Z$ (`eqp0.dat`), not `eqp1.dat`; the like-for-like
diagonal control of a rotated run is `eqp_corrections eqp0.dat`, and the rotated minus
that control is the off-diagonal $\Sigma - v_{xc}$ alone.

## The screened interaction W(ω = 0)

The direct term is always screened. Bare V is never used as W:
`restart_bundle.read_bse_payload` refuses without a stored W0 or a rebuilt one
(`GATE bse_requires_screened_w0`). A kernel without the direct term
(`local_fields = true`) loads with `need_W = False`: no W is read, rebuilt or
kept (the matvec's W slot is a (p_x, p_y, 1, 1, 1) zero tile), the screened
q = 0 head is not taken, and a bundle without W0 loads.

**Stored W0.** A bundle with `W0_ready = true` is read as it is. Which GW runs
store it (`gw.screening.driver_persists_w0`, `restart_static_w`):

| GW run | `W0_qmunu` |
|---|---|
| `cohsex`, `gn_ppm`, `hl_ppm` with `screening_diagrams = w_rpa` | the Dyson W(0) |
| `compute_mode = tangential`, scalar store, one-shot | $V + W^c(0)$ of the model (`gw.mpa.sigma.tangential_static_wc`) |
| the same with `w_band_tail = true` | the static W with the bands above `number_bands`, $\tilde V + W^c[\tilde V](0)$ ([band tail](../theory/band-tail.md#w)); `V_qmunu` stays bare |
| `compute_mode = tangential`, scalar store, `qp_solver = self_consistent` | $V + W^c(0)$ of the accepted final map, evaluated once after the loop |
| `w_bse`, `w_rpa_resolvent` | the RPA W(0), written by the ladder stage before the ladder runs. A `w_bse` run under `cohsex` or `gn_ppm` also stores the ladder W(0) Σ used, as `W0_ladder_qmunu` with its head `whead_ladder` (`gw.gw_output.persist_ladder_w0`); the tangential route and `w_rpa_resolvent` store no resolvent W |
| bispinor `compute_mode = tangential`, `bispinor_gw = bare_transverse`, one-shot or self-consistent | $V + W^c(0)$ of the four-component charge store on the charge V, the same evaluator (charge sector only) |
| bispinor `compute_mode = tangential`, `bispinor_gw = full_tangential` | $V + W^c_{CC}(0)$ of the CC sector (`gw.mpa.sector_sigma.sector_static_wc`) |
| `x_only` | nothing |
| tangential on a metal, or `head_correction = full` without an ω = 0 head sample | nothing; the log says why |

**Which W the file holds.** `W0_qmunu`, `whead` and (when written) `W0_lr`
carry `screening_diagrams`, the series of that object. `W0_qmunu` and `W0_lr`
also carry `w_band_tail`: `off`, or the scheme that put the bands above
`number_bands` into them (the head sums the stored bands). The file attribute
`gw_screening_diagrams` is the series of the W the producing run's Σ used
(`gw.gw_output.stamp_w0_route`). After a `w_bse` run the two differ:
`W0_qmunu`/`whead` say `w_rpa` (the ladder's rung), the file says `w_bse`,
and the ladder W itself is in no file a BSE reads. Every W0 reader logs one
`W0 provenance:` line saying which W it reads and, when they differ, which W
Σ used (`file_io.restart_bundle.describe_w0_provenance`): the BSE loader
(direct term, TD-aGW, the ladder's own reload), the downfold, the bsemat
export and a GW run with `screening_source = bgw_epsmat`
(`gw.screening.read_imported_screening`). `tests/unit/test_unit_bsemat_and_w0.py`
lists the readers and fails when one loses its line. Consumers that
need one series refuse another (`GATE w0_series`,
`restart_bundle.require_w0_series`): the ladder's rung (`bse.w_ladder.
require_rpa_rung`, the RPA W(0) by construction), the epsmat export (an RPA
ε⁻¹) and `bse_w_exact`. A file whose body and head carry different series
refuses for every consumer (`GATE w0_series_torn`). An unstamped file
(written before the stamp) is read as RPA, the only series any producer
stored, and the log says so.

**Which W the BSE reads.** `bse_screening_diagrams` (the BSE's input file;
`restart_bundle.resolve_bse_w_series`) selects the stored static W of the
direct term: `w_rpa` (the default) reads `W0_qmunu`, which after a `w_bse` GW
run is the RPA rung; `w_bse` reads `W0_ladder_qmunu` and `whead_ladder`, the
ladder W(0) and head of that run's Σ, on the same q storage and unfold
tables. TD-aGW follows the same key through the loader. The ladder's own
reload, `bse_w_exact` and the bsemat export always read the rung
(`w_series = "w_rpa"`), so a shared input file cannot feed the ladder its own
W. The bsemat export refuses the key at `w_bse` (`GATE bsemat_ladder_w0`):
its head split uses the RPA head tensor and wings, which the ladder W(0)
does not store. `w_bse` refuses a file
without the ladder W(0) (`GATE bse_ladder_w0`) and a `kgrid_fine` run
(`GATE bse_ladder_w0_fine_grid`: no ladder `W0_lr` or head tensor is stored).

W0 is stored on the q parents of `V_qmunu`, with their unfold tables, whenever
the run's q axis reduces (`LORRAX_RESTART_Q_STORAGE`, default `auto`, resolves `ibz`;
[symmetry register](symmetry_register.md)); a deck whose q axis does not reduce
stores every q. GW never forms a full-q W0 for the file: the tangential
evaluators run at the parent rows and the writer stores the producer's parents
(`gw_output.persist_w0_and_head`). The BSE reader restores the full q grid on
load (`restart_bundle.read_interaction` → `symmetry_maps.unfold_isdf_operator`,
bounded q tiles), which is the layout the kernels read. Files of either layout
read.

**Rebuilt W0.** With `W0_ready = false`, the loader calls
`gw.static_screening.build_static_w_from_restart`. It reads
the WFN and centroids named in the deck, authenticates them against the bundle's
receipt, reuses the bundle's ζ and V, and solves the static Dyson equation
$W = (1 - V\chi_0)^{-1}V$ at one frequency through the response owner
(`gw.screening.compute_screening`). Insulators use the static minimax
quadrature; Fermi–Dirac occupations use the ν = 0 Matsubara response
(`w_isdf.compute_chi0_matsubara`), whose q = 0 row's Fermi-surface block takes
the head's tetrahedron measure (`qsgw_head.static_fermi_surface_swap`,
[metal head §3](../theory/metal-q0-head.md#3-the-cell-average)). The q→0 head at ω = 0 comes from the head
owner (`qsgw_head.build_dft_head_response`) unless `head_correction = off`. No Σ
is evaluated, no pole is fitted, and the bundle is not modified: the rebuild
runs on every BSE call (doubling BSE wall time on small cells while matching
stored tangential W0 exciton energies to $\le 0.01$ meV; metallic static
rebuilds run unvalidated).

**The q = 0 head.** The loader adds the rank-one head
$(v_{head}/\Omega)\,g_0^*g_0$ to the q = 0 exchange tile, and $w_{head}$ to the
q = 0 W tile only when W is screened (`bse_head._inject_q0_head`). The
values come from the rebuilt head, else the bundle's `vhead`/`whead`; deck keys
`vhead` and `whead_0freq` override both (`bse_head._resolve_head_params`), read as the GW side reads
them (`key = value`, `key: value` and BerkeleyGW's `key value`; an empty value refuses with
`GATE bse_head_override`). A
rebuild on a bundle without `G0_mu_nu` refuses, and so does a load whose head cannot be built: no
`G0_mu_nu`, no cell volume, or no head value beside a stored $W(0)$ (`GATE bse_q0_head`). A GW run
made with `head_correction = off` stores exact zeros; it loads, and the report says once that the
run has no $q = 0$ head.

## Hamiltonian

In the transition basis $|vk \to ck\rangle$, with resonant $X$ and
antiresonant $Y$ amplitudes,

$$\begin{pmatrix} A & B \\ -B^* & -A^* \end{pmatrix}\begin{pmatrix} X \\ Y \end{pmatrix} = \Omega \begin{pmatrix} X \\ Y \end{pmatrix},\qquad
A = D + w_x V - W,\qquad B = w_x V^B - W^B,$$

with $D_{cvk} = \varepsilon_{ck} - \varepsilon_{vk}$, $V$ the bare exchange at
q = 0 and $W$ the static screened direct term at momentum transfer $k - k'$.
$w_x = 2$ for a spin-restricted scalar singlet, $0$ for a scalar triplet,
and $1$ for spinors,
whose pair amplitude already sums both components
(`bse_preconditioner.exchange_spin_weight`, applied at every exchange encode).
The Tamm–Dancoff approximation keeps $A$; the RPA kernel drops $W$ and $W^B$.
With occupations $f$ per spin-orbital the pairs are those with $f_v > f_c$ and the kernel is
scaled on both sides, $A = D + \sqrt{\Delta f}\,K_A\sqrt{\Delta f}$ and
$B = \sqrt{\Delta f}\,K_B\sqrt{\Delta f'}$ ($\Delta f = f_v - f_c$ of the resonant pairs,
$\Delta f'$ of the antiresonant ones, the same set at $Q = 0$); a pair with $\Delta f \le 0$ is
masked, with $10^3$ Ry on its diagonal. The applier carries the weights as operands
(`occupations=True`; `bse_preconditioner.occupation_weight_cv_k`) and the dense solve and the
Davidsons solve a payload that has `occupation_weights`. No driver builds them: the loader splits
the bands at one integer ([Limits](#limits)).
The screened kernel and the Tamm–Dancoff problem are the defaults.
`spin_triplet = true` selects the scalar triplet; `local_fields = true`
drops the screened direct term. `full_bse = true` selects the full resonant
and antiresonant problem, at $Q = 0$ in `bse.bse_jax` and at a finite pair
momentum in `bse.exciton_bands` ([below](#the-full-bse-at-a-finite-pair-momentum)).

The loader records the optical choice in `data['exchange_channel']` through
the existing deck owner. Stack/pair factories take it explicitly, and the
exact-diagonal JIT, diagonal memo and planned Davidson solver include it in
their structural identities. There is no process-global channel: interleaved
singlet and triplet solves use the same operands without borrowing a cached
operator or diagonal from the other channel.

With $\psi_{nk,s}(\mu) \equiv \psi_{nk,s}(r_\mu)$:

- pair density $M_{cv}(\mu,k) = \sum_s \psi^*_{ck,s}(\mu)\,\psi_{vk,s}(\mu)$,
  evaluated **factorized** through the single-particle wavefunctions (the 4-D
  $M_{cv}(\mu,k)$ tensor is never materialized);
- exchange, dense in $(k,k')$:
  $(VX)_{cvk} = \dfrac{w_x}{N_k} \sum_{\mu\nu} M_{cv}(\mu,k)\, V_{\mu\nu}
  \sum_{c'v'k'} M^*_{c'v'}(\nu,k')\, X_{c'v'k'}$;
- direct term through $T_{ts}(\mu,\nu,k) = \sum_{cv} \psi_{ck,t}(\mu)\,\psi^*_{vk,s}(\nu)\,X_{cvk}$:
  $$(WX)_{cvk} = \frac{1}{N_k}\sum_{\mu\nu ts} \psi^*_{ck,t}(\mu)\,\psi_{vk,s}(\nu) \sum_{k'} W_{\mu\nu}(k-k')\, T_{ts}(\mu,\nu,k').$$

The $k'$ sum is a k-grid convolution,
$U = \mathrm{FFT}_k\big(W_R \cdot \mathrm{IFFT}_k T\big)$, with $W_R$ the
screened tile already in R space. A dense $N_k \times N_k$ contraction is not
used: it is $O(N_k^2)$ against the FFT's $O(N_k \log N_k)$.

`kgrid_fine` densifies the bundle before any solve (`bse.bse_densify`). ψ and
ε go through one htransform $f(H)$; with `eqp_corrections` (or `eqp_co_corrections`) its energies are the
quasiparticle ones, so the fine ε are QP. W is embedded in R per centroid
pair, at the Wigner–Seitz images of minimal |R + L T + r_μ − r_ν|
(`common.ws_images`), after the `srlr` model (the sole densification model;
the retired deck key `w_head_densify` refuses at parse time) removes a fitted model of W's whole long-range part (the screened head and, in a slab, its G_z
channels) before the embedding and adds it back at every fine q, from the
dressed channels GW stored in `W0_lr`
([SR/LR densification](../theory/w-srlr-densification.md)). Both
additions go into the fine W's donated buffer: the long-range model in q
blocks of the fixed tile, the head as one fused pass. The shared W densifier
scans independent centroid-face tiles: a local inverse FFT, the same exact
pair-dependent WS embedding, then the fine FFT. It writes each completed
tile directly into the final fine W, keeping coarse input and fine output
resident with bounded FFT/WS scratch. The final five-dimensional accumulator
also avoids a whole-fine-W layout copy at the scan boundary. The
q = 0 exchange tile is k-grid invariant and is carried through unchanged,
unless `head_minibz_average = true`: then it is rebuilt through
`bse.vq_interp` with the fine grid's mini-BZ head
([LT head](../theory/lt-exchange-head.md)), and the W head's Γ-cell reference
uses the analytic sphere. Without `kgrid_fine` the optical BSE does not read
`head_minibz_average`. With `dipole_file`, the velocity goes through the same
htransform as ψ ([dipoles](#dipoles-and-absorption)).

### The full BSE at a finite pair momentum

`bse.exciton_bands` with `full_bse = true` solves the full problem at every $Q$ of its path. The
resonant pair is the Tamm–Dancoff one, $(c\,k{+}Q,\ v\,k)$; the antiresonant pair is
$(v\,k{+}Q,\ c\,k)$, both labelled by $k$. Their pair functions

$$\phi^{\rm res}_t(r,r') = \psi_{c,k+Q}(r)\,\psi^*_{vk}(r'),\qquad
\phi^{\rm anti}_t(r,r') = \psi_{v,k+Q}(r)\,\psi^*_{ck}(r')$$

both carry momentum $Q$, so the antiresonant one has the resonant one's Bloch structure, the two
ISDF encodes add, and one k convolution serves both. With one kernel, $D + w_x V(Q) - W$ (plus the
head tensor when it is on), projected on the $2N$ pair functions,

$$\mathcal K z = \Omega\,\Sigma z,\qquad
\mathcal K = \begin{pmatrix} A(Q) & B(Q)\\ B(Q)^\dagger & A'(Q)\end{pmatrix} = \mathcal K^\dagger,\qquad
A'(Q) = \overline{A(-Q)},\qquad \Sigma = \mathrm{diag}(1,-1).$$

$\mathcal K$ is Hermitian when $W_{\mu\nu}(q) = \overline{W_{\mu\nu}(-q)}$ (the
`check_restart_reciprocity` preflight, which the driver runs once on $W_q$ before the transform
donates it) and $V(Q)$ is Hermitian.

At a general $Q$ there is no $B = B^{\mathsf T}$ and no $\pm\Omega$ pairing: the spectrum of
$\Sigma\mathcal K(Q)$ is $\{\Omega_i(Q) > 0,\ z^\dagger\Sigma z > 0\} \cup \{-\Omega_i(-Q) < 0,\
z^\dagger\Sigma z < 0\}$. The conjugation $J[X;Y] = [\bar Y;\bar X]$, $HJ = -JH$, on which the
paired Davidson rests, holds only when a symmetry links $Q$ and $-Q$ and the two orbital sets are in
matching gauges ($Q = 0$, or $2Q$ a reciprocal lattice vector). The solvers therefore take
$\mathcal K z = \Omega\,\Sigma z$ as it stands: the dense solve, and the
[unpaired form](iterative_eigensolvers.md#structure-preserving-davidson) of the Davidson.

- **Diagonals.** $D_t = \varepsilon_{c,k+Q} - \varepsilon_{vk}$ and
  $D'_t = \varepsilon_{ck} - \varepsilon_{v,k+Q}$. Both conduction energies take the exact screened
  $q = 0$ head shift (`head_shifted_eps_c`); the coupling block has none, because its overlaps
  $\langle c\,k{+}Q|v'\,k{+}Q\rangle$ and $\langle c'k|vk\rangle$ vanish.
- **Exchange.** Both pair densities have momentum $Q$, so one tile $V(Q)$ serves all four blocks.
  The two pair amplitudes are $M_t(\mu) = \sum_s \psi^*_{c,k+Q,s}(\mu)\,\psi_{vk,s}(\mu)$ for the
  resonant vertex and $M^b_t(\mu) = \sum_s \psi^*_{ck,s}(\mu)\,\psi_{v,k+Q,s}(\mu)$ for the
  antiresonant one; they are equal at $Q = 0$.
- **Head tensor.** The screened head is a diagonal shift on $A$ and $A'$ only: its $q = 0$,
  $G = G' = 0$ pair densities in $B$ are the overlaps $\langle c\,k|v'k\rangle = 0$, and the mini-BZ
  average leaves a term of order $q^2 W_{\rm head}(q)$, the order the diagonal form drops in $A$.
  The exchange head tensor (`head_tensor`, the $G = 0$ term of the exchange) does enter the coupling
  block, and it follows the exchange term's conjugations. The antiresonant pair density is the
  conjugate of the resonant one to the order the head keeps, so its vertex is $\bar d$:
  $$A^{\rm head}_{tt'} = \frac{w_x}{N_k}\,\bar d_a(t)\,M_{ab}\,d_b(t'),\qquad
  B^{\rm head}_{tt'} = \frac{w_x}{N_k}\,\bar d_a(t)\,M_{ab}\,\bar d_b(t'),$$
  Hermitian and complex symmetric for a real symmetric $M$. Both full routes carry it, with or
  without a partner. The head tensor with an off-grid $Q$ under the full BSE has not been examined:
  it uses the Tamm–Dancoff path's $Q$-independent dipole operand.

## The matvec

`bse_stack_matvec.build_bse_stack_matvec` is the TDA matvec: the
Davidson under `full_bse = false`, Haydock, and
`bse.exciton_bands` (its `full_bse = true` scan takes the pair applier below).
It and the pair applier are two entries of one assembly
(`bse_stack_matvec._build_applier` for $D$, the exchange, the head tensor and
$W$; `_make_w` for the one `shard_map` of the screened direct term): the
Tamm–Dancoff operator is the pair applier with the coupling encodes absent
from the trace, not multiplied by zero. Its lowered program is the one it was
before the two were joined, character for character, on every W route. Per trial block:

1. one all-gather of the block over `'y'` then `'x'`: each rank holds every
   trial whole, $(n_c, n_v, N_k)$;
2. the screened direct W term into the rank's $(\mu_{loc}, \nu_{loc})$ partial
   of $(n_c, n_v, N_k)$ with no collective in the body: on the fused outer
   decode path (`lorrax_mathdx_kconv_klead_outer_decode` / `kdft`), multiple
   trials share one GPU-resident `W_R` load — automatically compressed to real
   `float64` when `W_R` is verified real on the grid (`w_q_is_real_in_r` /
   `maybe_real_w_r` at relative imaginary threshold `1e-12`; `1e-10` in
   `densify_w_srlr`, halving HBM capacity and traffic; `output='R'` from
   `srlr`) with an automatic `complex128` fallback when imaginary parts exceed
   the gate (on TRS-breaking magnets, unprojected TRIM or non-TRIM $W(q)$ with
   finite-ISDF noise above `1e-12` falls back to `complex128` at `2×` $W_R$
   HBM, while `full_bse` hard-refuses reciprocity error above `1e-6` via
   `check_restart_reciprocity`) — with `t_groups` SM wave-tail balancing;
3. one reduce-scatter back to the `X` layout.

The exchange term is always factorized through the single-particle
wavefunctions (no hoisted 4-D $M(k,c,v,\mu)$ tensor): a k-summed encode to
$(n_{\rm trials}, N_\mu)$, one product with $V_{q0}$, and a tiled broadcast
decode. For `kernel='bse'` (both TDA and full BSE, at $Q = 0$ and finite $Q$),
exchange is fused directly into the W `shard_map`, reusing $X_{\rm full}$, the
half-contracted $R_a$/$R_b$ intermediates (and $S_B = \overline{S_A}$ at
$Q = 0$), and the single trailing `reduce_scatter_to_band_block`; `kernel='rpa'`
runs the standalone factorized exchange `shard_map`.

For finite-$Q$ exchange refits, `vq_interp.refit_vq` keeps streamed
$\zeta_Q(\mu,G)$ and $V_{\mu\nu}$ on `P('x','y')` faces via `gw.v_q_g_flat`
(zero host gather; padding masked before contraction; real-space host
diagnostics refuse above `TILE_BYTES`). Fine-$q$ htransform WFNs preserve
padded $q$ carriers through batch-to-face exchanges before the physical $q$
crop (`return_coeffs=False` omits coefficient outputs; WS geometry stays outside
globally ordered compiles, [compilation](compilation.md#rank-local-geometry)).
Both the SR/LR W model and arbitrary-$Q$ interpolation keep form-factor rows
centroid-sharded across all ranks through `SlabIO` and `device_put_process_tiles`
(small channel-pair matrices and normal equations replicated; no full host
form-factor mirrors).

**The W term** has three routes, chosen at trace time by what the device
serves and printed once (`[bse] W term:`, `[bse] W term decode:`):

1. T is formed from its two legs, $T = \sum_K L\,R$ with $K = \min(n_c, n_v)$,
   on the convolution's load, and the decode's (t, μ) contraction runs in its
   store: neither T nor U reaches HBM (two warp groups in ping-pong).
2. T is formed on the load; U is stored and decoded by XLA.
3. XLA builds T; the k-leading convolution reads it and writes U.

The CPU plan backend and a plain XLA fallback use route 3. Their outer/decode
factories compose materialized T and U arrays, so they cannot use route 1's
whole-tile memory plan. Native CPU FFTs reduce convolution scratch while the
same block plan bounds the stored T/U carrier.

The kernels, their refusals and the `LORRAX_BSE_OUTER_KSUM` A/B switch are in
[the FFI layer](ffi_layout.md#kernel-operations). The decode keeps the
(t, μ)-first order on every route.

**Blocks.** T, U and $W_R$ are local in $(\mu, \nu)$: T is an outer product of
its two ζ legs at each k, the convolution acts on each $(t\mu, s\nu)$ column
with its own $W_R(\mu, \nu)$, and the decode sums over μ and ν. The W term is
therefore an exact sum over blocks $I_i \times J_j$ of the rank's
$(\mu_{loc}, \nu_{loc})$ tile,

$$(WX)_{cvk} = \sum_j \frac{1}{\sqrt{N_k}} \sum_{s,\,\nu \in J_j} \psi_{vk,s}(\nu)\, A^{(j)}_{cs\nu}(k),\qquad
A^{(j)}_{cs\nu}(k) = \sum_i \sum_{t,\,\mu \in I_i} \psi^*_{ck,t}(\mu)\, U^{(ij)}_{t\mu,s\nu}(k),$$

with $U^{(ij)}$ the convolution of T's $(I_i, J_j)$ block with $W_R$'s:
blocking reorders the μ and ν sums and nothing else.
`bse_stack_matvec.plan_w_blocks` sizes the blocks from the shapes alone (the
[fixed-tile rule](decisions.md#fixed-tile)). Routes 2 and 3 store U (route 3's
T is U, in place), so they take the largest square-ish block, widths multiples
of 8 or the whole axis, whose U block and $W_R$ block,
$16\,N_k\,(n_s^2 + 1)\,b_\mu b_\nu$ bytes, fit `runtime.tiles.TILE_BYTES`
(1 GiB). Route 1 stores neither (its handler bounds its scratch at U/16) and
keeps the whole tile. On every route each operand of a block's handler call
stays below $2^{31}$ elements, the outer load's 32-bit offsets. One block is
the unblocked program, bit for bit. Otherwise, inside the trial scan, a
`lax.scan` over ν blocks carries the $(c, v, k)$ partial and a nested
`lax.scan` over μ blocks carries $A^{(j)}$; each block's $W_R$ slice is laid
out in its step, and the last block of an axis is clamped onto its neighbour
with the shared rows zeroed in the legs. Each block's $W_R$ slice is cut from
the tile's 2-D $(\mu_{loc}, \nu_{loc} N_k)$ view (`_w_block`) so XLA does not
relayout the whole loop-invariant 5-D tile ahead of the scans. On a route-1
block the fused store forms $A^{(ij)}$ directly. The block plan and per-rank
price print once (`[bse] W term blocks:`); a price over budget warns and runs.

Full (non-TDA) BSE runs on the same kernels. `build_bse_stack_pair_matvec` is
the real-linear applier $\mathrm{pair}(X, s) = AX + s\,B\bar X$ (Shao–da
Jornada–Yang, Algorithm 4): the B encode swaps the two ζ legs, so $T_A + s\,T_B$
goes through one convolution and one decode, and the sign rides each trial.
`build_bse_stack_matvec_full` is $H[X; Y]$ from one pair call on the $2b$
trials $z = X + \bar Y$ ($s = +1$) and $w = X - \bar Y$ ($s = -1$):
$F + G = 2(AX + BY)$ and $\overline{G - F} = 2Y_{out}$, exact. `bse_nontda` builds the dense
$(A, B)$ (N ≤ 4096) from pair calls on real identity columns,
$A = (F + G)/2$, $B = (F - G)/2$, 256 columns a call, and its Davidson
route runs on the same applier (with $s = +1$ only:
$\mathrm{pair}(x, -1) = -i\,\mathrm{pair}(ix, +1)$). Its live set, like the TDA
matvec's, is one T-family per rank whatever the trial width (flat XLA scratch vs
linear trial growth in the retired ring matvec, agreeing to $2.8\times 10^{-16}$
relative and $1.4\times 10^{-14}$ Ry on spectra).
`bse_ring_comm.build_bse_ring_matvec_full` remains the screening operator entry
point for `bse.w_ladder` (`w_bse`, `w_rpa_resolvent`), `bse.bse_w_exact`, and
`bse.w_omega_chain` (refusing `screening=False`). On its physical resonant/antiresonant
branch, it delegates the direct screened rung directly to
`bse_stack_matvec.make_physical_w_term` and evaluates the exchange term in
factorized form (sharing the same GPU-resident `W_R`, fused kernels, and trial
blocking as optical BSE without materializing separate 4-D `M`/`M_A` buffers).

Two builder options carry the finite-$Q$ and head-tensor forms; without them the builder traces what
it traced before. `partner=True` returns $\mathrm{couple}(X, Y_c, s) = AX + sBY_c$, with the
antiresonant amplitude $Y_c$ an independent input in place of $\bar X$ and three partner
wavefunction legs $(\psi_{c,Y}^{(A)}, \psi_{v,X}^{(A)}, \psi_{v,Y}^{(B)})$ after $V_{q0}$ for the
factorized exchange encode/decode (no hoisted $M$ or $M^b$). `head_tensor=True` adds the operands
$(D_{\rm head}, M_{\rm head})$ to both blocks.
The applier gives the upper row of $\mathcal K$. The lower row comes from the same program on the
partner's operand set (`bse_nontda.operand_sets`: the payload's orbitals $(c$ at $k{+}Q$, $v$ at
$k)$ and `data['partner']`, $(c$ at $k$, $v$ at $k{+}Q)$, each with its energies; the lower row takes
$\overline{V(Q)}$ and the two orbital sets exchanged):
$\overline{(\mathcal K z)_{\rm lower}} = \mathrm{couple}(\bar Y, \bar X, 1, \text{partner operands})$,
which needs only
$W_{\mu\nu}(q) = \overline{W_{\nu\mu}(q)}$. `bse_nontda.kernel_matvec` applies $\mathcal K$ to pair
rows $(b, 2, n_c, n_v, N_k)$ with two such calls per row block. `bse_davidson_helpers.payload_w_r`
transforms $W_q$ once per payload through the memoised donating program and leaves $W_R$ on the
payload, so a payload is solved twice without a second transform and `keep_W_R` is honoured by both
full routes. It is the one transform of every eigensolve and of the Haydock recursion: each
application of the screened-direct term is then a pointwise product in $R$, with no transform of $W$
inside the matvec.

## Solvers

| route | driver flags | module | use |
|---|---|---|---|
| Davidson (default) | `full_bse = false` (default TDA eigensolve) | `solvers.davidson.davidson` with `lock_converged`, the exact diagonal preconditioner and start subspace from `bse.bse_davidson_helpers` | lowest `number_eigenvalues` roots, stopped when every residual is below `davidson_tol_mev` (0.01 meV) |
| full BSE, dense (reference) | `full_bse = true full_bse_solver = dense` (also `bse.exciton_bands`' input key) | `bse.bse_nontda`, dense build | structure-preserving non-TDA solve of the assembled $A$ and $B$, N ≤ 4096; at a finite pair momentum, of the four assembled blocks of $\mathcal K$ |
| full BSE, Davidson (default) | `full_bse = true` (`full_bse_solver = davidson`, the default; also `bse.exciton_bands`' input key) | `solvers.bse_sp_davidson` through `bse.bse_nontda`, with the exact diagonal ($[D; -D]$, or $[D; -D']$ at finite $Q$) and the start subspace of `bse.bse_davidson_helpers` | lowest `number_eigenvalues` roots with their $(X, Y)$, no assembly and no size limit, stopped when every residual is below `davidson_tol_mev` (0.01 meV); reports $\lambda_{\min}(\mathcal K)$; at finite $Q$ the unpaired form |
| absorption | `haydock = true` with `number_iterations`, after the eigensolve | `bse.absorption_haydock` (library code `bse.bse_jax` calls) | ε₂(ω) by continued fraction on the TDA BSE (D + V − W), no eigenvectors |

Both full routes serve a finite pair momentum through `bse.exciton_bands`
([the form](#the-full-bse-at-a-finite-pair-momentum); the driver's keys are under *Exciton bands with
`full_bse`* below); `bse.bse_jax` solves $Q = 0$.

With `full_bse = true` the dense solve (`full_bse_solver = dense`, the reference; the default is the Davidson)
reads `number_eigenvalues` and the
kernel only (`bse_solve.solve_bse_sharded` returns to `bse_nontda` before it reads any
solver option). `bse_jax` refuses a `davidson_*` key set away from its
default. Under `dense` so do `davidson_tol_mev` and `solver_max_iter`; the refusal names
`full_bse_solver` or the key to drop. The keys of the retired Lanczos routes (`block_size`,
`lanczos_rtol`, `lanczos_check_every`, `lanczos_n_reorth`, `trlan_m_max`, `trlan_n_keep`) and the
values `solver = block_lanczos` and `solver = trlan` refuse on every route
(`GATE bse_retired_key`, retired 2026-11-27), and so do `kpm_dos` and every `kpm_*` key
(retired 2026-12-01; the spectrum comes from `haydock`, the energies from the eigensolve). The dense solve reduces
$\mathcal K z = \Omega\,\Sigma z$, $\mathcal K = \begin{pmatrix} A & B \\ B^* & A^* \end{pmatrix}$,
$\Sigma = \mathrm{diag}(1, -1)$, by a Cholesky factor $\mathcal K = LL^\dagger$ and the Hermitian
$L^{-1}\Sigma L^{-\dagger}$ (Shao et al., Linear Algebra Appl. 488 (2016) 148, Algorithm 1). It
replaced the $\mathcal K^{-1/2}$ form on 2026-11-27, which lost digits on every root near a zero
mode: at $\lambda_{\min}(\mathcal K) = 10^{-8}$ Ry on a 40-transition pencil the roots above the
soft one were wrong by $4.3\times10^{-10}$ Ry and are now right to $4.3\times10^{-13}$ Ry. It
refuses a $\mathcal K$ whose smallest eigenvalue is below $10^{-10}$ of its largest.

At a finite pair momentum the dense route measures all four blocks (`bse_nontda._materialize_K`: two
coupled-applier calls per chunk of identity columns) and passes the lower row to
`solve_nontda_definite_pencil(A, B, n_eig, lower=(B_low, A_low))`. The lower row is measured, not set
to $B^\dagger$: the solve refuses unless $A_{\rm low}$ is Hermitian and $B_{\rm low} =
B^\dagger$ to $10^{-6}$ (`GATE nontda_lower_row`; $A$'s own Hermiticity is checked first, as at
$Q = 0$), then runs the same Cholesky reduction and returns the
roots of positive type. $B$ has no symmetry there, so `GATE nontda_coupling_symmetric` does not apply.

**Full BSE, Davidson** (`full_bse_solver = davidson`). `bse_nontda._solve_nontda_davidson` runs the
[structure-preserving Davidson](iterative_eigensolvers.md#structure-preserving-davidson) over the
pair applier, with the pieces the Tamm–Dancoff Davidson uses:

- **Preconditioner.** The diagonal of $H = \begin{pmatrix} A & B \\ -B^* & -A^* \end{pmatrix}$ is
  $[D; -D]$: $A$ is Hermitian, so its diagonal $D$ is real, the lower block's is $-D$, and $B$ sits
  off the diagonal of $H$. $D$ is the Tamm–Dancoff operator's diagonal,
  $D_{cvk} = \Delta E_{cvk} + (w_x V^x_{cvk} - W^d_{cvk})/N_k$ from
  `bse_davidson_helpers.build_bse_exact_diagonal` (the $q = 0$ slice of $W_q$ is taken before the
  transform consumes it, `w_q0_for_precond`), or the bare $\Delta E$ under `davidson_precond = bare`.
  The correction is $t_X = R_X/(D - \Omega + \epsilon)$, $t_Y = -R_Y/(D + \Omega + \epsilon)$
  (`bse_pair_diagonal_precond`); it equals the diagonal of the assembled $A$ to $10^{-12}$ on the
  test payload. At a finite pair momentum the diagonal of $H = \Sigma\mathcal K$ is $[D; -D']$, $D'$
  the exact diagonal of the partner's operand set, and $t_Y = -R_Y/(D' + \Omega + \epsilon)$.
- **Olsen.** `davidson_olsen = true` is read here. With $t = (H_D - \Omega)^{-1} r$ and
  $u = (H_D - \Omega)^{-1} z$ the correction is $t - \epsilon u$,
  $\epsilon = z^\dagger\Sigma t / z^\dagger\Sigma u$, so that $z^\dagger\Sigma(t - \epsilon u) = 0$
  ($(\Sigma z)^\dagger$ is the left eigenvector of $H = \Sigma\mathcal K$); with $Y = 0$ it is the
  Tamm–Dancoff correction. The dense solve refuses the key.
- **Start block, margin, locking.** `init_bse_subspace` on the physical transitions (the mesh padding
  stays exactly zero through the solve), `davidson_margin` roots above `number_eigenvalues`, soft
  locking, `davidson_margin_tol_mev`.
- **Basis.** At most `davidson_m_max` real-form vectors (default $20\,n_{eig}$, at least six blocks);
  the basis and its images, twice that many trial vectors, are priced and admitted as
  `bse.davidson_basis`. Every vector stays on `P(None, 'x', 'y', None)`; only coefficient matrices
  cross the mesh. In the unpaired form (finite $Q$) the capacity counts pair vectors $[x; y]$ and
  the request is halved, so the storage is the same: $4\times$ the capacity in transition vectors,
  which is twice the request.
- **Stop.** Every root's residual $\lVert Hz - \Omega z\rVert/\lVert z\rVert$ below
  `davidson_tol_mev`, within `solver_max_iter` iterations; any other stop refuses before anything is
  written (`GATE nontda_davidson_converged`). The stop line gives the pair calls, also per root, and
  $\lambda_{\min}$.
- **Output.** The pairs $(X, Y)$ with $X^\dagger X - Y^\dagger Y = 1$ on
  `P(None, None, 'x', 'y', None)`, the dense route's layout. The solve gathers no vector to a host. The eigenvector
  writer (`bse_window.write_eigenvectors_stream`) then gathers each state's $(X, Y)$ to the host, one
  state at a time and on every rank, as it does for the other routes; the dipole contraction reads the
  sharded pairs unchanged.
- **Stability.** $\lambda_{\min}(M_r) \ge \lambda_{\min}(\mathcal K)$ is measured every iteration. If
  it is not positive the reference state is unstable. `full_bse_instability = refuse` (the default)
  stops with the measured value (`GATE sp_davidson_definite`). `continue` solves on: the unstable
  roots (imaginary or complex $\Omega$, or a real root of positive norm at $\Omega \le 0$) are logged
  and listed in RESULTS, kept with their vectors in `bse_nontda.LAST_DAVIDSON`, and are not written to
  the eigenvalue or eigenvector files, which hold the `number_eigenvalues` positive roots above them.
  The margin must have room for them (`GATE nontda_davidson_block`).
  At a finite $Q$ a root of negative type at $\Omega \ge 0$ (the $-Q$ problem's non-positive roots)
  is also kept in the basis and not returned.
- **Not read.** The Lanczos keys refuse. `davidson_olsen`, a `head_tensor` payload and
  `keep_W_R` are honoured.

Verification summary: on CPU test payloads ($Q = 0$ and finite $Q$, 1×1 and 2×2),
paired/unpaired Davidson agrees with dense `eig` to $2.5\times 10^{-12}$ Ry
($\le 6\times 10^{-11}$ eV on indefinite pencils with `continue`). On Perlmutter
GPUs (NiO $4^3$ spinor, 4–16 ranks, up to 589,824 transitions), full Davidson
matches dense roots to $10^{-8}$ eV at $\approx 2.1\times$ TDA matvec count
($1.9\text{--}2.6\times$ warm wall time); `tests/hsuite` gates `bse_full`,
`bse_full_dense`, and `exciton_bands_full` on the H₂⁻ fixture.

**Exciton bands with `full_bse`.** `bse.exciton_bands` reads three input keys of `bse.bse_jax` for
this problem: `full_bse`, `full_bse_solver = davidson | dense` (default `davidson`; the dense reference is
limited to 4096 transitions per $Q$) and `full_bse_instability = refuse | continue`. One htransform
returns the joint window, the BSE valence bands then the conduction bands, at every $k + Q$
(`exciton_bands._htransform_window`); `build_pair_stacks` slices it into the conduction stacks and
the valence stacks $\psi_v(k+Q)$, $\varepsilon_v(k+Q)$ (pad bands at $-$`PAD_EPS_GUARD_RY`). The
partner's conduction leg is the grid's stored $\psi_c(k)$ with the head-shifted diagonal.
`build_path_solver_davidson(full=dict(solver=, on_indefinite=))` hands each $Q$'s payload, with
`data['partner']`, to `bse_solve.solve_bse_sharded(tda=False, ...)`; one planned kernel set serves
the path. `solve_path.stability` holds $(\lambda_{\min}, \text{special roots})$ per $Q$; the run
logs the smallest margin and writes it into the `.dat` header, whose title says which problem was
solved. $W$'s $q \leftrightarrow -q$ reciprocity is measured once, before `W_q` is donated. The
driver's refusals are in the table below.

Random seeds name physical support by its logical band/k extents,
not a host transition mask or index list
(`solvers.lanczos._supported_start_block`). The existing subspace layout
constrains the logical-shaped Gaussian draw before zero-padding; physical
draw order and the supported-space exhaustion count are unchanged.

Davidson selects its lowest-energy unit starts on the distributed band
tiles. Only bounded score/index candidates are gathered; neither the full
transition-energy array nor the dense seed bank is built on host. Equal
transition energies are ordered by global transition index. Its normalized
random tail uses the same physical-shaped JAX Gaussian owner, replacing NumPy draws while keeping the public seed reproducible
and padding exactly zero. This changes the initial random vectors and may
change iteration counts; the residual tests and stored science references
are unchanged. A full physical-manifold request uses its complete unit basis.

## Dipoles and absorption

The dipole files hold velocity matrix elements. Absorption uses the position
form $d^\alpha_{cvk} = \langle ck|\hat v_\alpha|vk\rangle / (E_c - E_v)$
(`absorption_common.slice_dipole_to_bse_window`), with the energies of the
dipole file's own `band_energies`: DFT energies for `dipole.h5`, $E_{QP}$ for
`dipole_qsgw.h5`. `eqp_corrections` changes the transition energies of the Hamiltonian,
not the dipoles.

`file_io.restart_bundle.load_dipole_h5` reads selected band windows through
SlabIO onto `P(None, None, 'x', 'y')` matrix faces. Ordinary optical sources
request only their conduction/valence rectangle. A `qp_rotations_file` source
requests the **complete active square**: the same-class velocity block in
`qp_window_dipoles` contributes whenever the QP rotation mixes the occupied
and empty classes. Both terms use the shared distributed matrix product.
The stored band axis must still start at zero and cover the requested bands.
Selected windows keep legal mesh carriers; zero velocity and infinite energy
differences mark padding, including when more physical bands follow the
window on disk. No carrier slot reads a neighbouring physical file band.

Head seeds, optical contractions and independent-particle spectra keep these
faces on device. Spectra reduce only the frequency/polarization table; the
BerkeleyGW noninteracting-transition text writer transfers at most 1024
transitions at a time and only rank 0 writes. All ranks must enter that writer.
This removes a whole-file dipole read and downstream CV host copies; it does
not change the already host-owned QP rotation artifact, the densifier's
velocity preparation, or TD's active-space position model.

A `kgrid_fine` bundle carries its own dipoles (`bse_densify.densified_dipoles`)
and never slices a file (`absorption_common.window_dipoles` is the one source
of both). The deck WFN's velocity, unfolded in the loader's gauge, which is
the Galerkin fit's, enters the htransform's basis and is Fourier-interpolated
as $f(H)$ is (`bandstructure.orbital.interpolate_band_operator`), then
contracted with the same fine eigenvectors $U_q$ that build the densified ψ:

$$v_B(k) = C_k^{T}\, g\, v(k)\, g\, C_k^{*},\qquad
V_R = \frac{1}{N_k}\sum_k e^{2\pi i k\cdot R}\, v_B(k),\qquad
v(q) = G_q^{-1}\, U_q^\dagger\, \mathrm{Herm}\Big[\sum_R e^{-2\pi i q\cdot R} V_R\Big]\, U_q\, G_q^{-1} .$$

The input operator read selects the complete guarded **fit** window before
the parent-window gather. Its width is `nval + ncond` plus the requested
guards (`number_cond_bands_coarse` can adjust the conduction side), rather
than every band stored in the WFN or dipole file. The complete two-dimensional
energy table is retained for the unfitted-edge weighting below. This removes
the whole-file square from the densifier's read; its selected fit-square
host banks and replicated four-operator preparation remain a large-fit memory
floor. A small final BSE c/v window does not shrink that fitted operator.

The weight $g = g(\varepsilon)$ (`bse_densify.velocity_weight`) is
$1 - e^{-x^2}$, $x = (E_{\rm cut} - \varepsilon)/w$, and zero above
$E_{\rm cut}$, the lowest energy of the first band above the fit window;
$w$ is half the distance from the BSE window's top to $E_{\rm cut}$, so
$g \ge 1 - e^{-4}$ on the window, and $G_q = g$ of the window block of the
file's $f(H)$ in the fine states. When the fit window's top band meets that
band the window projector jumps where they cross and the unweighted $v$ is
not smooth in k (Si 4³→8³, 36 of 100 bands: outer-shell image 26 % against
1.9 % for $f(H)$; window-sum velocity over exact $\Delta E$ off-grid 6.1 %
rms, weighted 2.7 %).
A fit window whose top stays below every unfitted band takes $g \equiv 1$,
bit for bit the unweighted route; on-grid both are exact.

The energies are the velocity's own. On the DFT path the fine states
diagonalize the file's $f(H)$, each state's energy is its Rayleigh quotient,
Newton-inverted, and

$$E_n(q) = f^{-1}\big(U_{qn}^\dagger\,[f(H)]_{\rm file}(q)\, U_{qn}\big),\qquad
d^\alpha_{cvq} = \frac{v^\alpha_{cv}(q)}{E_c(q) - E_v(q)} .$$

Under `eqp_corrections` the fine states diagonalize the interpolated QP $f(H)$,
and the default dipoles use $v/\Delta E$ of their Rayleigh quotients. When a
strongly band-dependent QP shift mixes bands off the coarse grid, the opt-in
`dipole_position_fix` (`qp_states`; TD-aGW `[lorrax] dipole_position_fix = true`)
takes positions from the DFT $f(H)$ eigenbasis of the window (prefer the default
on near-scissor ladders where DFT window blocks mix valence/conduction; the log
prints the off-block mixing receipt either way). Per $q$, with
$F = U^\dagger [f(H)]_{\rm file} U = W\,\mathrm{diag}(\varphi)\,W^\dagger$ and
$\varepsilon = f^{-1}(\varphi)$,

$$r' = \frac{(W^\dagger v W)_{mn}}{i(\varepsilon_m - \varepsilon_n)},\qquad
\langle \tilde c|\hat r|\tilde v\rangle = (W r' W^\dagger)_{cv},\qquad
d_{cvq} = i\,\langle \tilde c|\hat r|\tilde v\rangle ,$$

exact for the c↔v pairs when $W$ does not mix the window's valence and
conduction rows (the log gives that off-block mixing, the window-sum
invariance and $\sum|d|^2$ after/before). Same-occupation pairs of $r'$ follow
`tdagw.td_system.position_from_velocity`'s rule (`mask`, default:
$1 - e^{-\Delta\varepsilon^2/2\,\mathrm{gap}^2}$ at 0.05 eV; `cut`; `cv`); they
enter $d$ only through that mixing. `full_window` also returns
`r_window`, the whole window's position in the same states (zero diagonal in
the velocity's eigenbasis; on the DFT path $v/(i\Delta E)$ with the rule), so
$d = i\,r_{\rm window}[c, v]$; `d_alpha_rq` keeps the previous dipoles. The
route label ends with the corrected form.

Dipoles and ψ share $U_q$, so no map between two sets of states, and no
gauge fit, exists, and no fine NSCF is needed. A fine WFN's own `dipole.h5`
is in that loader's gauge, which differs from the densified ψ by the random
per-(k, band) phases of an independent diagonalization; it refuses
(`GATE velocity_wfn_fingerprint`). At every fine q that is a coarse k the
fine window states span the coarse states at the window's positions in
the fH's own energy order (QP under `eqp_corrections`, which can move a band across
a window edge: MoS₂ 9×9 at Γ), and the interpolated operators reproduce
the coarse ones in them (`GATE densified_dipole_on_grid`); the
log also gives each velocity image's outer-shell locality beside $f(H)$'s,
the signature of a velocity in another gauge. Their accuracy is the
densified ψ's: the guard bands and rank that converge ψ converge the dipoles.
On MoS₂ 9×9→12×12 (DFT fH) the window dipoles match the fine NSCF's own
`dipole.h5` to 6e-6 at shared k and to 0.8 % rms off them (Frobenius norm
per k, 2 % max), and the ε₂ of the SR/LR densified BSE is 2.0 % rms of
the direct 12×12 peak.

Under `qp_rotations_file` the dipoles come from the same `window_dipoles`, after
the same k-grid and WFN-stamp checks, and the velocity is the
interband-commutator QP velocity of
[QP velocity §7](../theory/qp-velocity.md#7-the-heads-that-use-the-velocity),
$v^{QP} \approx v^\mathrm{DFT} + [\Delta H, \mathcal W]$ with
$\mathcal W_{mn} = v_{mn}/(E_m - E_n)$ on cross-gap pairs and zero within each
class. Writing $v^\mathrm{DFT} = [E^\mathrm{DFT}, \mathcal W] + v^\mathrm{same}$, the
QP-basis dipole $d = v^{QP}_{c'v'}/(E'_{c'} - E'_{v'})$ is exactly

$$d_{c'v'} = \big(U_c^\dagger\,\mathcal W\,U_v\big)_{c'v'}
 + \frac{\big(U_c^\dagger\,v^\mathrm{same}\,U_v\big)_{c'v'}}{E'_{c'} - E'_{v'}}
\qquad(\texttt{bse\_qp\_rotation.qp\_window\_dipoles}).$$

At $U = I$ the second term vanishes and the first is the `eqp_corrections` dipole, bit for
bit. It omits the explicit $\partial_k\Delta H$ of $D_k\Delta H$, an error first
order in $\theta$; the pure DFT velocity $U^\dagger v^\mathrm{DFT}U/\Delta E'$ would
also drop $[\Delta H, \mathcal W]$, which for a diagonal $\Delta H$ is the term
that keeps $r^{QP} = r^\mathrm{DFT}$. The dipole must carry $-i[r, V_\mathrm{NL}]$.

The Haydock recursion (`bse.absorption_haydock`, run by `bse.bse_jax` with
`haydock = true`) always uses the TDA BSE kernel, D + V − W. It seeds one
Lanczos recursion per polarization; the seeds (the `polarization` key, default
the three axes `b1`, `b2`, `b3`; each costs one matvec per step) are one trial
block of the stack matvec. The recursion (`haydock_coefficients`) reuses the
payload's `W_R` that the eigensolve kept, in the same process. It runs 200
steps without reorthogonalization by default (converged to $\le 10^{-5}$ of max
$\varepsilon_2$ against exact sum-over-states on CrI₃ 8×8). The $\varepsilon_2$
prefactor is $16\pi^2/(V N_k n_\mathrm{spin} n_\mathrm{spinor})$ and the
continued fraction is scaled by $\lVert d\rVert^2$, as in BerkeleyGW
(`BSE/absh.f90`, `BSE/haydock.f90`).

Per-state dipoles: running `bse.bse_jax` with `write_eigenvectors = N` and
`dipole_file = dipole.h5` contracts each eigenvector with the dipole
(`absorption_common.exciton_dipoles_distributed`, blocked over each rank's own
eigenvector tile) and stores $\langle 0|\hat r_\alpha|S\rangle$ as
`exciton_data/dipoles`, shape (1, N, 3, 2), in bohr. Under `full_bse = true`
the paired $(X, Y)$ ($X^\dagger X - Y^\dagger Y = 1$) enters as
$\sum_t X_t d^*_t - Y_t d_t$: the coupling block's exchange term
$K^x_B = M V M^T$ pairs $Y$ with the conjugate pair density
(`absorption_common.exciton_dipole_projections`; the f-sum rule is the test).
Flag rules: [drivers](../drivers.md#bse-bsebse_jax).

In-plane helicity: `helicity_table` adds each written state's circular
strengths to `bse.out` (`absorption_common.inplane_helicity`, the one place
the convention lives). σ+ is the field $E(t) = E_0(\cos\omega t, \sin\omega t,
0) = \mathrm{Re}[E_0\varepsilon_+ e^{-i\omega t}]$ with
$\varepsilon_\pm = (\hat x \pm i\hat y)/\sqrt2$: it rotates x → y,
counter-clockwise seen from +z. Absorption into $|S\rangle$ goes as
$|\langle S|\varepsilon\cdot\hat r|0\rangle|^2 = |\varepsilon\cdot D^*|^2$ with
$D = \langle 0|\hat r|S\rangle$, so

$$I_\pm = \frac{|D_x \mp i D_y|^2}{2N_k},\qquad \eta = \frac{I_+ - I_-}{I_+ + I_-},$$

per unit cell in bohr² (an exciton normalized over $N_k$ points has
$|D|^2 \propto N_k$). The stored dipoles are $D$ times the global $-i$ of the
velocity form ($d = \langle c|\hat v|v\rangle/\Delta E = i\langle c|\hat r|v\rangle$)
on the native and the `kgrid_fine` routes alike, which no modulus sees; the
conjugated spelling $\langle S|\hat r|0\rangle$ would swap $I_+$ and $I_-$. On a
C3-symmetric toy the transitions into $p_\pm = (p_x \pm i p_y)/\sqrt2$ come out
pure σ± ($\langle L_z\rangle = \pm1$), and the two routes agree to 1e-14 at
shared k (`tests/unit/test_unit_bse_dipoles_and_helicity.py`). Within a degenerate multiplet only
the multiplet sums of $I_\pm$ are basis independent. A TD-aGW σ± drive uses the
same field ([TD-aGW end to end](../how-to/td-agw-workflow.md#circular-drives)).

## Outputs

- `bse.out`: the run report of the eigensolve (`--report-file`). For each spectrum file it
  says the broadening profile and width; for `absorption_eh.dat` it also says the number of states the
  file sums and the energy below which it is complete; it lists `eigenvalues*_noeh.dat`.
- `eigenvectors.h5` (`write_eigenvectors`), rank 0, BerkeleyGW layout
  (`src/bse/eigenvectors.h5.spec`) through `bse_window.write_eigenvectors_stream`:
  `exciton_data/eigenvalues` in eV; `exciton_data/eigenvectors`
  (1, N, N_k, n_c, n_v, 1, 2); full BSE adds `eigenvectors_coupling` (Y). The
  file follows BerkeleyGW's index conventions, which differ from LORRAX's
  internal ones: the valence axis is reversed (BerkeleyGW `iv = 1` is the
  highest valence band, LORRAX `v = 0` the lowest; the conduction axis is the
  same), eigenvalues are in eV (Ry internally), and the Fortran shape
  `[scalar, ns, nv, nc, nk, N, nq]` reads through h5py as
  `(nq, N, nk, nc, nv, ns, 2)`. BerkeleyGW's `vmtxel` flat index is
  `is + (iv−1 + (ic−1 + (ik−1)·nc)·nv)·nspin`, k slowest and v fastest.
  Compare eigenvectors between codes only through gauge-invariant
  quantities ($\sum|A_{cvk}|^2$ per state, manifold-summed
  $|\langle 0|\hat r|S\rangle|^2$, ε₂): each code fixes its own phase per
  $(c, v, k)$. The writer refuses to trim
  nonzero amplitude when the declared window is narrower than the solved one.
  Under `qp_rotations_file` the amplitudes are on QP states and `exciton_header`
  carries `transition_basis = qp_rotations` and `qp_rotations_file`; `nv`/`nc`
  then do not index `dipole.h5`.
- `exciton_gradient.h5` (`exciton_weights`), for the forces on the atoms
  ([equations](../theory/exciton-forces.md#kernel)), energies in Ry, bands in the order of the WFN: `density_matrix`
  (N_k, n, n) of the window; `density` (N_k, bands), its diagonal, for all bands up to the top of the window; `energies` (N_k, n) of the
  one-particle part; `amplitudes` (S, c, v, N_k) of the excitons whose `exciton_weights` are not zero; `pair_distribution` (N_k, N_μ, N_μ), electron at the first point, hole at the second, one
  matrix per lattice vector, with the energies `omega` = `bands` + `exchange` + `direct` and the factor `exchange_weight` of the exchange as attributes. The amplitudes carry the phases of
  the orbitals, so the force pass needs the same WFN.
- `absorption_haydock.h5` (ε₂, ε₁, `jdos`, α, β, norms; with `no_eps1 = true` the
  ε₁ dataset is ones) and one `absorption_haydock_<pol>_eh.dat` per
  polarization, `<pol>` = `b1`, `b2`, `b3`. Column 4 of the text files is headed
  `eps2(omega) without electron-hole interaction`. With `--out-prefix P` every
  Haydock file is named `P_haydock…`.

## W_BSE: the ladder in GW screening

`screening_diagrams = w_bse` is a GW option: $\Sigma$ uses the ladder-corrected
screened interaction $W^c(z) = C(z - H)^{-1}B$, with density vertices at both
ends and the static RPA direct rung $-W^{\rm RPA}(0)$ in $H$
(`gw.screening_bse`, `bse.w_ladder`). The stage persists the static RPA $W(0)$
and solves the BSE resolvent across irreducible $q$ and frequencies $z$.
Keys, supported modes, and parse refusals live in the
[input reference](../input_reference.md). This changes the screening inside
$\Sigma = iGW$; it does not add a matching self-energy vertex or close the
self-consistent Hedin equations. Solver, preconditioner, probing, and memory
mechanics are documented below after the physical formulation and applicability
contracts.

### Physical resonant and antiresonant branches

At stored $+q$ use the two physical transitions

$$
R=(m=c,k+q;n=v,k),\qquad A=(m=v,k+q;n=c,k).
$$

Let $I$ run over both branches, $\eta_I=f_{n_I}-f_{m_I}$ ($+1$ on R,
$-1$ on A), $D_{II}=\epsilon_{m_I}-\epsilon_{n_I}$, and
$F_I(\mu)=\sum_s\overline{\psi_{m_I}(\mu,s)}\psi_{n_I}(\mu,s)$.
The antiresonant diagonal is negative and its orbitals differ from R.
With uniform full-zone k weights the physical density operator is

$$
H=D+\eta(K^{\rm H}-K^{\rm d}),\qquad
K^{\rm H}=\frac{g}{N_k}FV_qF^\dagger,
\qquad B=\frac{1}{\sqrt{N_k}}\eta FV_q,\qquad
C=\frac{g}{\sqrt{N_k}}V_qF^\dagger.
$$

$g$ is the shared exchange spin weight (2 for closed-shell scalar charge,
1 for spinors). Density screening explicitly selects this charge operator
for its matvec, preconditioner, readout and head, independently of an optical
payload's channel. It does not add triplet response to the charge-screened
interaction. The head cache records the resolved charge spin weight, and
the bank identity records the charge convention and numerical weight;
artifacts from the former implicit global choice must be rebuilt.
All four Hartree blocks use these same vertices. For any two
physical pairs the positive direct matrix element is

$$
K^{\rm d}_{IJ}=\frac{1}{N_k}\sum_{\mu\nu ss'}
\overline{\psi_{m_I}(\mu,s)}\psi_{m_J}(\mu,s)
W^{\rm RPA}_{\mu\nu}(k_I-k_J;0)
\psi_{n_I}(\nu,s')\overline{\psi_{n_J}(\nu,s')}.
$$

This equation supplies R–R, R–A, A–R and A–A. The direct rung has no extra
singlet factor. Both shifted electron and shifted hole orbitals are loaded
at physical $k+q$; `build_finite_q_data` uses the existing roll-index owner
with argument $-q$ to obtain that gather, while keeping the tile $V_q$.
The construction needs neither real orbitals nor a band sewing matrix at
Kramers points. Arbitrary complex phases and rotations of degenerate
one-particle states must transform source, operator and readout together.

The rung uses the same k-convolution router and band-projection owner as
the optical/exciton kernels. One summed ket field and one k convolution
serve both physical bra decodes; the anti band owners move through the
existing transpose-peer collective. This shares the contraction machinery,
without identifying the two physical vertices or substituting the optical
solver's real-linear coordinate convention.

The unchanged folded RPA body remains an independent control. Setting
$K^{\rm d}=0$ in the explicit-branch response reproduces the Dyson RPA
response at every q. The former hybrid of folded density vertices and
optical direct blocks is not a valid ladder operator in complex orbital
gauges. Its results are historical, not a convention to reuse. The backend
identity is `physical-ra-exact-static-head-v2`; response banks from the former convention
must be rebuilt.

The internal transfer $k-k'=0$ screened head is distinct from the external
macroscopic Hartree channel. The restart stores the static RPA body and
screened head separately. The ladder loads the internal screened head through
the optical exact-overlap owner: $h=\mathrm{Re}(w_{\rm head})/(\Omega N_k)$
subtracts $hI$ in R–R, adds $hI$ in A–A, and contributes zero in R–A/A–R
because conduction and valence orbitals are orthogonal. Both physical
conduction operand tables use `head_shifted_eps_c`; stored DFT gaps and
dipole normalization remain unchanged. The external bare head stays omitted
until the existing macroscopic completion. The bank identity binds the actual
screened scalar, volume, k grid, G=0 vector and this policy as well as the
static dense body. Older banks must be rebuilt, without metadata migration.
The density ladder explicitly loads the native GW restart grid. Optional
`kgrid_fine` and `kgrid_fine_shift` settings for a later optical calculation
in the same deck do not change its response manifold or normalization.

### Samples, slopes and moments

Both branches remain present through the shifted solves and exact actions:

$$
W^c(z)=C(z-H)^{-1}B,\qquad
\partial_z W^c(z)=-C(z-H)^{-2}B,\qquad
\mathcal M_j=\tfrac12 CH^jB.
$$

For $s=z^2$ and $z\ne0$, the tangential slope is
$\partial_sW^c=(2z)^{-1}\partial_zW^c$. With measured time reversal,
$W^c(z)=W^c(-z)$ and $\mathcal M_0=\mathcal M_2=0$, so
$W^c(z)=2\mathcal M_1/z^2+2\mathcal M_3/z^4+\cdots$.
The bank gates the reflected solves and forbidden moments before the
even-$s$ fit. It does not average a noneven response into this model or
replace ladder slopes or moments with RPA values.

The tangential adapter samples this operator at the ordinary recipe's
complex supports, supplies its exact slopes and moments to the existing
constructor, and passes the resulting shared real poles to the unchanged
$\Sigma$ executor. At complex line supports ($\operatorname{Re} z \ne 0$),
the adapter probes only the active tangential subspace rather than building
dense $N_\mu \times N_\mu$ matrices (see
[Direct tangential line-panel probing](#direct-tangential-line-panel-probing)
below). Canonical centroid outputs are packed through the run's one
basis owner before fitting. The identity binds the branch convention,
static-rung digest, head policy and solver tolerance/iteration cap; an RPA bank or another rung cannot
authenticate as this ladder. Supported modes and parse refusals are owned by the
[input reference](../input_reference.md).

Hermite construction consumes values and slopes, so this path has a
stricter input-solve budget than the production GN-PPM ladder. Its body
uses the true-residual tolerance:
`0.1 * min(bank_rule_tolerance, abs(normalized_gram_validity))`, giving
`1e-9` for the production recipe and `1e-8` for the relaxed recipe, with
the existing 300-iteration cap. Every returned residual must meet that
requested tolerance; a solve at the cap is refused. The accuracy policy,
tolerance and cap authenticate the bank/model identity, so an older
looser bank cannot be reused. This allocates one decade below the existing
certificate budgets; it does not bound Gram error amplification. The
constructor still applies its unchanged positivity gate without PSD repair.
The GN-PPM ladder retains its `1e-6` tolerance.
The tangential scalar-head certificate below uses the existing tight Γ
reference tolerance `1e-10` for values, slopes and reflected solves.

### Macroscopic head: the same operator, restored once

The headless Γ operator already includes microscopic Hartree local fields
and the direct rung. For the velocity dipole $d=v_{cv}/\Delta=i r_{cv}$ its
matched source is $[d;\bar d]$ and readout $[d^\dagger,-d^T]$:

$$
\Xi_{ab}(z)=\frac{2}{\Omega N_k n_{\rm spin}n_{\rm spinor}}
\big[d^\dagger,-d^T\big]_a(z-H_\Gamma)^{-1}
\begin{bmatrix}d\\\bar d\end{bmatrix}_b.
$$

`head_resolvent.project_head_response` owns this readout. With both Hartree
and direct kernels disabled, the free-pair limit agrees with the direct
velocity tensor in the same units and band window. Properly matched folded
RPA coordinates remain valid;
mixing their branch sum with the physical operator does not.

Only the longitudinal symmetric part of $\Xi$ enters the scalar head.
`response_kind=micro_reducible` tells the shared head provider that its
microscopic local fields are already present. It restores the omitted
macroscopic Coulomb channel once, then performs the same 3D or slab
mini-BZ average. Applying the RPA $S+YWZ$ Schur fold again would double
count microscopic screening. No Γ head is also inserted into the body
resolvent.

For tangential `w_bse`, fresh Γ solves provide values, exact even-$s$
slopes and high-frequency moments through the same response-action owners
as the body. One prepared operator, wavefunction payload and dipole RHS
survive frequency refinement; they are not reloaded per batch. Evenness,
imaginary-axis sign, odd moments and every true solve residual are checked.
The final macroscopic completion is differentiated on the same Coulomb
quadrature, with no finite differences. If
$\Xi=C_1/z^2+C_3/z^4+\cdots$, its scalar coefficients are

$$
C^{h}_1=\langle v^2 q^T C_1q\rangle,\qquad
C^{h}_3=\langle v^2 q^T C_3q+v^3(q^T C_1q)^2\rangle .
$$

The nonlinear $C_1^2$ term is part of macroscopic completion. These
coefficients enter the common Hermite/Ritz constructor as $2\mathcal M_1$
and $2\mathcal M_3$ on one scalar port. Its convention remains
$W^c_{\rm head}(z)=\sum_p2\Omega_p B_p/(z^2-\Omega_p^2)$;
the head's inverse-frequency moment $M_1^{\rm head}=\sum_pB_p/\Omega_p^2$
is distinct from the body's high-frequency $\mathcal M_1$ above.

`ladder_head_fit` reuses the body recipe's fit/held supports, the tangential
span supports, static and imaginary-axis moment observations. Its guards
project supports within the low-energy optical edge $[0, 2E_{\mathrm{gap}}]$
onto the consumer $\eta$ with independent midpoint checks, while guarding
higher-energy continuum supports ($> 2E_{\mathrm{gap}}$) along their smooth
contour height rather than probing finite-k-mesh continuum spikes at
$\operatorname{Im} z = \eta$. Moment-quadrature
nodes remain independent observations until selected: after an inverse-moment
failure, the largest measured contribution to that error becomes one support.
This avoids near-static/infinity columns that add conditioning loss without
information. A failed physical held site becomes fitted only after failure;
its interval is bisected and the new sites are solved independently. The
inherited recipe sample cap bounds reference promotions and fresh sites.
Held roles take priority over coincident
supports from another construction. Scalar-only retention refinement may
retain more Gram directions; Gram validity, metric and zero-weight gates
remain the common constructor's. No pole or residue is repaired or pinned.

Publication requires Coulomb-normalized passivity using the same bare-head
receipt, finite positive real poles, static relative error at most `1e-10`,
inverse-moment and high-frequency errors within `bank_rule_tolerance`, and
sampled value/slope errors within `direction_cutoff`. The inverse moment's
24/48-point rule must converge; a 96-point check is available before named
refusal. These are measured support certificates, not a uniform real-axis
error theorem. Pole count follows the admitted span rather than an eight-pole
cap. All ranks use one agreed pole payload and worst-rank admission errors.
Policy version, supports, solve controls, promotions and budgets are recorded
in the head provenance; a head is rebuilt and certified even on body restart.

The response-action scalar average currently supports the production slab
polygon and the ordinary bulk mini-BZ draw (using the GPU-accelerated 3D
`scalar_resolvent_head` evaluator in [`vcoul`](../services/vcoul.md)).
Tangential `w_bse` with a full
head refuses the bulk analytic-sphere option rather than guessing its
screened response actions. The GN-PPM head path is unchanged.

### What the time-reversal gate excludes

`GATE w_bse_requires_measured_trs` (`gw.screening.refuse_w_bse_without_trs`)
refuses `w_bse` whenever `SymMaps.trs_allowed` (`WfnLoader.trs_holds`) is false,
before any basis, ζ, or V. On a two-component WFN this requires an authenticated
QE `data-file-schema.xml` beside `WFN.h5` confirming zero `t_rev = 1` ops and
negligible magnetization: it excludes (1) magnetic references (use `w_rpa` or
`w_rpa_resolvent`) and (2) nonmagnetic spinor WFNs missing their schema/SCF
evidence (stage `data-file-schema.xml` and `.save` beside `WFN.h5`; the refusal
names the class and fix). The tangential adapter repeats the gate
(`GATE ladder_tangential_representation`) because both wedge unfolding
($W_{-q}=\overline{W_q}$) and the even-$s$ tangential model ($W^c(z)=W^c(-z)$)
assume time reversal; lifting it requires an ordered-response ladder.

### Self-consistent ladder screening (`qp_solver = self_consistent`, QSGŴ)

`screening_diagrams = w_bse` is supported under `qp_solver = self_consistent`
for `compute_mode = tangential` (full-frequency QSGŴ), `cohsex`, and `gn_ppm`
on measured-TRS insulators. On every SC map $n$, the loop builds all ladder
operands live in memory from map $n$'s own rotated wavefunctions `wfns_qp`,
current QP + scissored-tail energies, freshly screened static RPA rung
$W^{\rm RPA}[G_n](0)$ and its current-map static RPA head, and (under
`head_correction = full`) map $n$'s rotated QP velocity dipoles (`sc_head_update`
in `parallel_transport`, `interband_commutator`, or `dft_velocity`, resolved
automatically from `parallel_transport.h5` / `dipole.h5` when unnamed).
Intermediate SC maps never mutate `isdf_tensors_*.h5`; each map binds its own
current-map identity (`ladder_static_w_sha256`, `ladder_static_head`, and
`ladder_head_velocity_sha256`) and rebuilds the ladder bank, certified scalar
head, and tangential poles before evaluating $\Sigma$. At SC convergence,
`run_sc_driver` persists the accepted final map's RPA static rung `W0_qmunu`
(stamped `w_rpa`), stamps `gw_screening_diagrams = w_bse`, and (on `cohsex` /
`gn_ppm`) stores `W0_ladder_qmunu` beside it.

Refusals retained under self-consistency:
- `GATE w_bse_cd_unimplemented`: `compute_mode = cd` (contour deformation streams
  the RPA Dyson $W(z)$ directly; full-frequency `w_bse` uses
  `compute_mode = tangential`).
- `GATE w_bse_sc_head_requires_velocity`: `head_correction = full` with
  `sc_head_update = off` (freezing unrotated DFT dipoles beside a QP-basis
  ladder operator is refused).
- `GATE w_bse_insulators_only` (checked on every SC map if the gap closes or
  partial occupations appear) and `GATE w_bse_requires_measured_trs`.

The live payload builder handles single-face GW wavefunction storage
(`1× psi_parent`, where `psi_mun` is omitted on square meshes) via a single
point-to-point partner swap and supports host- or disk-backed `V_q` sources
seamlessly.

### Solver mechanics: batched GMRES, 2-level deflation, and Woodbury lift

The subsections above define the physical ladder operator and its certification
gates. Internally, `bse.w_ladder` and `bse.bse_gmres` evaluate that exact
operator using four solver optimizations layered thinly over the shared BSE
matvec:

1. **Shared GPU-resident matvec and `W_R` compression.** The ladder operator
   reuses `bse_stack_matvec.make_physical_w_term` and factorized exchange
   directly rather than maintaining a separate 4-D `M`/`M_A` matvec. Its static
   $W_R$ stays GPU-resident across all frequencies and $q$-points, compressed
   automatically to real `float64` whenever verified real on the grid (with
   automatic `complex128` fallback).
2. **Batched GMRES with Rational-Krylov warm starts.** Probe columns are solved
   in blocks (up to 96 columns per batch, bounded by the outer trial tile
   budget) so every fused direct-W kernel amortizes its `W_R` load across
   multiple columns. When solving a sequence of frequencies at fixed $q$,
   previous-frequency solutions supply an initial guess $x_0$ via a small
   Rational-Krylov projection, and the initial residual $r_0$ is assembled
   analytically without an extra matvec.
3. **Frequency-independent 2-level deflation preconditioner.** A simple
   diagonal preconditioner $(z - D)^{-1}$ slows down when low-lying bound
   excitons or plasmons sit near the imaginary axis. To eliminate those slow
   modes without rebuilding a preconditioner at every frequency, `bse_gmres`
   runs one short Block-Arnoldi harvest per irreducible $q$ on the unshifted
   BSE operator $H$ (shared across all $z$ at that $q$). At each frequency $z$,
   the preconditioner applies exact diagonal inversion $(z - D)^{-1}$ corrected
   by a small low-rank Woodbury projection onto the harvested basis (with the
   left projection matrix $C_z^\dagger$ hoisted outside the GMRES inner loop).
   Because the subspace is tiny and harvested once per $q$, applying the
   preconditioner costs a negligible fraction of a BSE matvec while cutting
   GMRES iterations substantially.
4. **Woodbury lift (`route = "lift"`).** Splitting $H = H_0 + \eta K^{\rm H}$
   separates the Hartree exchange rank-$N_\mu$ term from the direct-only
   operator $H_0 = D - \eta K^{\rm d}$. Solving $(z - H_0)^{-1}$ on the
   $N_\mu$ density vertices and closing the Hartree Dyson equation
   $W^c = v T (I - T)^{-1}$ via batched LU / face GEMM removes the strong
   long-range plasmon eigenvalues from the iterative solver; at $z = 0$, the
   static response uses the exact $z = 0$ bilinear identity. The `auto` route
   selects `lift` or `plain` based on the run geometry; both compute the exact
   same operator, slopes, and moments to the requested true-residual tolerance.

### Direct tangential line-panel probing

In `compute_mode = tangential`, imaginary-axis supports supply dense
$N_\mu \times N_\mu$ matrices, whereas complex line supports
($\operatorname{Re} z \ne 0$) enter the tangential pencil only through a narrow
panel of dominant singular directions $Q$ (typically $r \sim 8\text{--}16$
columns; see [Tangential model §3](tangential_model.md#3-directions)).
Building all $N_\mu$ columns at every line support would waste most of the
solver time on discarded directions. `gw.ladder_tangential` therefore probes
each line support directly:

1. **Pure-diagonal surrogate direction finder.** At each line support $z$, a
   cheap $G_q$-invariant diagonal surrogate $W_{\rm surr}(z)$ (built without
   deflation so in-subspace plasmon modes cannot leak into the probing basis)
   identifies an oversampled set of candidate directions ($r_{\rm ov} = 12\text{--}16$).
   The probe count is automatically closed across crystal-degenerate multiplets
   so symmetry doublets or triplets are never split at the cutoff.
2. **Exact probing and Rayleigh–Ritz SVD alignment.** The exact ladder
   resolvent is solved only on those $r_{\rm ov}$ probe columns (rather than
   all $N_\mu$), and a small Rayleigh–Ritz SVD rotates the probed span onto the
   exact dominant singular vectors of $W^c_q(z)$ before trimming to the active
   rank.
3. **Per-$q$ reciprocity and zero-Solve-2 confluent slopes.** The conjugate
   line direction uses $\bar Q$ at TRIM $q$-points (where $W_q(z)$ is complex
   symmetric) and the solved output $O_1 = W^c_q(z) Q$ at non-TRIM $q$-points.
   Exact confluent slopes $\partial_z W^c_q(z) Q = -C(z - H)^{-2} B Q$ are
   evaluated directly from the two value-solve vectors via the $\Sigma_z$-bilinear
   identity, eliminating a separate second GMRES solve for slopes.
4. **Omitted held-out solves.** Because the line supports are probed directly
   and dense imaginary-axis samples already anchor the fit, redundant held-out
   sample solves are omitted (`held_samples_omitted = true`); model acceptance
   continues to enforce the exact passivity, high-frequency moment, evenness,
   and reciprocity gates.

### Memory envelope, scaling regime, and progress

`screening_diagrams = w_bse` targets modest correlated systems (up to roughly
30 atoms on a single 4-GPU NVLink node) where static $W_R$ stays GPU-resident
throughout the solve rather than streaming over PCIe or disk. Before launching
the resolvent loop, `w_ladder` evaluates the live memory envelope (`W_R`, trial
and Krylov blocks, and Woodbury workspace) and refuses upfront with
`GATE w_bse_memory_limit` — reporting the measured footprint and practical
remedies — rather than silently hitting an out-of-memory failure mid-solve.
With direct line probing active, dense imaginary-axis solves account for the
majority (~70%) of `w_bse` runtime.

Progress and timing telemetry follow the standard GW/BSE format: the stage logs
its operator dimensions, route, tolerance, and cap once, followed by per-block
and per-`q` `ResolventProgress` / `LoopProgress` updates (GMRES mean/max
iterations, worst true residual, wall time, and ETA) and a stage timing summary.

## Refusals

| refusal | where | condition |
|---|---|---|
| `GATE bse_restart_ambiguous` | `restart_bundle._find_restart_file` | more than one `isdf_tensors_*.h5` in the run directory and its `tmp/` |
| `GATE bse_requires_screened_w0` | `restart_bundle.read_bse_payload` | no stored W0 and no rebuilt one |
| `GATE w0_series` | `restart_bundle.require_w0_series` (the ladder rung `w_ladder.require_rpa_rung`, `epsmat_export.open_export_source`, `bse.bse_w_exact`, `bsemat_export.export_w0_provenance`) | a stored `W0_qmunu` whose `screening_diagrams` is not the series the consumer needs (an unstamped file reads as `w_rpa`) |
| `GATE w0_series_torn` | the same | `W0_qmunu`, `whead` and `W0_lr` stamped with different series |
| `GATE bse_ladder_w0` | `restart_bundle.require_ladder_w0` (`bse_loading`, `read_bse_payload`) | `bse_screening_diagrams = w_bse` on a file without a ready `W0_ladder_qmunu` stamped `w_bse` and its `whead_ladder`, or with a rebuilt static W |
| `GATE bse_ladder_w0_fine_grid` | `bse_loading.load_bse_data_from_restart_sharded` | `bse_screening_diagrams = w_bse` with `kgrid_fine` |
| `GATE w_bse_bispinor_uncertified` | `gw_config.refuse_unsupported_screening_diagrams` (GW parse) | `screening_diagrams = w_bse` with `bispinor = true`: the ladder is certified on scalar and two-component references only |
| `GATE w_bse_memory_limit` | `bse.w_ladder` (pre-solve memory guard) | GPU-resident `W_R` plus batched GMRES / Krylov / lift scratch exceeds the single-node device memory envelope |
| `GATE w_bse_cd_unimplemented` | `gw_config.refuse_unsupported_screening_diagrams` | `screening_diagrams = w_bse` with `compute_mode = cd` (use `compute_mode = tangential`, or keep `screening_diagrams = w_rpa` under `cd`) |
| `GATE w_bse_sc_head_requires_velocity` | `gw_config` / `gw.sc_iteration` | `screening_diagrams = w_bse` under `qp_solver = self_consistent` with `head_correction = full` and `sc_head_update = off` |
| `GATE ladder_tangential_reciprocity` | `bse.w_ladder` | TRIM transpose symmetry or non-TRIM reciprocity violation on probed tangential ladder panels |
| `GATE bsemat_ladder_w0` | `bsemat_export.export_w0_provenance` | the bsemat export with `bse_screening_diagrams = w_bse`: the export's head split reads the RPA head tensor and wings |
| `GATE bse_static_w_inputs` | `static_screening.build_static_w_from_restart` | a rebuild without `-i` |
| `GATE bse_static_w_bispinor_sectors` | the same | a four-current bundle without W0: the BSE has no packed CC/CT/TC/TT handoff, and a scalar rebuild would omit the coupled sectors |
| `GATE bse_static_w_sc_state` | the same | a QSGW deck without final-map W0: the parent WFN is the DFT state |
| `GATE bse_static_w_provenance` | the same | the bundle has no WFN/centroid receipt |
| `GATE bse_static_w_head_vector` | `bse_loading.load_bse_data_from_restart_sharded` | a rebuild on a bundle without `G0_mu_nu` |
| `GATE dipole_basis` | `file_io.dipole.require_dipole_basis` | a dipole whose `basis` stamp (`dft` or `qp`; an unstamped file reads `dft`) differs from the basis of the WFN's ψ, e.g. `dipole_qsgw.h5` with a DFT WFN |
| `GATE dipole_k_grid` | `file_io.dipole.require_dipole_k_grid` | a dipole whose k list is not the bundle's (another grid's file) |
| `GATE velocity_wfn_fingerprint` | `file_io.dipole.require_dipole_wfn_fingerprint` (from `velocity_stamp` and `absorption_common.window_dipoles`) | a `dipole_file` that is not the deck WFN's: under `kgrid_fine` e.g. the fine grid's own `dipole.h5` (read before the htransform fit); on an undensified run another WFN's file with the same k list, or a file with no `prov_wfn_sha256` |
| `GATE densified_dipoles` | `absorption_common.window_dipoles` | a `kgrid_fine` bundle whose dipoles were not built from `dipole_file` (loaded without `velocity_file`) |
| `GATE densified_velocity_bands` | `bse_densify.densified_dipoles` | a velocity file with fewer bands than the htransform window |
| `GATE densified_velocity_weight` | `bse_densify.densified_dipoles` | an unfitted band reaching the BSE window's top, or a velocity weight below 1e-3 of its maximum in the fine window |
| `GATE dipole_band_window` | `file_io.dipole.require_dipole_bands` (`absorption_common.window_dipoles` and `slice_dipole_to_bse_window`, `gw.qsgw_head.head_source`) | a `dipole.h5` whose stored bands (`band_min`/`band_max`, else `[0, nb)`) do not cover the window from band 0 |
| `GATE densified_position_gap` | `bse_densify.densified_dipoles` | `eqp_corrections` fine states whose DFT eigenbasis puts a conduction row at or below a valence row |
| `GATE densified_pair_rule` | `bse_densify.densified_dipoles` | a pair rule other than `mask`, `cut`, `cv` |
| `GATE densified_dipole_gap` | the same | a non-positive $E_c - E_v$ in the velocity's own energies |
| `GATE densified_dipole_on_grid` | the same | the on-grid identities fail: a fine q list, band window or contraction that is not the htransform's |
| `BseWindowOutsideZetaTrainingError` | `bse_window.assert_bse_window_in_zeta_training` | a window band outside the ζ fit legs |
| `GATE bse_qp_rotation_block` | `bse_qp_rotation.load_qp_rotation` | a QP block $[q_0, q_1)$ outside the ζ fit legs or the stored bands: a sliced eigenvector matrix is not unitary |
| `GATE bse_qp_window_outside_block` | `bse_qp_rotation.qp_window_from_artifact` | a window, or its occupied boundary, outside the QP block |
| `GATE bse_qp_k_order` | `bse_qp_rotation.load_qp_rotation` | a symmetry-service full-BZ list that is not the BSE's C-order grid |
| `GATE bse_qp_star_tables` | the same | a wedge-stored artifact whose unfold tables are not the WFN's |
| `GATE bse_qp_star_gauge` | the same; `bse_qp_rotation.certify_star_gauge` | an artifact $H_{QP}(k)$, or a restart centroid band matrix of 1 or $\sigma_z$, that misses its (anti)unitary star image by more than $10^{-10}$ |
| `GATE bse_qp_dipole_velocity` | `absorption_common.window_dipoles` | `qp_rotations_file` with `dipole_file` pointing to a momentum-only (`skip_vnl`) dipole |
| `GATE bse_qp_rotations_k_grid` | `bse_loading.load_bse_data_from_restart_sharded` | `qp_rotations_file` with `kgrid_fine` and the TD-aGW full-window velocity |
| `GATE eqp_star_spread` | `restart_bundle.apply_eqp_corrections` (`_eqp_on_full_bz`) | an `eqp_corrections` file whose QP shifts $E_{QP} - E_{DFT}$, averaged over each DFT multiplet, differ across a symmetry star by more than 1 meV (`EQP_STAR_SPREAD_TOL_EV`); the message names the band, its multiplet and the two k. Per-band values are applied as given |
| `GATE eqp_full_zone_count`, eqp k coverage | the same | an `eqp_corrections` file with more blocks than the full BZ; a full-zone-sized file in which some full-BZ k matches no block or two (crystal coordinates mod G to 1e-6); a file that is neither the wedge nor the full zone |
| two QP descriptions | `bse_jax.parse_args`, `file_io.qp_wfn.refuse_conflicting_qp_state_sources` | `eqp_corrections` with `qp_rotations_file`; a rotation on a QP WFN deck or on a restart from another WFN |
| band-window degeneracy | `common.band_degeneracy.resolve_band_window` | a window edge inside a multiplet under `band_degeneracy = strict` |
| route-ignored flag | `bse_jax.parse_args` | a flag set on a route that does not read it; a retired flag |
| non-TDA reciprocity preflight | `bse_nontda.check_restart_reciprocity` (also run by `bse.exciton_bands` under `full_bse`) | `full_bse = true`, with W on: a restart whose W fails the q ↔ −q reciprocity check, before the dense build |
| non-TDA dense size | `bse_nontda` (`_DENSE_N_MAX`) | `full_bse = true` with `full_bse_solver = dense` at N = n_c,pad · n_v,pad · N_k > 4096; the message names `full_bse_solver = davidson`, which has no size limit |
| `GATE nontda_coupling_symmetric` | `bse_nontda.refuse_asymmetric_coupling`, on both dense solves at $Q = 0$ (not at a finite pair momentum, where $B$ has no symmetry) | the coupling block $B$ is not complex symmetric: $\lVert B - B^{\mathsf T}\rVert / \lVert B\rVert$ above $10^{-6}$ (a structural check, not a convergence tolerance); the message names `check_restart_reciprocity` |
| `GATE nontda_davidson_converged` | `bse_nontda.refuse_unconverged_davidson` | `full_bse_solver = davidson`: any stop but CONVERGED at `davidson_tol_mev` (the cap `solver_max_iter`, a stall, no new directions), or a pair normalisation $\lvert X_i^\dagger X_j - Y_i^\dagger Y_j - \delta_{ij}\rvert$ above $10^{-8}$; before anything is written |
| `GATE sp_davidson_definite` | `solvers.bse_sp_davidson.sp_davidson` | `full_bse_solver = davidson` with `full_bse_instability = refuse` (the default): the projected stability matrix is not positive definite, so $\mathcal K$ is not; the message gives the measured $\lambda_{\min}$ in Ry and names `full_bse_instability = continue` |
| `GATE sp_davidson_operator` | the same | $\mathrm{Re}(P^\dagger M P)$ of a block asymmetric beyond $10^{-8}$: $A$ is not Hermitian or $B$ not symmetric (the dense route's `GATE nontda_coupling_symmetric`, measured on the applied operator); in the unpaired form $P^\dagger\mathcal K P$ not Hermitian |
| `GATE sp_davidson_start` | `solvers.bse_sp_davidson.sp_davidson` | a start block $[X_0, iX_0]$ that is rank deficient over the reals; the message gives the rank |
| `GATE sp_davidson_finite` | the same | an operator or preconditioner output with NaN or Inf |
| `GATE sp_davidson_argument` | the same | `on_indefinite`, `tol`, `margin_lock`, `max_iter`, `n_converge`, the start block's dtype or its row count out of range; the message gives the value and the range |
| `GATE nontda_davidson_block` | `bse_nontda._solve_nontda_davidson` | `full_bse_instability = continue` with fewer margin roots than unstable or non-positive roots found |
| `GATE nontda_route_option` | `bse_nontda.solve_bse_nontda_sharded`, `bse_solve.solve_bse_sharded` | an unknown solver or option name, or an option another full-BSE route reads (`davidson_*` or `on_indefinite` on the dense solve; `solver='matrixfree'`, retired 2026-11-27, is an unknown solver); `bse_jax` refuses the matching deck keys at parse time |
| `GATE nontda_lower_row` | `bse_nontda.solve_nontda_definite_pencil` | the dense solve at a finite pair momentum: $A_{\rm low}$ not Hermitian, or $B_{\rm low} \ne B^\dagger$, to $10^{-6}$ (relative); the two rows are built from the payload's and the partner's orbitals with one kernel, and disagree when $W$ is not conjugate-reciprocal, $V(Q)$ is not Hermitian or the partner orbitals are not the payload's bands at the other momentum |
| `GATE exb_full_bse_key` | `bse.exciton_bands._check_full_bse_keys` | `full_bse_solver` or `full_bse_instability` without `full_bse = true`; `full_bse_instability`, `davidson_tol_mev` or `solver_max_iter` with `full_bse_solver = dense` |
| `GATE exb_unserved_key` | `bse.exciton_bands.deck_settings` | `qp_rotations_file` or `highest_occupied_band` named (and not false) in an exciton-bands input file: `bse.bse_jax` keys that change the Hamiltonian and that this driver does not read |
| `GATE exb_full_bse_valence_window` | `bse.exciton_bands._htransform_window` | `full_bse = true` with `nval` below `number_val_bands_fine`: the htransform must fit the BSE valence bands for the antiresonant pair's hole state |
| `GATE bse_w_block_operand` | `bse_stack_matvec.plan_w_blocks` | an 8 × 8 (μ, ν) W-term block whose outer-load handler call still has an operand of $2^{31}$ elements or more (a k grid near $8\cdot 10^6$ points at $n_s$ = 2) |
| `GATE bse_retired_key` | `bse_deck` (`bse.bsemat_cli` too) | an input key or `solver` value of a retired route (the Lanczos routes, FEAST, the KPM density of states); the message names the replacement |
| `GATE bse_retired_entry` | `absorption_haydock` (as `__main__`) | `python -m bse.absorption_haydock`; the message names `haydock = true` in the input file of `bse.bse_jax` |
| `GATE bse_band_count` | `bse_loading.require_band_counts` | `number_val_bands_fine` or `number_cond_bands_fine` (`number_val_bands`, `number_cond_bands` for the kernel export) above the valence or conduction bands the ISDF tensor file holds; the message gives the most it holds on each side |
| `GATE bse_head_override` | `bse_head` | `vhead` or `whead_0freq` in the input file with an empty or non-numeric value |
| `GATE bse_q0_head` | `bse_loading.load_bse_data_from_restart_sharded` | the ISDF tensor file lacks a piece of the $q = 0$ head the load needs: the head vector `G0_mu_nu`, the cell volume, or a head value; the message names the piece |
| `GATE exb_htransform_on_grid` | `bse.exciton_bands` (the on-grid check of the htransform conduction cache) | the largest on-grid conduction-energy error $\max\lvert\Delta\varepsilon_c\rvert$ at or above 0.05 Ry, or a smallest overlap singular value at or below 0.5, against the stored grid; the message gives both numbers |

## Limits

- Occupations are an operator and solver capability, not an input key. The loader splits the
  bands at one integer (`highest_occupied_band`, else the WFN's electron count), so a window in
  which a partially filled band is both a valence and a conduction band cannot be loaded, and the
  occupations are not read from the WFN. A Python caller that builds the payload sets
  `occupation_weights` (and the partner's at a finite pair momentum). Per-state dipoles and
  spectra do not carry $\sqrt{\Delta f}$.
- At a finite pair momentum the Davidson searches the roots of positive type from a start block
  $[X_0; 0]$. Its stability margin $\lambda_{\min}$ is a bound from above on
  $\lambda_{\min}(\mathcal K)$ over the space it built: an instability that shows only as a root
  of negative type at $\Omega \ge 0$ (a non-positive root of the $-Q$ problem) is not searched
  for, and `full_bse_instability = refuse` then does not fire. In a crystal with inversion or
  time reversal $\Omega_i(-Q) = \Omega_i(Q)$, the same instability is the lowest root of
  positive type at $Q$, and it is found. The dense solve tests $\mathcal K$ itself.

- **Four-current bundles:** read only with stored charge-sector $W_{CC}(0)$
  (no packed CC/CT/TC/TT rebuild or handoff; CT/TC/TT never enter BSE).
- **QP states:** `eqp_corrections` updates energies only; `qp_rotations_file`
  rotates $\psi$ on the native grid (or nodal $f(H_{QP})$ under `kgrid_fine`,
  refusing TD-aGW full-window velocity); a restart built from `WFN_qp.h5`
  rebuilds $W$ in the QP basis.
- **Full BSE & finite-$Q$ scope:** `full_bse_solver = dense` caps at
  $N \le 4096$ (`_DENSE_N_MAX`); `davidson` has no size cap. Finite-$Q$ full BSE
  lives in `bse.exciton_bands` only (where `qp_rotations_file` and
  `highest_occupied_band` refuse), and off-grid $Q$ with `head_tensor` reuses
  the TDA $Q$-independent dipole operand (covered by CPU tests and the H₂⁻
  hsuite fixture).
- `screening_diagrams = w_bse` with `compute_mode = cd`, or
  `screening_diagrams = w_rpa_resolvent` with `compute_mode = tangential` or
  `cd`, refuses at setup (`GATE parent_screening_diagrams`,
  `file_io/restart_bundle.py`).
