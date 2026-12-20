# Contour-deformation frequency integration of $\Sigma_c$ (`gw.cd`)

Activated by `compute_mode = cd` (legacy INI) or `[gw] frequency_dependence = "cd"`
(or `"contour_deformation"`) in `lorrax.in` / `lorrax.toml` (`src/common/deck_toml.py`).
Evaluates $\Sigma_c$ directly on the ISDF screened interaction $W(z)$ ($\chi^0$
from bank quadrature) rather than a pole model. Dispatch
(`gw.sigma_dispatch._compute_mpa_sigma`), $\eta$, Fermi reference, occupations,
and finalizer (`finalize_dynamic_sigma`) are shared with the dynamic-$\Sigma$
path. This is LORRAX's only CD implementation; $\chi^0$ is never a Lehmann sum
(`compute_chi0_direct_fractional(ordered=True)` is a test reference only).

## Contour identity & component owners

For pair $(k, k-q)$, intermediate band $l$, $x = \omega_E - \varepsilon_l(k-q)$,
$a[k,m,n,l] = -(1/N_k)\langle k m,l|W_{c,q}(z)|k n,l\rangle$, and
$d = \langle\cdots|dW_{c,q}/ds|\cdots\rangle$ ($s = z^2$), with one broadening
$\eta =$ `sigma_regularization_ev` (Ry):

$$\Sigma_c(E) = A(E) + \sum_i I_i(E) - S_A(E) + \sum_j R_j(E)$$

- **$I_i$:** imaginary axis $z = iu_i$ via two-panel Gauss–Legendre under
  $u = \eta\tan\theta$ (`gw.cd.rule`, `cd_imaginary_nodes`).
- **$A, S_A$:** two-pole anchor fitted to $W_c, dW_c/ds$ at $z = i\eta$
  ($\beta = 0.5, 4\text{ eV}$), integrated analytically with its node sum subtracted.
- **$R_j$:** real-axis residues on knots $z_j = jh + i\eta$ (`cd_knot_step_ev`,
  $h \le \eta/4$) by cubic Hermite interpolation in $|x|$ ($d/dx = 2z\,d/ds$);
  $x \ge 0$ reads $W_{c,q}$, $x < 0$ reads $W_{c,-q}^T$. Live residues past the
  last knot refuse. Laws live in `gw.cd.laws`.

| Quantity | Owner |
|---|---|
| $\chi^0(z)$ at nodes & knots | `gw.cd.sigma.bank_chi0` with rules from `gw.cd.chi0_rules` (insulator imaginary windows: `minimax.response_laplace_rule` with bank-tree/even-only fallback; knot windows: `response_bank.response_quadrature` at `cd_chi0_rule_capacity`, evaluated by `integrate_response_group(ordered=True)`) |
| $d\chi^0/ds$ at knots | 9-point central $d/dx$ on the knot grid divided by $2z$ (rolling ghost knots across chunks) |
| $W_c$, $dW_c/ds$ | `gw.cd.sigma.build_dyson_kernels` ($X = \mathrm{pref}\cdot H\chi H$, $W_c = HX(1-X)^{-1}H$, $dW_c/ds = W(\mathrm{pref}\cdot d\chi)W$) via local batched LU over flat `(q, z)` |
| $q$-star / $k$-star unfolds | `symmetry_maps.QirrOperator.unfold` (`pair_transpose`) and `unfold_file_wedge_band_operator` (`transpose`) |
| Band contraction | `gw.cd.sigma.build_contraction_kernels`: one `shard_map` over $q$, recomputing $\rho_q$ per band tile from per-rank pair slabs |

## Banded residue rows, streaming & memory

- **Banded residues (`residue_band_tables`).** Each Hermite residue reads only
  its two bracketing knots (`laws.HERMITE_STENCIL`, widened by 1 knot each
  side). Host bit-tables list live $(q,k,l)$ bands per chunk and branch, padded
  to `BAND_RUNG = 8` with zero weights so kernels compile once per distinct
  $(L_+, L_-)$ pair and skip dead chunks/branches (`cd_sigma_receipt.json`
  records `residue_bands`).
- **Chunk & band-tile streaming.** $W(z)$ is never stored. Chunks size via
  `runtime.tiles.tile_units` from per-unit bytes: imaginary
  $16 n^2(2N_{q,\mathrm{irr}} + N_q)/P$ and real
  $16 n^2(5N_{q,\mathrm{irr}} + 2N_q)/P$ (`knot_chunk`, zero-padded to a
  multiple of $P$ on `(q, z)` via `qz_flat_programs`). The rank owning $W_{q'}$
  handles both $+q'$ ($x \ge 0$) and $-q'$ ($x < 0$) without gathering $W_{-q}$.
  The $l$-sum scans `LORRAX_CD_BAND_TILE` bands (automatic by default via
  `band_bytes_per_unit`; legacy deck key `cd_band_tile` is retired).
- **Carriers, plan & checkpoints.** `pair_psi_slabs` builds $q$-sharded
  $\psi_{k-q,l}$ slabs one band block at a time (`carrier_band_blocks`); Coulomb
  roots $H$ stay on the face and map via `roots_qz`. `cd_memory_plan` logs
  resident and phase peaks. `cd_own_energy_band_min` narrows own-energy
  diagonals and `auto` reach. `cd_checkpoint = write | resume` (`CdCheckpoint`,
  `tmp/cd_checkpoint.h5`) checkpoints the six accumulators per chunk and replays
  FD-9 ghost tails on resume. `LORRAX_CD_STOP_AFTER` stops timing probes early
  with `cd_stop_receipt.json`.

## Refusals & rank-0 outputs

- **Parse-time gates (`gw_config._resolve_cd_inputs`):** `GATE cd_applicability`
  (requires `compute_mode = cd` and `screening_diagrams = w_rpa`; pole/bank
  keys refuse inside CD and `cd_*` keys refuse outside it),
  `GATE cd_self_consistent_unimplemented` (one-shot only),
  `GATE cd_head_unimplemented` (`head_correction = off` only),
  `GATE cd_band_extrapolation_unimplemented`, `GATE cd_single_eta`,
  `GATE cd_knot_step` ($h \le \eta/4$), `GATE cd_imaginary_nodes` ($\ge 5$),
  `GATE cd_residue_reach`, `GATE cd_chi0_rule_tolerance`,
  `GATE cd_chi0_rule_capacity`, `GATE cd_chi0_band_windows` /
  `GATE cd_chi0_band_windows_metal` (`auto` is insulator-only),
  `GATE cd_chi0_remote_margin_ev`, `GATE cd_own_energy_band_min`,
  `GATE cd_checkpoint`.
- **Runtime gates (`gw.cd.sigma`, `gw.cd.chi0_rules`):** `GATE cd_stop_after`,
  `GATE cd_residue_reach` / `cd_residue_coverage`, `GATE cd_chi0_rule*` /
  `cd_chi0_rules_identity` / `cd_chi0_point_unplanned` / `cd_chi0_band_windows`,
  `GATE cd_vq_wedge`, `GATE cd_coulomb_psd`, `GATE cd_sigma_x_identity`
  ($\le 10^{-3}\text{ meV}$), `GATE cd_finite`, `GATE cd_on_shell_{lookup,axis,shape}`.
- **Rank-0 outputs:** `cd_sigma_own_energy.npz`, `cd_sigma_receipt.json`,
  `cd_leak_ledger.csv`, optional `cd_chi0_rules.pkl` / `tmp/cd_checkpoint.h5` /
  `cd_stop_receipt.json`, plus `LORRAX_CD_STAR_CERTIFICATE=N` diagnostics.

## $\chi^0$ rules & band windows (`gw.cd.chi0_rules`)

One rule request per chunk window (including FD-9 ghosts). Precompute wide
decks on a CPU node using the geometry printed on `chi0 rule geometry` (supports
`--windows` partial builds + `--merge`, identity-checked via `cd_chi0_rules_file`):

```bash
python -m gw.cd.chi0_rules --wfn WFN.h5 --nocc N --nb-chi NB --b4-logical NB \
  --knots J --ndev P --nq-irr NQ --nk NK --n-packed N_MU --knot-chunk C \
  --imaginary-nodes 96 --eta-ev 0.25 --knot-step-ev 0.0625 [--time-reversal] \
  --tolerance 1e-8 --band-windows auto --out cd_chi0_rules.pkl
```

With `cd_chi0_band_windows = auto` (insulators), each knot window splits pairs
at $R = \max|\mathrm{Re}\,z|$ and margin $m =$ `cd_chi0_remote_margin_ev`
(cutoff $c$ above $E_{\mathrm{VBM}} + R + m$, semicore $s$ below
$E_{\mathrm{CBM}} - (R + m)$):

| Window | Occupied $\times$ empty bands | Rule |
|---|---|---|
| crossing | $[s, n_{\mathrm{occ}}) \times [n_{\mathrm{occ}}, c)$ | `minimax.response_imaginary_rule` ($t = is$, $O(1)$ mass, $\le 2\times$ `cd_chi0_rule_capacity`) |
| remote valence | $[s, n_{\mathrm{occ}}) \times [c, n_b)$ | `minimax.response_laplace_rule` (even-only fallback under TRS) |
| remote semicore | $[0, s) \times [n_{\mathrm{occ}}, n_b)$ | `minimax.response_laplace_rule` (same) |
