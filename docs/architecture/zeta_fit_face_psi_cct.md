# ζ fitting on raw-parent faces

`gw.gw_init.fit_zeta` decides reuse separately for the charge family and (under
`bispinor`) the three current channels. Each fresh fit calls
`gw.isdf_fitting.fit_zeta_to_h5` once per family on a typed `CentroidKUnfoldPlan`
and packed raw-parent faces (no full-k fallback). This page owns the normal
equations ($C_q$, completion, pad exclusion), factor and back-solve, and
centroid ordering; every right-hand side runs on [route G](zeta_fit_mubatch.md).
Theory: [ISDF](../theory/isdf-zeta-vq.md).

## Carriers and band windows

On square non-bispinor meshes (`p_x = p_y`), GW holds **permanent `1× psi_parent`**
(`psi_nmu[parent, band, spin, mu]` at `P(None, 'x', None, 'y')`; `psi_mun = None`),
and `isdf.core.c_q_from_psi_sm` contracts directly on `psi_nmu` via 4D
`distrib_la.panel_matmul`. Bispinor and non-square meshes retain both
orientations (`psi_mun[parent, spin, mu, band]` and `psi_nmu`). The shared
sampler masks logical centroids and pads once before face reshards; left/right
band windows are 0/1 weights over the padded band extent (pseudobands refuse).

## C_q on the parents

`isdf.core.c_q_from_psi_sm` builds the metric with planned face GEMMs (4D
`panel_matmul` on `1× psi_parent`, or `distrib_la.gemm_plan` with `warmup=False`
on `2×` faces) and parent-load k-convolution (`ffi.fft.make_fused_conv_kparent`,
centroid-major):

```text
D^X_k̄(μ a, ν b) = Σ_n w^X_n ψ_{n k̄ a}(r_μ) conj ψ_{n k̄ b}(r_ν)          X = L, R
C_q(μ, ν)       = Σ_k Σ_ab D^L_{k,ab}(μ, ν) conj D^R_{k+q,ab}(μ, ν)
```

Each Y column tile is a union of whole centroid orbits on that Y owner
(`mu_batch_tables`). Under tight budgets (`b_host_staged=True`), column tiles
stream directly into `QHostSpill` or `QDiskSpill` (zero monolithic `Q·M` GPU
allocation); small fits keep the one-tile face route. The chooser tests orbit
bins using the compiled executable's `temp + output - alias` against agreed
room before allocating `C_q`; vertices and q/neg-q maps stay traced runtime
operands. For four-spinor fits, `CentroidKUnfoldPlan.dirac_halves` accumulates
the four Dirac-half pairs `(h, g)` sequentially (`16·n_parent·4·(μ/Px)·tile`
bytes/rank) so no 4-spinor parent matrix is materialized.

Cost per fit: $2\,n_p\,n_s^2\,\mu^2\,n_b / P$ GEMM MACs plus
$O(\mu^2 n_s^2 N_k \log N_k / P)$ correlation.

## Normal equations

1. **LR+RL completion.** Asymmetric charge windows (L: occ + Σ cond; R: Σ occ +
   empty) add $\overline{C_{-q}}$ to $C_q$ (`symmetry_maps.q_negation_index`),
   matching $Z$'s completion (for currents, per Cartesian pair before circular
   weights combine them).
2. **q selection.** Orbit-closed centroid sets store only the IBZ q rows
   (`resolve_qgrid_symmetry_tables`); non-closed charge sets store full q (and
   current channels refuse because four-current $V_q$ assumes IBZ ζ).
3. **Pad handling.** Orbit-packed centroids interleave exact-zero pad slots on
   every shard (`meta.mu_solve_extent`).
   - **Charge (`isdf.cplus.factor_from_eigh`):** passes `pad_mask` / `n_logical`
     explicitly so zero-padded rows/columns are excluded from the kept spectrum
     and eigenvectors inside `factor_from_eigh` itself (replacing legacy
     `add_pad_diagonal_sharded` on charge, ensuring zero pad-mode leakage under
     both resident faces and 1-$q$ `QDiskSpill` solves).
   - **Currents:** solved at the logical extent (`runtime.padding.solve_at_logical`)
     because pad-extent LU round-off amplifies $O(1)$ in near-null current modes.

## Factor and back-solve

**Charge.** `isdf.core._factor_c_q_face` runs checked `eigh` (`distrib_la`,
retaining $\lambda > \texttt{zeta\_rcond}\cdot\lambda_{\max}$, default `1e-8`,
multiplet-clean, certified against $\kappa \le 10^8$ and discarded weight
$\le 10^{-3}$ under [rank-truncation policy](rank_truncation_policy.md)) and
forms $B = V_{\rm keep}\Lambda_{\rm keep}^{-1/2}$ ($B B^\dagger = C^+$):
- **Staged 1-$q$ path (`b_host_staged=True`):** streams 1 $q$ at a time from
  `QHostSpill`/`QDiskSpill`, runs donated `cuSOLVERMp` `eigh` (`6M → 4M`, with
  optional `F_1` vacate via `vacate_psi_faces_for_class2` when tight), and
  spills $B_q$ back to `QHostSpill`/`QDiskSpill` (reusing `QDiskSpill` slots).
- **Resident face path:** admits the compiled Cplus program + native EIGH query
  + backup room on `P(None, 'x', 'y')` (`16·Q·μ²/P`), stepping through batch
  shares before whole-mesh.

**Back-solve.** Charge forms $\zeta = B(B^\dagger Z)$ on the face per G tile
(`ZetaG._contract_v_face`), or uses the exact 1-$q$ 2-GEMM algebraic path
$V_q = \overline{B_q M_q B_q^\dagger}$ when `write_zeta_file=False` and above
the crossover ([finalize](zeta_fit_mubatch.md#finalize-v_q-and-the-head-columns)).
Current channels apply sign-aware ridged whole-tile local LU of $C + \delta I$
($\delta = 10^{-12}\operatorname{sign}(\operatorname{Re}\operatorname{tr}C)|\operatorname{tr}C|/\mu$,
refusing $\kappa_{\rm lb} > 10^{12}$) on q-owners (`16·⌈Q/P⌉·μ²` bytes/rank).

## One centroid order; canonical files

In memory every centroid axis uses orbit-packed `PackedCentroidBasis`
([padding](padding.md#orbit-packed-runtime-centroids)); files store canonical
logical order (`unpack_axis` / `unpack_operator` at the I/O seam only), keeping
all restart, ζ, V, W, and MPA artifacts independent of the process grid.

## Unreduced admission for nonclosed centroid sets

If a charge or current centroid set is not orbit-closed, GW logs a warning and
switches to `SymMaps.trivial_view()` (`parent_k_domain = "full_bz"`, identity k
actions, every q row) without changing the WFN's measured physical symmetry
([decisions](decisions.md)).
