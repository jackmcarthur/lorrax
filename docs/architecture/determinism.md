# Determinism: bitwise-reproducible reductions {#top}

This page owns the bitwise regression gate, collective reduction wrappers
(`lxkit.ordered_psum` / `ordered_psum_scatter`), rank-0 eigensolve broadcasts,
bit-exact tier invariance, and floating-point reduction tolerance.

## 1. The bitwise gate {#gate}

Two runs are **bitwise identical** when every stored product (`ζ`, ISDF tensors,
W model, `sigma_mnk.h5`, and `eqp0.dat`/`eqp1.dat` excluding `#` timestamp
lines) compares equal byte for byte on the same node and rank→GPU placement:

```bash
cmp <(grep -v '^#' base/eqp0.dat) <(grep -v '^#' new/eqp0.dat)
```

Changes that intentionally move numbers report `max|ΔE_qp|` in eV over every
state against a named reference (plus relative `|Re Σ_c|` for metals).

## 2. Collective reductions (`ordered_psum` / `ordered_psum_scatter`) {#ordered}

`lxkit.ordered_psum(x, axis_name)` and
`lxkit.ordered_psum_scatter(x, axis_name, *, scatter_dimension=0, tiled=False)`
(`services/lxkit/src/lxkit/collectives.py`) are thin wrappers around native
hardware collectives (`jax.lax.psum` and `jax.lax.psum_scatter`), reserving
**zero** extra slab transient memory (`lxkit.ordered_transient_bytes() == 0`)
and issuing zero host syncs. Cross-rank and cross-placement agreement holds to
floating-point reduction tolerance (`~1e-11–1e-12`) rather than emulating
left-to-right summation order via `all_to_all` / `all_gather`. Routing all
floating reductions through `lxkit.ordered_*` (enforced statically by
`tools/lint/test_collective_determinism_lint.py`, where raw `lax.psum` /
`psum_scatter` requires `# exact-reduce: <reason>`, and auditable at runtime
via `lxkit.install_reduction_guard`) preserves one collective seam across
drivers and services. Production sites include `psi_G_store` (G-slot DFT),
`isdf/zeta_mubatch.py` (`X`), `gw/isdf_fitting.py` (`tr C`),
`common/contract_bands.py` (`ordered_psum_scatter` across both `x`/`y`
contraction stages and `reduce_scatter_to_band_block`),
`common/collectives.py` (`psum_replicate`), `common/mtxel_sweep.py`, and
`gw/qsgw_density.py` (Hartree `ρ`).

## 3. Rank-0 `eigh` broadcast & tier invariance {#tier-invariance}

- **Replicated local `eigh` feeding `P()`:** Run on rank `(0,0)` and broadcast
  `(lam, U)` across the mesh via `common.collectives.broadcast_from_process`
  (or rank-0 broadcast helpers: `distrib_la/chol_qr.py` `_eigh_r0`/`_eigh_r0_bcast`,
  `gw/tangential_directions.py` `_solve_eigh_r0_bcast`,
  `bse/exciton_bands.py` `_broadcast_r0_eigh`).
- **Bit-exact tier invariance:** Switching residency tiers (Tier 1 GPU-resident
  vs Tier 2 `QHostSpill` vs Tier 3 `QDiskSpill` / `ZDiskSpill` / `DiskPoleSource`)
  preserves logical reduction order and produces `0.000e+00 eV` bitwise parity.

## 4. Not covered {#open}

- **Native hardware reduction order (`~1e-11–1e-12` tolerance):** because
  `ordered_psum` and `ordered_psum_scatter` wrap native hardware
  `jax.lax.psum` / `psum_scatter` (including `common/contract_bands.py` across
  its `x`/`y` stages and `reduce_scatter_to_band_block`), floating reductions
  across differing link topologies or rank counts (`P >= 9`; at `P = 4`, each
  mesh axis has 2 ranks so single-axis addition commutes) agree to
  floating-point reduction tolerance (`~1e-11–1e-12`) rather than bit-exact ULP
  order.
- **Direct library reductions outside `ordered_*`:** `distrib_la` GEMM
  `psum_scatter`, `bse_ring_comm` reduce-scatters, `pivoted_cholesky`,
  `qsgw_head`, `photon_direct_head`, `head_correction`, `galerkin`,
  `centroid.distribution`, `common.collectives.psum_scatter_checked`, and
  XLA-inserted internal reductions likewise follow hardware collective order to
  `~1e-11–1e-12` tolerance.
- **A tangential bank resumed after an interruption:** the line selection starts each
  parent's rSVD at the rung it needed one frequency before, so the first frequency after
  the resume climbs the small rungs again and its directions agree to the certified
  tolerance (`1e-13`; `1e-8` where $W$ is complex symmetric and the port of $\bar z$ is
  $\bar Q$ itself, spread over the mesh), not bitwise.
