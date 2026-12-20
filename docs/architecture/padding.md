# Mesh-padded axes {#top}

`runtime.padding` is the sole owner of mesh-divisibility arithmetic. Physics
code names an axis and its `PartitionSpec`; it never writes its own modulus,
LCM, or carrier round-up (`tools/lint/test_mesh_divisibility_lint.py`).

## 1. `PaddedAxis` contract & pad-extent invariance {#contract}

A suffix-padded axis carries one receipt `PaddedAxis(name, logical, carrier, divisor)`:
`divisor` is the product of mesh axes assigned by its `PartitionSpec` (or their
LCM across multiple specs via `padded_axis(..., specs=...)`), and `carrier` is
the smallest multiple of `divisor`. Producers build carriers (`padded_axis`,
`padded_mu_axis`, `pad_to_axis`, `pad_axis`, `pad_square`) filled with exact
zeros (or diagonal sentinels `±PAD_EPS_GUARD_RY` / identity for eigensolves).
Consumers authenticate receipts (`authenticate_axis`), mask with `axis_mask`,
and strip back at public boundaries (`strip_axis`).

- **Logical extents never come from carrier shapes.** Restart bundles serialize
  `restart_padded_axes`; band-window provenance (`file_io.tagged_arrays.{build,write,verify}_artifact_identity`,
  `"b4"`, `"b4_chi"`, `"b4_sigma"`) always records logical unpadded edges
  (`BandSlices.b4_logical`, `Meta.b_id_4*_user`). `SlabIO` stores logical shapes
  (writes clip pad rows; reads zero-fill to `mesh_divisible_shape`, [SlabIO](slab_io.md)).
- **`solve_at_logical` & pad-free counts:** Dense solves on suffix-padded axes
  run on the logical block (`runtime.padding.solve_at_logical` in `isdf.core`,
  `gw.w_dyson`) so ill-conditioned/indefinite factorizations never amplify
  pad-dependent roundoff. Mode counts and GN-PPM fits (`fit_gn_ppm_from_wc_pair`)
  mask pads at birth (`Ω = 0, B = 0`) so discrete choices stay independent of
  `P`. Moving beyond roundoff under test-only `LORRAX_EXTRA_MU_PAD` at fixed `P`
  is a defect.
- **Carrier alignment (`ladder_extent`):** Where distributed solvers pick block
  edges from divisors of `n / p` (notably cuSOLVERMp `eigh`, where a prime
  `n / p` drops block edge to `1`), `runtime.padding.ladder_extent` aligns
  extents onto a power-of-2-multiple rung (`<= 12.5%` pad) to bound both block
  efficiency and compiled-shape cardinality.

## 2. Orbit-packed runtime centroids {#orbit-packed-runtime-centroids}

GW's `meta.mu_basis` (`common.centroid_basis.PackedCentroidBasis`) packs whole
symmetry orbits per shard followed by per-shard interior zero pads (not a global
suffix): `basis.solve_axis` gives the packed solve extent while `meta.n_rmu`
stays physical. The ζ fit makes pad diagonals nonsingular with `C_q`'s mean
diagonal ([normal equations](zeta_fit_mubatch.md#normal-equations)), and
consumers mask via the basis active-slot map.

Files store canonical logical rows; only the basis pack/unpack seam converts
between the canonical staging carrier (`padded_mu_axis`) and the packed layout
(`common.staged_reshard.permute_sharded_operator`, streaming `<= 256 MiB`/rank
row-major tiles on replicated-`q` operators). `LORRAX_EXTRA_MU_PAD` enlarges
only the canonical staging carrier; transverse channels keep their own basis.

## 3. Owned axis families {#owned-axes}

| family | producer | receipt | consumer boundary |
|---|---|---|---|
| loaded, χ, ζ & masked band windows | `Meta`, WFN loaders, ζ fit | `BandSlices` (`b4_logical`), `Meta.b_id_4*_user`, `PaddedAxis` | masks keep requested interval; provenance/output use logical edge |
| Σ band window | `gw.ppm_sigma.sigma_band_axis` | `SigmaOmegaResult.band_axis` → `SigmaResult.sigma_band_axis` | QP, QSGW, `eqp.dat`, `sigma.h5` strip from it |
| SC & QP square matrices | rotation / history producers | shared 2-axis receipt | sentinel/identity pad stripped after `eigh` or at QP boundary |
| charge & current centroids | `PackedCentroidBasis`, `PhotonBasisLayout` | basis active map + solve receipt or suffix `PaddedAxis` | packed solves keep carrier; suffix solves use prefix; files store logical |
| `q` batches & band chunks | screening, ζ, BSE, WFN loaders | local lifetime `PaddedAxis` | sliced/masked to logical count |
| route-G axes | `_fit_mubatch` | `PaddedAxis` (`-1` pad in `OwnerOrbitBatches.mu`) | pad `q`/G slots carry `v = 0`, `ngk = 0` ([route G](zeta_fit_mubatch.md#refusals-and-pads)) |

## 4. Refusals that are not pad opportunities {#refusals}

1. Runtime and BSE rings require a supported square processor mesh (`P = p²`).
2. The current-channel ridge LU solves at the logical extent via
   `solve_at_logical`; when logical extent does not divide the mesh axes, the
   automatic route selector keeps per-`q` local LU if it fits or refuses if
   distributed LU is required ([factor and back-solve](zeta_fit_mubatch.md#factor-and-back-solve)).
3. `distrib_la` and `symmetry_maps` authenticate incoming carriers and never
   invent a new carrier extent.
4. Cyclic ring / `ppermute` neighbor arithmetic selects ranks, not carrier sizes.
5. `lxkit.deck_doctor` reports `sigma_band_axis` padding and does not refuse
   indivisible physical band windows.
