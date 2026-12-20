# Open seams & v1.1 engineering/physics limits

Single tracked register of known open engineering ceilings, unverified prototypes,
and unimplemented physics paths carried forward from LORRAX 1.0 into v1.1. Update
or remove entries as each seam closes; do not duplicate backlog prose across
architecture or theory pages. Related: [Memory model](memory-model.md#scaling-ceiling),
[ROCm leg](rocm_leg.md), [Metals how-to](../how-to/metals.md), [BSE](bse.md).

## Engineering & Scaling Ceilings {#scaling-seams}

- **Tangential Stage-4 HBM ceiling (`~20× M`) & `model.h5:factor` residency:**
  `spole.gram_reduction` and `passivity_held` (`src/gw/screening.py`,
  `src/gw/tangential_reduction.py`) peak near `~20× M` ($M = 16 N_\mu^2/P$, vs
  GN-PPM `~5× M`), capping 1-node tangential band capacity at ~60% of GN-PPM.
  Separately, `gw.mpa.sigma_tangential._tangential_w_synthesis` holds all `n_q`
  parent factors `(b_X, b_Y)` from `model.h5:factor` GPU-resident across $\Sigma_c$
  (`~2 n_q M` when `Kmax ~ N_μ`) until streamed per `(b, c)` slab ([memory model](memory-model.md#scaling-ceiling)).
- **WFN synchronous Lustre read floor (`~4.4 GB/s`):** Stage 0 (`src/centroid/sampling_metric.py`)
  and Stage 1 (`src/common/psi_G_store.py` Tier-3) still issue synchronous Lustre reads
  (`1.165 TB` on 80 Ry); async `SlabIO.open_prefetch` band-chunk overlap and a fused
  static + probe $\chi_0(0, i\omega_p)$ 2D sub-tile sweep remain open.
- **C++ `KleadChiUnfoldQ` hardcoded `1 GiB` scratch forwarder:** in
  `src/ffi/cpp/cufft/kconv_mathdx_cuda_ffi.cc`, `KleadChiUnfoldQ` (`m11q`) passes
  `scratch_bytes = 0` into `KleadChiUnfoldImpl`, hardcoding `(1LL << 30)` (`1 GiB`)
  for split-arm scratch with no Python override knob.
- **Frontier ROCm LA donation & workspace:** ROCm dense-LA donation (`6M → 4M`) and
  ROCm local LU workspace query (`services/distrib_la/src/distrib_la/workspace.py`)
  remain open alongside full Frontier/Frontera verification matrix closure ([ROCm leg](rocm_leg.md)).

## Physics, Feature & Prototype Limits {#physics-seams}

- **DFT+U (`src/psp/hubbard_ops.py`) — ZERO-TEST PROTOTYPE WARNING:** noncollinear-only
  (`nspinor = 2`) QE ortho-atomic DFT+U (`lda_plus_u_kind` 0/1; refuses unsupported
  layouts via `GATE dftu_occupations` / `GATE dftu_atomic_wfc`). Lacks scalar (`nspinor = 1`)
  support and has **zero numerical or behavioral regression tests** — treat as an
  unverified prototype until numerically gated.
- **QE SOC HSE06 `~2e-6` Kramers noise:** nonmagnetic SOC HSE06 WFNs from QE can show
  `~2e-6` Kramers noise against LORRAX's `1e-6` TRS gate
  (`services/symmetry_maps/src/symmetry_maps/density_symmetry_check.py`).
- **`bse_ladder` (`w_bse`) `W_R` ceiling & TRS/export limits:** GPU-resident `W_R`
  ceiling refuses via `GATE w_bse_memory_limit` (~30 atoms on 4×A100; streamed tiles
  not yet built, `src/bse/w_ladder.py`); magnetic runs refuse via
  `GATE w_bse_requires_measured_trs` (`src/gw/screening.py`); tangential `w_bse` does
  not yet persist `W0_lr` / `W0_ladder_qmunu` for `kgrid_fine` or `bsemat`.
- **`exciton_bands` 3D interp & non-TDA BSE limits:** `--vq-mode interp` (`src/bse/exciton_bands.py`)
  is 2D slab-only (3D bulk forces expensive `--vq-mode refit`); `exciton_bands` lacks
  QSGW `/qp_rotations` and nonzero `kshift_fine`; `full_bse = true` lacks pseudo-Hermitian
  Haydock recursion and `use_tda = 0` eigenvector loading (`src/bse/absorption_common.py`).
- **Metals completeness limits:** off-grid Coulomb refinement `J_x` (`src/centroid/refine_stage.py`)
  falls back to unrefined FFT-grid points (`1.65×` $N_\mu$); 2D metallic slabs refuse
  (`GATE slab_2d_scalar_metal_unsupported`, `src/gw/gw_config.py`); dense/H-transform
  metallic head refuses (`GATE head_dense_metal`, `src/gw/qsgw_head.py`); scalar bulk
  metallic head uses generalized Drude rather than dynamic anisotropic Lindhard;
  metallic/doped BSE refuses (`GATE bse_metal_unsupported`, `src/bse/bse_window.py`).
  *(Collinear `nspin = 2` is permanently out of scope; use `noncolin = .true.`.)*

## Secondary v1.1 Backlog {#secondary}

- **4c / `cd` / `0D box` / `rotate-wfn`:** port 4c `photon_subtiles`/`sector_node` onto
  `SubTile2DGrid` `"axis"` (`src/gw/photon_sigma.py`); add head correction, band
  extrapolation, and QSGW to `compute_mode = cd`; complete `0D box` Coulomb truncation
  for $q \ne 0$ (`services/vcoul/src/vcoul/box_0d.py`); auto-read `lorrax.in` in `lorrax rotate-wfn`.
- **TD-aGW, `nscf`, & `hsuite` coverage:** add `[tdgw]` TOML support and fix `_copy_gw_deck`
  EOF append/symlinks (`src/tdagw/dynsig.py`); implement `collision_screening = "refreshed" | "tangential"`;
  fix `_load_deterministic_bands` QE G-order guard & `P`-linear gathers (`src/psp/run_nscf.py`);
  expand `tests/hsuite/chain.py` GPU E2E stages and complete a matched BerkeleyGW metal parity benchmark.
