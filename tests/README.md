# LORRAX Test Suite (1.0 Architecture)

LORRAX tests are organized into five tiers under `tests/`, alongside the static
AST suites in `tools/lint/`:

| Tier | Path | Files | Role & Where It Runs |
|---|---|---:|---|
| **Unit** | `tests/unit/test_*.py` | 163 | Domain-grouped CPU physics, algebra, config/deck gates, I/O, symmetry, runtime, Wave 19–35 regression suites (`158` `test_unit_*.py` + `5` CPU kernel/regression suites), and `hsuite` comparator unit tests. Runs on login nodes and Linux CPU CI (`P=4` emulated `2x2` host mesh). |
| **Subsystem** | `tests/subsys/test_subsys_*.py` | 9 | Consolidated domain regression suites (absorbing Wave 1–18 tests across ISDF/k-means, `distrib_la`, `kconv`/ROCm, GW/Σ, screening/minimax, `htransform`/exciton-bands, QSGW/metals/runtime, BSE roofline, and I/O/PHDF5/`SlabIO`). Runs on CPU CI and compute nodes. |
| **Stress** | `tests/stress/test_stress_*.py` | 4 | Opt-in adversarial stress, 7-regime GW digital-twin planner/workspace/AOT-ceiling, multi-tier spill/PHDF5 lifecycle, and `1N-40G` real-GPU micro-stress suites ([stress/README.md](stress/README.md)). Excluded from default `pytest` (`norecursedirs`); runnable explicitly via path or `-m stress` (`stress_cpu` on CPU, `stress_gpu` on `1N-40G`). |
| **Gates** | `tests/gates/` | 76 | Compute-node native GPU/ROCm/CPU-FFI gates (`13` `test_*_gate.py`, `2` `phdf5_*_gate.py`) and `61` standalone P=4/MPI/TD-aGW scripts (`gate_*.py`). Excluded from default CPU `pytest tests/unit tests/subsys`; runnable on compute nodes via `pytest tests/gates` or `python -m tests.gates.<name>`. |
| **End-to-End (`hsuite`)** | `tests/hsuite/` | 1 (`22` stages) | Production drivers run end-to-end at `P=4` on magnetic H₂⁻ and bcc Na 3³ ([hsuite/README.md](hsuite/README.md)): 21 reference-compared stages plus the self-verified `kmeans_auto_refine` stage (`n_centroids auto` + `--refine auto`). The canonical verdict for driver/physics changes. |
| **Static AST Lint** | `../tools/lint/` | 31 | Source-level architectural gates (layering, cross-file requests, env registry/grammar, FFT shard-map context, ordered reductions, runtime-first imports, Wave 32–34 canonical guards, docs register, eigh ownership, etc.). Run via `bash tools/release_check.sh`. |

Auxiliary non-test directories kept in place: `tests/data/`, `tests/fixtures/`,
`tests/fixtures_cd/`, `tests/multinode/`, `tests/replays/`, and the manual CrI₃
diagnostics `tests/tdagw/_*_516_case.py` + `tests/tdagw/_validation_systems.py`.

## Shared Harness (`tests/conftest.py` & `tests/_wave_fixtures.py`)

- `tests/conftest.py` seals the first-party source closure once per process
  (`runtime.source_closure.ensure_source_closure`), defaults `JAX_ENABLE_X64=1`
  and `XLA_FLAGS=--xla_force_host_platform_device_count=4` before any test
  imports JAX, provides session-scoped `mesh_2x2`, `cpu_mesh_2x2`, `mesh_1x1`,
  and `cpu_mesh_1x1` fixtures, thaws `runtime.env_guard` and resets
  `lxkit.memory` after every test, and sets `LORRAX_BANDS_GEMM_FFI=0` on CPU
  hosts lacking a compiled `liblorrax_ffi_host.so`.
- `tests/_wave_fixtures.py` provides shared synthetic builders (`put`, `gather`,
  `make_minimal_wfn_h5`, `make_synthetic_bse_payload`, symmetry groups,
  `toy_bse_deck`, and lazy driver loaders `import_bse_jax` /
  `import_exciton_bands` so collection never aborts on bare CPU hosts).

## Commands

### Login-Node / Linux CPU CI Verification

```bash
# 1. Static AST lint & release hygiene
bash tools/release_check.sh

# 2. CPU unit + subsystem regression suites on an emulated 2x2 (P=4) host mesh
JAX_PLATFORMS=cpu \
XLA_FLAGS="--xla_force_host_platform_device_count=4" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest -q -p no:cacheprovider tests/unit tests/subsys

# 3. Opt-in CPU stress suites (run sequentially; excluded from default pytest)
JAX_PLATFORMS=cpu \
XLA_FLAGS="--xla_force_host_platform_device_count=4" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest -q -p no:cacheprovider -m stress_cpu \
  tests/stress/test_stress_services_la.py \
  tests/stress/test_stress_services_io_spill.py \
  tests/stress/test_stress_gw_regimes_and_aot.py
```

### Perlmutter / Frontier Compute-Node P=4 GPU Verification

```bash
# Canonical 22-stage P=4 end-to-end driver suite (88 rank records)
lx run -N 1 -G 4 -n 4 -- python3 -m pytest tests/hsuite -q -p no:cacheprovider

# Opt-in 1N-40G (4xA100-40GB) GPU micro-stress roofline suite
LORRAX_STRESS_REQUIRE_GPU=1 \
lx run -N 1 -G 4 -n 4 -- python3 -m pytest -s -v -m stress_gpu tests/stress/test_stress_gpu_1n40g_micro.py

# Native GPU/ROCm/host FFI gates (on a GPU node)
lx run -N 1 -G 4 -n 4 -- python3 -m pytest tests/gates -q -p no:cacheprovider
python -m tests.gates.test_kconv_xla_gate
python -m tests.gates.test_fourier_plan_xla_gate
python -m tests.gates.test_rocsolver_lu_gate
```

## Domain Module Map

### `tests/unit/` (163 modules)

- **Core Domain Modules (39):**
  - **Centroids & ISDF:** `test_unit_centroid_refine.py` (includes `hsuite` `--refine auto` + `n_centroids auto` live check), `test_unit_centroid_lattice.py`, `test_unit_centroid_selection.py`, `test_unit_centroid_face_step.py`, `test_unit_centroid_face_sketch.py`, `test_unit_centroid_face_stage.py` and `test_unit_centroid_face_sweep.py` (the face step, the default `--refine-step`: the step against the kernel, the band sketch and its intake, the stage, the weight sweep's band sink; the argument namespaces of `test_unit_centroid_refine.py` name `refine_step="kernel"`, the step those tests are about), `test_unit_zeta_store.py`, `test_unit_vq_and_isdf.py`
  - **BSE & Excitons:** `test_unit_bse_deck_and_gates.py`, `test_unit_bse_full_davidson.py`, `test_unit_bse_sp_davidson.py`, `test_unit_bse_finite_q.py`, `test_unit_bse_dipoles_and_helicity.py`, `test_unit_bsemat_and_w0.py`, `test_unit_exciton_bands.py`
  - **Band Structure & BGW Export:** `test_unit_htransform.py`, `test_unit_bgw_export.py`
  - **GW, Tangential, Ladder & Screening:** `test_unit_sigma_and_ppm.py`, `test_unit_tangential_core.py`, `test_unit_tangential_tails.py`, `test_unit_ladder_screening.py`, `test_unit_ladder_heads.py`, `test_unit_response_and_minimax.py`, `test_unit_metals_and_vcoul.py`, `test_unit_cd.py`, `test_unit_bispinor.py`, `test_unit_dipole_and_psp.py`
  - **Services, I/O, Linear Algebra & Runtime:** `test_unit_symmetry_maps.py`, `test_unit_slab_io_and_restart.py`, `test_unit_wfn_loader.py`, `test_unit_distrib_la_core.py`, `test_unit_distrib_la_probes.py`, `test_unit_rocm_cpu.py`, `test_unit_runtime_and_closure.py`, `test_unit_env_and_launch.py`, `test_unit_tdagw.py`
- **Wave 19–35 Targeted Regression & Kernel Suites (124):** `test_unit_w19_*.py` through `test_unit_w35_*.py`, plus targeted CPU physics/kernel tests (`test_bse_w_term_xla_fusion.py`, `test_cpu_kernels_and_kconv.py`, `test_gw_sigma_xla_fusion.py`, `test_isdf_core_cct_and_streaming.py`, `test_kconv_xla_reference.py`).

### `tests/stress/` (4 opt-in modules, see [stress/README.md](stress/README.md))

- `test_stress_services_la.py` (`stress_cpu`): adversarial `distrib_la` spectra, CholQR2 / Gram SVD / subspace eigh / rSVD conditioning, and 200+ `(P, budget, outside)` `lxkit.memory` + lazy `cuSOLVERMp` sweeps.
- `test_stress_services_io_spill.py` (`stress_cpu`): multi-cycle HDF5/PHDF5 suspend/resume lifecycles, `require_finite=True`, zero fd leaks, and `QHostSpill` / `QDiskSpill` / `DiskPoleStore` / `CollectiveIOGuard` fault injection.
- `test_stress_gw_regimes_and_aot.py` (`stress_cpu`): 7-regime GW digital-twin planner/workspace/calibration/timing matrix, CCT fixed-floor & `room=0` parametric guards, strict non-xfail JAX AOT HBM ceilings & zero-replication checks, and `P=4` tier-switching parity & 0-recompile room-bucket stability.
- `test_stress_gpu_1n40g_micro.py` (`stress_gpu`): `1N-40G` (`4×A100-40GB`) native GPU micro-stress roofline benchmarks and baseline scorecard.

### `tests/subsys/` (9 modules)

- `test_subsys_isdf_kmeans.py` (incl. former `test_w12_bfgs_fold`, `test_w12_multigpu_oom`)
- `test_subsys_distrib_la.py` (incl. former `test_w16_la_interfaces`, `test_w16_route_and_comm`, `test_w17_batched_eigh_and_pipeline`, `test_w18_lane3_compile_and_face_stability`)
- `test_subsys_kconv_rocm.py` (incl. former `test_w12_cuda_roofline`, `test_w17_nvrtc_prewarm`, `test_w18_lane1_prewarm_hlo_vcoul`)
- `test_subsys_gw_sigma.py` (incl. former `test_w17_xla_compile_head_sigma`, `test_w18_lane2_compile_hlo_crusher`)
- `test_subsys_screening_minimax.py` (incl. former `test_w16_single_q_and_tile2d`, `test_w17_xla_compile_tangential`, `test_w18_lane4_compile_crusher`)
- `test_subsys_htrans_exb_prep.py` (incl. former `test_w12_htransform_rank_bound`)
- `test_subsys_qsgw_metals_runtime.py` (incl. former `test_w13_sys_overlap`, `test_w16_log_format`)
- `test_subsys_bse_roofline.py`
- `test_subsys_io_phdf5_slab.py`
