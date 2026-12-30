# LORRAX Stress & Performance/Memory-Workspace Regression Suite (`tests/stress/`)

Opt-in 5-minute "Big Kahuna" stress suite covering adversarial numerical spectra, memory/workspace admission, multi-tier spill and PHDF5 I/O lifecycles, and real `1N-40G` (`4×A100-40GB`) GPU micro-stress roofines.

`tests/stress` is listed in `pyproject.toml`'s `norecursedirs`, so everyday `pytest`, `pytest tests/unit`, `pytest tests/subsys`, and `pytest tests/hsuite` add **zero** collection or runtime overhead.

## Test Modules

| Module | Marker | Target Runtime | Coverage |
| --- | --- | --- | --- |
| `test_stress_services_la.py` | `stress_cpu` | <= 25 s | Adversarial `distrib_la` spectra (`float64`/`complex128`, `P=1`/`P=4`, zero-padded `cut=1e-6`, underflow `1e-160`/`1e-200`, overflow `1e200`, `±inf`/`NaN`, clusters, PSD vs indefinite), CholQR2 / Gram SVD / subspace eigh / rSVD conditioning, and 200+ `(P, budget, outside)` `lxkit.memory` + lazy `cuSOLVERMp` sweeps. |
| `test_stress_services_io_spill.py` | `stress_cpu` | <= 25 s | Multi-cycle `_FfiBackend` & `_SerialBackend` HDF5 `w -> a -> suspend/resume x5 -> PHDF5 flush -> r`, deterministic sorted multi-dataset deferred flush, `_BackendStateSnapshot` + `overwrite_mismatch=False` + `can_write_3d_face` guards, `require_finite=True` refusal, zero fd leaks; `QHostSpill` / `QDiskSpill` / `DiskPoleStore` / `CollectiveIOGuard` parity & fault injection (`ENOSPC`/`EIO`). |
| `test_stress_gw_regimes_and_aot.py` | `stress_cpu` | <= 25 s | 7-regime GWJAX Digital Twin (`NiO`, `Fe 20³`, `MoS₂ 4×4`, `MoS₂ 8×8 60k/86.9k`, `Tiny H₂⁻/Si`, `Prime/Ragged/1000-atom`) checking `peak <= budget`, monotonicity, planner `<8s` timing, single-owner consolidations (`solve_bounded_chunk`, `select_finest_subtile_grid`, `isdf`, `response_bank`, `sigma_tangential`, `bse_stack_matvec`), strict AOT HBM ceilings on 5 hot kernels, and `P=4` tier-switching parity + 0-compile bucket stability. |
| `test_stress_gpu_1n40g_micro.py` | `stress_gpu` | <= 300 s | 7 ordered real-GPU tests on `1N-40G` (`4×A100-40GB`): tight-budget lazy `_factor_c_q_face`, `distrib_la` local-batch & `cuSOLVERMp` roofline, the compiled SUMMA panel schedule, CUDA `kconv` + `_sigma_subtile_kernel` parity/throughput, real P=4 PHDF5 suspend/resume + `read_multi`, 10-round multi-tier Dyson stationarity, and total-time/baseline scorecard. |

## Running Locally (CPU)

Run sequentially (safe on 8 GB WSL VMs):

```bash
python -m pytest -q tests/stress -m stress_cpu
```

## Running on Perlmutter `1N-40G` (`4×A100-40GB`)

Launch one MPI rank per GPU (`--gpus-per-node=4`, `-p no:cacheprovider` to avoid 4-rank `.pytest_cache` write races, + `select_gpu.sh`):

```bash
export LORRAX_STRESS_REQUIRE_GPU=1
export LORRAX_STRESS_SCRATCH="$SCRATCH/lorrax_stress_scratch"
export LORRAX_STRESS_REPORT_DIR="$SCRATCH/lorrax_stress_reports"

srun --kill-on-bad-exit=1 -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 \
  --gpus-per-node=4 --output=stress_rank%t.log --error=stress_rank%t.log \
  "$REPO/src/ffi/cpp/select_gpu.sh" "$VENV/bin/python" -m pytest -p no:cacheprovider -s -v \
  tests/stress -m stress_gpu
```

## Environment Knobs

| Variable | Effect |
| --- | --- |
| `LORRAX_STRESS_REQUIRE_GPU=1` | Fail closed instead of skipping `stress_gpu` tests when no CUDA/ROCm GPU is available. |
| `LORRAX_STRESS_SCRATCH=<dir>` | Override shared scratch directory for multi-rank PHDF5 and disk-spill tests. |
| `LORRAX_STRESS_UPDATE_BASELINE=1` | Update `tests/stress/baselines/perlmutter_1n40g.json` on rank 0 and mark `calibrated: true`. |
| `LORRAX_STRESS_REPORT_DIR=<dir>` | Write structured JSON telemetry to `<dir>/stress_report.json` on rank 0. |

## When to Run (and How to Monitor Creep)

Do **not** run this on every commit. Run it periodically:
- **CPU (`stress_cpu`, `~20 s`):** after edits to `distrib_la`, `lxkit.memory`, `SlabIO`/spill, GWJAX chunking/sub-tiling, or `MemoryPlan`.
- **GPU (`stress_gpu`, `~41 s` warm / `~150 s` cold on `1N-40G`):** after major allocator, kernel, `SlabIO`/PHDF5, or compile-cache waves, or before a release cut.

If a benchmark shows `WARN`, note the creep in your report and investigate before it compounds into a `FAIL`. **Never** run `LORRAX_STRESS_UPDATE_BASELINE=1` to silence a `WARN` or `FAIL` — recalibrate only after an intentional, reviewed algorithmic/hardware change (and record the Perlmutter job ID + git SHA in the commit message).

## Default Regression & Creep-Watch Tolerances

| Metric | Soft `WARN` (creep watch, non-fatal) | Hard `FAIL` (breaks pytest) |
| --- | --- | --- |
| Peak HBM ratio vs baseline | `> 1.08×` | `> 1.15×` |
| Warm latency vs baseline (`+2.0 ms` floor) | `> max(1.15×, +2.0 ms)` | `> max(1.25×, +2.0 ms)` |
| Steady-state HBM leak | `> 4.0 MiB` | `> 16.0 MiB` |
| Steady-state host RSS leak | `> 32.0 MiB` | `> 64.0 MiB` |
| Extra steady-state compiles | — | `> 0` |
| Open FDs / pending PHDF5 controls | — | `> 0` |
