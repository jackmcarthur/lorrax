#!/usr/bin/env python3
"""Frontier MI250X kernel roofline & ``rocprofv3`` benchmark suite (with Perlmutter A100 comparison).

Standalone benchmark and profiling driver covering LORRAX's ten hot GPU kernel
families across ``P=1`` (``--mode micro``, safe under ``rocprofv3``) and square
multi-GCD meshes (``--mode p4`` 2×2 half-node, ``--mode p16`` 4×4 2-node;
**never** non-square ``P=8``):

1. ``active_gemm`` — ``active_gemm_device`` at ``M=N=2048, K=512`` (f64 + c128,
   full-K & 50%-active bounds) and Fe ``Sigma(tau)`` shape ``64×156×936×156`` vs
   XLA, compared against MI250X 1-GCD ``47.9 TF/s`` FP64 MFMA peak (``23.9 TF/s``
   VALU) and Perlmutter A100 ``19.5 TF/s`` DMMA peak (``19.3 TF/s`` measured).
2. ``active_subspace`` — CDNA2 MFMA active-prefix subspace GEMMs (``project``,
   ``reconstruct``, ``orthogonalize``) vs ``XlaSubspacePlan``.
3. ``kdft_m6`` — ``kdft`` Mode 6 (``kbox_plane`` via ``make_fused_conv_kplane``)
   vs XLA on ``4×4×4`` and ``8×8×1``.
4. ``kdft_m7`` — ``kdft`` Mode 7 (``kbox_unfold`` single ``4×4×4 ns=2``,
   col/split ``12×12×12 ns=2`` and ``20×20×20 ns=1``, plus fused ``kbox_wparent``
   on ``4×4×4 ns=1``) vs XLA, reporting both ``compulsory_gb`` and
   ``algorithmic_pass_gb``.
5. ``kdft_m11`` — ``kdft`` Mode 11 ``m11q`` (``make_kconv_chi_unfold(..., rows=q)``)
   vs XLA on ``4×4×4`` and ``12×12×12``, reporting both ``compulsory_gb`` and
   ``algorithmic_pass_gb``.
6. ``kconv_outer`` — BSE outer load & fused decode (``kconv_outer`` /
   ``kconv_outer_dec`` at ``nc=8`` VALU and ``nc=16, 32`` CDNA2 MFMA) vs XLA on
   ``5×5×1`` and ``4×4×4``.
7. ``lg_project`` — native fused shard-local little-group Reynolds projector
   (``ffi.lg_project.lg_project_local``) vs exact reference.
8. ``plane_gather`` — route-G 2D plane FFT gather (``make_plane_fft_gather``)
   vs XLA on ``(32, 30)`` and ``(45, 36)``.
9. ``la`` — ``rocsolver`` batched ``eigh`` (``c128[16,312,312]``,
   ``c128[4,600,600]``, ``f64[16,312,312]``), ``face_chol_qr2``
   (``n=2048,4096``), and distributed ``ELPA`` ``eigh`` (``P=4``/``P=16``,
   ``n=2048,4096``; falls back to ``cusolvermp`` when executed on CUDA).
10. ``native2d_calu`` — distributed blocked-panel CALU solve
    (``distrib_la._native2d.batched_distributed_solve_lu``) on ``P=4``/``P=16``.

Launch examples on Frontier (after ``source config/frontier/gpu_env.sh``):

  # P=1 kernel trace + stats under rocprofv3 (NEVER run rocprofv3 at P > 1!):
  srun -N 1 -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest --mpi=cray_shasta \\
    rocprofv3 --kernel-trace --stats -d ./rocprof_micro -- \\
    python3 -u tools/frontier_profile_suite.py --mode micro --out-json micro.json --out-md micro.md

  # P=4 half-node (2x2 square mesh, NO rocprofv3):
  srun -N 1 -n 4 -c 7 --gpus-per-task=1 --gpu-bind=closest --mpi=cray_shasta \\
    python3 -u tools/frontier_profile_suite.py --mode p4 --out-json p4.json --out-md p4.md

  # P=16 2-node (4x4 square mesh, NO rocprofv3):
  srun -N 2 -n 16 -c 7 --gpus-per-task=1 --gpu-bind=closest --mpi=cray_shasta \\
    python3 -u tools/frontier_profile_suite.py --mode p16 --out-json p16.json --out-md p16.md

  # Login-node dry run (stdlib only, zero JAX/GPU imports):
  python3 tools/frontier_profile_suite.py --mode micro --dry-run

Stdlib-only at module top level so ``--help`` and ``--dry-run`` run cleanly on
login nodes or constrained VMs without loading JAX or GPU libraries.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import math
import os
import platform as _platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Single-device hardware roofline peaks (FP64 matrix/tensor, FP64 vector ALU,
#: and HBM2e bandwidth).
#: MI250X values are per 1 GCD (1/2 of a dual-GCD MI250X package; gfx90a, 110 CUs @ 1.70 GHz):
#:   - FP64 MFMA: 256 FLOPs/CU/cycle * 110 CUs * 1.70 GHz = 47.87 -> 47.9 TF/s (2-GCD card = 95.7 TF/s)
#:   - FP64 VALU: 128 FLOPs/CU/cycle * 110 CUs * 1.70 GHz = 23.94 -> 23.9 TF/s (2-GCD card = 47.9 TF/s)
HARDWARE_PEAKS: dict[str, dict[str, float | str]] = {
    "MI250X_1GCD": {
        "label": "AMD MI250X (1 GCD, gfx90a, 110 CUs @ 1.70 GHz)",
        "fp64_mfma_tflops": 47.9,
        "fp64_vec_tflops": 23.9,
        "fp64_tflops": 47.9,
        "hbm_gb_s": 1638.4,
        "hbm_gib": 64.0,
    },
    "A100_SXM4_40GB": {
        "label": "NVIDIA A100-SXM4-40GB (Perlmutter)",
        "fp64_mfma_tflops": 19.5,
        "fp64_vec_tflops": 9.7,
        "fp64_tflops": 19.5,
        "hbm_gb_s": 1555.0,
        "hbm_gib": 40.0,
    },
    "A100_SXM4_80GB": {
        "label": "NVIDIA A100-SXM4-80GB (Perlmutter)",
        "fp64_mfma_tflops": 19.5,
        "fp64_vec_tflops": 9.7,
        "fp64_tflops": 19.5,
        "hbm_gb_s": 2039.0,
        "hbm_gib": 80.0,
    },
}

#: Perlmutter A100 reference baselines for side-by-side comparison.
#: ``source`` distinguishes measured Perlmutter runs (``measured_a100``) from
#: analytic hardware roofline references (``analytic_a100_roofline``).
A100_REFERENCES: dict[str, dict[str, Any]] = {
    "active_gemm/f64_2048x2048x512_full": {
        "metric": "tflops",
        "value": 19.3,
        "unit": "TF/s",
        "ms_est": 0.89,
        "source": "measured_a100 (perf_check.py A100-SXM4 19.3 TF/s FP64 DMMA)",
    },
    "active_gemm/c128_2048x2048x512_full": {
        "metric": "tflops",
        "value": 19.5,
        "unit": "TF/s",
        "ms_est": 3.52,
        "source": "analytic_a100_roofline (A100 FP64 DMMA peak 19.5 TF/s; c128 cuBLASLt ~21.9 TF/s)",
    },
    "active_gemm/c128_2048x2048x512_half": {
        "metric": "tflops",
        "value": 16.0,
        "unit": "TF/s",
        "ms_est": 2.15,
        "source": "analytic_a100_roofline (active-bounds 50% K DMMA target)",
    },
    "active_gemm/c128_fe_64x156x936x156_half": {
        "metric": "tflops",
        "value": 12.0,
        "unit": "TF/s",
        "ms_est": 0.48,
        "source": "analytic_a100_roofline (Fe Sigma tau active-bounds DMMA target)",
    },
    "kdft_m6/4x4x4_ns2_g8_c78_p40": {
        "metric": "gb_s",
        "value": 1150.0,
        "unit": "GB/s",
        "ms_est": 0.20,
        "source": "analytic_a100_roofline (~74% of A100-40G 1555 GB/s HBM; mathdx Mode 6)",
    },
    "kdft_m6/8x8x1_ns2_g8_c90_p40": {
        "metric": "gb_s",
        "value": 1150.0,
        "unit": "GB/s",
        "ms_est": 0.23,
        "source": "analytic_a100_roofline (~74% of A100-40G 1555 GB/s HBM; mathdx Mode 6)",
    },
    "kdft_m7/4x4x4_ns2_single": {
        "metric": "gb_s",
        "value": 1100.0,
        "unit": "GB/s",
        "ms_est": 0.15,
        "source": "analytic_a100_roofline (mathdx Mode 7 m7f HBM target at m=256, 167.8 MB)",
    },
    "kdft_m7/12x12x12_ns2_col": {
        "metric": "gb_s",
        "value": 1000.0,
        "unit": "GB/s",
        "ms_est": 0.07,
        "source": "analytic_a100_roofline (mathdx Mode 7 m7s split HBM target, 70.8 MB)",
    },
    "kdft_m7/20x20x20_ns1_split": {
        "metric": "gb_s",
        "value": 950.0,
        "unit": "GB/s",
        "ms_est": 0.05,
        "source": "analytic_a100_roofline (mathdx Mode 7 arm1 split HBM target, 45.1 MB)",
    },
    "kdft_m7/4x4x4_ns1_wparent": {
        "metric": "gb_s",
        "value": 1100.0,
        "unit": "GB/s",
        "ms_est": 0.04,
        "source": "analytic_a100_roofline (mathdx Mode 7 fused W_wedge HBM target at m=256, 41.9 MB)",
    },
    "kdft_m11/4x4x4_ns2_m11q": {
        "metric": "gb_s",
        "value": 1050.0,
        "unit": "GB/s",
        "ms_est": 0.14,
        "source": "analytic_a100_roofline (mathdx Mode 11 m11q HBM target at m=256, 142.6 MB)",
    },
    "kdft_m11/12x12x12_ns2_m11q": {
        "metric": "gb_s",
        "value": 950.0,
        "unit": "GB/s",
        "ms_est": 0.06,
        "source": "analytic_a100_roofline (mathdx Mode 11 split/m11q HBM target, 57.8 MB)",
    },
    "kconv_outer/5x5x1_outer": {
        "metric": "gb_s",
        "value": 1050.0,
        "unit": "GB/s",
        "ms_est": 0.02,
        "source": "analytic_a100_roofline (mathdx BSE outer DMMA+WarpFft3D target, 19.7 MB)",
    },
    "kconv_outer/5x5x1_outer_dec": {
        "metric": "tflops",
        "value": 12.0,
        "unit": "TF/s",
        "ms_est": 0.013,
        "source": "analytic_a100_roofline (compute-bound 26.2 FLOP/B fused outer decode nc=8 target, 0.161 GFLOP)",
    },
    "kconv_outer/5x5x1_outer_dec_nc16": {
        "metric": "tflops",
        "value": 14.0,
        "unit": "TF/s",
        "ms_est": 0.017,
        "source": "analytic_a100_roofline (MFMA/DMMA fused outer decode nc=16 target)",
    },
    "kconv_outer/5x5x1_outer_dec_nc32": {
        "metric": "tflops",
        "value": 15.5,
        "unit": "TF/s",
        "ms_est": 0.025,
        "source": "analytic_a100_roofline (MFMA/DMMA fused outer decode nc=32 target)",
    },
    "kconv_outer/4x4x4_outer": {
        "metric": "gb_s",
        "value": 1000.0,
        "unit": "GB/s",
        "ms_est": 0.09,
        "source": "analytic_a100_roofline (mathdx BSE outer 4x4x4 target, 88.1 MB)",
    },
    "kconv_outer/4x4x4_outer_dec": {
        "metric": "tflops",
        "value": 14.0,
        "unit": "TF/s",
        "ms_est": 0.056,
        "source": "analytic_a100_roofline (compute-bound 31.3 FLOP/B fused outer decode nc=8 target, 0.789 GFLOP)",
    },
    "kconv_outer/4x4x4_outer_dec_nc16": {
        "metric": "tflops",
        "value": 15.5,
        "unit": "TF/s",
        "ms_est": 0.075,
        "source": "analytic_a100_roofline (MFMA/DMMA fused outer decode nc=16 target)",
    },
    "kconv_outer/4x4x4_outer_dec_nc32": {
        "metric": "tflops",
        "value": 16.5,
        "unit": "TF/s",
        "ms_est": 0.115,
        "source": "analytic_a100_roofline (MFMA/DMMA fused outer decode nc=32 target)",
    },
    "active_subspace/project_c128_cap128_b32_d16384": {
        "metric": "tflops",
        "value": 14.5,
        "unit": "TF/s",
        "ms_est": 0.019,
        "source": "analytic_a100_roofline (cuBLASLt active-prefix subspace projection DMMA target)",
    },
    "active_subspace/reconstruct_c128_cap128_b32_d16384": {
        "metric": "tflops",
        "value": 15.0,
        "unit": "TF/s",
        "ms_est": 0.036,
        "source": "analytic_a100_roofline (cuBLASLt active-prefix subspace reconstruct DMMA target)",
    },
    "active_subspace/ortho_c128_cap128_b32_d16384": {
        "metric": "tflops",
        "value": 14.0,
        "unit": "TF/s",
        "ms_est": 0.077,
        "source": "analytic_a100_roofline (2-pass CGS active-prefix orthogonalize DMMA target)",
    },
    "lg_project/c128_b16_256x256_ops8": {
        "metric": "gb_s",
        "value": 950.0,
        "unit": "GB/s",
        "ms_est": 0.070,
        "source": "analytic_a100_roofline (fused little-group Reynolds projector HBM target, 67.1 MB)",
    },
    "lg_project/c128_b32_512x512_ops8": {
        "metric": "gb_s",
        "value": 1050.0,
        "unit": "GB/s",
        "ms_est": 0.51,
        "source": "analytic_a100_roofline (fused little-group Reynolds projector HBM target, 536.9 MB)",
    },
    "plane_gather/c128_b128_32x30": {
        "metric": "gb_s",
        "value": 1050.0,
        "unit": "GB/s",
        "ms_est": 0.003,
        "source": "analytic_a100_roofline (mode-10 route-G plane FFT gather HBM target)",
    },
    "plane_gather/c128_b128_45x36": {
        "metric": "gb_s",
        "value": 1050.0,
        "unit": "GB/s",
        "ms_est": 0.005,
        "source": "analytic_a100_roofline (mode-10 route-G plane FFT gather HBM target)",
    },
    "native2d_calu/solve_lu_c128_q4_n1024_rhs128": {
        "metric": "tflops",
        "value": 8.0,
        "unit": "TF/s/GPU",
        "ms_est": 0.45,
        "source": "analytic_a100_roofline (blocked-panel CALU on P=4/16 square mesh)",
    },
    "native2d_calu/solve_lu_c128_q4_n2048_rhs256": {
        "metric": "tflops",
        "value": 11.0,
        "unit": "TF/s/GPU",
        "ms_est": 2.4,
        "source": "analytic_a100_roofline (blocked-panel CALU on P=4/16 square mesh)",
    },
    "la/batched_eigh_c128_16x312": {
        "metric": "ms",
        "value": 28.0,
        "unit": "ms",
        "ms_est": 28.0,
        "source": "analytic_a100_roofline (cuSOLVER batched zheevd reference)",
    },
    "la/batched_eigh_c128_4x600": {
        "metric": "ms",
        "value": 36.0,
        "unit": "ms",
        "ms_est": 36.0,
        "source": "analytic_a100_roofline (cuSOLVER batched zheevd reference)",
    },
    "la/batched_eigh_f64_16x312": {
        "metric": "ms",
        "value": 14.0,
        "unit": "ms",
        "ms_est": 14.0,
        "source": "analytic_a100_roofline (cuSOLVER batched dsyevd reference)",
    },
    "la/face_chol_qr2_c128_4x2048x256": {
        "metric": "tflops",
        "value": 14.0,
        "unit": "TF/s/GPU",
        "ms_est": 0.92,
        "source": "analytic_a100_roofline (2-pass CholQR2 row-slab GEMM+TRSM; P=1 ms_est)",
    },
    "la/face_chol_qr2_c128_4x4096x512": {
        "metric": "tflops",
        "value": 15.5,
        "unit": "TF/s/GPU",
        "ms_est": 6.65,
        "source": "analytic_a100_roofline (2-pass CholQR2 row-slab GEMM+TRSM; P=1 ms_est)",
    },
    "la/dist_eigh_c128_2048": {
        "metric": "ms",
        "value": 115.0,
        "unit": "ms",
        "ms_est": 115.0,
        "source": "measured_a100 (Perlmutter 1N-40G P=4 cuSOLVERMp eigh n=2048)",
    },
    "la/dist_eigh_f64_2048": {
        "metric": "ms",
        "value": 65.0,
        "unit": "ms",
        "ms_est": 65.0,
        "source": "measured_a100 (Perlmutter 1N-40G P=4 cuSOLVERMp eigh n=2048 f64)",
    },
    "la/dist_eigh_c128_4096": {
        "metric": "ms",
        "value": 340.0,
        "unit": "ms",
        "ms_est": 340.0,
        "source": "measured_a100 (Perlmutter 1N-40G P=4 cuSOLVERMp eigh n=4096)",
    },
    "la/dist_eigh_f64_4096": {
        "metric": "ms",
        "value": 190.0,
        "unit": "ms",
        "ms_est": 190.0,
        "source": "measured_a100 (Perlmutter 1N-40G P=4 cuSOLVERMp eigh n=4096 f64)",
    },
}

ALL_FAMILIES = (
    "active_gemm",
    "active_subspace",
    "kdft_m6",
    "kdft_m7",
    "kdft_m11",
    "kconv_outer",
    "lg_project",
    "plane_gather",
    "la",
    "native2d_calu",
)


@dataclasses.dataclass
class BenchRecord:
    """One measured (or planned dry-run) kernel benchmark row."""

    key: str
    family: str
    label: str
    shape_desc: str
    route: str
    status: str = "OK"
    native_ms: float | None = None
    xla_ms: float | None = None
    speedup_vs_xla: float | None = None
    achieved_tflops: float | None = None
    achieved_gb_s: float | None = None
    analytic_peak_pct: float | None = None
    peak_kind: str = ""
    rel_err: float | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        ref = A100_REFERENCES.get(self.key)
        if ref is not None:
            d["a100_ref"] = ref
            d["ratio_vs_a100"] = _compute_ratio_vs_a100(self, ref)
        return d


# ---------------------------------------------------------------------------
# Pure-stdlib utilities (safe on login nodes / dry-run)
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _detect_rocprof() -> bool:
    """True if running under ``rocprofv3`` (checked via ``/proc/self/maps`` and env)."""
    try:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
        if "librocprofiler-sdk-tool" in maps or "librocprofiler" in maps:
            return True
    except OSError:
        pass
    return any(
        os.environ.get(k)
        for k in ("ROCPROF_OUTPUT_PATH", "ROCPROFILER_LIBRARY_CTOR", "ROCP_TOOL_LIBRARIES")
    )


def _compute_ratio_vs_a100(rec: BenchRecord, ref: dict[str, Any]) -> float | None:
    """Return MI250X / A100 performance ratio (>1.0 means MI250X faster / higher throughput)."""
    metric = ref.get("metric")
    rval = ref.get("value")
    if not rval or rval <= 0:
        return None
    if metric == "tflops" and rec.achieved_tflops is not None:
        return rec.achieved_tflops / float(rval)
    if metric == "gb_s" and rec.achieved_gb_s is not None:
        return rec.achieved_gb_s / float(rval)
    if metric == "ms" and rec.native_ms is not None and rec.native_ms > 0:
        return float(rval) / rec.native_ms
    return None


def _fmt_num(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:{fmt}}{suffix}"


def _format_a100_ref(ref: dict[str, Any] | None) -> str:
    if not ref:
        return "-"
    tag = "M" if str(ref.get("source", "")).startswith("measured_") else "R"
    return f"{ref['value']:.1f} {ref['unit']} [{tag}]"


def render_markdown_table(meta: dict[str, Any], records: list[BenchRecord]) -> str:
    """Format a compact Markdown roofline & A100 comparison report."""
    lines: list[str] = []
    lines.append("# Frontier MI250X Kernel Roofline & A100 Comparison")
    lines.append("")
    lines.append(
        f"- **Mode:** `{meta['mode']}` | **Platform:** `{meta['platform']}` | "
        f"**Device:** `{meta['device_kind']}` | **Mesh:** `{meta['mesh_shape']}` "
        f"(`P={meta['process_count']}`)"
    )
    lines.append(
        f"- **JAX:** `{meta['jax_version']}` | **Git:** `{meta['git_sha']}` | "
        f"**rocprofv3:** `{meta['rocprof_active']}` | **UTC:** `{meta['timestamp_utc']}`"
    )
    lines.append(
        f"- **Peak Reference (analytic):** MI250X 1-GCD = "
        f"`{HARDWARE_PEAKS['MI250X_1GCD']['fp64_mfma_tflops']} TF/s` FP64 MFMA / "
        f"`{HARDWARE_PEAKS['MI250X_1GCD']['fp64_vec_tflops']} TF/s` FP64 VALU / "
        f"`{HARDWARE_PEAKS['MI250X_1GCD']['hbm_gb_s']:.1f} GB/s` HBM2e; "
        f"Perlmutter A100 = `{HARDWARE_PEAKS['A100_SXM4_40GB']['fp64_mfma_tflops']} TF/s` FP64 DMMA / "
        f"`{HARDWARE_PEAKS['A100_SXM4_40GB']['fp64_vec_tflops']} TF/s` FP64 VALU / "
        f"`{HARDWARE_PEAKS['A100_SXM4_40GB']['hbm_gb_s']:.0f} GB/s` (40G) or "
        f"`{HARDWARE_PEAKS['A100_SXM4_80GB']['hbm_gb_s']:.0f} GB/s` (80G)."
    )
    lines.append(
        "- **Legend:** `% Peak` is **analytic** (compulsory work / measured kernel time, not hardware PMU counters). "
        "A100 Ref tags: `[M]` measured Perlmutter, `[R]` analytic A100 roofline; `MI250X/A100 > 1.0×` = faster."
    )
    lines.append("")
    lines.append(
        "| Kernel | Shape / Route | MI250X ms | XLA ms | vs XLA | Achieved | % Peak (analytic) | A100 Ref | MI250X/A100 | Rel Err / Status |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for rec in records:
        ref = A100_REFERENCES.get(rec.key)
        ratio = _compute_ratio_vs_a100(rec, ref) if ref else None
        if rec.achieved_tflops is not None and rec.achieved_gb_s is not None:
            ach = f"{rec.achieved_tflops:.2f} TF/s ({rec.achieved_gb_s:.0f} GB/s)"
        elif rec.achieved_tflops is not None:
            ach = f"{rec.achieved_tflops:.2f} TF/s"
        elif rec.achieved_gb_s is not None:
            ach = f"{rec.achieved_gb_s:.0f} GB/s"
        else:
            ach = "-"
        pct = _fmt_num(rec.analytic_peak_pct, ".1f", "%")
        if rec.peak_kind and pct != "-":
            pct = f"{pct} ({rec.peak_kind})"
        status_cell = rec.status
        if rec.rel_err is not None and math.isfinite(rec.rel_err):
            status_cell = f"{rec.rel_err:.1e} ({rec.status})"
        lines.append(
            f"| `{rec.label}` | {rec.shape_desc} (`{rec.route}`) "
            f"| {_fmt_num(rec.native_ms, '.3f')} "
            f"| {_fmt_num(rec.xla_ms, '.3f')} "
            f"| {_fmt_num(rec.speedup_vs_xla, '.2f', '×')} "
            f"| {ach} | {pct} | {_format_a100_ref(ref)} "
            f"| {_fmt_num(ratio, '.2f', '×')} | {status_cell} |"
        )
    lines.append("")
    return "\n".join(lines)


def planned_dry_run_records(mode: str, families: set[str]) -> list[BenchRecord]:
    """Build the planned benchmark manifest without importing JAX or touching GPUs."""
    p_est = {"micro": 1, "p4": 4, "p16": 16, "auto": 1}.get(mode, 1)
    rows: list[BenchRecord] = []
    if "active_gemm" in families:
        rows.extend([
            BenchRecord("active_gemm/f64_2048x2048x512_full", "active_gemm",
                        "active_gemm f64 2048²×512 (full)", "nq=4, M=N=2048, K=512 f64", "device_mfma", "DRY_RUN"),
            BenchRecord("active_gemm/c128_2048x2048x512_full", "active_gemm",
                        "active_gemm c128 2048²×512 (full)", "nq=4, M=N=2048, K=512 c128", "device_mfma", "DRY_RUN"),
            BenchRecord("active_gemm/c128_2048x2048x512_half", "active_gemm",
                        "active_gemm c128 2048²×512 (50% K)", "nq=4, M=N=2048, K_act=256/512 c128", "device_mfma", "DRY_RUN"),
            BenchRecord("active_gemm/c128_fe_64x156x936x156_half", "active_gemm",
                        "active_gemm Fe Sigma(tau)", "nq=64, M=N=156, K_act~468/936 c128", "device_mfma", "DRY_RUN"),
        ])
    if "active_subspace" in families:
        rows.extend([
            BenchRecord("active_subspace/project_c128_cap128_b32_d16384", "active_subspace",
                        "active_subspace project c128", "cap=128 act=64 blk=32 D=16384 c128", "active_subspace_mfma", "DRY_RUN"),
            BenchRecord("active_subspace/reconstruct_c128_cap128_b32_d16384", "active_subspace",
                        "active_subspace reconstruct c128", "cap=128 act=64 cols=32 D=16384 c128", "active_subspace_mfma", "DRY_RUN"),
            BenchRecord("active_subspace/ortho_c128_cap128_b32_d16384", "active_subspace",
                        "active_subspace ortho c128", "cap=128 act=64 blk=32 D=16384 c128", "active_subspace_mfma", "DRY_RUN"),
        ])
    if "kdft_m6" in families:
        rows.extend([
            BenchRecord("kdft_m6/4x4x4_ns2_g8_c78_p40", "kdft_m6",
                        "kdft Mode 6 (4×4×4)", "4×4×4 ns=2 g=8 c=78 p=40", "kbox_plane", "DRY_RUN"),
            BenchRecord("kdft_m6/8x8x1_ns2_g8_c90_p40", "kdft_m6",
                        "kdft Mode 6 (8×8×1)", "8×8×1 ns=2 g=8 c=90 p=40", "kbox_plane", "DRY_RUN"),
        ])
    if "kdft_m7" in families:
        rows.extend([
            BenchRecord("kdft_m7/4x4x4_ns2_single", "kdft_m7",
                        "kdft Mode 7 (4×4×4 single)", "4×4×4 ns=2 m=256", "kbox_unfold/single", "DRY_RUN"),
            BenchRecord("kdft_m7/12x12x12_ns2_col", "kdft_m7",
                        "kdft Mode 7 (12³ ns=2 col)", "12×12×12 ns=2 m=32", "kbox_unfold/col", "DRY_RUN"),
            BenchRecord("kdft_m7/20x20x20_ns1_split", "kdft_m7",
                        "kdft Mode 7 (20³ ns=1 split)", "20×20×20 ns=1 m=16", "kbox_unfold/split", "DRY_RUN"),
            BenchRecord("kdft_m7/4x4x4_ns1_wparent", "kdft_m7",
                        "kdft Mode 7 (4×4×4 wparent)", "4×4×4 ns=1 m=256 fused W", "kbox_wparent", "DRY_RUN"),
        ])
    if "kdft_m11" in families:
        rows.extend([
            BenchRecord("kdft_m11/4x4x4_ns2_m11q", "kdft_m11",
                        "kdft Mode 11 m11q (4×4×4)", "4×4×4 ns=2 m=256 nq_out=8", "kbox_chi_q", "DRY_RUN"),
            BenchRecord("kdft_m11/12x12x12_ns2_m11q", "kdft_m11",
                        "kdft Mode 11 m11q (12³)", "12×12×12 ns=2 m=32 nq_out=72", "kbox_chi_q", "DRY_RUN"),
        ])
    if "kconv_outer" in families:
        rows.extend([
            BenchRecord("kconv_outer/5x5x1_outer", "kconv_outer",
                        "BSE kconv_outer (5×5×1)", "5×5×1 na=nb=2 mx=my=96 K=8", "kdft_outer", "DRY_RUN"),
            BenchRecord("kconv_outer/5x5x1_outer_dec", "kconv_outer",
                        "BSE kconv_outer_dec (5×5×1 nc=8)", "5×5×1 na=nb=2 mx=my=96 K=8 nc=8", "kdft_outer_dec/valu", "DRY_RUN"),
            BenchRecord("kconv_outer/5x5x1_outer_dec_nc16", "kconv_outer",
                        "BSE kconv_outer_dec (5×5×1 nc=16 MFMA)", "5×5×1 na=nb=2 mx=my=96 K=8 nc=16", "kdft_outer_dec/mfma", "DRY_RUN"),
            BenchRecord("kconv_outer/5x5x1_outer_dec_nc32", "kconv_outer",
                        "BSE kconv_outer_dec (5×5×1 nc=32 MFMA)", "5×5×1 na=nb=2 mx=my=96 K=8 nc=32", "kdft_outer_dec/mfma", "DRY_RUN"),
            BenchRecord("kconv_outer/4x4x4_outer", "kconv_outer",
                        "BSE kconv_outer (4×4×4)", "4×4×4 na=nb=2 mx=my=128 K=8", "kdft_outer", "DRY_RUN"),
            BenchRecord("kconv_outer/4x4x4_outer_dec", "kconv_outer",
                        "BSE kconv_outer_dec (4×4×4 nc=8)", "4×4×4 na=nb=2 mx=my=128 K=8 nc=8", "kdft_outer_dec/valu", "DRY_RUN"),
            BenchRecord("kconv_outer/4x4x4_outer_dec_nc16", "kconv_outer",
                        "BSE kconv_outer_dec (4×4×4 nc=16 MFMA)", "4×4×4 na=nb=2 mx=my=128 K=8 nc=16", "kdft_outer_dec/mfma", "DRY_RUN"),
            BenchRecord("kconv_outer/4x4x4_outer_dec_nc32", "kconv_outer",
                        "BSE kconv_outer_dec (4×4×4 nc=32 MFMA)", "4×4×4 na=nb=2 mx=my=128 K=8 nc=32", "kdft_outer_dec/mfma", "DRY_RUN"),
        ])
    if "lg_project" in families:
        rows.extend([
            BenchRecord("lg_project/c128_b16_256x256_ops8", "lg_project",
                        "lg_project c128 (16×256²)", "B=16 ml=nl=256 n_ops=8 c128", "lorrax_lg_project", "DRY_RUN"),
            BenchRecord("lg_project/c128_b32_512x512_ops8", "lg_project",
                        "lg_project c128 (32×512²)", "B=32 ml=nl=512 n_ops=8 c128", "lorrax_lg_project", "DRY_RUN"),
        ])
    if "plane_gather" in families:
        rows.extend([
            BenchRecord("plane_gather/c128_b128_32x30", "plane_gather",
                        "plane_gather c128 (32×30)", "B=128 plane=32×30 c128", "kdft_plane_gather", "DRY_RUN"),
            BenchRecord("plane_gather/c128_b128_45x36", "plane_gather",
                        "plane_gather c128 (45×36)", "B=128 plane=45×36 c128", "kdft_plane_gather", "DRY_RUN"),
        ])
    if "la" in families:
        rows.extend([
            BenchRecord("la/batched_eigh_c128_16x312", "la",
                        "rocsolver batched eigh c128", "16×312×312 c128/rank", "rocsolver_heevd", "DRY_RUN"),
            BenchRecord("la/batched_eigh_c128_4x600", "la",
                        "rocsolver batched eigh c128", "4×600×600 c128/rank", "rocsolver_heevd", "DRY_RUN"),
            BenchRecord("la/batched_eigh_f64_16x312", "la",
                        "rocsolver batched eigh f64", "16×312×312 f64/rank", "rocsolver_syevd", "DRY_RUN"),
            BenchRecord("la/face_chol_qr2_c128_4x2048x256", "la",
                        "face_chol_qr2 (n=2048)", f"4×2048×256 c128 (P={p_est})", "face_chol_qr2", "DRY_RUN"),
            BenchRecord("la/face_chol_qr2_c128_4x4096x512", "la",
                        "face_chol_qr2 (n=4096)", f"4×4096×512 c128 (P={p_est})", "face_chol_qr2", "DRY_RUN"),
        ])
        if p_est >= 4:
            rows.extend([
                BenchRecord("la/dist_eigh_c128_2048", "la",
                            "ELPA dist eigh c128 n=2048", f"2048×2048 c128 (P={p_est})", "elpa_1stage", "DRY_RUN"),
                BenchRecord("la/dist_eigh_f64_2048", "la",
                            "ELPA dist eigh f64 n=2048", f"2048×2048 f64 (P={p_est})", "elpa_1stage", "DRY_RUN"),
                BenchRecord("la/dist_eigh_c128_4096", "la",
                            "ELPA dist eigh c128 n=4096", f"4096×4096 c128 (P={p_est})", "elpa_1stage", "DRY_RUN"),
                BenchRecord("la/dist_eigh_f64_4096", "la",
                            "ELPA dist eigh f64 n=4096", f"4096×4096 f64 (P={p_est})", "elpa_1stage", "DRY_RUN"),
            ])
    if "native2d_calu" in families:
        if p_est >= 4:
            rows.extend([
                BenchRecord("native2d_calu/solve_lu_c128_q4_n1024_rhs128", "native2d_calu",
                            "native2d CALU solve (n=1024)", f"q=4 1024×1024 rhs=128 c128 (P={p_est})", "native2d_calu", "DRY_RUN"),
                BenchRecord("native2d_calu/solve_lu_c128_q4_n2048_rhs256", "native2d_calu",
                            "native2d CALU solve (n=2048)", f"q=4 2048×2048 rhs=256 c128 (P={p_est})", "native2d_calu", "DRY_RUN"),
            ])
        else:
            rows.extend([
                BenchRecord("native2d_calu/solve_lu_c128_q4_n1024_rhs128", "native2d_calu",
                            "native2d CALU solve (n=1024)", f"q=4 1024×1024 rhs=128 c128 (P={p_est})", "native2d_calu",
                            "DRY_RUN (P<4 skip; use --mode p4/p16)"),
                BenchRecord("native2d_calu/solve_lu_c128_q4_n2048_rhs256", "native2d_calu",
                            "native2d CALU solve (n=2048)", f"q=4 2048×2048 rhs=256 c128 (P={p_est})", "native2d_calu",
                            "DRY_RUN (P<4 skip; use --mode p4/p16)"),
            ])
    return rows


# ---------------------------------------------------------------------------
# Runtime / GPU helpers (imported lazily after runtime init)
# ---------------------------------------------------------------------------


def _ensure_repo_pythonpath() -> None:
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    services_root = REPO_ROOT / "services"
    if services_root.is_dir():
        for entry in sorted(services_root.iterdir()):
            svc_src = entry / "src"
            if svc_src.is_dir():
                s = str(svc_src)
                if s not in sys.path:
                    sys.path.insert(0, s)


def _rel_err(a, b) -> float:
    import numpy as np

    a_np, b_np = np.asarray(a), np.asarray(b)
    if a_np.shape != b_np.shape or not (np.isfinite(a_np).all() and np.isfinite(b_np).all()):
        return float("inf")
    diff = float(np.max(np.abs(a_np - b_np)))
    scale = float(np.max(np.abs(b_np)))
    return diff / max(scale, 1e-300)


def _timed_ms(fn, args: tuple, *, warmup: int = 2, reps: int = 10, rounds: int = 3, collective: bool = False) -> float:
    """Return median per-call wall time in milliseconds across ``rounds`` rounds (max across ranks if collective)."""
    import jax
    import numpy as np
    from jax.experimental import multihost_utils

    for _ in range(max(1, warmup)):
        out = fn(*args)
        jax.block_until_ready(out)

    round_ms: list[float] = []
    for r_idx in range(max(1, rounds)):
        if collective and int(jax.process_count()) > 1:
            multihost_utils.sync_global_devices(f"frontier_profile_r{r_idx}")
        t0 = time.perf_counter()
        out = None
        for _ in range(max(1, reps)):
            out = fn(*args)
        jax.block_until_ready(out)
        dt_ms = (time.perf_counter() - t0) / max(1, reps) * 1e3
        round_ms.append(dt_ms)

    med_ms = float(np.median(round_ms))
    if collective and int(jax.process_count()) > 1:
        gathered = np.asarray(multihost_utils.process_allgather(np.asarray([med_ms], dtype=np.float64)))
        med_ms = float(np.max(gathered))
    return med_ms


def _make_unfold_tables(rng, nk: int, n_parent: int, m_l: int, m_r: int, ns: int, n_l: int, n_r: int, mesh_shape: tuple[int, int]):
    """Self-contained synthetic valid ``UnfoldLoadTables`` (no dependency on ``tests/``)."""
    import numpy as np
    from symmetry_maps import UnfoldLoadTables

    px, py = mesh_shape
    row = rng.integers(0, n_parent, nk).astype(np.int32)
    trs = (rng.random(nk) < 0.4).astype(np.int32)
    lsrc = rng.integers(-1, m_l * n_l, (nk, px * m_l * n_l)).astype(np.int32)
    rsrc = rng.integers(-1, m_r * n_r, (nk, py * m_r * n_r)).astype(np.int32)
    mph = np.exp(2j * np.pi * rng.random(lsrc.shape)).astype(np.complex128)
    nph = np.exp(2j * np.pi * rng.random(rsrc.shape)).astype(np.complex128)
    if ns == 1:
        spin = np.ones((nk, 1, 1), dtype=np.complex128)
    else:
        raw = rng.standard_normal((nk, ns, ns)) + 1j * rng.standard_normal((nk, ns, ns))
        spin, _ = np.linalg.qr(raw)
        spin = spin.astype(np.complex128)
    return UnfoldLoadTables(
        row=row,
        trs=trs,
        lsrc=lsrc,
        rsrc=rsrc,
        mph=mph,
        nph=nph,
        spin=spin,
        n_parent=n_parent,
        mesh_shape=(px, py),
        conj_trs=0,
    )


def _peak_profile(platform: str) -> dict[str, float | str]:
    if platform == "ROCM":
        return HARDWARE_PEAKS["MI250X_1GCD"]
    return HARDWARE_PEAKS["A100_SXM4_40GB"]


# ---------------------------------------------------------------------------
# Benchmark Family 1: active_gemm
# ---------------------------------------------------------------------------


def bench_active_gemm(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from distrib_la import _active_local_device as dvc
    from distrib_la._active_local import active_local_matmul

    dev = jax.local_devices()[0]
    rng = np.random.default_rng(4001)
    peaks = _peak_profile(platform)
    peak_tf = float(peaks["fp64_mfma_tflops"])

    cases = [
        ("active_gemm/f64_2048x2048x512_full", "active_gemm f64 2048²×512 (full)",
         4, 2048, 512, 2048, np.float64, 1.0),
        ("active_gemm/c128_2048x2048x512_full", "active_gemm c128 2048²×512 (full)",
         4, 2048, 512, 2048, np.complex128, 1.0),
        ("active_gemm/c128_2048x2048x512_half", "active_gemm c128 2048²×512 (50% K)",
         4, 2048, 512, 2048, np.complex128, 0.5),
        ("active_gemm/c128_fe_64x156x936x156_half", "active_gemm Fe Sigma(tau)",
         64, 156, 936, 156, np.complex128, 0.5),
    ]

    records: list[BenchRecord] = []
    for key, label, nq, m, k, n, dt, active_frac in cases:
        cplx = np.dtype(dt).kind == "c"
        if active_frac >= 1.0:
            bounds_np = np.tile(np.array([[0, k]], dtype=np.int32), (nq, 1))
        else:
            k_act = max(1, int(round(k * active_frac)))
            lo = rng.integers(0, max(1, k - k_act + 1), size=nq, dtype=np.int32)
            bounds_np = np.stack([lo, lo + k_act], axis=1).astype(np.int32)
        mean_k_act = float(np.mean(bounds_np[:, 1] - bounds_np[:, 0]))
        flops_per_mac = 8.0 if cplx else 2.0
        total_flops = flops_per_mac * nq * m * n * mean_k_act
        shape_desc = f"nq={nq}, {m}×{int(round(mean_k_act))}/{k}×{n} {np.dtype(dt).name}"

        def _draw(*s):
            x = rng.standard_normal(s)
            if cplx:
                x = x + 1j * rng.standard_normal(s)
            return x.astype(dt)

        A = jax.device_put(jnp.asarray(_draw(nq, m, k)), dev)
        B = jax.device_put(jnp.asarray(_draw(nq, k, n)), dev)
        W = jax.device_put(jnp.asarray(_draw(nq, k)), dev)
        BD = jax.device_put(jnp.asarray(bounds_np), dev)
        alpha = np.complex128(1.0)
        beta = np.complex128(0.0)

        try:
            dvc.require_active_local_device(platform)
            fn_dev = jax.jit(lambda a, b, bd, w: dvc.active_local_device(
                a, b, bd, w, None, alpha=alpha, beta=beta))
            fn_xla = jax.jit(lambda a, b, bd, w: active_local_matmul(
                a, b, bd, w, None, alpha=alpha, beta=beta))
            t_dev = _timed_ms(fn_dev, (A, B, BD, W), warmup=warmup, reps=reps, rounds=rounds)
            t_xla = _timed_ms(fn_xla, (A, B, BD, W), warmup=warmup, reps=reps, rounds=rounds)
            err = _rel_err(fn_dev(A, B, BD, W), fn_xla(A, B, BD, W))
            tflops = (total_flops / 1e12) / (t_dev / 1e3)
            pct = 100.0 * tflops / peak_tf
            records.append(BenchRecord(
                key=key,
                family="active_gemm",
                label=label,
                shape_desc=shape_desc,
                route="active_gemm_device",
                status="OK" if err <= 1e-12 else "WARN_ERR",
                native_ms=t_dev,
                xla_ms=t_xla,
                speedup_vs_xla=t_xla / t_dev if t_dev > 0 else None,
                achieved_tflops=tflops,
                analytic_peak_pct=pct,
                peak_kind="FP64-MFMA",
                rel_err=err,
                extra={"flops": total_flops, "mean_k_active": mean_k_act},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="active_gemm", label=label, shape_desc=shape_desc,
                route="active_gemm_device", status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del A, B, W, BD
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 1b: active_subspace (CDNA2 MFMA subspace GEMMs vs XLA)
# ---------------------------------------------------------------------------


def bench_active_subspace(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from distrib_la.active_subspace import plan_local_subspace
    from distrib_la.subspace import XlaSubspacePlan

    dev = jax.local_devices()[0]
    rng = np.random.default_rng(4003)
    peaks = _peak_profile(platform)
    peak_mfma = float(peaks["fp64_mfma_tflops"])

    cap, b, act, dim = 128, 32, 64, 16384
    rnd = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex128)
    v_np = rnd(cap, dim)
    v_np /= np.maximum(np.linalg.norm(v_np, axis=1, keepdims=True), 1e-12)
    hv_np = rnd(cap, dim)
    p_np = rnd(b, dim)
    c_np = rnd(cap, b)
    h0_np = np.zeros((cap, cap), dtype=np.complex128)
    tmpl_np = np.zeros((b, dim), dtype=np.complex128)

    V = jax.device_put(jnp.asarray(v_np), dev)
    HV = jax.device_put(jnp.asarray(hv_np), dev)
    P_blk = jax.device_put(jnp.asarray(p_np), dev)
    C = jax.device_put(jnp.asarray(c_np), dev)
    H0 = jax.device_put(jnp.asarray(h0_np), dev)
    TMPL = jax.device_put(jnp.asarray(tmpl_np), dev)

    records: list[BenchRecord] = []
    try:
        nat = plan_local_subspace(capacity=cap, n_eig=b, max_block_size=b)
        xla = XlaSubspacePlan(capacity=cap, n_eig=b)
        route = f"active_subspace/{nat.handlers}"

        # 1. project: active (act x b) Gram block of V^H @ HV
        try:
            f_n = jax.jit(lambda v, hv, h: nat.project(v, hv, act, h, act - b, b))
            f_x = jax.jit(lambda v, hv, h: xla.project(v, hv, act, h, act - b, b))
            tn = _timed_ms(f_n, (V, HV, H0), warmup=warmup, reps=reps, rounds=rounds)
            tx = _timed_ms(f_x, (V, HV, H0), warmup=warmup, reps=reps, rounds=rounds)
            err = _rel_err(f_n(V, HV, H0), f_x(V, HV, H0))
            flops = 8.0 * act * b * dim
            tf = (flops / 1e12) / (tn / 1e3)
            records.append(BenchRecord(
                key="active_subspace/project_c128_cap128_b32_d16384",
                family="active_subspace",
                label="active_subspace project c128",
                shape_desc=f"cap={cap} act={act} blk={b} D={dim} c128",
                route=route,
                status="OK" if err <= 1e-11 else "WARN_ERR",
                native_ms=tn,
                xla_ms=tx,
                speedup_vs_xla=tx / tn if tn > 0 else None,
                achieved_tflops=tf,
                analytic_peak_pct=100.0 * tf / peak_mfma,
                peak_kind="FP64-MFMA",
                rel_err=err,
                extra={"flops": flops},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key="active_subspace/project_c128_cap128_b32_d16384",
                family="active_subspace",
                label="active_subspace project c128",
                shape_desc=f"cap={cap} act={act} blk={b} D={dim} c128",
                route=route,
                status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))

        # 2. reconstruct: X = C^T V, HX = C^T HV over active prefix
        try:
            f_n = jax.jit(lambda v, hv, c, t: nat.reconstruct(v, hv, c, act, t, columns=b, compute_image=True))
            f_x = jax.jit(lambda v, hv, c, t: xla.reconstruct(v, hv, c, act, t, columns=b, compute_image=True))
            tn = _timed_ms(f_n, (V, HV, C, TMPL), warmup=warmup, reps=reps, rounds=rounds)
            tx = _timed_ms(f_x, (V, HV, C, TMPL), warmup=warmup, reps=reps, rounds=rounds)
            on = f_n(V, HV, C, TMPL)
            ox = f_x(V, HV, C, TMPL)
            err = max(_rel_err(on[0], ox[0]), _rel_err(on[1], ox[1]))
            flops = 2.0 * 8.0 * act * b * dim
            tf = (flops / 1e12) / (tn / 1e3)
            records.append(BenchRecord(
                key="active_subspace/reconstruct_c128_cap128_b32_d16384",
                family="active_subspace",
                label="active_subspace reconstruct c128",
                shape_desc=f"cap={cap} act={act} cols={b} D={dim} c128",
                route=route,
                status="OK" if err <= 1e-11 else "WARN_ERR",
                native_ms=tn,
                xla_ms=tx,
                speedup_vs_xla=tx / tn if tn > 0 else None,
                achieved_tflops=tf,
                analytic_peak_pct=100.0 * tf / peak_mfma,
                peak_kind="FP64-MFMA",
                rel_err=err,
                extra={"flops": flops},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key="active_subspace/reconstruct_c128_cap128_b32_d16384",
                family="active_subspace",
                label="active_subspace reconstruct c128",
                shape_desc=f"cap={cap} act={act} cols={b} D={dim} c128",
                route=route,
                status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))

        # 3. orthogonalize: 2-pass CGS (2 * (V^H P + P -= V G))
        try:
            f_n = jax.jit(lambda v, p: nat.orthogonalize(v, p, act))
            f_x = jax.jit(lambda v, p: xla.orthogonalize(v, p, act))
            tn = _timed_ms(f_n, (V, P_blk), warmup=warmup, reps=reps, rounds=rounds)
            tx = _timed_ms(f_x, (V, P_blk), warmup=warmup, reps=reps, rounds=rounds)
            err = _rel_err(f_n(V, P_blk), f_x(V, P_blk))
            flops = 4.0 * 8.0 * act * b * dim
            tf = (flops / 1e12) / (tn / 1e3)
            records.append(BenchRecord(
                key="active_subspace/ortho_c128_cap128_b32_d16384",
                family="active_subspace",
                label="active_subspace ortho c128",
                shape_desc=f"cap={cap} act={act} blk={b} D={dim} c128",
                route=route,
                status="OK" if err <= 1e-11 else "WARN_ERR",
                native_ms=tn,
                xla_ms=tx,
                speedup_vs_xla=tx / tn if tn > 0 else None,
                achieved_tflops=tf,
                analytic_peak_pct=100.0 * tf / peak_mfma,
                peak_kind="FP64-MFMA",
                rel_err=err,
                extra={"flops": flops},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key="active_subspace/ortho_c128_cap128_b32_d16384",
                family="active_subspace",
                label="active_subspace ortho c128",
                shape_desc=f"cap={cap} act={act} blk={b} D={dim} c128",
                route=route,
                status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
    except Exception as exc:  # noqa: BLE001
        records.append(BenchRecord(
            key="active_subspace/project_c128_cap128_b32_d16384",
            family="active_subspace",
            label="active_subspace (plan)",
            shape_desc=f"cap={cap} act={act} blk={b} D={dim} c128",
            route="active_subspace",
            status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
        ))
    finally:
        del V, HV, P_blk, C, H0, TMPL
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 2: kdft Mode 6 (kbox_plane vs XLA)
# ---------------------------------------------------------------------------


def bench_kdft_mode6(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import numpy as np
    from ffi import fft as F

    dev = jax.local_devices()[0]
    rng = np.random.default_rng(4006)
    peak_bw = float(_peak_profile(platform)["hbm_gb_s"])
    cases = [
        ("kdft_m6/4x4x4_ns2_g8_c78_p40", "kdft Mode 6 (4×4×4)", (4, 4, 4), 2, 8, 78, 40),
        ("kdft_m6/8x8x1_ns2_g8_c90_p40", "kdft Mode 6 (8×8×1)", (8, 8, 1), 2, 8, 90, 40),
    ]
    records: list[BenchRecord] = []
    for key, label, kg, ns, g, c, p in cases:
        nk = math.prod(kg)
        shape_desc = f"{kg[0]}×{kg[1]}×{kg[2]} ns={ns} g={g} c={c} p={p}"
        rnd = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex128)
        D = jax.device_put(rnd(nk, g, ns, 2 * c, ns, p), dev)
        Fp = jax.device_put(np.exp(2j * np.pi * rng.random((nk, g, p))).astype(np.complex128), dev)
        q4 = np.asarray([1, 1j, -1, -1j], dtype=np.complex128)
        tabs = dict(
            perm_l=rng.permutation(ns), phase_l=q4[rng.integers(0, 4, ns)],
            perm_r=rng.permutation(ns), phase_r=q4[rng.integers(0, 4, ns)],
        )
        # Compulsory HBM bytes: D read + F read + U write (nk, c, g*p) complex128
        compulsory_gb = (D.size + Fp.size + nk * c * g * p) * 16.0 / 1e9
        route = "kdft_plane" if platform == "ROCM" else "mathdx_plane"
        try:
            f_nat = jax.jit(F.make_fused_conv_kplane(mesh, kg, ns, **tabs))
            with F.xla_reference():
                f_xla = jax.jit(F.make_fused_conv_kplane(mesh, kg, ns, **tabs))
            t_nat = _timed_ms(f_nat, (D, Fp), warmup=warmup, reps=reps, rounds=rounds)
            t_xla = _timed_ms(f_xla, (D, Fp), warmup=warmup, reps=reps, rounds=rounds)
            err = _rel_err(f_nat(D, Fp), f_xla(D, Fp))
            gb_s = compulsory_gb / (t_nat / 1e3)
            records.append(BenchRecord(
                key=key,
                family="kdft_m6",
                label=label,
                shape_desc=shape_desc,
                route=route,
                status="OK" if err <= 1e-12 else "WARN_ERR",
                native_ms=t_nat,
                xla_ms=t_xla,
                speedup_vs_xla=t_xla / t_nat if t_nat > 0 else None,
                achieved_gb_s=gb_s,
                analytic_peak_pct=100.0 * gb_s / peak_bw,
                peak_kind="HBM",
                rel_err=err,
                extra={"compulsory_gb": compulsory_gb},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="kdft_m6", label=label, shape_desc=shape_desc,
                route=route, status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del D, Fp
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 3: kdft Mode 7 (kbox_unfold single + col/split + wparent)
# ---------------------------------------------------------------------------


def bench_kdft_mode7(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from ffi import fft as F
    from lxkit import device_put_process_local
    from symmetry_maps import device_load_tables

    rng = np.random.default_rng(4007)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))
    rnd = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex128)
    peak_bw = float(_peak_profile(platform)["hbm_gb_s"])
    collective = (px * py) > 1

    cases = [
        ("kdft_m7/4x4x4_ns2_single", "kdft Mode 7 (4×4×4 single)", (4, 4, 4), 2, 256, False),
        ("kdft_m7/12x12x12_ns2_col", "kdft Mode 7 (12³ ns=2 col)", (12, 12, 12), 2, 32, False),
        ("kdft_m7/20x20x20_ns1_split", "kdft Mode 7 (20³ ns=1 split)", (20, 20, 20), 1, 16, False),
        ("kdft_m7/4x4x4_ns1_wparent", "kdft Mode 7 (4×4×4 wparent)", (4, 4, 4), 1, 256, True),
    ]

    records: list[BenchRecord] = []
    for key, label, kg, ns, m_loc, fused_w in cases:
        nk = math.prod(kg)
        n_parent = max(2, nk // 8)
        mu, nu = m_loc * px, m_loc * py
        tg = _make_unfold_tables(rng, nk, n_parent, m_loc, m_loc, ns, ns, ns, (px, py))
        rows = sorted(rng.choice(nk, size=n_parent, replace=False).tolist())
        gl = device_load_tables(tg, mesh)
        G = put(rnd(n_parent, mu, ns, nu, ns), P(None, "x", None, "y", None))
        Gt = put(rnd(n_parent, mu, ns, nu, ns), P(None, "x", None, "y", None))

        arm = "wparent" if fused_w else (
            F._kdft_kbox_m7_plan(kg, ns)[0] if platform == "ROCM" else "mathdx"
        )
        scratch_b = 0 if fused_w else (
            F.kdft_kbox_m7_scratch_bytes(kg, ns, m_loc * m_loc) if platform == "ROCM" else 0
        )
        shape_desc = f"{kg[0]}×{kg[1]}×{kg[2]} ns={ns} m={m_loc}/rank"
        route = f"m7/{arm}"

        try:
            if fused_w:
                tw = _make_unfold_tables(rng, nk, n_parent, m_loc, m_loc, 1, 1, 1, (px, py))
                wl = device_load_tables(tw, mesh)
                Wp = put(rnd(n_parent, mu, nu), P(None, "x", "y"))
                Wt = put(rnd(n_parent, mu, nu), P(None, "x", "y"))
                build = lambda: F.make_kconv_klead_unfold(
                    mesh, kg, tg, store_rows=rows, norm="ortho", mult=1.0, w_tables=tw,
                )
                fn_nat_raw = build()
                f_nat = jax.jit(lambda g, gt, wp, wt, l, wl_: fn_nat_raw(g, gt, wp, load=l, Wt=wt, w_load=wl_))
                with F.xla_reference():
                    fx = build()
                f_xla = jax.jit(lambda g, gt, wp, wt, l, wl_: fx(g, gt, wp, load=l, Wt=wt, w_load=wl_))
                call_args = (G, Gt, Wp, Wt, gl, wl)
                # Per-rank compulsory HBM bytes: G+Gt read, Wp+Wt read, U write
                compulsory_gb = (
                    2 * n_parent * (ns * m_loc) ** 2 + 2 * n_parent * m_loc * m_loc + n_parent * (ns * m_loc) ** 2
                ) * 16.0 / 1e9
            else:
                W = put(rnd(nk, mu, nu), P(None, "x", "y"))
                build = lambda: F.make_kconv_klead_unfold(
                    mesh, kg, tg, store_rows=rows, norm="ortho", mult=1.0,
                )
                fn_nat_raw = build()
                f_nat = jax.jit(lambda g, gt, w, l: fn_nat_raw(g, gt, w, load=l))
                with F.xla_reference():
                    fx = build()
                f_xla = jax.jit(lambda g, gt, w, l: fx(g, gt, w, load=l))
                call_args = (G, Gt, W, gl)
                compulsory_gb = (
                    2 * n_parent * (ns * m_loc) ** 2 + nk * m_loc * m_loc + n_parent * (ns * m_loc) ** 2
                ) * 16.0 / 1e9

            t_nat = _timed_ms(f_nat, call_args, warmup=warmup, reps=reps, rounds=rounds, collective=collective)
            t_xla = _timed_ms(f_xla, call_args, warmup=warmup, reps=reps, rounds=rounds, collective=collective)
            out_nat = jax.block_until_ready(f_nat(*call_args))
            out_xla = jax.block_until_ready(f_xla(*call_args))
            err = _rel_err(out_nat.addressable_shards[0].data, out_xla.addressable_shards[0].data)
            gb_s = compulsory_gb / (t_nat / 1e3)
            # Multi-pass scratch traffic: single/wparent are 1-pass fused (0 extra scratch);
            # col/split stream intermediate scratch between passes (1 write + 1 read per pass).
            if fused_w or arm == "single":
                scratch_traffic_gb = 0.0
            elif scratch_b > 0:
                pass_mult = 4.0 if arm == "split" else 2.0
                scratch_traffic_gb = pass_mult * float(scratch_b) / 1e9
            else:
                scratch_traffic_gb = (
                    (4.0 if arm == "split" else 2.0) * nk * (ns * m_loc) ** 2 * 16.0 / 1e9
                    if arm in ("col", "split") else 0.0
                )
            algorithmic_pass_gb = compulsory_gb + scratch_traffic_gb
            alg_gb_s = algorithmic_pass_gb / (t_nat / 1e3)
            records.append(BenchRecord(
                key=key,
                family="kdft_m7",
                label=label,
                shape_desc=shape_desc,
                route=route,
                status="OK" if err <= 1e-12 else "WARN_ERR",
                native_ms=t_nat,
                xla_ms=t_xla,
                speedup_vs_xla=t_xla / t_nat if t_nat > 0 else None,
                achieved_gb_s=gb_s,
                analytic_peak_pct=100.0 * gb_s / peak_bw,
                peak_kind="HBM",
                rel_err=err,
                extra={
                    "arm": arm,
                    "scratch_bytes": int(scratch_b),
                    "has_fused_w_parent": bool(F.has_fused_w_parent(mesh, kg, ns)) if fused_w else None,
                    "compulsory_gb": compulsory_gb,
                    "compulsory_gb_per_rank": compulsory_gb,
                    "algorithmic_pass_gb": algorithmic_pass_gb,
                    "algorithmic_pass_gb_s": alg_gb_s,
                    "algorithmic_peak_pct": 100.0 * alg_gb_s / peak_bw,
                },
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="kdft_m7", label=label, shape_desc=shape_desc,
                route=route, status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del G, Gt
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 4: kdft Mode 11 (m11q on 4x4x4 & 12x12x12)
# ---------------------------------------------------------------------------


def bench_kdft_mode11(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from ffi import fft as F
    from lxkit import device_put_process_local
    from symmetry_maps import device_load_tables

    rng = np.random.default_rng(4011)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))
    rnd = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex128)
    peak_bw = float(_peak_profile(platform)["hbm_gb_s"])
    collective = (px * py) > 1

    cases = [
        ("kdft_m11/4x4x4_ns2_m11q", "kdft Mode 11 m11q (4×4×4)", (4, 4, 4), 2, 256, 8),
        ("kdft_m11/12x12x12_ns2_m11q", "kdft Mode 11 m11q (12³)", (12, 12, 12), 2, 32, 72),
    ]

    records: list[BenchRecord] = []
    for key, label, kg, ns, m_loc, nq_out in cases:
        nk = math.prod(kg)
        n_parent = max(2, nk // 8)
        mu, nu = m_loc * px, m_loc * py
        q_rows = sorted(rng.choice(nk, size=min(nk, nq_out), replace=False).tolist())
        q_arr = jnp.asarray(q_rows, dtype=jnp.int32)
        tg = _make_unfold_tables(rng, nk, n_parent, m_loc, m_loc, ns, ns, ns, (px, py))
        gl = device_load_tables(tg, mesh)
        Gv = put(rnd(n_parent, mu, ns, nu, ns), P(None, "x", None, "y", None))
        Gvt = put(rnd(n_parent, mu, ns, nu, ns), P(None, "x", None, "y", None))
        Gc = put(rnd(n_parent, mu, ns, nu, ns), P(None, "x", None, "y", None))
        Gct = put(rnd(n_parent, mu, ns, nu, ns), P(None, "x", None, "y", None))
        alpha = put(rnd(1), P())
        shape_desc = f"{kg[0]}×{kg[1]}×{kg[2]} ns={ns} m={m_loc} nq={len(q_rows)}"
        route = "m11q"

        try:
            fn_nat = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=1, complete=True, norm="ortho")
            with F.xla_reference():
                fn_xla = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=1, complete=True, norm="ortho")
                fft_xla = F.make_kfft_klead(mesh, kg, P(None, None, None, "x", "y"), kind="fftn", norm="ortho")

            if getattr(fn_nat, "q_store", False):
                j_nat = jax.jit(lambda gv, gc, al, gvt, gct, l: fn_nat(None, gv, gc, al, gvt, gct, load=l, rows=q_arr))
                zeros_acc = put(np.zeros((1, nk, mu, nu), dtype=np.complex128), P(None, None, "x", "y"))

                def _xla_m11q(acc0, gv, gc, al, gvt, gct, l):
                    z = fn_xla(acc0, gv, gc, al, gvt, gct, load=l)
                    return jnp.take(fft_xla(z[0]), q_arr, axis=0)[None]

                j_xla = jax.jit(_xla_m11q)
                t_nat = _timed_ms(j_nat, (Gv, Gc, alpha, Gvt, Gct, gl),
                                  warmup=warmup, reps=reps, rounds=rounds, collective=collective)
                t_xla = _timed_ms(j_xla, (zeros_acc, Gv, Gc, alpha, Gvt, Gct, gl),
                                  warmup=warmup, reps=reps, rounds=rounds, collective=collective)
                out_n = jax.block_until_ready(j_nat(Gv, Gc, alpha, Gvt, Gct, gl))
                out_x = jax.block_until_ready(j_xla(zeros_acc, Gv, Gc, alpha, Gvt, Gct, gl))
                err = _rel_err(out_n.addressable_shards[0].data, out_x.addressable_shards[0].data)
                compulsory_gb = (
                    4 * n_parent * (ns * m_loc) ** 2 + len(q_rows) * m_loc * m_loc
                ) * 16.0 / 1e9
            else:
                route = "m11_full(no_q_store)"
                acc0 = put(np.zeros((1, nk, mu, nu), dtype=np.complex128), P(None, None, "x", "y"))
                j_nat = jax.jit(lambda c, gv, gc, al, gvt, gct, l: fn_nat(c, gv, gc, al, gvt, gct, load=l))
                j_xla = jax.jit(lambda c, gv, gc, al, gvt, gct, l: fn_xla(c, gv, gc, al, gvt, gct, load=l))
                t_nat = _timed_ms(j_nat, (acc0, Gv, Gc, alpha, Gvt, Gct, gl),
                                  warmup=warmup, reps=reps, rounds=rounds, collective=collective)
                t_xla = _timed_ms(j_xla, (acc0, Gv, Gc, alpha, Gvt, Gct, gl),
                                  warmup=warmup, reps=reps, rounds=rounds, collective=collective)
                out_n = jax.block_until_ready(j_nat(acc0, Gv, Gc, alpha, Gvt, Gct, gl))
                out_x = jax.block_until_ready(j_xla(acc0, Gv, Gc, alpha, Gvt, Gct, gl))
                err = _rel_err(out_n.addressable_shards[0].data, out_x.addressable_shards[0].data)
                compulsory_gb = (
                    4 * n_parent * (ns * m_loc) ** 2 + 2 * nk * m_loc * m_loc
                ) * 16.0 / 1e9

            gb_s = compulsory_gb / (t_nat / 1e3)
            # Multi-pass scratch traffic for Mode 11: small grids (e.g. 4^3) run fused 1-pass;
            # large grids (e.g. 12^3) stage intermediate (nk, m_loc, m_loc) scratch across passes.
            m11_scratch_fn = getattr(F, "kdft_kbox_m11_scratch_bytes", None)
            m11_scratch_b = 0
            if callable(m11_scratch_fn) and platform == "ROCM":
                try:
                    m11_scratch_b = int(m11_scratch_fn(kg, ns, m_loc * m_loc))
                except Exception:  # noqa: BLE001
                    m11_scratch_b = 0
            if m11_scratch_b > 0:
                m11_scratch_traffic_gb = 2.0 * float(m11_scratch_b) / 1e9
            elif nk > 512:
                m11_scratch_traffic_gb = 2.0 * nk * (m_loc * m_loc) * 16.0 / 1e9
            else:
                m11_scratch_traffic_gb = 0.0
            algorithmic_pass_gb = compulsory_gb + m11_scratch_traffic_gb
            alg_gb_s = algorithmic_pass_gb / (t_nat / 1e3)
            records.append(BenchRecord(
                key=key,
                family="kdft_m11",
                label=label,
                shape_desc=shape_desc,
                route=route,
                status="OK" if err <= 1e-12 else "WARN_ERR",
                native_ms=t_nat,
                xla_ms=t_xla,
                speedup_vs_xla=t_xla / t_nat if t_nat > 0 else None,
                achieved_gb_s=gb_s,
                analytic_peak_pct=100.0 * gb_s / peak_bw,
                peak_kind="HBM",
                rel_err=err,
                extra={
                    "q_store": bool(getattr(fn_nat, "q_store", False)),
                    "scratch_bytes": int(m11_scratch_b),
                    "compulsory_gb": compulsory_gb,
                    "compulsory_gb_per_rank": compulsory_gb,
                    "algorithmic_pass_gb": algorithmic_pass_gb,
                    "algorithmic_pass_gb_s": alg_gb_s,
                    "algorithmic_peak_pct": 100.0 * alg_gb_s / peak_bw,
                },
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="kdft_m11", label=label, shape_desc=shape_desc,
                route=route, status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del Gv, Gvt, Gc, Gct, alpha
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 5: kconv_outer & kconv_outer_dec (BSE vs XLA)
# ---------------------------------------------------------------------------


def bench_kconv_outer(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import numpy as np
    from ffi import fft as F

    dev = jax.local_devices()[0]
    rng = np.random.default_rng(4015)
    peaks = _peak_profile(platform)
    peak_bw = float(peaks["hbm_gb_s"])
    peak_mfma = float(peaks["fp64_mfma_tflops"])
    peak_vec = float(peaks["fp64_vec_tflops"])
    cases = [
        ("5x5x1", (5, 5, 1), 2, 96, 2, 96, 8, (8, 16, 32)),
        ("4x4x4", (4, 4, 4), 2, 128, 2, 128, 8, (8, 16, 32)),
    ]
    records: list[BenchRecord] = []
    for tag, kg, na, mx, nb, my, k_dim, nc_list in cases:
        nk = math.prod(kg)
        rnd = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex128)
        L = jax.device_put(rnd(nk, na, mx, k_dim), dev)
        R = jax.device_put(rnd(nk, k_dim, nb, my), dev)
        V = jax.device_put(rnd(mx, my, nk), dev)
        desc_u = f"{tag} na={na} nb={nb} mx={mx} my={my} K={k_dim}"
        # Compulsory HBM bytes: L+R+V read + U (nk, na, mx, nb, my) write
        gb_u = (L.size + R.size + V.size + nk * na * mx * nb * my) * 16.0 / 1e9
        outer_elems = nk * na * mx * nb * my

        try:
            # Default LORRAX_KDFT_OUTER="measured" routes both outer and outer_dec
            # natively with zero post-init environment mutation (respecting GATE env-frozen).
            f_u_nat = F.make_local_kconv_klead_outer(mesh, kg, norm="ortho")
            p_nat, a_nat = F.make_local_kconv_klead_outer_decode(mesh, kg, norm="ortho")
            with F.xla_reference():
                f_u_xla = F.make_local_kconv_klead_outer(mesh, kg, norm="ortho")
                p_xla, a_xla = F.make_local_kconv_klead_outer_decode(mesh, kg, norm="ortho")

            ju_n = jax.jit(lambda l, r, v: f_u_nat(l, r, v, conj_r=True))
            ju_x = jax.jit(lambda l, r, v: f_u_xla(l, r, v, conj_r=True))
            tu_n = _timed_ms(ju_n, (L, R, V), warmup=warmup, reps=reps, rounds=rounds)
            tu_x = _timed_ms(ju_x, (L, R, V), warmup=warmup, reps=reps, rounds=rounds)
            err_u = _rel_err(ju_n(L, R, V), ju_x(L, R, V))
            bwu = gb_u / (tu_n / 1e3)
            records.append(BenchRecord(
                key=f"kconv_outer/{tag}_outer",
                family="kconv_outer",
                label=f"BSE kconv_outer ({tag})",
                shape_desc=desc_u,
                route="kdft_outer" if platform == "ROCM" else "mathdx_outer",
                status="OK" if err_u <= 1e-12 else "WARN_ERR",
                native_ms=tu_n,
                xla_ms=tu_x,
                speedup_vs_xla=tu_x / tu_n if tu_n > 0 else None,
                achieved_gb_s=bwu,
                analytic_peak_pct=100.0 * bwu / peak_bw,
                peak_kind="HBM",
                rel_err=err_u,
            ))

            ja_n = jax.jit(lambda l, r, v, pc: a_nat(l, r, v, p_nat(pc), conj_r=True))
            ja_x = jax.jit(lambda l, r, v, pc: a_xla(l, r, v, p_xla(pc), conj_r=True))
            for nc in nc_list:
                desc_a = f"{desc_u} nc={nc}"
                use_mfma = (nc >= 8) or (platform != "ROCM")
                key_suffix = "" if nc == 8 else f"_nc{nc}"
                lbl_suffix = f"nc={nc} MFMA" if use_mfma else f"nc={nc}"
                route_dec = (
                    f"kdft_outer_dec/{'mfma' if nc >= 8 else 'valu'}"
                    if platform == "ROCM"
                    else "mathdx_outer_dec"
                )
                refusal = F.klead_outer_decode_refusal(mesh, kg, nc)
                if refusal is not None:
                    records.append(BenchRecord(
                        key=f"kconv_outer/{tag}_outer_dec{key_suffix}",
                        family="kconv_outer",
                        label=f"BSE kconv_outer_dec ({tag} {lbl_suffix})",
                        shape_desc=desc_a,
                        route=route_dec,
                        status=f"SKIP ({refusal[:72]})",
                    ))
                    continue
                Pc = jax.device_put(rnd(nk, nc, na, mx), dev)
                try:
                    gb_a = (L.size + R.size + V.size + Pc.size + nk * nc * nb * my) * 16.0 / 1e9
                    flops_dec = (
                        8.0 * outer_elems * (k_dim + nc)
                        + 10.0 * math.log2(max(nk, 2)) * outer_elems
                    )
                    ta_n = _timed_ms(ja_n, (L, R, V, Pc), warmup=warmup, reps=reps, rounds=rounds)
                    ta_x = _timed_ms(ja_x, (L, R, V, Pc), warmup=warmup, reps=reps, rounds=rounds)
                    err_a = _rel_err(ja_n(L, R, V, Pc), ja_x(L, R, V, Pc))
                    bwa = gb_a / (ta_n / 1e3)
                    tfa = (flops_dec / 1e12) / (ta_n / 1e3)
                    denom_tf = peak_mfma if use_mfma else peak_vec
                    peak_kind = "FP64-MFMA" if use_mfma else "FP64-VALU"
                    records.append(BenchRecord(
                        key=f"kconv_outer/{tag}_outer_dec{key_suffix}",
                        family="kconv_outer",
                        label=f"BSE kconv_outer_dec ({tag} {lbl_suffix})",
                        shape_desc=desc_a,
                        route=route_dec,
                        status="OK" if err_a <= 1e-12 else "WARN_ERR",
                        native_ms=ta_n,
                        xla_ms=ta_x,
                        speedup_vs_xla=ta_x / ta_n if ta_n > 0 else None,
                        achieved_tflops=tfa,
                        achieved_gb_s=bwa,
                        analytic_peak_pct=100.0 * tfa / denom_tf,
                        peak_kind=peak_kind,
                        rel_err=err_a,
                        extra={
                            "nc": int(nc),
                            "compulsory_gb": gb_a,
                            "compulsory_gflops": flops_dec / 1e9,
                            "arith_intensity_flop_per_b": flops_dec / (gb_a * 1e9),
                        },
                    ))
                except Exception as exc:  # noqa: BLE001
                    records.append(BenchRecord(
                        key=f"kconv_outer/{tag}_outer_dec{key_suffix}",
                        family="kconv_outer",
                        label=f"BSE kconv_outer_dec ({tag} {lbl_suffix})",
                        shape_desc=desc_a,
                        route=route_dec,
                        status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
                    ))
                finally:
                    del Pc
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=f"kconv_outer/{tag}_outer", family="kconv_outer",
                label=f"BSE kconv_outer ({tag})", shape_desc=desc_u,
                route="kdft_outer" if platform == "ROCM" else "mathdx_outer",
                status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del L, R, V
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 5b: lg_project (native little-group Reynolds projector)
# ---------------------------------------------------------------------------


def bench_lg_project(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ffi import lg_project as lgp

    dev = jax.local_devices()[0]
    rng = np.random.default_rng(4017)
    peak_bw = float(_peak_profile(platform)["hbm_gb_s"])
    cases = [
        ("lg_project/c128_b16_256x256_ops8", "lg_project c128 (16×256²)", 16, 256, 8),
        ("lg_project/c128_b32_512x512_ops8", "lg_project c128 (32×512²)", 32, 512, 8),
    ]
    records: list[BenchRecord] = []
    for key, label, b_cnt, side, n_ops in cases:
        shape_desc = f"B={b_cnt} ml=nl={side} n_ops={n_ops} c128"
        rnd = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex128)
        plus_np = rnd(b_cnt, side, side)
        partner_np = rnd(b_cnt, side, side)
        local_x_np = np.stack([rng.permutation(side) for _ in range(n_ops)], axis=0).astype(np.int32)
        local_y_np = np.stack([rng.permutation(side) for _ in range(n_ops)], axis=0).astype(np.int32)
        wraps_np = rng.integers(-1, 2, size=(n_ops, side, 3), dtype=np.int32)
        op_offsets_np = (np.arange(b_cnt + 1, dtype=np.int32) * n_ops)
        op_ids_np = np.tile(np.arange(n_ops, dtype=np.int32), b_cnt)
        op_anti_np = rng.integers(0, 2, size=(b_cnt * n_ops,), dtype=np.int32)
        # Exercise modes 0 (complex phase), 1 (parity sign), 2 (real), 4 (TRS avg)
        parent_mode_np = np.asarray([0, 1, 2, 4] * (b_cnt // 4), dtype=np.int32)
        parent_scale_np = np.full((b_cnt,), 1.0 / n_ops, dtype=np.float64)
        q_frac_np = rng.uniform(-0.5, 0.5, size=(b_cnt, 3)).astype(np.float64)
        q2_int_np = rng.integers(0, 2, size=(b_cnt, 3), dtype=np.int32)

        plus = jax.device_put(jnp.asarray(plus_np), dev)
        partner = jax.device_put(jnp.asarray(partner_np), dev)
        x_idx = jax.device_put(jnp.asarray(0, dtype=jnp.int32), dev)
        y_idx = jax.device_put(jnp.asarray(0, dtype=jnp.int32), dev)
        local_x = jax.device_put(jnp.asarray(local_x_np), dev)
        local_y = jax.device_put(jnp.asarray(local_y_np), dev)
        wraps = jax.device_put(jnp.asarray(wraps_np), dev)
        op_offsets = jax.device_put(jnp.asarray(op_offsets_np), dev)
        op_ids = jax.device_put(jnp.asarray(op_ids_np), dev)
        op_anti = jax.device_put(jnp.asarray(op_anti_np), dev)
        parent_mode = jax.device_put(jnp.asarray(parent_mode_np), dev)
        parent_scale = jax.device_put(jnp.asarray(parent_scale_np), dev)
        q_frac = jax.device_put(jnp.asarray(q_frac_np), dev)
        q2_int = jax.device_put(jnp.asarray(q2_int_np), dev)
        # Compulsory HBM traffic: read plus + partner + write w_out + wt_out (4 tensors * 16 B)
        compulsory_gb = 4.0 * b_cnt * side * side * 16.0 / 1e9

        try:
            lgp.require_lg_project(mesh)
            f_nat = jax.jit(
                lambda pl, pa, xi, yi, lx, ly, wr, oo, oi, oa, pm, ps, qf, q2: lgp.lg_project_local(
                    pl, pa, xi, yi, lx, ly, wr, oo, oi, oa, pm, ps, qf, q2,
                    partner_transposed=False,
                )
            )
            args_nat = (
                plus, partner, x_idx, y_idx, local_x, local_y, wraps,
                op_offsets, op_ids, op_anti, parent_mode, parent_scale,
                q_frac, q2_int,
            )
            t_nat = _timed_ms(f_nat, args_nat, warmup=warmup, reps=reps, rounds=rounds)
            w_out, wt_out = jax.block_until_ready(f_nat(*args_nat))
            finite_ok = bool(np.isfinite(np.asarray(w_out)).all() and np.isfinite(np.asarray(wt_out)).all())
            gb_s = compulsory_gb / (t_nat / 1e3)
            records.append(BenchRecord(
                key=key,
                family="lg_project",
                label=label,
                shape_desc=shape_desc,
                route="lorrax_lg_project",
                status="OK" if finite_ok else "WARN_NAN",
                native_ms=t_nat,
                achieved_gb_s=gb_s,
                analytic_peak_pct=100.0 * gb_s / peak_bw,
                peak_kind="HBM",
                extra={"compulsory_gb": compulsory_gb, "n_ops": n_ops},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="lg_project", label=label, shape_desc=shape_desc,
                route="lorrax_lg_project", status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del plus, partner, local_x, local_y, wraps, op_offsets, op_ids, op_anti
            del parent_mode, parent_scale, q_frac, q2_int
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 5c: plane_gather (route-G 2D plane FFT gather vs XLA)
# ---------------------------------------------------------------------------


def bench_plane_gather(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ffi import fft as F

    dev = jax.local_devices()[0]
    rng = np.random.default_rng(4019)
    peak_bw = float(_peak_profile(platform)["hbm_gb_s"])
    cases = [
        ("plane_gather/c128_b128_32x30", "plane_gather c128 (32×30)", 128, (32, 30)),
        ("plane_gather/c128_b128_45x36", "plane_gather c128 (45×36)", 128, (45, 36)),
    ]
    records: list[BenchRecord] = []
    for key, label, batch, (nb, nc) in cases:
        n_cells = nb * nc
        # ~60% occupied cylinder cells (representative of spherical PW cutoff)
        occ = rng.random(n_cells) < 0.6
        if not occ.any():
            occ[0] = True
        n_col = int(occ.sum())
        pfc = np.full(n_cells, n_col, dtype=np.int64)
        pfc[occ] = np.arange(n_col, dtype=np.int64)
        f_host = (rng.standard_normal((batch, n_col)) + 1j * rng.standard_normal((batch, n_col))).astype(np.complex128)
        F_in = jax.device_put(jnp.asarray(f_host), dev)
        shape_desc = f"B={batch} plane={nb}×{nc} n_col={n_col} c128"
        compulsory_gb = batch * (n_col + n_cells) * 16.0 / 1e9
        route = "kdft_plane_gather" if platform == "ROCM" else "mathdx_plane_gather"
        try:
            fn_nat = F.make_plane_fft_gather(mesh, pfc, n_col, (nb, nc))
            route = str(getattr(fn_nat, "route", route))
            with F.xla_reference():
                fn_xla = F.make_plane_fft_gather(mesh, pfc, n_col, (nb, nc))
            j_nat = jax.jit(fn_nat)
            j_xla = jax.jit(fn_xla)
            t_nat = _timed_ms(j_nat, (F_in,), warmup=warmup, reps=reps, rounds=rounds)
            t_xla = _timed_ms(j_xla, (F_in,), warmup=warmup, reps=reps, rounds=rounds)
            err = _rel_err(j_nat(F_in), j_xla(F_in))
            gb_s = compulsory_gb / (t_nat / 1e3)
            records.append(BenchRecord(
                key=key,
                family="plane_gather",
                label=label,
                shape_desc=shape_desc,
                route=route,
                status="OK" if err <= 1e-12 else "WARN_ERR",
                native_ms=t_nat,
                xla_ms=t_xla,
                speedup_vs_xla=t_xla / t_nat if t_nat > 0 else None,
                achieved_gb_s=gb_s,
                analytic_peak_pct=100.0 * gb_s / peak_bw,
                peak_kind="HBM",
                rel_err=err,
                extra={"compulsory_gb": compulsory_gb, "n_col": n_col},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="plane_gather", label=label, shape_desc=shape_desc,
                route=route, status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del F_in
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 6: rocsolver batched eigh + face_chol_qr2 + ELPA eigh
# ---------------------------------------------------------------------------


def bench_linear_algebra(mesh, platform: str, mode: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from distrib_la import chol_qr, local_eigh
    from lxkit import device_put_process_local

    dev = jax.local_devices()[0]
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    collective = ndev > 1
    rng = np.random.default_rng(4020)
    peaks = _peak_profile(platform)
    peak_mfma = float(peaks["fp64_mfma_tflops"])
    peak_vec = float(peaks["fp64_vec_tflops"])
    records: list[BenchRecord] = []

    # 6a. rocSOLVER / local batched eigh vs jnp.linalg.eigh
    eigh_cases = [
        ("la/batched_eigh_c128_16x312", "rocsolver batched eigh c128", 16, 312, np.complex128),
        ("la/batched_eigh_c128_4x600", "rocsolver batched eigh c128", 4, 600, np.complex128),
        ("la/batched_eigh_f64_16x312", "rocsolver batched eigh f64", 16, 312, np.float64),
    ]
    for key, label, b, n, dt in eigh_cases:
        cplx = np.dtype(dt).kind == "c"
        x = rng.standard_normal((b, n, n))
        if cplx:
            x = x + 1j * rng.standard_normal((b, n, n))
        h = ((x + np.conj(np.swapaxes(x, -1, -2))) / np.sqrt(2.0 * n)).astype(dt)
        H = jax.device_put(jnp.asarray(h), dev)
        shape_desc = f"{b}×{n}×{n} {np.dtype(dt).name}/rank"
        route = "rocsolver_eigh" if platform == "ROCM" else "cusolver_eigh"
        # Analytic dense Hermitian/symmetric tridiagonal + D&C backtransform ~ (32/3 or 8/3) n^3 FLOPs
        flops_per_mat = (32.0 / 3.0 if cplx else 8.0 / 3.0) * (n ** 3)
        total_flops = b * flops_per_mat
        try:
            f_nat = jax.jit(lambda a: local_eigh.eigh_local(a, symmetrize_input=True))
            f_xla = jax.jit(lambda a: jnp.linalg.eigh(a, symmetrize_input=True))
            t_nat = _timed_ms(f_nat, (H,), warmup=warmup, reps=max(3, reps // 2), rounds=rounds)
            t_xla = _timed_ms(f_xla, (H,), warmup=warmup, reps=max(3, reps // 2), rounds=rounds)
            w_n, _v_n = f_nat(H)
            w_x, _v_x = f_xla(H)
            err = _rel_err(w_n, w_x)
            tf = (total_flops / 1e12) / (t_nat / 1e3)
            records.append(BenchRecord(
                key=key,
                family="la",
                label=label,
                shape_desc=shape_desc,
                route=route,
                status="OK" if err <= 1e-12 else "WARN_ERR",
                native_ms=t_nat,
                xla_ms=t_xla,
                speedup_vs_xla=t_xla / t_nat if t_nat > 0 else None,
                achieved_tflops=tf,
                analytic_peak_pct=100.0 * tf / peak_vec,
                peak_kind="FP64-VALU",
                rel_err=err,
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="la", label=label, shape_desc=shape_desc,
                route=route, status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del H

    # 6b. face_chol_qr2 (2-pass CholQR2 on square mesh P(None, 'x', 'y'))
    if px == py:
        chol_cases = [
            ("la/face_chol_qr2_c128_4x2048x256", "face_chol_qr2 (n=2048)", 4, 2048, 256),
            ("la/face_chol_qr2_c128_4x4096x512", "face_chol_qr2 (n=4096)", 4, 4096, 512),
        ]
        face3 = NamedSharding(mesh, P(None, "x", "y"))
        for key, label, b, n, ell in chol_cases:
            shape_desc = f"{b}×{n}×{ell} c128 (P={ndev})"
            y_host = (
                rng.standard_normal((b, n, ell)) + 1j * rng.standard_normal((b, n, ell))
            ).astype(np.complex128) / np.sqrt(float(n))
            Y = device_put_process_local(y_host, face3)
            # 2 passes of (Gram Y^H Y: 8*b*n*ell^2 + TRSM Y L^-H: 4*b*n*ell^2) = 24*b*n*ell^2 complex FLOPs
            total_flops = 24.0 * b * n * (ell ** 2)
            try:
                f_qr = jax.jit(lambda a: chol_qr.face_chol_qr2(a, mesh, fallback_eigh=False, return_ok=False))
                t_ms = _timed_ms(f_qr, (Y,), warmup=warmup, reps=max(3, reps // 2),
                                 rounds=rounds, collective=collective)
                Q = jax.block_until_ready(f_qr(Y))
                # Quick orthogonality sanity check on first matrix via distributed dot
                orth_err = float(jax.jit(lambda q: jnp.max(jnp.abs(
                    jnp.matmul(jnp.conj(jnp.swapaxes(q[0], -1, -2)), q[0]) - jnp.eye(ell, dtype=q.dtype)
                )))(Q))
                per_gpu_tf = (total_flops / 1e12) / (t_ms / 1e3) / max(1, ndev)
                records.append(BenchRecord(
                    key=key,
                    family="la",
                    label=label,
                    shape_desc=shape_desc,
                    route="face_chol_qr2",
                    status="OK" if orth_err <= 1e-12 else "WARN_ORTH",
                    native_ms=t_ms,
                    achieved_tflops=per_gpu_tf,
                    analytic_peak_pct=100.0 * per_gpu_tf / peak_mfma,
                    peak_kind="FP64-MFMA/GPU",
                    rel_err=orth_err,
                    extra={"aggregate_tflops": per_gpu_tf * ndev},
                ))
            except Exception as exc:  # noqa: BLE001
                records.append(BenchRecord(
                    key=key, family="la", label=label, shape_desc=shape_desc,
                    route="face_chol_qr2", status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
                ))
            finally:
                del Y

    # 6c. Distributed ELPA (ROCm) / cuSOLVERMp (CUDA) eigh on P=4 / P=16 square meshes
    dist_backend = "elpa" if platform == "ROCM" else ("cusolvermp" if platform == "CUDA" else "scalapack")
    dist_cases = [
        ("la/dist_eigh_c128_2048", f"{dist_backend.upper()} dist eigh c128 n=2048", 2048, np.complex128),
        ("la/dist_eigh_f64_2048", f"{dist_backend.upper()} dist eigh f64 n=2048", 2048, np.float64),
        ("la/dist_eigh_c128_4096", f"{dist_backend.upper()} dist eigh c128 n=4096", 4096, np.complex128),
        ("la/dist_eigh_f64_4096", f"{dist_backend.upper()} dist eigh f64 n=4096", 4096, np.float64),
    ]
    if ndev < 4 or px != py:
        for key, label, n, dt in dist_cases:
            records.append(BenchRecord(
                key=key,
                family="la",
                label=label,
                shape_desc=f"{n}×{n} {np.dtype(dt).name} (P={ndev})",
                route=dist_backend,
                status="SKIP (P<4; use --mode p4/p16)",
            ))
    else:
        face2 = NamedSharding(mesh, P("x", "y"))
        for key, label, n, dt in dist_cases:
            cplx = np.dtype(dt).kind == "c"
            shape_desc = f"{n}×{n} {np.dtype(dt).name} (P={ndev})"
            g = rng.standard_normal((n, n))
            if cplx:
                g = g + 1j * rng.standard_normal((n, n))
            a_host = ((g + np.conj(g.T)) / np.sqrt(2.0 * n)).astype(dt)
            A = device_put_process_local(a_host, face2)
            flops = (32.0 / 3.0 if cplx else 8.0 / 3.0) * (n ** 3)
            try:
                plan_fn = distrib_la.plan("eigh", mesh, backend=dist_backend, n=n)
                t_ms = _timed_ms(plan_fn, (A,), warmup=1, reps=max(2, reps // 3),
                                 rounds=max(2, rounds), collective=True)
                W, Q = plan_fn(A)
                jax.block_until_ready((W, Q))
                scale = float(jnp.max(jnp.abs(W))) or 1.0
                res = float(jax.jit(lambda a, w, q: jnp.max(jnp.abs(a @ q - q * w[None, :])))(A, W, Q)) / scale
                per_gpu_tf = (flops / 1e12) / (t_ms / 1e3) / ndev
                records.append(BenchRecord(
                    key=key,
                    family="la",
                    label=label,
                    shape_desc=shape_desc,
                    route=dist_backend,
                    status="OK" if res <= 1e-11 else "WARN_RES",
                    native_ms=t_ms,
                    achieved_tflops=per_gpu_tf,
                    analytic_peak_pct=100.0 * per_gpu_tf / peak_mfma,
                    peak_kind="FP64-MFMA/GPU",
                    rel_err=res,
                    extra={"aggregate_tflops": per_gpu_tf * ndev},
                ))
            except Exception as exc:  # noqa: BLE001
                records.append(BenchRecord(
                    key=key, family="la", label=label, shape_desc=shape_desc,
                    route=dist_backend, status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
                ))
            finally:
                del A
    return records


# ---------------------------------------------------------------------------
# Benchmark Family 7: native2d_calu (P=4/P=16 blocked-panel distributed CALU)
# ---------------------------------------------------------------------------


def bench_native2d_calu(mesh, platform: str, *, warmup: int, reps: int, rounds: int) -> list[BenchRecord]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la._native2d import batched_distributed_solve_lu
    from lxkit import device_put_process_local

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = px * py
    peak_mfma = float(_peak_profile(platform)["fp64_mfma_tflops"])
    rng = np.random.default_rng(4025)
    cases = [
        ("native2d_calu/solve_lu_c128_q4_n1024_rhs128", "native2d CALU solve (n=1024)", 4, 1024, 128),
        ("native2d_calu/solve_lu_c128_q4_n2048_rhs256", "native2d CALU solve (n=2048)", 4, 2048, 256),
    ]
    records: list[BenchRecord] = []
    if ndev < 4 or px != py:
        for key, label, q, n, nrhs in cases:
            records.append(BenchRecord(
                key=key,
                family="native2d_calu",
                label=label,
                shape_desc=f"q={q} {n}×{n} rhs={nrhs} c128 (P={ndev})",
                route="native2d_calu",
                status="SKIP (P<4; use --mode p4/p16)",
            ))
        return records

    face3 = NamedSharding(mesh, P(None, "x", "y"))
    for key, label, q, n, nrhs in cases:
        shape_desc = f"q={q} {n}×{n} rhs={nrhs} c128 (P={ndev})"
        a_host = (rng.standard_normal((q, n, n)) + 1j * rng.standard_normal((q, n, n))) / np.sqrt(float(n))
        a_host = (a_host + 4.0 * np.eye(n, dtype=np.complex128)[None, :, :]).astype(np.complex128)
        b_host = (rng.standard_normal((q, n, nrhs)) + 1j * rng.standard_normal((q, n, nrhs))).astype(np.complex128)
        A = device_put_process_local(a_host, face3)
        B = device_put_process_local(b_host, face3)
        # Complex LU (8/3 n^3) + fwd/bwd triangular solves (8 n^2 nrhs)
        flops = float(q) * ((8.0 / 3.0) * (n ** 3) + 8.0 * (n ** 2) * nrhs)
        try:
            f_lu = lambda a, b: batched_distributed_solve_lu(a, b, mesh=mesh, block_size=128)
            t_ms = _timed_ms(f_lu, (A, B), warmup=1, reps=max(2, reps // 3),
                             rounds=max(2, rounds), collective=True)
            X = jax.block_until_ready(f_lu(A, B))
            res = float(jax.jit(lambda a, x, b: jnp.max(jnp.abs(a[0] @ x[0] - b[0])) / jnp.maximum(jnp.max(jnp.abs(b[0])), 1e-300))(A, X, B))
            per_gpu_tf = (flops / 1e12) / (t_ms / 1e3) / ndev
            records.append(BenchRecord(
                key=key,
                family="native2d_calu",
                label=label,
                shape_desc=shape_desc,
                route="native2d_calu",
                status="OK" if res <= 1e-11 else "WARN_RES",
                native_ms=t_ms,
                achieved_tflops=per_gpu_tf,
                analytic_peak_pct=100.0 * per_gpu_tf / peak_mfma,
                peak_kind="FP64-MFMA/GPU",
                rel_err=res,
                extra={"aggregate_tflops": per_gpu_tf * ndev, "flops": flops},
            ))
        except Exception as exc:  # noqa: BLE001
            records.append(BenchRecord(
                key=key, family="native2d_calu", label=label, shape_desc=shape_desc,
                route="native2d_calu", status=f"ERROR: {type(exc).__name__}: {str(exc)[:80]}",
            ))
        finally:
            del A, B
    return records


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Frontier MI250X kernel roofline & rocprofv3 benchmark suite vs Perlmutter A100."
    )
    ap.add_argument(
        "--mode",
        choices=("auto", "micro", "p4", "p16"),
        default="auto",
        help="Execution tier: micro (P=1, rocprofv3-safe), p4 (2x2), p16 (4x4), or auto (by process count).",
    )
    ap.add_argument(
        "--kernels",
        default="all",
        help=f"Comma-separated kernel families ({','.join(ALL_FAMILIES)}) or 'all'.",
    )
    ap.add_argument("--warmup", type=int, default=2, help="Warmup iterations per timed callable.")
    ap.add_argument("--reps", type=int, default=10, help="Timed iterations per round.")
    ap.add_argument("--rounds", type=int, default=3, help="Timing rounds (median reported).")
    ap.add_argument("--out-json", default="", help="Optional path to write compact JSON report (rank 0).")
    ap.add_argument("--out-md", default="", help="Optional path to write Markdown comparison table (rank 0).")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned benchmark matrix & A100 reference table without importing JAX or touching GPUs.",
    )
    return ap.parse_args(argv)


def _resolve_families(spec: str) -> set[str]:
    if not spec or spec.strip().lower() == "all":
        return set(ALL_FAMILIES)
    chosen = {tok.strip() for tok in spec.split(",") if tok.strip()}
    unknown = chosen - set(ALL_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown --kernels entries {sorted(unknown)}; expected subset of {ALL_FAMILIES}")
    return chosen


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    families = _resolve_families(args.kernels)
    rocprof_active = _detect_rocprof()

    if args.dry_run:
        mode = "micro" if args.mode == "auto" else args.mode
        p_est = {"micro": 1, "p4": 4, "p16": 16}[mode]
        side = int(math.isqrt(p_est))
        meta = {
            "mode": mode,
            "platform": "DRY_RUN",
            "device_kind": "AMD MI250X (dry-run)",
            "mesh_shape": [side, side],
            "process_count": p_est,
            "jax_version": "not-imported",
            "git_sha": _git_sha(),
            "hostname": socket.gethostname(),
            "python_version": _platform.python_version(),
            "rocprof_active": rocprof_active,
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        records = planned_dry_run_records(mode, families)
        md = render_markdown_table(meta, records)
        payload = {"meta": meta, "hardware_peaks": HARDWARE_PEAKS, "benchmarks": [r.to_dict() for r in records]}
        print(md, flush=True)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_md).write_text(md + "\n", encoding="utf-8")
        return 0

    _ensure_repo_pythonpath()
    # Import runtime BEFORE numpy/jax (GATE blas_spin).
    import runtime

    stack = runtime.initialize_communicator_stack()
    import jax
    from ffi.gate import mesh_ffi_platform

    jax.config.update("jax_enable_x64", True)
    mesh = stack.mesh
    rank = int(jax.process_index())
    nproc = int(jax.process_count())
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    plat = mesh_ffi_platform(mesh)
    dev_kind = str(getattr(jax.local_devices()[0], "device_kind", "unknown"))

    # Enforce Frontier rocprofv3 P=1-only contract & square-mesh discipline.
    if rocprof_active and nproc > 1:
        msg = (
            f"GATE frontier-profile-rocprof-p1: got rocprofv3 active at P={nproc}; "
            "want P=1; why: rocprofv3 --kernel-trace deadlocks RCCL collectives at P > 1; "
            "fix: run --mode micro at -n 1 under rocprofv3, or drop rocprofv3 for --mode p4/p16."
        )
        if rank == 0:
            print(msg, file=sys.stderr, flush=True)
        runtime.finalize_process(2)
        return 2

    if px != py:
        msg = (
            f"GATE frontier-profile-square-mesh: got non-square mesh {px}x{py} (P={nproc}); "
            "want square mesh (P=1, P=4 2x2 half-node, or P=16 4x4 2-node; NEVER P=8); "
            "fix: relaunch with -n 1, -n 4, or -N 2 -n 16."
        )
        if rank == 0:
            print(msg, file=sys.stderr, flush=True)
        runtime.finalize_process(2)
        return 2

    mode = args.mode
    if mode == "auto":
        mode = "micro" if nproc == 1 else ("p4" if nproc == 4 else ("p16" if nproc == 16 else f"p{nproc}"))
    else:
        want_p = {"micro": 1, "p4": 4, "p16": 16}[mode]
        if nproc != want_p:
            msg = (
                f"GATE frontier-profile-mode: --mode {mode} expects P={want_p}, got P={nproc}; "
                "fix: match srun -n to --mode or pass --mode auto."
            )
            if rank == 0:
                print(msg, file=sys.stderr, flush=True)
            runtime.finalize_process(2)
            return 2

    # Resolve device memory budget collectively so planners (e.g. face_chol_qr2)
    # reflect real device headroom instead of unset-budget fallback paths.
    from common.gpu_utils import resolve_device_budget_gb
    budget_gb = resolve_device_budget_gb()

    records: list[BenchRecord] = []
    if "active_gemm" in families:
        records.extend(bench_active_gemm(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "active_subspace" in families:
        records.extend(bench_active_subspace(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "kdft_m6" in families:
        records.extend(bench_kdft_mode6(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "kdft_m7" in families:
        records.extend(bench_kdft_mode7(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "kdft_m11" in families:
        records.extend(bench_kdft_mode11(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "kconv_outer" in families:
        records.extend(bench_kconv_outer(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "lg_project" in families:
        records.extend(bench_lg_project(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "plane_gather" in families:
        records.extend(bench_plane_gather(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "la" in families:
        records.extend(bench_linear_algebra(mesh, plat, mode, warmup=args.warmup, reps=args.reps, rounds=args.rounds))
    if "native2d_calu" in families:
        records.extend(bench_native2d_calu(mesh, plat, warmup=args.warmup, reps=args.reps, rounds=args.rounds))

    meta = {
        "mode": mode,
        "platform": plat,
        "device_kind": dev_kind,
        "mesh_shape": [px, py],
        "process_count": nproc,
        "budget_gb": round(float(budget_gb), 2),
        "jax_version": getattr(jax, "__version__", "unknown"),
        "git_sha": _git_sha(),
        "hostname": socket.gethostname(),
        "python_version": _platform.python_version(),
        "rocprof_active": rocprof_active,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    md = render_markdown_table(meta, records)
    payload = {
        "meta": meta,
        "hardware_peaks": HARDWARE_PEAKS,
        "benchmarks": [r.to_dict() for r in records],
    }

    if rank == 0:
        print(md, flush=True)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[frontier_profile_suite] wrote JSON -> {args.out_json}", flush=True)
        if args.out_md:
            Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_md).write_text(md + "\n", encoding="utf-8")
            print(f"[frontier_profile_suite] wrote Markdown -> {args.out_md}", flush=True)

    had_err = any(r.status.startswith("ERROR") for r in records)
    rc = 1 if had_err else 0
    runtime.finalize_process(rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
