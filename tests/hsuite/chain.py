"""The driver chain on the magnetic H2⁻ spinor fixture, at P4 on one node.

Every stage is a production driver's entry point, called in sequence in one
Python process on each of the four srun ranks (one GPU each, MPI world 4;
one runtime, one FFI load, one compile cache), in one shared run directory,
in the order a user runs them:

    kmeans -> onebody (kin_ion + dipole -> onebody.h5) -> gwjax GN-PPM one-shot
           -> BSE (Tamm-Dancoff, then the full BSE with the Davidson and the
              dense solver) -> htransform
           -> exciton bands (Tamm-Dancoff, then the full BSE at every Q)
           -> restarted: COHSEX, tangential one-shot with
              W and pole exports
           -> bispinor onebody (onebody_bisp.h5) -> four-current tangential QSGW
              (2 maps, fresh zeta; its map 0 is the one-shot)
           -> bcc Na (run/na): fixed kin_ion input, na_onebody (dipole +
              parallel_transport -> onebody.h5) -> metal tangential QSGW (2 maps,
              the production defaults)

Each stage is then checked against the stored outputs in ``reference/``
(eqp columns, numeric members of the written h5 files, solver outputs)
within the tolerances below, and every rank log is scanned for failure
signatures.  An exit code alone is never a pass.

    lx run -N 1 -G 4 -n 4 -- python3 -m tests.hsuite.chain --out DIR
    lx run -N 1 -G 4 -n 4 -- python3 -m tests.hsuite.chain --out DIR --regenerate

The second rewrites ``reference/``.  A local four-process launch is not
enough: the drivers' parallel HDF5 needs an MPI world of four, which only
srun provides.  At one rank (``lx test``'s launch shape) the same chain runs
at P1 with a 1x1 excited-state mesh and is checked against the same P4
references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
# runtime before numpy: its first statement sets OPENBLAS_THREAD_TIMEOUT, read once when numpy maps OpenBLAS (runtime.blas_env; GATE blas_spin).
import runtime  # noqa: F401,E402
import numpy as np  # noqa: E402
from tests.hsuite import rank_session  # noqa: E402
from tests.hsuite import watchdog  # noqa: E402

FIXTURE = HERE / "fixture"
# The metal + semicore fixture, staged in its own subdirectory of the run.
FIXTURE_NA = HERE / "fixture_na"
NA_DIR = "na"
REFERENCE = HERE / "reference"

# Tolerances.  Static objects (centroid-free preprocessing, ISDF fits) are
# deterministic to round-off; Sigma carries the quadrature rule set, which is
# rebuilt every run (no rule cache) and may split boxes differently by P, so
# the Sigma tolerance is the 0.5 meV rule-set budget of the old core GN cell.
ATOL = {
    "h5": 1.0e-8,        # kin_ion / dipole members (relative + absolute)
    "w_bank": 1.0e-6,    # exported tangential W samples (relative)
    "eqp_ev": 5.0e-4,    # eqp0/eqp1 columns, GN-PPM and tangential
    "bse_ev": 1.0e-4,    # BSE, exciton-band and htransform eigenvalues:
                         # P1 vs P4 agree to 1 ueV (the fH basis pivots
                         # break residual ties by index, galerkin.py)
    "sc_residual_ev": 2.0e-3,  # per-map SC max|dE| read from the report
    # Sigma members of the SC stages' sigma h5 (SC_SIGMA_H5): an SC map
    # amplifies the P-dependent rule-set split, and the owner's target is
    # <= 1 meV rule-set reproducibility.  Measured P1 vs P4 on na_sc map 1:
    # 0.66 meV (main 8e33b82d3 and GRAMRP alike).  eqp files keep eqp_ev.
    "sc_sigma_ev": 1.0e-3,
    # ... per point at least this fraction of |Sigma(omega)| (SC_SIGMA_H5 frequency grids).
    "sc_sigma_pole_rel": 1.0e-4,
    # The null test (bisp_bt_null against bt_twin, same P, same centroids):
    # every transverse term off must reproduce the two-component matrices
    # element by element; the physics audit's gate is 0.05 meV.
    "null_ev": 5.0e-5,
    # Embedded /qp_rotations/U_mnk gauge-invariant multiplet block singular
    # values (perturbed by O(dSigma/dE) across P1 vs P4 rule splits) and
    # strict unitarity bound max|U^H U - I|.
    "qp_rotation": 1.0e-2,
    "qp_unitarity": 1.0e-8,
    "qp_occ": 1.0e-4,
}
# The SC stages' sigma h5 files, compared at ATOL["sc_sigma_ev"], and the
# GN-PPM one: its output window holds the deep occupied bands 1-2 of the
# H2- fixture, where P1 vs P4 reads 0.98 meV.
SC_SIGMA_H5 = ("bsc_sigma.h5:", "na_sigma.h5:", "gnppm_sigma.h5:")

# h5 members unconditionally excluded.  line_charge_* are the W bank's selected
# direction states: a gauge per direction, and padded to the mesh (P1 6x1,
# P4 8x2); Wc, dWc_ds and the moments are compared.
H5_UNCOMPARED = ("_w.h5:line_charge_",)

# Subgroups compared strictly whenever present in ``reference/<stage>.npz``,
# and tolerated only when comparing against pre-1.0 reference archives written
# before ``/qp_rotations`` (embedded in ``<prefix>_sigma.h5``) and unified
# ``onebody.h5:/parallel_transport`` existed.  Regenerating references on P4
# (``--regenerate all``) automatically activates strict comparison for both.
H5_LEGACY_OPTIONAL = (
    ":qp_rotations/",
    ":parallel_transport/",
    "star_irr_idx_k",
    "star_is_anti_k",
    "star_rot_cart_k",
    "kpoints_ibz",
    ":dipole/kpoints",
)

FAILURE_SIGNATURES = (
    "Traceback (most recent call last)",
    "Fatal Python error",
    "Segmentation fault",
    "CUDA_ERROR",
    "CUBLAS_STATUS_",
    "CUFFT_",
    "RESOURCE_EXHAUSTED",
    "out of memory",
    "MPI_Abort",
    "TIMED OUT",
    "[EXC] ",            # an exception passed a stage timer (caught or not)
)
# A refusal carried by an exception (``ValueError: GATE name: ...``), caught
# or not.  A bare ``GATE name`` line is not a failure: several stages log
# declined options by gate name (the dipole's parallel-transport artifact,
# the na_sc head's zeroed Sigma term).
REFUSAL = re.compile(r"\w+(?:Error|Exception): GATE \w+")
# A GATE name logged on rank r > 0 that rank 0's log of the same stage does
# not show is rank-divergent, and a failure.
GATE_NAME = re.compile(r"GATE (\w+)")
# How long a failed rank waits for the others at the stage-end join.  Ranks
# that refuse together arrive within seconds; a rank that fails alone leaves
# the others in a collective, and then reports its own record and exits.
FAIL_JOIN_S = 60
# Test-only hook, never read by src: HSUITE_INJECT_REFUSAL="stage:rank" makes
# that rank raise a GATE refusal after the stage's driver returns (the others
# join); "stage:rank:before" raises before the driver runs (the others are
# left in a collective).  Gate for the harness itself.
INJECT = os.environ.get("HSUITE_INJECT_REFUSAL", "")
# Set when a failed rank could not join the others: the process must then
# end with os._exit after pytest's report (conftest.pytest_unconfigure), since
# a normal exit waits on peers blocked in a collective.
LONE_FAILURE = False
# The first stage's start-up (jax.distributed.initialize + the device warm-up)
# runs under watchdog.FirstCollectiveWatchdog: a rank that does not finish it
# within watchdog.timeout_s() names itself, its node and GPU, and ends with
# status 1 instead of hanging.  TERMINAL_WRITE: set by the pytest cell
# (watchdog.terminal_writer) so the line reaches the terminal past pytest's
# capture; None for the CLI, whose stderr is the terminal.
TERMINAL_WRITE = None
_FIRST_STARTUP_DONE = False


def _coordinator():
    """The jax.distributed coordinator this step uses (runtime's own resolution)."""
    return runtime._resolve_coordinator_address() or "from jax cluster detection"


def _runtime_started():
    return getattr(runtime, "_STACK", None) is not None

# Canonical 1.0 TOML decks (lorrax.in syntax).  Every stage deck uses [system],
# [gw], [gw.sc], [bse], [bands], and [expert] tables — no legacy [cohsex] INI
# or inline K_POINTS blocks.
#
# nval = 3: every occupied band of the H2⁻ fixture, which htransform requires
# (it refuses a window that omits one) and every restarted stage must share.
_SYS_H2 = """[system]
coulomb_truncation = "none"
wfn_file = "WFN.h5"
"""

_GW_H2_COMMON = """[gw]
interp_points_file = "{centroids}"
nval = 3
ncond = 2
number_bands = 7
relativity = "2c"
onebody_file = "onebody.h5"
"""

_EXPERT_H2_COMMON = """write_restart_tensors = true
sigma_freq_debug_output = false
"""


def _h2_output_expert(prefix: str) -> str:
    return (
        f'sigma_diag_file = "{prefix}_sigma.dat"\n'
        f'eqp0_file = "{prefix}_eqp0.dat"\n'
        f'eqp1_file = "{prefix}_eqp1.dat"\n'
        f'report_file = "{prefix}.out"\n'
        f'sigma_omega_h5_file = "{prefix}_sigma.h5"\n'
    )


def _toml_deck(
    *,
    system: str = _SYS_H2,
    gw: str = "",
    gw_sc: str = "",
    bands: str = "",
    bse: str = "",
    expert: str = "",
) -> str:
    blocks = [system.strip()]
    if gw.strip():
        blocks.append(gw.strip())
    if gw_sc.strip():
        blocks.append("[gw.sc]\n" + gw_sc.strip())
    if bands.strip():
        blocks.append("[bands]\n" + bands.strip())
    if bse.strip():
        blocks.append("[bse]\n" + bse.strip())
    if expert.strip():
        blocks.append("[expert]\n" + expert.strip())
    return "\n\n".join(blocks) + "\n"


_GNPPM_GW = _GW_H2_COMMON + """calculation = "g0w0"
frequency_dependence = "gn_ppm"
restart = false
broadening = 0.25
"""

_GNPPM_BSE = """nval = 1
ncond = 2
number_eigenvalues = 2
eqp_corrections = "none"
dipoles = false
"""

_GNPPM_EXPERT_BASE = _EXPERT_H2_COMMON + _h2_output_expert("gnppm") + """highest_occupied_band = 3
band_degeneracy = "off"
"""

# GN-PPM one-shot: fresh zeta fit, local dense algebra, default heads (onebody.h5
# written by the stage before) and default band extrapolation.
GNPPM_DECK = _toml_deck(
    gw=_GNPPM_GW,
    bse=_GNPPM_BSE,
    expert=_GNPPM_EXPERT_BASE + "solver_max_iter = 40\n",
)

# Three corners on the 5 x 5 x 1 coarse grid (every Q on-grid for --vq-mode ongrid).
# Doubled braces survive str.format(centroids=...) in write_decks().
_PATH_SEGMENTS = (
    '{{ segments = [\n'
    '  {{ k = [0.0, 0.0, 0.0], n = 1, label = "G" }},\n'
    '  {{ k = [0.4, 0.0, 0.0], n = 1, label = "X" }},\n'
    '  {{ k = [0.4, 0.4, 0.0], n = 1, label = "M" }},\n'
    '] }}'
)

# The same corners with two interior points per segment (QE's crystal_b: each
# count is the steps to the next corner).  The 5 x 5 x 1 coarse grid
# has spacing 0.2, so the points at multiples of 2/15 are OFF the grid: the
# htransform stage then evaluates the interpolant, not just f(eps) at a grid
# point (star covariance, the WS images, the top-block solve, the back-map).
# exciton_bands keeps the corner-only path above: its `--vq-mode ongrid`
# needs every Q on the grid.
_PATH_OFFGRID_SEGMENTS = (
    '{{ segments = [\n'
    '  {{ k = [0.0, 0.0, 0.0], n = 3, label = "G" }},\n'
    '  {{ k = [0.4, 0.0, 0.0], n = 3, label = "X" }},\n'
    '  {{ k = [0.4, 0.4, 0.0], n = 1, label = "M" }},\n'
    '] }}'
)

# Five k-points per side leave the Galerkin basis no room below the full
# state count at the default QRCP tolerance (1e-3 saturates at 80 of 80).
_EXCITED_GW = _GW_H2_COMMON + """calculation = "g0w0"
frequency_dependence = "cohsex"
restart = true
"""

# bse.exciton_bands: one conduction band, so the window's top band lies below
# the fitted window's top (compute_wfns_fi refuses otherwise).
_EXCITED_BSE_COMMON = f"""nval = 1
ncond = 1
number_eigenvalues = 1
dipoles = false
qpath = {_PATH_SEGMENTS}
"""

_EXCITED_EXPERT_COMMON = _EXPERT_H2_COMMON + """htransform_qr_eps = 1e-2
solver_max_iter = 40
band_degeneracy = "off"
"""

EXCITED_DECK = _toml_deck(
    gw=_EXCITED_GW,
    bse=_EXCITED_BSE_COMMON + 'eqp_corrections = "none"\n',
    expert=_EXCITED_EXPERT_COMMON,
)

# The full (non-Tamm-Dancoff) BSE stages: bse_full and bse_full_dense (bse.bse_jax
# on the `bse` stage's window) and exciton_bands_full (bse.exciton_bands on the
# `exciton_bands` stage's window and path).  On the DFT energies this fixture's
# Tamm-Dancoff roots are negative (-0.89 eV, `bse` and `exciton_bands`
# references): the resonant block A is not positive definite, so neither is
# K = [[A, B], [B*, A*]], and the dense solve and the Davidson under
# full_bse_instability = refuse refuse it by design.  The three stages therefore
# read the DFT energies with a scissor: every conduction band above the occupied
# set raised by FULL_BSE_SCISSOR_EV in a BerkeleyGW eqp file written from
# gnppm_eqp1.dat's own DFT column (write_full_bse_eqp).  With one valence band
# every transition energy rises by the same amount, so K -> K + s I and
# lam_min(K) = lam_min(K at DFT) + s: positive whenever s > |lam_min| at DFT,
# which |B| < 4 eV guarantees for s = 5 eV.  The kernel is unchanged (W and V
# are those of the GN-PPM restart), so these are regression stages of the full
# BSE's two solvers and of its finite-Q path, not an exciton calculation.
FULL_BSE_SCISSOR_EV = 5.0
FULL_BSE_EQP = "full_bse_eqp.dat"
_FULL_BSE_GNPPM_BSE = (
    _GNPPM_BSE.replace('eqp_corrections = "none"', f'eqp_corrections = "{FULL_BSE_EQP}"')
    + "full_bse = true\n"
)
# bse_jax refuses a dense solve that names solver_max_iter or davidson_tol_mev
# away from their defaults (the dense solve has no iteration): the dense input
# file drops the shared solver_max_iter = 40 that the GN-PPM deck carries.
BSE_FULL_DECKS = {
    "bse_full.in": _toml_deck(
        gw=_GNPPM_GW,
        bse=_FULL_BSE_GNPPM_BSE,
        expert=_GNPPM_EXPERT_BASE + 'solver_max_iter = 40\nfull_bse_solver = "davidson"\n',
    ),
    "bse_full_dense.in": _toml_deck(
        gw=_GNPPM_GW,
        bse=_FULL_BSE_GNPPM_BSE,
        expert=_GNPPM_EXPERT_BASE + 'full_bse_solver = "dense"\n',
    ),
}
# exciton_bands reads the same three input keys; its Davidson reads
# solver_max_iter (it refuses it under the dense solve) and `solver` stays default.
EXCITED_FULL_DECK = _toml_deck(
    gw=_EXCITED_GW,
    bse=_EXCITED_BSE_COMMON + f'eqp_corrections = "{FULL_BSE_EQP}"\nfull_bse = true\n',
    expert=_EXCITED_EXPERT_COMMON + 'full_bse_solver = "davidson"\n',
)

HTRANSFORM_DECK = _toml_deck(
    gw=_EXCITED_GW,
    bands=f'eqp_corrections = "none"\nkpath = {_PATH_OFFGRID_SEGMENTS}\n',
    expert=_EXPERT_H2_COMMON + "htransform_qr_eps = 1e-2\n",
)

_SIDE = "2" if rank_session._resolve_proc_count() == 4 else "1"


# Restarted steps: each reads the tmp/ state (zeta, V(q), W0) the chain has
# written and covers one more route.
def _restart_deck(prefix: str, gw_extra: str, expert_extra: str = "") -> str:
    return _toml_deck(
        gw=_GW_H2_COMMON + "restart = true\n" + gw_extra,
        expert=_EXPERT_H2_COMMON + expert_extra + _h2_output_expert(prefix),
    )


RESTART_DECKS = {
    "cohsex.in": _restart_deck(
        "cohsex",
        'calculation = "g0w0"\nfrequency_dependence = "cohsex"\n',
    ),
    # The tangential file-model path: one-shot with the W bank, the folded
    # head and the pole model exported.
    "sp_export.in": _restart_deck(
        "spx",
        'calculation = "g0w0"\nfrequency_dependence = "tangential"\n'
        "broadening = 0.25\nwrite_poles = true\n",
        expert_extra="write_w = true\n",
    ),
}

# The four-current route, last in the chain: its fresh bispinor zeta fit
# rewrites the tmp/ restart the scalar restarted steps read.  SP-full
# (bispinor_route = "full_tangential": ordered CC/CT/TC/TT sector poles, direct
# four-current Gamma head) through the SC driver for two maps, with its own
# onebody_bisp.h5, the per-map head (dft_velocity), the live four-current
# density (density_self_consistent, required) and the default band extrapolation
# (the CC class's band sum).  Map 0 is the one-shot, so there is no separate
# one-shot stage (suite wall).  The transverse zeta is fitted on the charge
# centroid set: one kmeans stage, and any point set is a legal ISDF basis for
# the current rows.
_GW_BISP_BASE = """[gw]
interp_points_file = "{centroids}"
interp_points_file_current = "{centroids}"
nval = 1
ncond = 2
number_bands = 7
relativity = "4c"
bispinor_route = "full_tangential"
frequency_dependence = "tangential"
broadening = 0.25
onebody_file = "onebody_bisp.h5"
"""


def _bisp_deck(
    prefix: str,
    gw_extra: str,
    *,
    gw_sc: str = "",
    bse: str = "",
    expert_extra: str = "",
    bispinor_route: str = "full_tangential",
) -> str:
    # nval = 1: the fresh bispinor fit shares no restart window with the
    # scalar stages, and three SC bands keep the stage wall.
    gw_body = _GW_BISP_BASE.replace(
        'bispinor_route = "full_tangential"',
        f'bispinor_route = "{bispinor_route}"',
    ) + gw_extra
    return _toml_deck(
        gw=gw_body,
        gw_sc=gw_sc,
        bse=bse,
        expert=_EXPERT_H2_COMMON + expert_extra + _h2_output_expert(prefix),
    )


# The bare_transverse one-shots (the default bispinor_route): CC screening on
# the two-component charge (the Pauli carrier) plus the transverse direct field
# and the bare transverse exchange Sigma^B, fresh fit, on the bisp_sc window.
# bisp_bt keeps both terms and is the one-shot reference stage; it writes the
# sector matrices (sigma_lorentz_oneshot.h5, TT = Sigma^B).  bisp_bt_null turns
# both off and must equal bt_twin, the two-component run of the same deck (the
# null test).
def _bt_deck(prefix: str, expert_extra: str = "") -> str:
    return _bisp_deck(
        prefix,
        'restart = false\ncalculation = "g0w0"\n',
        expert_extra=expert_extra,
        bispinor_route="bare_transverse",
    )


BT_NULL_KEYS = """bispinor_transverse_hartree = false
bispinor_transverse_exchange = false
"""
RESTART_DECKS.update({
    "bisp_bt.in": _bt_deck("bbt", "sigma_lorentz_debug_output = true\n"),
    "bisp_bt_null.in": _bt_deck("bbtn", BT_NULL_KEYS),
    # The twin: the same deck on the two-component WFN path, the scalar
    # onebody.h5:/kin_ion, and onebody_bisp.h5:/dipole of the same window
    # (nval = 1, prov_bispinor = false), its own fresh fit on the same centroids.
    "bt_twin.in": _toml_deck(
        gw=(
            '[gw]\n'
            'interp_points_file = "{centroids}"\n'
            'nval = 1\n'
            'ncond = 2\n'
            'number_bands = 7\n'
            'relativity = "2c"\n'
            'frequency_dependence = "tangential"\n'
            'broadening = 0.25\n'
            'onebody_file = "onebody_bisp.h5"\n'
            'restart = false\n'
            'calculation = "g0w0"\n'
        ),
        expert=(
            _EXPERT_H2_COMMON
            + 'kin_ion_file = "onebody.h5"\n'
            + _h2_output_expert("btw")
        ),
    ),
})

RESTART_DECKS.update({
    "bisp_sc.in": _bisp_deck(
        "bsc",
        'restart = false\ncalculation = "qsgw"\n',
        gw_sc='max_iter = 2\ntol_ev = 3.0\nhead_update = "dft_velocity"\n',
        bse=_GNPPM_BSE,
        expert_extra=(
            "density_self_consistent = true\n"
            "highest_occupied_band = 3\n"
            'band_degeneracy = "off"\n'
            "solver_max_iter = 40\n"
        ),
    ),
    # The compile check (steady_compile_problems), run only when named in
    # --only: the bisp_sc deck on the face route (LORRAX_FORCE_DISTRIBUTED_LA=1 at P4)
    # for three maps, so map 2 is a steady map. It ends unconverged by design.
    "bisp_sc3.in": _bisp_deck(
        "bsc3",
        'restart = false\ncalculation = "qsgw"\n',
        gw_sc='max_iter = 3\ntol_ev = 1e-9\nhead_update = "dft_velocity"\n',
        expert_extra="density_self_consistent = true\n",
    ),
})
_P = ["--px", _SIDE, "--py", _SIDE]

# The metal + semicore route on bcc Na (fixture_na/): the production
# defaults the H2⁻ fixture cannot reach.  Fermi-Dirac occupations, the
# partition by number_bands_protected (2s and 2p lie below a 20 eV gap, so
# they are the coarse class, read on held windows at eta_semi and pinned at
# their DFT block by the default sc_semicore = dft), the rigid tail above the
# QP window with its min(Z, 1/Z) law, the unnamed head update
# (parallel_transport; the 3^3 links fail the window gate, so its Sigma term
# is zero on every map) and its per-map head block (gap 0 on a metal),
# spectral_shell extrapolation, and the held SC windows, all at their defaults.  Scalar WFN, fresh zeta.
# Fixed fixture_na/kin_ion.h5 stays in [expert] kin_ion_file while na_onebody
# writes /dipole and /parallel_transport into na/onebody.h5 (auto-discovered).
NA_DECK = """[system]
coulomb_truncation = "none"
wfn_file = "WFN.h5"

[gw]
calculation = "qsgw"
frequency_dependence = "tangential"
restart = false
interp_points_file = "{centroids}"
number_bands_protected = 8
number_bands = 13
relativity = "scalar"
smearing = 0.13605693122994
write_qsgw_datasets = true

[gw.sc]
max_iter = 2
tol_ev = {sc_tol}

[expert]
kin_ion_file = "kin_ion.h5"
sigma_freq_debug_output = false
sigma_diag_file = "na_sigma.dat"
eqp0_file = "na_eqp0.dat"
eqp1_file = "na_eqp1.dat"
report_file = "na.out"
sigma_omega_h5_file = "na_sigma.h5"
"""
# Map 1 moves 1.04 eV: the 1.5 eV criterion stops after two maps, converged.
NA_SC_TOL_EV = "1.5"

# Scratch the lead removes before a stage.  The four-current QSGW is a
# fresh model in a run directory that already holds the scalar tangential
# models (checked at sp_export), and a fresh run refuses to overwrite a
# completed model (GATE tangential_output).  The same holds for every
# bare_transverse stage: each is a fresh tangential one-shot after another.
_CLEAR_BEFORE = {name: ("tmp/screening", "tmp/mpa") for name in (
    "bt_twin", "bisp_bt", "bisp_bt_null", "bisp_sc", "bisp_sc3")}
# Stages that run only when --only names them, and have no reference.
OPT_IN = ("bisp_sc3",)
_UNCONVERGED = "RuntimeError: GATE sc_fixed_point_not_converged"
# Each SC map's compile receipt (common.jax_compile_cache.compile_receipt).
_RECEIPT = re.compile(r"SC map (\d+) compile: real (\d+) \(([0-9.]+) s\), "
                      r"cache hits \d+(.*)")
# The stage's own receipt, printed at its end: it also closes the receipt
# window, so a driver's first SC receipt counts that driver only, not every
# stage since the process started.
_STAGE_RECEIPT = re.compile(r"compile: real (\d+) \(([0-9.]+) s\), cache hits (\d+)")
# The NVRTC images (k-convolution, BSE outer, Fourier pair) built when their
# cubin is not in ffi.fft.cubin_cache_dir, about 7 s each on every rank that
# misses. "NVRTC rebuilt" is a cached image the driver refused, compiled again:
# it costs the same, so it counts. \b, not a space: the Fourier pair's line has
# nothing between "built" and "in".
# NVRTC (CUDA) and hipRTC (ROCm) builds through common/rtc_build: one census row.
_NVRTC = re.compile(r"(?:NVRTC|hiprtc) (?:re)?built\b.*? in ([0-9.]+) ms")
# JAX's compile-path events (jax._src.dispatch): tracing, lowering to MLIR,
# and compile_or_get_cached (a persistent-cache read or an XLA compile).  A
# trace nests inside another, so a stage's seconds are the union of its spans.
_COMPILE_EVENTS = {"/jax/core/compile/jaxpr_trace_duration": "trace",
                   "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower",
                   "/jax/core/compile/backend_compile_duration": "compile"}
_SPANS = []
_LISTENING = False


def _listen():
    """Record compile-path spans from here on (once; after the first driver's
    import has brought the runtime up, which sets its env before jax loads)."""
    global _LISTENING
    if not _LISTENING:
        import jax.monitoring
        jax.monitoring.register_event_time_span_listener(_record_span)
        _LISTENING = True


def _record_span(event, start, end, **_):
    kind = _COMPILE_EVENTS.get(event)
    if kind:
        _SPANS.append((kind, start, end))


def _union(spans):
    """Seconds covered by a set of (start, end) intervals."""
    total, edge = 0.0, float("-inf")
    for start, end in sorted(spans):
        if end > edge:
            total += end - max(start, edge)
            edge = end
    return total


def _census_start():
    """A stage's census origin: (first span, compile_cache_stats()).

    Taken after the driver's import, which brings the runtime up: ``common``
    imports jax, and jax must load after the runtime has set its env.
    """
    from common.jax_compile_cache import compile_cache_stats
    _listen()
    return len(_SPANS), compile_cache_stats()


def compile_census(log_text, first_span, before):
    """Where a stage's wall went on the compile path, from rank 0's view.

    ``before`` is ``compile_cache_stats()`` at the stage's start: the
    persistent-cache lookups and their read seconds, and the seconds of the
    cross-rank compile agreement (module fingerprint and key exchange).
    """
    from common.jax_compile_cache import compile_cache_stats
    after, spans = compile_cache_stats(), _SPANS[first_span:]
    out = {kind: round(_union([(s, e) for k, s, e in spans if k == kind]), 2)
           for kind in ("trace", "lower", "compile")}
    out["compile_path"] = round(_union([(s, e) for _, s, e in spans]), 2)
    # The receipts in the stage log (the SC maps', then the stage's own) tile
    # the stage's receipt windows, so their sum is the stage's count.
    rows = [[float(v) for v in m] for m in _STAGE_RECEIPT.findall(log_text)]
    real, secs, hits = (sum(col) for col in zip(*rows)) if rows else (0,) * 3
    out.update(xla_compiles=int(real), xla_s=round(secs, 1), cache_hits=int(hits))
    nvrtc = [float(ms) / 1e3 for ms in _NVRTC.findall(log_text)]
    out.update(nvrtc_builds=len(nvrtc), nvrtc_s=round(sum(nvrtc), 1))
    for key, field in (("cache_lookups", "probes"), ("read_s", "read_secs"),
                       ("fingerprint_s", "compile_fingerprint_secs"),
                       ("agreement_s", "compile_agreement_secs")):
        out[key] = round(after[field] - before[field], 2)
    return out


def steady_compile_problems(run, name):
    """From SC map 2 on nothing compiles."""
    text = (run / f"{name}.rank0.log").read_text(errors="replace")
    rows = _RECEIPT.findall(text)
    if not rows:
        return [f"{name}: no SC map compile receipt in the rank-0 log"]
    return [f"{name}: SC map {m} compile: real {r} ({sec} s){rest}"
            for m, r, sec, rest in rows if int(m) >= 2 and int(r)]

# (name, module, argv, deck name -> template).  The decks are written into
# the run directory after kmeans, which names the centroid file.
STAGES = (
    ("kmeans", "centroid.kmeans_cli",
     ["6", "--seed", "42",
      "--fit-window", "0:3,0:7", "--density-mode", "scalar"]),
    ("onebody", "psp.get_onebody_mtxels",
     ["-i", "gnppm.in", "-o", "onebody.h5", "--report-file", "onebody.out"]),
    ("gnppm", "gw.gw_jax", ["-i", "gnppm.in"]),
    # A regression check, not physics: the DFT gap is 72 meV, far below the
    # ~1 eV exciton binding of this weakly screened molecule, so the TDA
    # eigenvalues come out negative (-0.94, -0.78 eV).
    ("bse", "bse.bse_jax", ["-i", "gnppm.in", *_P, "--report-file", "bse.out"]),
    # The full (non-Tamm-Dancoff) BSE on the same window, scissored (see
    # FULL_BSE_SCISSOR_EV): the structure-preserving Davidson, then the dense
    # solve; bse_full_dense must reproduce bse_full (CHECKS "stdout_twin").
    ("bse_full", "bse.bse_jax",
     ["-i", "bse_full.in", *_P, "--report-file", "bse_full.out"]),
    ("bse_full_dense", "bse.bse_jax",
     ["-i", "bse_full_dense.in", *_P, "--report-file", "bse_full_dense.out"]),
    ("htransform", "bandstructure.htransform",
     ["-i", "htransform.in", "--guard-bands", "1", "-o", "htransform.dat",
      "--report-file", "htransform.out"]),
    # One conduction band: the window's top band must lie below the fitted
    # window's top, or fH cannot see it (compute_wfns_fi refuses).  The default
    # per-Q solver (Davidson, 0.01 meV); solver_max_iter caps its iterations.
    # The BSE keys are in excited.in.
    ("exciton_bands", "bse.exciton_bands",
     ["-i", "excited.in", "--vq-mode", "ongrid", "--q-per-segment", "1", *_P,
      "--out-prefix", "exciton", "--report-file", "exciton.out"]),
    # The full BSE at every Q of the same path (Davidson, scissored: see
    # FULL_BSE_SCISSOR_EV), own output prefix and report.
    ("exciton_bands_full", "bse.exciton_bands",
     ["-i", "excited_full.in", "--vq-mode", "ongrid", "--q-per-segment", "1", *_P,
      "--out-prefix", "exciton_full", "--report-file", "exciton_full.out"]),
    ("cohsex", "gw.gw_jax", ["-i", "cohsex.in"]),
    ("sp_export", "gw.gw_jax", ["-i", "sp_export.in"]),
    # Unified 4c onebody bundle: kinetic-balance /kin_ion (bispinor=true) plus
    # two-spinor /dipole (prov_bispinor=false, nval=1) in one pass.
    ("onebody_bisp", "psp.get_onebody_mtxels",
     ["-i", "bisp_sc.in", "-o", "onebody_bisp.h5", "--report-file", "onebody_bisp.out"]),
    # The null test's two-component twin.  It runs AFTER onebody_bisp and reads
    # onebody.h5:/kin_ion (scalar) + onebody_bisp.h5:/dipole (the nval=1 two-spinor
    # window the head authenticates, prov_bispinor=false): one dipole group for
    # both sides of the null test.
    ("bt_twin", "gw.gw_jax", ["-i", "bt_twin.in"]),
    # bare_transverse one-shots: the reference stage, then every transverse
    # term off, compared with bt_twin (CHECKS "twin") rather than a reference.
    ("bisp_bt", "gw.gw_jax", ["-i", "bisp_bt.in"]),
    ("bisp_bt_null", "gw.gw_jax", ["-i", "bisp_bt_null.in"]),
    ("bisp_sc", "gw.gw_jax", ["-i", "bisp_sc.in"]),
    ("bisp_sc3", "gw.gw_jax", ["-i", "bisp_sc3.in"]),
    # BSE after SP-full: the final map's W0 = V + Wc_CC(0) (charge sector
    # only; CT/TC/TT are not stored), on the four-component restart.
    ("bse_bisp", "bse.bse_jax", ["-i", "bisp_sc.in", *_P, "--report-file", "bse_bisp.out"]),
    # Production 1.0 centroid defaults: n_centroids auto + --refine auto against
    # gnppm.in.  H2- is an insulator (ifmax = 3 at every k) on an IBZ-unfolded
    # 5x5x1 uniform k-grid with 4 nonsymmorphic spatial operations, so
    # refine_policy activates Coulomb refinement onto a fine invariant centroid
    # lattice.  --out-suffix _auto_refine keeps interp_points.dat and
    # interp_points.out untouched and preserves all stored reference digests.
    # The refinement runs on the default step (--refine-step face, REQUIRED_LINES
    # below); the stage verifies itself and holds no reference of either step.
    ("kmeans_auto_refine", "centroid.kmeans_cli",
     ["auto", "-i", "gnppm.in", "--refine", "auto", "--seed", "42",
      "--out-suffix", "_auto_refine"]),
    # bcc Na in run/na/.  Its centroids are stored in fixture_na/ (kmeans
    # is covered above): 56 orbit-closed points from `centroid.kmeans_cli 64
    # --seed 42 --oversample 1.5 --fit-window 0:8,0:13` (the zeta legs).
    # kin_ion.h5 is a fixed fixture input; na_onebody builds /dipole and
    # /parallel_transport into na/onebody.h5.
    ("na_onebody", "psp.get_onebody_mtxels",
     ["-i", "na.in", "--components", "dipole,parallel_transport",
      "-o", "onebody.h5", "--report-file", "na_onebody.out"]),
    ("na_sc", "gw.gw_jax", ["-i", "na.in"]),
)

# Stages that run in a subdirectory of the run (their own fixture).
_STAGE_DIR = {name: NA_DIR for name in ("na_onebody", "na_sc")}
# Per-stage env overrides (applied in-process for the stage and restored after).
_STAGE_ENV = {
    "bisp_sc3": {"LORRAX_FORCE_DISTRIBUTED_LA": "1"},
    **({"na_onebody": {"LORRAX_FORCE_DISTRIBUTED_LA": "1"},
        "na_sc": {"LORRAX_FORCE_DISTRIBUTED_LA": "1"}} if _SIDE == "2" else {}),
}

# One exciton root per line of a BSE driver's rank-0 log (bse.report_lines.exciton_energy_lines).
BSE_ROOT_ROW = r"^\s*S\d+\s+([0-9.+-]+)\s*$"

# What each stage leaves behind and how it is compared.
#   eqp: eqp files (column compare); h5: numeric members; rows: whitespace
#   tables (numeric columns after `skip`); text: regex list captured from a
#   report and compared as floats; stdout_twin: the named stage's stdout_floats
#   must agree with this stage's within ATOL["bse_ev"] (stdout_twin_problems),
#   in addition to this stage's own reference.
CHECKS = {
    "onebody": {"h5": ["onebody.h5"]},
    "gnppm": {"eqp": ["gnppm_eqp0.dat", "gnppm_eqp1.dat"],
              "h5": ["gnppm_sigma.h5"]},
    "bse": {"stdout_floats": BSE_ROOT_ROW},
    "bse_full": {"stdout_floats": BSE_ROOT_ROW},
    # Its own reference, and the same roots as bse_full within ATOL["bse_ev"].
    "bse_full_dense": {"stdout_floats": BSE_ROOT_ROW, "stdout_twin": "bse_full"},
    "exciton_bands": {"rows": [("exciton.dat", 6)]},
    "exciton_bands_full": {"rows": [("exciton_full.dat", 6)]},
    "htransform": {"rows": [("htransform.dat", 6)]},
    "cohsex": {"eqp": ["cohsex_eqp0.dat", "cohsex_eqp1.dat"]},
    # The exported W bank is compared by value; the pole model (b, Lambda)
    # has a gauge per pole, so only its members' shapes are pinned.
    "sp_export": {"eqp": ["spx_eqp0.dat", "spx_eqp1.dat"],
                  "h5": ["spx_sigma.h5", "tmp/screening/oneshot_w.h5"],
                  "shapes": ["tmp/screening/oneshot_poles.h5"]},
    "onebody_bisp": {"h5": ["onebody_bisp.h5"]},
    # Judged through bisp_bt_null (no stored reference of its own).
    "bt_twin": {"twin": None},
    "bisp_bt": {"eqp": ["bbt_eqp0.dat", "bbt_eqp1.dat"],
                "h5": ["bbt_sigma.h5", "sigma_lorentz_oneshot.h5"]},
    # The null test: matrices against the twin, the transverse direct field
    # exactly zero.  (bispinor file member, two-component file member).
    "bisp_bt_null": {"twin": ("bbtn_sigma.h5", "btw_sigma.h5", (
        ("hartree_scalar_kij_ev", "hartree_kij_ev"),
        ("sigma_sx_kij_ev", "sigma_sx_kij_ev"),
        ("sigma_c_kij_ev", "sigma_c_kij_ev")),
        ("hartree_transverse_kij_ev",))},
    "bisp_sc": {"eqp": ["bsc_eqp0.dat", "bsc_eqp1.dat"],
                "h5": ["bsc_sigma.h5"],
                "report_floats": ("bsc.out",
                                  r"SC iteration: call=\d+ .*?max\|dE\|=([0-9.e+-]+)")},
    "bse_bisp": {"stdout_floats": BSE_ROOT_ROW},
    # Self-verified against the written fine centroid lattice, objective descent,
    # and WFN symmetry orbit closure (no stored .npz reference required).
    "kmeans_auto_refine": {"auto_refine_centroid": "_auto_refine"},
    "na_onebody": {"h5": ["onebody.h5"]},
    "na_sc": {"eqp": ["na_eqp0.dat", "na_eqp1.dat"],
              "h5": ["na_sigma.h5"],
              "report_floats": ("na.out",
                                r"SC iteration: call=\d+ .*?max\|dE\|=([0-9.e+-]+)")},
}

# Lines a stage's rank-0 log must show: the production defaults the stage is
# there to cover, by name, so a default that silently changes fails here.
REQUIRED_LINES = {
    "kmeans_auto_refine": (
        ("refine auto resolves to coulomb",
         r"coulomb \(auto\)"),
        ("count auto resolves from count rule",
         r"auto:\s*\d+\s*=\s*the count rule"),
        ("the refinement runs on the face step, the default --refine-step",
         r"\[refine\] band sketch: "),
        ("Coulomb refinement descends with WFN symmetry closure",
         r"\[refine\] J .* -> .*closed under the 4 wavefunction operations: True"),
    ),
    "na_sc": (
        ("partition by number_bands_protected",
         r"QP matrix: bands 1-8 counted \(nval=5, ncond=3\).*coarse \(semicore\) "
         r"Sigma read: 16 \(k,state\).*\(number_bands_protected\)"),
        ("2s and 2p coarse windows at eta_semi 5 eV",
         r"SC coarse windows \(plan, map 0\): \[[^\]]+\]@5, \[[^\]]+\]@5 eV"),
        ("sc_semicore = dft pin",
         r"SC semicore = dft: 16 coarse \(k,label\) hold their DFT block"),
        ("tail law with min(Z, 1/Z) weights at map 1",
         r"SC sum-band tail: scissored \[8, 13\) .*Z-weighted\)"),
        ("unnamed sc_head_update: parallel_transport, Sigma term zeroed",
         r"SC head: map 1: parallel_transport Sigma term D_k dH set to 0 "
         r"\(GATE pt_head_window_hybridized"),
        ("Fermi-Dirac fixed-N metal head",
         r"SC metal head: fixed-N fd occupations"),
        ("per-map head block at map 1, metal gap",
         r"SC head velocity, map 1:(?:.*\n){1,8}?\s+band gap: 0\.0000 eV \(metal\)"),
        ("held Sigma windows re-planned on escape at map 1",
         r"SC map event at call 1: sampled grid or Sigma rule set changed"),
    ),
}


def _env(cache_dir):
    """The drivers' environment, set in this process before any driver import.

    ``cache_dir`` None leaves the compile cache to the runtime: an exported
    ``ISDF_JAX_CACHE_DIR``, else its default namespace (one per jax, jaxlib
    and FFI bundle, pruned after a week unused).
    """
    env = os.environ
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    if rank_session._resolve_proc_count() == 1:
        # P1 (lx test): the drivers run on ONE device.  A single process
        # holding four devices is the in-process mesh the flat-k FFT refuses.
        # Through the GPU leg's own visibility variable (ROCm: HIP_VISIBLE_DEVICES
        # inside ROCR_VISIBLE_DEVICES), not CUDA_VISIBLE_DEVICES everywhere.
        from runtime import pin_first_visible_device
        pin_first_visible_device(env)
    if cache_dir is not None:
        env["ISDF_JAX_CACHE_DIR"] = str(cache_dir)
    env["JAX_ENABLE_X64"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def stage_fixture(run):
    # Bind the fixed Na operator to its physical inputs, independently of
    # metallic/SC settings. The loader checks representation and band extent.
    provenance = json.loads((FIXTURE_NA / "kin_ion_provenance.json").read_text())
    for name, wanted in provenance["sha256"].items():
        if hashlib.sha256((FIXTURE_NA / name).read_bytes()).hexdigest() != wanted:
            raise ValueError(f"hsuite Na fixture {name} differs from kin_ion_provenance.json")
    run.mkdir(parents=True, exist_ok=False)
    (run / NA_DIR).mkdir()
    for src, dst in ((FIXTURE, run), (FIXTURE_NA, run / NA_DIR)):
        for path in src.iterdir():
            shutil.copy2(path, dst / path.name)
            os.chmod(dst / path.name, 0o644)
    write_na_deck(run / NA_DIR)


def _centroid_file(run):
    if (run / "interp_points.dat").is_file():
        return "interp_points.dat"
    found = sorted(p.name for p in run.glob("centroids_frac_*.txt"))
    assert len(found) == 1, f"kmeans left {found} in {run}"
    return found[0]


def write_na_deck(run_na):
    (run_na / "na.in").write_text(NA_DECK.format(
        centroids=_centroid_file(run_na), sc_tol=NA_SC_TOL_EV))


def write_decks(run):
    centroids = _centroid_file(run)
    (run / "gnppm.in").write_text(GNPPM_DECK.format(centroids=centroids))
    (run / "excited.in").write_text(EXCITED_DECK.format(centroids=centroids))
    (run / "htransform.in").write_text(HTRANSFORM_DECK.format(centroids=centroids))
    (run / "excited_full.in").write_text(EXCITED_FULL_DECK.format(centroids=centroids))
    for fname, deck in BSE_FULL_DECKS.items():
        (run / fname).write_text(deck.format(centroids=centroids))
    for fname, deck in RESTART_DECKS.items():
        (run / fname).write_text(deck.format(centroids=centroids))
    return centroids


def _cache_dir():
    """The persistent compile cache this process used."""
    from common.jax_compile_cache import compile_cache_stats
    return compile_cache_stats()["dir"]


def _release_devices():
    """Drop what one driver left behind before the next one starts."""
    import gc
    import jax
    gc.collect()
    jax.clear_caches()
    gc.collect()


def _injected(name, rank, when):
    stage, _, rest = INJECT.partition(":")
    target, _, moment = rest.partition(":")
    if stage == name and target == str(rank) and (moment or "after") == when:
        raise ValueError(f"GATE hsuite_injected_refusal: got: HSUITE_INJECT_REFUSAL="
                         f"{INJECT!r} on rank {rank}; want: unset; why: harness test")


def run_stage(run, name, module, argv, env, timeout):
    """Run one driver's entry point in this process on every rank.

    One runtime per rank for the whole chain: one jax.distributed world,
    one FFI load, one compile cache.  The driver's stdout/stderr (Python
    and native) go to ``<name>.rank<r>.log``.  Every rank then scans its own
    log and joins the others with a record (rc, failure signatures, GATE
    names, and the log tail on a failure); the return value is every rank's
    record, the same list on every rank.  A failed rank waits FAIL_JOIN_S at
    most: if the others are left in a collective, it returns its own record
    alone and sets LONE_FAILURE.
    """
    global LONE_FAILURE, _FIRST_STARTUP_DONE
    import importlib
    import inspect
    import traceback
    t0 = time.monotonic()
    rank = rank_session._resolve_proc_id()
    log = run / f"{name}.rank{rank}.log"
    sys.stdout.flush()
    sys.stderr.flush()
    # Both levels: native writes go to fds 1/2, Python writes to sys.stdout /
    # sys.stderr, which pytest's capture replaces with objects that never
    # reach fd 1.  One append-mode stream on the log serves both.
    log.write_text("")
    stream = open(log, "a", buffering=1, encoding="utf-8", errors="replace")
    saved = (os.dup(1), os.dup(2))
    saved_py = (sys.stdout, sys.stderr)
    os.dup2(stream.fileno(), 1)
    os.dup2(stream.fileno(), 2)
    sys.stdout = sys.stderr = stream
    cwd, saved_argv = os.getcwd(), sys.argv
    stage_env = _STAGE_ENV.get(name, {})
    saved_env = {k: os.environ.get(k) for k in stage_env}
    for k, v in stage_env.items():
        os.environ[k] = v
    rc = 0
    start = None
    guard = None
    try:
        os.chdir(run)
        sys.argv = [module, *argv]
        if not _FIRST_STARTUP_DONE:
            guard = watchdog.FirstCollectiveWatchdog(
                stage=name, rank=rank, count=rank_session._resolve_proc_count(),
                coordinator=_coordinator(), timeout=watchdog.timeout_s(),
                fds=(2, saved[1]), writers=(TERMINAL_WRITE,)).start()
        main = importlib.import_module(module).main
        # The driver module's import brings the runtime up.  A driver that
        # starts it in main() stays guarded until main returns, and every exit
        # from this block disarms the guard (the finally below).
        if guard is not None and _runtime_started():
            guard.done()
            _FIRST_STARTUP_DONE = True
        start = _census_start()
        try:
            _injected(name, rank, "before")
            ret = main(argv) if inspect.signature(main).parameters else main()
            rc = int(ret or 0)
            _injected(name, rank, "after")
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        except BaseException:                                  # noqa: BLE001
            traceback.print_exc()
            rc = 1
        from common.jax_compile_cache import compile_receipt
        compile_receipt(f"hsuite {name}")
    finally:
        if guard is not None and not _FIRST_STARTUP_DONE:
            guard.done()
            _FIRST_STARTUP_DONE = True
        stream.flush()
        sys.stdout, sys.stderr = saved_py
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        stream.close()
        os.chdir(cwd)
        sys.argv = saved_argv
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    record = rank_record(log, name, rank, rc)
    record["compile"] = compile_census(log.read_text(errors="replace"), *start) if start else {}
    failed = bool(rc or record["hits"])
    if failed:
        # pytest's capture holds this until the report, which prints it.
        print(f"hsuite FAIL {name}: rc={rc} on rank {rank}; see {log}", flush=True)
    _release_devices()
    try:
        records = rank_session.exchange(
            record, **({"timeout": FAIL_JOIN_S} if failed else {}))
    except (TimeoutError, OSError) as exc:
        if not failed:
            raise
        LONE_FAILURE = True
        record["hits"].append(f"the other ranks did not join within {FAIL_JOIN_S} s "
                              f"(left in a collective?): {exc!r}")
        records = [record]
    return records, time.monotonic() - t0


def rank_record(log, name, rank, rc):
    """One rank's verdict on its own stage log: signatures, GATE names, tail."""
    text = log.read_text(errors="replace")
    hits = [sig for sig in FAILURE_SIGNATURES if sig in text]
    hits += sorted(set(REFUSAL.findall(text)))
    tail = ""
    if rc or hits:
        tail = "\n".join(text.splitlines()[-60:])
    return {"stage": name, "rank": rank, "rc": rc, "hits": hits,
            "gates": sorted(set(GATE_NAME.findall(text))), "tail": tail}


def stage_verdict(name, records):
    """Problems from every rank's record of one stage (same on every rank)."""
    problems = []
    count = rank_session._resolve_proc_count()
    joined = {rec["rank"] for rec in records}
    if len(joined) < count:
        problems.append(f"{name}: ranks {sorted(set(range(count)) - joined)} "
                        "did not report")
    lead_gates = set(next((rec["gates"] for rec in records if rec["rank"] == 0), ()))
    for rec in records:
        divergent = [g for g in rec["gates"] if g not in lead_gates]
        if rec["rank"] and divergent and 0 in joined:
            rec["hits"].append(f"GATE {divergent} absent from rank 0")
        if rec["rc"] or rec["hits"]:
            problems.append(f"{name}: rank {rec['rank']} failed: rc={rec['rc']} "
                            f"{rec['hits'][:4]}\n--- {name}.rank{rec['rank']}.log "
                            f"(tail) ---\n{rec['tail']}")
    return problems


def missing_lines(run, name):
    """The REQUIRED_LINES a stage's rank-0 log does not show."""
    text = (run / f"{name}.rank0.log").read_text(errors="replace")
    return [f"{name}: log lacks {label!r} ({pattern})"
            for label, pattern in REQUIRED_LINES.get(name, ())
            if not re.search(pattern, text, re.MULTILINE)]


def _eqp(path):
    rows = [line.split() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    return np.asarray([[float(v) for v in row] for row in rows
                       if all(_isfloat(v) for v in row)])


def _isfloat(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def _rows(path, skip):
    return np.asarray([[float(v) for v in line.split()[skip:]]
                       for line in Path(path).read_text().splitlines()
                       if line.strip() and not line.startswith("#")])


def _h5_members(path):
    import h5py
    out = {}
    with h5py.File(path, "r") as h5:
        def visit(key, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fciub":
                value = np.asarray(obj[()])
                out[key] = value.astype(np.int64) if value.dtype.kind in "ub" else value
        h5.visititems(visit)
    return out


def captured(run, name, rule):
    """The numbers a stage is judged by, as {label: array}."""
    got = {}
    for fname in rule.get("eqp", []):
        got[fname] = _eqp(run / fname)
    for fname in rule.get("h5", []):
        if not (run / fname).is_file():
            # A file the stage did not write fails as a comparison ("... not
            # in the reference" / the reference's members "missing") instead
            # of raising on the lead rank alone while the others wait.
            got[f"{fname}:FILE_NOT_WRITTEN"] = np.zeros(0)
            continue
        for key, value in _h5_members(run / fname).items():
            got[f"{fname}:{key}"] = value
    for fname in rule.get("shapes", []):
        for key, value in _h5_members(run / fname).items():
            got[f"{fname}:{key}:shape"] = np.asarray(value.shape)
    for fname, skip in rule.get("rows", []):
        got[fname] = _rows(run / fname, skip)
    if "report_floats" in rule:
        fname, pattern = rule["report_floats"]
        got[f"{fname}:residuals"] = np.asarray([float(v) for v in re.findall(
            pattern, (run / fname).read_text(errors="replace"))])
    if "stdout_floats" in rule:
        got["stdout"] = _stdout_floats(run, name, rule["stdout_floats"])
    return got


def _stdout_floats(run, name, pattern):
    """The numbers ``pattern`` captures from a stage's rank-0 log."""
    text = (run / f"{name}.rank0.log").read_text(errors="replace")
    return np.asarray([float(v) for v in re.findall(pattern, text, re.MULTILINE)])


def _tol(label):
    """(atol, relative?) for one captured array."""
    if label.endswith(":shape"):
        return 0.0, False
    if "_w.h5:" in label:
        # The W bank: chi0 and V(q) reductions reorder with P.
        return ATOL["w_bank"], True
    if ":qp_rotations/" in label:
        ry_ev = 13.605693122994
        base_ev = (ATOL["sc_sigma_ev"] if label.startswith(SC_SIGMA_H5)
                   else ATOL["eqp_ev"])
        if label.endswith("E_qp_nk_rydberg") or label.endswith("E_full_nk_rydberg"):
            return base_ev / ry_ev, False
        if label.endswith("E_qp_nk_hartree"):
            return base_ev / (2.0 * ry_ev), False
        if label.endswith("/U_mnk"):
            return ATOL["qp_rotation"], False
        if label.endswith("/occupations_kn"):
            return ATOL["qp_occ"], False
        return ATOL["h5"], True
    if "sigma" in label or "eqp" in label:
        # Sigma-derived: absolute, in the file's energy unit (eV).
        return (ATOL["sc_sigma_ev"] if label.startswith(SC_SIGMA_H5)
                else ATOL["eqp_ev"]), False
    if ".h5:" in label:
        return ATOL["h5"], True
    if label.endswith(":residuals"):
        return ATOL["sc_residual_ev"], False
    return ATOL["bse_ev"], False


def _energy_groups(energies, degenerate_ev=1e-5):
    order = np.argsort(energies)
    return np.split(order, np.flatnonzero(np.diff(energies[order]) > degenerate_ev) + 1)


def _qp_rotation_gauge_free(u_mnk, e_in_ev, e_out_ev, degenerate_ev=1e-5):
    """Gauge-invariant multiplet block singular values of ``U_mnk`` (shape ``(nk, nb, nb)``).

    ``U_mnk`` transforms DFT states (rows) into QP eigenstates (columns), so each
    nondegenerate state carries an arbitrary phase and each degenerate multiplet
    carries an arbitrary unitary mixing on both axes.  The singular values of each
    ``(DFT-multiplet, QP-multiplet)`` sub-block are invariant under both gauges.
    """
    u = np.asarray(u_mnk)
    if u.ndim != 3 or u.shape[1] != u.shape[2]:
        return np.abs(u).ravel()
    nk, nb, _ = u.shape
    have_in = e_in_ev is not None and np.asarray(e_in_ev).shape == (nk, nb)
    have_out = e_out_ev is not None and np.asarray(e_out_ev).shape == (nk, nb)
    if not (have_in or have_out):
        return np.abs(u).ravel()
    ein = np.asarray(e_in_ev if have_in else e_out_ev, dtype=np.float64).real
    eout = np.asarray(e_out_ev if have_out else e_in_ev, dtype=np.float64).real
    out = []
    for k in range(nk):
        g_rows = _energy_groups(ein[k], degenerate_ev)
        g_cols = _energy_groups(eout[k], degenerate_ev)
        for gr in g_rows:
            for gc in g_cols:
                blk = u[k][gr[:, None], gc[None, :]]
                out.append(np.linalg.svd(blk, compute_uv=False).ravel())
    return np.concatenate(out)


def _qp_rotation_unitarity_defect(u_mnk) -> float:
    u = np.asarray(u_mnk)
    if u.ndim != 3 or u.shape[1] != u.shape[2] or u.size == 0:
        return 0.0
    eye = np.eye(u.shape[1], dtype=np.complex128)[None, :, :]
    prod = np.matmul(np.swapaxes(u.conj(), -1, -2), u)
    return float(np.max(np.abs(prod - eye)))


def _is_uncompared(label: str, legacy_skip: tuple[str, ...]) -> bool:
    return any(tag in label for tag in H5_UNCOMPARED) or any(
        tag in label for tag in legacy_skip
    )


def _gauge_free(m, energies, degenerate_ev=1e-5):
    """A band matrix ``[..., k, i, j]`` as numbers a band gauge keeps.

    With the file's band energies ``[k, i]``: each nondegenerate band's
    diagonal entry, each multiplet's diagonal-block singular values, and the
    Frobenius norm of every off-diagonal block between two groups.  Without
    them, the diagonal and the element moduli (a phase per band only).
    """
    if energies is None or energies.shape != m.shape[-3:-1]:
        return np.concatenate([np.einsum("...ii->...i", m).ravel(), np.abs(m).ravel()])
    out = []
    for k, e in enumerate(np.asarray(energies).real):
        groups = _energy_groups(e, degenerate_ev)
        for ga in groups:
            for gb in groups:
                block = m[..., k, :, :][..., ga[:, None], gb[None, :]]
                if gb is not ga:
                    out.append(np.linalg.norm(block, axis=(-2, -1)).ravel())
                elif len(ga) == 1:
                    out.append(block.ravel())
                else:
                    out.append(np.linalg.svd(block, compute_uv=False).ravel())
    return np.concatenate(out)


def _unfold_ibz_dipoles_for_legacy_ref(got: dict, ref: dict) -> dict:
    """When ``got`` stores IBZ dipoles (``star_irr_idx_k`` present) and a pre-IBZ
    ``ref`` archive holds full-BZ ``dipole_cart`` / ``band_energies``, unfold
    ``got`` through the canonical polar time-odd helper so comparison tests
    exact full-BZ parity against immutable golden references."""
    out = dict(got)
    for key in list(got):
        if not key.endswith("star_irr_idx_k"):
            continue
        prefix = key[:-len("star_irr_idx_k")]
        if key in ref:
            continue
        dc_key = prefix + "dipole_cart"
        if dc_key not in out or dc_key not in ref:
            continue
        if out[dc_key].shape == ref[dc_key].shape:
            continue
        anti_key = prefix + "star_is_anti_k"
        rot_key = prefix + "star_rot_cart_k"
        if anti_key not in out or rot_key not in out:
            continue
        from file_io.dipole import (
            DipoleStarTables, unfold_band_energies_np, unfold_dipole_polar_np,
        )
        star = DipoleStarTables(
            irr_idx_k=np.asarray(out[key], dtype=np.int32),
            is_anti_k=np.asarray(out[anti_key], dtype=bool),
            rot_cart_k=np.asarray(out[rot_key], dtype=np.float64),
            kpoints_ibz=np.asarray(out.get(prefix + "kpoints_ibz", np.zeros((out[dc_key].shape[1], 3))), dtype=np.float64),
            kpoints_full=np.asarray(out.get(prefix + "kpoints", np.zeros((out[key].shape[0], 3))), dtype=np.float64),
        )
        out[dc_key] = unfold_dipole_polar_np(out[dc_key], star)
        be_key = prefix + "band_energies"
        if be_key in out and be_key in ref and out[be_key].shape != ref[be_key].shape:
            out[be_key] = unfold_band_energies_np(out[be_key], star)
    return out


def compare(name, got, ref):
    problems = []
    got = _unfold_ibz_dipoles_for_legacy_ref(got, ref)
    # Pre-1.0 reference archives lack embedded /qp_rotations and /parallel_transport
    # subgroups; compare them strictly as soon as the reference includes them.
    legacy_skip = tuple(
        tag for tag in H5_LEGACY_OPTIONAL
        if not any(tag in k for k in ref)
    )
    for label, want in ref.items():
        if _is_uncompared(label, legacy_skip):
            continue
        if label not in got:
            problems.append(f"{name}: {label} missing")
            continue
        have = got[label]
        if have.shape != want.shape:
            problems.append(f"{name}: {label} shape {have.shape} != {want.shape}")
            continue
        if have.size and not np.all(np.isfinite(have)):
            problems.append(f"{name}: {label} has non-finite values")
            continue
        tol, relative = _tol(label)
        scale = max(1.0, float(np.max(np.abs(want)))) if (
            relative and want.size) else 1.0
        bound = tol * scale
        if label.endswith(":qp_rotations/U_mnk"):
            defect = _qp_rotation_unitarity_defect(have)
            if not np.isfinite(defect) or defect > ATOL["qp_unitarity"]:
                problems.append(
                    f"{name}: {label} unitarity defect {defect:.3e} > {ATOL['qp_unitarity']:.1e}"
                )
                continue
            prefix = label.split(":", 1)[0]
            e_in = ref.get(prefix + ":sigma_eval_rel_ev")
            e_qp_ry = ref.get(prefix + ":qp_rotations/E_qp_nk_rydberg")
            e_out = None if e_qp_ry is None else (np.asarray(e_qp_ry) * 13.605693122994)
            have = _qp_rotation_gauge_free(have, e_in, e_out)
            want = _qp_rotation_gauge_free(want, e_in, e_out)
        elif label.endswith("_kij_ev"):
            # Band-basis matrices carry the eigensolver's gauge, a phase per
            # band and a rotation inside each degenerate multiplet: compare
            # what that gauge keeps (_gauge_free).
            per_point = want.ndim == 4 and label.startswith(SC_SIGMA_H5)
            energies = ref.get(label.split(":")[0] + ":sigma_eval_rel_ev")
            have, want = (_gauge_free(m, energies) for m in (have, want))
            if per_point:
                # Sigma(omega) is compared relatively near its poles, where it reaches
                # hundreds of eV and any change of summation order moves it by meV.
                bound = np.maximum(bound, ATOL["sc_sigma_pole_rel"] * np.abs(want))
        excess = np.abs(have - want) - bound
        if want.size and np.max(excess) > 0:
            at = int(np.argmax(excess))
            problems.append(f"{name}: {label} |diff| {abs(have - want).ravel()[at]:.3e} > "
                            f"{np.broadcast_to(bound, want.shape).ravel()[at]:.1e}")
    for label in got:
        if _is_uncompared(label, legacy_skip):
            continue
        if label not in ref:
            problems.append(f"{name}: {label} not in the reference")
    return problems


def twin_problems(run, name, rule):
    """The null test: this stage's matrices against its two-component twin's.

    ``rule`` is ``(mine.h5, twin.h5, ((member, twin member), ...), zeros)``:
    each pair must agree element by element within ``ATOL["null_ev"]`` (eV;
    both runs read one WFN, so the DFT band gauge is the same and the raw
    matrices compare), and every member in ``zeros`` must be exactly zero.
    The twin's ``hartree_kij_ev`` is the scalar name of the bispinor run's
    ``hartree_scalar_kij_ev``.
    """
    if rule is None:
        return []
    mine_file, twin_file, pairs, zeros = rule
    absent = [f for f in (mine_file, twin_file) if not (run / f).is_file()]
    if absent:
        return [f"{name}: {f} was not written" for f in absent]
    mine, twin = _h5_members(run / mine_file), _h5_members(run / twin_file)
    problems = []
    for member, twin_member in pairs:
        a = mine.get(member)
        b = twin.get(twin_member, twin.get(member))
        if a is None or b is None:
            problems.append(f"{name}: {member} missing in "
                            f"{mine_file if a is None else twin_file}")
            continue
        if a.shape != b.shape:
            problems.append(f"{name}: {member} shape {a.shape} != twin {b.shape}")
            continue
        diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        # The measured margin, printed pass or fail (the record of the null test).
        print(f"hsuite {name}: {member} max|diff| vs {twin_file}:{twin_member} "
              f"= {diff:.3e} eV (bound {ATOL['null_ev']:.0e})", flush=True)
        if not np.isfinite(diff) or diff > ATOL["null_ev"]:
            problems.append(f"{name}: {member} differs from the two-component "
                            f"twin by {diff:.3e} eV > {ATOL['null_ev']:.0e}")
    for member in zeros:
        value = mine.get(member)
        if value is not None and np.any(value):
            problems.append(f"{name}: {member} is not exactly zero "
                            f"(max {float(np.max(np.abs(value))):.3e})")
    return problems


def stdout_twin_problems(run, name, twin, pattern=BSE_ROOT_ROW):
    """Two BSE stages of this run must print the same roots.

    ``bse_full_dense`` against ``bse_full``: the dense and the Davidson solve of
    one operator, within ``ATOL["bse_ev"]`` (the Davidson stops at 0.01 meV; both
    print five decimals).  Both rank-0 logs are in ``run``; a stage that was not
    run (``--only``) or printed no root fails here rather than passing on an
    empty comparison.  The measured margin is printed, pass or fail.
    """
    absent = [s for s in (name, twin) if not (run / f"{s}.rank0.log").is_file()]
    if absent:
        return [f"{name}: no rank-0 log of {s} (name it in --only)" for s in absent]
    mine, other = (_stdout_floats(run, s, pattern) for s in (name, twin))
    if mine.size == 0 or mine.shape != other.shape:
        return [f"{name}: {mine.size} roots against {other.size} of {twin}"]
    diff = float(np.max(np.abs(mine - other)))
    print(f"hsuite {name}: roots max|diff| vs {twin} = {diff:.3e} eV "
          f"(bound {ATOL['bse_ev']:.0e})", flush=True)
    if not np.isfinite(diff) or diff > ATOL["bse_ev"]:
        return [f"{name}: roots {mine.tolist()} differ from {twin}'s {other.tolist()} "
                f"by {diff:.3e} eV > {ATOL['bse_ev']:.0e}"]
    return []


def write_full_bse_eqp(run, shift_ev=FULL_BSE_SCISSOR_EV, n_occ=3):
    """``full_bse_eqp.dat``: DFT energies, bands above ``n_occ`` raised by ``shift_ev``.

    Written from ``gnppm_eqp1.dat`` (BerkeleyGW layout, ``write_bgw_eqp``: a
    ``(3f13.9, i8)`` header per k, then ``(2i8, 2f15.9)`` rows of spin, band,
    E_DFT, E_QP): the block structure and the DFT column are the GN-PPM stage's
    (the WFN's own energies), the QP column is DFT, plus the shift on the
    conduction bands.  ``n_occ`` is the input file's ``nval``.  The shift is the
    same at every k, so the star-symmetry check of the eqp reader sees none.
    """
    out = []
    lines = (run / "gnppm_eqp1.dat").read_text().splitlines()
    i = 0
    while i < len(lines) and lines[i].strip() and not lines[i].lstrip().startswith("#"):
        out.append(lines[i])
        nb = int(lines[i].split()[3])
        for row in lines[i + 1:i + 1 + nb]:
            spin, band = int(row[:8]), int(row[8:16])
            e_dft = float(row[16:31])
            out.append(f"{spin:8d}{band:8d}{e_dft:15.9f}"
                       f"{e_dft + (shift_ev if band > n_occ else 0.0):15.9f}")
        i += 1 + nb
    (run / FULL_BSE_EQP).write_text("\n".join(out) + "\n")


def ensure_auto_refine_deck(run):
    """Ensure ``gnppm.in`` exists for ``kmeans_auto_refine`` (even under ``--only``)."""
    if not (run / "gnppm.in").is_file():
        cfile = "interp_points.dat" if (run / "interp_points.dat").is_file() else "centroids_frac_6.txt"
        (run / "gnppm.in").write_text(GNPPM_DECK.format(centroids=cfile))


def auto_refine_centroid_problems(run, name, suffix):
    """Verify the ``kmeans_auto_refine`` output file, fine lattice, descent, and symmetry closure.

    Self-verifying check (no stored ``reference/<name>.npz`` needed): checks that
    ``interp_points<suffix>.out`` (or legacy ``kmeans<suffix>.out``) and
    ``interp_points<suffix>.dat`` (or legacy ``centroids_frac_*<suffix>.txt``) were
    written, that ``file_io.centroids.read_centroid_table`` reads exact rational
    rows on a fine invariant lattice strictly finer than the WFN FFT box, that
    the header's ``refine: coulomb J <j0> -> <j1>`` strictly decreased, and that
    the refined set is closed under the WFN's spatial symmetry operations.
    """
    from file_io.centroids import read_centroid_table
    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure
    from wfn_loader import WfnLoader

    problems = []
    report = run / f"interp_points{suffix}.out"
    if not report.is_file():
        legacy_report = run / f"kmeans{suffix}.out"
        if legacy_report.is_file():
            report = legacy_report
    if not report.is_file():
        problems.append(f"{name}: missing report {report.name}")
    else:
        rep_text = report.read_text(errors="replace")
        if "coulomb (auto)" not in rep_text:
            problems.append(f"{name}: {report.name} lacks 'coulomb (auto)'")
        if "auto:" not in rep_text:
            problems.append(f"{name}: {report.name} lacks auto count rule line")

    canonical = run / f"interp_points{suffix}.dat"
    found = [canonical] if canonical.is_file() else sorted(run.glob(f"centroids_frac_*{suffix}.txt"))
    if len(found) != 1:
        return problems + [f"{name}: expected interp_points{suffix}.dat, found {[p.name for p in found]}"]
    cpath = found[0]
    wfn = WfnLoader(str(run / "WFN.h5"))
    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    try:
        frac, rows, lattice, n_rmu = read_centroid_table(str(cpath), fft_grid)
    except Exception as exc:
        return problems + [f"{name}: failed to parse {cpath.name}: {exc}"]
    if n_rmu < 16 or frac.shape != (n_rmu, 3) or not np.isfinite(frac).all():
        problems.append(f"{name}: invalid centroid table shape={frac.shape} (n_rmu={n_rmu})")
    if tuple(lattice) == fft_grid or any(
        int(m) <= int(b) or int(m) % int(b) != 0 for m, b in zip(lattice, fft_grid)
    ):
        problems.append(f"{name}: expected refined fine lattice multiple of {fft_grid}, got {lattice}")

    header_lines = []
    for line in cpath.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if not s.startswith("#"):
            break
        header_lines.append(s)
    header_text = "\n".join(header_lines)
    m = re.search(r"refine:\s*coulomb\s+J\s+([0-9.eE+-]+)\s*->\s*([0-9.eE+-]+)", header_text)
    if not m:
        problems.append(f"{name}: {cpath.name} header lacks 'refine: coulomb J <j0> -> <j1>'")
    else:
        j0, j1 = float(m.group(1)), float(m.group(2))
        if not (np.isfinite(j0) and np.isfinite(j1) and 0.0 <= j1 < j0):
            problems.append(f"{name}: expected strict J descent (0 <= j1 < j0), got {j0:.4e} -> {j1:.4e}")

    sym = wfn.symmetry()
    n_tran = int(np.asarray(sym.sym_matrices).shape[0])
    verdict = verify_centroid_orbit_closure(
        rows / np.asarray(lattice, dtype=np.float64),
        np.asarray(sym.sym_matrices)[:n_tran],
        tnp=np.asarray(sym.translations)[:n_tran],
        tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(lattice))),
    )
    if not verdict.closed:
        problems.append(
            f"{name}: refined set not closed under WFN's {n_tran} ops "
            f"(worst residual {verdict.worst_residual:.3g})"
        )
    return problems


# Files the lead writes before a stage, from earlier stages' outputs.
_PREPARE = {
    **{name: write_full_bse_eqp
       for name in ("bse_full", "bse_full_dense", "exciton_bands_full")},
    "kmeans_auto_refine": ensure_auto_refine_deck,
}


def reference_missing_line(name, *, written):
    """One line for a stage with no stored reference (``reference/<name>.npz``).

    ``written``: ``--regenerate missing`` wrote it from this run, which is not
    a verdict; the file is committed only after a numeric review.  Otherwise
    the stage fails with this line.
    """
    if written:
        return (f"hsuite {name}: reference missing; written to reference/{name}.npz "
                "from this run (not a verdict: commit it after a numeric review)")
    return f"{name}: reference missing (run --regenerate missing, then review and commit it)"


def _save(name, got):
    np.savez(REFERENCE / f"{name}.npz", **{k.replace("/", "|"): v
                                           for k, v in got.items()})


# Compatibility mapping from pre-1.0 split kin_ion/dipole .npz archives to
# unified 1.0 onebody.h5 datasets until `--regenerate all` refreshes reference/.
_LEGACY_ONEBODY_REFS = {
    "onebody": ("onebody.h5", (("kin_ion", "kin_ion"), ("dipole", "dipole"))),
    "onebody_bisp": ("onebody_bisp.h5", (("kin_ion_bisp", "kin_ion"), ("dipole_bisp", "dipole"))),
    "na_onebody": ("onebody.h5", (("na_dipole", "dipole"),)),
}


def _load_npz(path: Path) -> dict:
    with np.load(path) as ref:
        out = {}
        for k in ref.files:
            label = k.replace("|", "/")
            if label.startswith("tmp/mpa/"):
                label = "tmp/screening/" + label[len("tmp/mpa/"):]
            out[label] = ref[k]
        return out


def _load(name):
    path = REFERENCE / f"{name}.npz"
    if path.is_file():
        return _load_npz(path)
    legacy = _LEGACY_ONEBODY_REFS.get(name)
    if legacy is None:
        return None
    target_h5, parts = legacy
    out = {}
    for ref_stage, group in parts:
        part_path = REFERENCE / f"{ref_stage}.npz"
        if not part_path.is_file():
            return None
        for label, arr in _load_npz(part_path).items():
            sub = label.split(":", 1)[1] if ":" in label else label
            if sub == "lorrax_io_committed":
                out[f"{target_h5}:lorrax_io_committed"] = arr
            else:
                out[f"{target_h5}:{group}/{sub}"] = arr
    return out


def run_chain(out, *, regenerate=False, cache_dir=None, timeout=600,
              only=None):
    """Run every stage on every rank; return (walls, problems) on all ranks."""
    if only is not None:
        unknown = set(only) - {name for name, _module, _argv in STAGES}
        if unknown:
            raise ValueError(f"unknown hsuite stages: {', '.join(sorted(unknown))}; "
                             "Na kin_ion is a fixed fixture input, not a stage")
    out = Path(out).resolve()
    run = out / "run"
    lead = rank_session._resolve_proc_id() == 0
    cache_dir = Path(cache_dir) if cache_dir else None
    setup_error = None
    if lead:
        try:
            stage_fixture(run)
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            setup_error = repr(exc)
    setup_error = rank_session.exchange(setup_error)[0]
    if setup_error is not None:
        raise RuntimeError(f"hsuite fixture setup failed: {setup_error}")
    # Host-side, before any device work: where every rank runs, and the
    # coordinator, so a later hang or node fault can be placed from the log.
    placements = rank_session.exchange(watchdog.placement())
    if lead:
        print(watchdog.rank_map_line(rank_session._resolve_proc_count(), _coordinator(),
                                     placements), flush=True)
    env = _env(cache_dir)
    walls, problems, ranks, census, regenerated = {}, [], {}, {}, []
    t_all = time.monotonic()
    for name, module, argv in STAGES:
        if name not in only if only else name in OPT_IN:
            continue
        where = run / _STAGE_DIR.get(name, "")
        if (name != "kmeans" and _STAGE_DIR.get(name) is None
                and not (run / "gnppm.in").is_file() and lead):
            write_decks(run)
        if lead:
            for rel in _CLEAR_BEFORE.get(name, ()):
                shutil.rmtree(run / rel, ignore_errors=True)
            if name in _PREPARE:
                _PREPARE[name](where)
        rank_session.exchange(name)
        records, walls[name] = run_stage(where, name, module, argv, env, timeout)
        ranks[name] = [{k: rec[k] for k in ("rank", "rc", "hits", "gates")}
                       for rec in records]
        census[name] = next((rec["compile"] for rec in records if rec["rank"] == 0), {})
        if name in OPT_IN:
            for rec in records:      # its expected end: same on every rank
                if _UNCONVERGED in rec["hits"]:
                    rec["rc"], rec["hits"] = 0, [h for h in rec["hits"] if h not in (
                        _UNCONVERGED, "Traceback (most recent call last)", "[EXC] ")]
        # One verdict for every rank (every rank holds the same records): a
        # rank that walks on alone hangs.
        failed = stage_verdict(name, records)
        if failed:
            problems += failed
            break
        if not lead:
            continue
        if name in OPT_IN:
            problems += steady_compile_problems(where, name)
            continue
        rule = CHECKS.get(name, {})
        problems += missing_lines(where, name)
        if "stdout_twin" in rule:
            problems += stdout_twin_problems(where, name, rule["stdout_twin"])
        if "auto_refine_centroid" in rule:
            # Self-verified production centroid default stage (no stored .npz reference).
            problems += auto_refine_centroid_problems(where, name, rule["auto_refine_centroid"])
            continue
        if "twin" in rule:
            # Judged against another stage of this run, not a reference.
            problems += twin_problems(where, name, rule["twin"])
            continue
        if name == "kmeans":
            canonical = where / "interp_points.dat"
            found = [canonical] if canonical.is_file() else list(where.glob("centroids_frac_*.txt"))
            pts = np.loadtxt(found[0]) if len(found) == 1 else np.zeros((0, 3))
            if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
                problems.append("kmeans: centroid file malformed")
            got = {"centroids": pts}
        else:
            got = captured(where, name, rule)
        missing = _load(name) is None
        if regenerate == "all" or (regenerate == "missing" and missing):
            REFERENCE.mkdir(exist_ok=True)
            _save(name, got)
            if missing:
                print(reference_missing_line(name, written=True), flush=True)
                regenerated.append(name)
            continue
        ref = _load(name)
        if ref is None:
            problems.append(reference_missing_line(name, written=False))
            continue
        if name == "kmeans":
            # The centroid set is compared as a set: row order is not a
            # contract, and every later stage checks what it feeds.
            a = np.round(np.sort(got["centroids"], axis=0), 6)
            b = np.round(np.sort(ref["centroids"], axis=0), 6)
            if a.shape != b.shape or np.max(np.abs(a - b)) > 1e-5:
                problems.append("kmeans: centroid set differs from reference")
            continue
        problems += compare(name, got, ref)
    walls["total"] = time.monotonic() - t_all
    summary = {"walls_s": walls, "problems": problems, "regenerate": regenerate,
               "ranks": rank_session._resolve_proc_count(),
               "stage_count": len(ranks), "rank_records": ranks, "compile_s": census,
               "references_written_missing": regenerated,
               "cache_dir": _cache_dir()}
    if LONE_FAILURE:
        # The others are blocked in a collective: no final join.
        rank = rank_session._resolve_proc_id()
        (out / f"summary.rank{rank}.json").write_text(json.dumps(summary, indent=1))
        return walls, problems
    if lead:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        if regenerate:
            (REFERENCE / "walls.json").write_text(json.dumps(walls, indent=1))
    return walls, rank_session.exchange(problems)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="new directory for the run")
    parser.add_argument("--regenerate", nargs="?", const="all", default=None,
                        choices=("all", "missing"),
                        help="rewrite reference/ from this run (all), or write "
                             "only the stages that have none (missing)")
    parser.add_argument("--cache-dir", default=None,
                        help="compile cache (default: <out>/jax-cache, cold)")
    parser.add_argument("--only", nargs="*", default=None,
                        choices=[name for name, _module, _argv in STAGES])
    args = parser.parse_args(argv)
    walls, problems = run_chain(args.out, regenerate=args.regenerate,
                                cache_dir=args.cache_dir or Path(args.out) / "jax-cache",
                                only=args.only)
    if rank_session._resolve_proc_id() != 0 and not LONE_FAILURE:
        return 0 if not problems else 1
    for name, wall in walls.items():
        print(f"hsuite {name:16s} {wall:7.1f} s")
    for line in problems:
        print(f"hsuite FAIL {line}")
    print("hsuite PASS" if not problems else "hsuite FAILED")
    return 0 if not problems else 1


def _cli():
    rc = main()
    if LONE_FAILURE:
        # Peers are blocked in a collective: a normal exit would wait on them.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc or 1)
    return rc


if __name__ == "__main__":
    raise SystemExit(_cli())
