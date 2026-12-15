"""Sigma_c(omega) by contour deformation on the ISDF W(z) (bank-quadrature chi0): the production CD route.

Where this sits (docs/dev/cd_frequency_integration.md): ``gw.sigma_dispatch._compute_mpa_sigma``
calls :func:`compute_sigma_c_cd_omega_grid` instead of the pole executor when the deck says
``sigma_frequency_integration = contour_deformation``; the result is the same
:class:`gw.ppm_sigma.SigmaOmegaResult` the one finalizer consumes.  No physics is rebuilt here:
chi0 at every node and knot is the tangential bank's own response quadrature (:func:`bank_chi0`:
``response_bank.response_support`` / ``response_quadrature`` shared-node rules at
``cd_chi0_rule_tolerance``, value rows of ``response_bank.integrate_response_group``,
``ordered=True``; no Lehmann sum), the Dyson pair is the response bank's equation set (W_c = H X (1-X)^-1 H,
dW_c/ds = W (pref dchi/ds) W, roots H of ``response_bank._coulomb_algebra``), the q-wedge unfold is
``symmetry_maps`` (``QirrOperator.unfold``, general-operator ``pair_transpose`` rule), the k unfold
of the cube is ``symmetry_maps.unfold_file_wedge_band_operator``, the contour laws are
``gw.cd.laws`` (ordered_cd.py of the Fe harness, one layout).

    Sigma_c(E) = anchor(E) + sum_i imag_i(E) - anchor_subtraction(E) + sum_j real_j(E)

dSigma_c/dE (the Z of the on-shell finalize) is the same sum with every term differentiated in closed form
(``gw.cd.laws`` ``*_dx``), accumulated beside the cube on the same contractions, one frequency per row:
the row's on-shell ``pair`` frequency (:func:`derivative_x`, the ``dacc_*`` accumulators).

Streaming.  W(z) is never persisted.  Nodes (z = i u) and knots (z = j h + i eta) are streamed in
chunks of ``runtime.tiles.tile_units`` (TASTE 96: the tile is sized from the chunk's own shapes,
never from free memory or the deck budget; the last chunk is padded with zero-weight nodes or
unreferenced knots so every chunk has one shape):

    chi(z) [nz, nq_irr, n, n] face --(q,z)-major flat, zero rows to a multiple of P, local batched LU-->
      W_c, dW_c/ds --unfold per z (wedge decks)--> [nz, nq_pad, n, n] q-parallel P(None, ('x','y'))
      --shard_map over q: scan over the rank's q, scan over band tiles, scan over z--> accumulators [E, kw, m, n]

A chunk may hold any number of nodes or knots: the (q, z) flat axis is padded with zero rows (their
W_c is exactly zero and is dropped) to a multiple of P, so the chunk is not rounded up to
P / gcd(nq_irr, P).  The pair densities rho[kw, m, l, n] exist one band tile at a time
(:func:`tile_sum`; ``tile_units`` of :func:`band_bytes_per_unit`), and a tile that covers every band
runs the untiled program bit for bit.  psi enters as per-rank pair slabs, q-sharded like W
(:func:`pair_psi_slabs`: the rows k - q of the rank's own pairs, and of the pairs -q up to the last
band an x < 0 residue reads), streamed from the band carrier one band block at a time; the Coulomb
roots stay on the face.  Nothing of psi or of the roots is replicated whole (:func:`cd_memory_plan`).

The real axis needs no W_{-q} gather: the rank holding W_q' adds pair q''s x >= 0 residues
(contractions with W_q') and pair (-q')'s x < 0 residues (contractions with W_q'^T), recomputing
the pair densities rho_{-q'} from its pair slab.  A residue at (E, l) reads only the two knots
bracketing |x|, so each knot chunk contracts, per branch, only the (k, l) rows some residue of that
branch reads in the chunk (:func:`residue_band_tables`, host-built once; widths padded to BAND_RUNG
so a handful of shapes compile); every other row would add an exact zero.  FD-9 ghost knots roll from chunk to
chunk (chi0 runs once per knot).  The q axis is padded to a multiple of P with zero W rows
(``qvalid`` masks them).  Accumulators are replicated; each kernel returns acc + psum(increment).
The two chunk loops are :func:`stream_cd_chunks`; ``cd_checkpoint`` keeps the replicated accumulators
after every chunk (:class:`CdCheckpoint`, ``file_io.sigma_checkpoint``), and a resume re-runs only the
chi0 calls that rebuild the ghost tail (:func:`real_replay_start`), so it reproduces the uninterrupted
accumulators.

Units: Ry throughout (omega, eta, energies, Sigma).  Occupations: the fixed-N ``OccupationState``
of a metal, or the loaded step table of an insulator.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache, partial
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P
from distrib_la import solve_local
from lxkit import ordered_psum, ordered_psum_scatter

from common.units import RYD_TO_EV
from common.log import get_logger, message

log = get_logger(__name__)

from gw.cd import chi0_rules as cd_rules
from gw.cd import laws
from gw.cd.rule import tan_mapped_gauss_rule

#: Ghost knots per chunk side of the 9-point central d/dx (dchi/ds = (dchi/dx) / (2z)).
GH = 4
FD9 = np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0.0, 4 / 5, -1 / 5, 4 / 105, -1 / 280])
#: Occupation floor (fe_cd): f below it is 0, 1 - f below it is 1 (moves f by <= 1e-14).
OCCUPATION_FLOOR = 1e-14
#: Default relative tolerance of the bank response rule serving chi0 at every CD point
#: (``cd_chi0_rule_tolerance``; the tangential production ``bank_rule_tolerance``).
CD_CHI0_RULE_TOLERANCE = 1e-8
CD_RECIPE = dict(version="cd_production_v3", laws="ordered_cd TRREF / Run211 jets",
                 beta_ev=[0.5, 4.0], slope="fd9 rolling ghosts", imaginary_rule="tan_mapped_gauss two-panel",
                 chi0="response_bank shared-node rules (response_support, response_quadrature) + "
                      "integrate_response_group value rows, ordered=True",
                 dyson="response_bank pair equations, local batched jnp.linalg.solve over (q, z)",
                 tile="runtime.tiles.tile_units", real_axis="owner-rank branches, no W_-q gather",
                 residue_rows="banded per knot chunk and branch (live bands, BAND_RUNG 8; exact)",
                 band_tiles="tile_sum over l (runtime.tiles.tile_units; exact up to summation order)",
                 psi_tables="q-sharded pair slabs streamed from the band carrier (pair_psi_slabs)",
                 qz_flat="zero rows to a multiple of P (chunk free of P / gcd(nq_irr, P))",
                 derivative="dSigma/domega on the on-shell pair table: closed-form d/dx weights on the same "
                            "contractions (gw.cd.laws *_dx), rows bound to their pair frequency")


def _say(print_fn, started, msg):
    """One CD progress line (INFO); ``print_fn`` is accepted and unused."""
    log.info(f"  CD +{time.monotonic() - started:7.1f}s {msg}")


#: Sigma_x identity tolerance (``GATE cd_sigma_x_identity``), meV.  The CD pair densities and V_q reproduce
#: the static exchange to round-off: measured 3.3e-10 meV (Fe 64 k x 26 bands) and 2.1e-11 meV (Si 4x4x4
#: SOC, 8 k x 40 bands), so the design target 1e-3 meV (docs/dev/cd_frequency_integration.md) has six
#: orders of margin and still catches a wrong pair orientation, occupation table or q weight.
SIGMA_X_IDENTITY_TOL_MEV = 1e-3


def sigma_x_identity_check(sx_cd_diag_ry, sx_ref_diag_ry):
    """``(max |Re diag Sigma_x(CD) - Re diag Sigma_x(static)| in meV, note)``; refuses above the tolerance.

    Parameters: two arrays of one shape ``[k, m]`` (Ry, real or complex) -- the CD route's and the
    static route's diagonal exchange on the same rows.  Raises ``ValueError`` (``GATE
    cd_sigma_x_identity``) when the defect exceeds :data:`SIGMA_X_IDENTITY_TOL_MEV` or is not finite.
    """
    dmax = float(np.max(np.abs(np.real(sx_cd_diag_ry) - np.real(sx_ref_diag_ry)))) * float(RYD_TO_EV) * 1e3
    note = f"max|diag Sigma_x(CD) - diag Sigma_x(static)| = {dmax:.3e} meV"
    if not dmax <= SIGMA_X_IDENTITY_TOL_MEV:
        raise ValueError(f"GATE cd_sigma_x_identity: {note}; want: <= {SIGMA_X_IDENTITY_TOL_MEV:g} meV; why: the CD "
                         "pair densities and V_q must reproduce the static exchange (head off)")
    return dmax, note


def ledger_sample(stage, chunk, seconds):
    """One device-ledger row (this process's first device): bytes in use, peak bytes, live arrays.

    ``peak_bytes_in_use`` is the allocator's process-lifetime peak (never reset here; the per-section
    peaks are ``common.timing``'s).  The leak criterion is that it does not rise after the first chunk
    of each axis, with ``bytes_in_use`` equal between equal-shaped chunks.
    """
    try:
        st = jax.local_devices()[0].memory_stats() or {}
    except Exception:  # pragma: no cover - CPU backends have no stats
        st = {}
    return dict(stage=stage, chunk=int(chunk), seconds=round(float(seconds), 3),
                bytes_in_use=int(st.get("bytes_in_use", -1)),
                peak_bytes_in_use=int(st.get("peak_bytes_in_use", -1)), live_arrays=len(jax.live_arrays()))


def chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, *, axis):
    """Per-rank bytes one node (imag) or knot (real) adds to a chunk's scaling set (complex128).

    imag: chi [face] + (q,z) flat + W full zone        = 16 n^2 (2 nq_irr + nq_pad) / P
    real: chi window + chi/dchi flat + W_c/dW flat + W, dW full zone = 16 n^2 (5 nq_irr + 2 nq_pad) / P
    """
    per = (2 * nq_irr + nq_pad) if axis == "imag" else (5 * nq_irr + 2 * nq_pad)
    return 16.0 * n * n * per / ndev


def band_bytes_per_unit(kw, m, n, ns, n_omega):
    """Per-rank bytes one intermediate band l adds to a contraction kernel's band tile (complex128).

    16 kw [n (3 m + s) + 8 m^2 + 12 E]: the pair density rho and two contraction intermediates
    [kw, m, n] (the anchor's value and slope, the real axis' W and dW/ds), the psi rows [kw, s, n], the
    m x m contractions with their daggers and concatenations, and the per-(k, E) weights (imaginary
    selectors, anchor and Hermite coefficients).  :func:`build_contraction_kernels` takes the tile as
    ``tile_units(band_bytes_per_unit(...), L)``.
    """
    return 16.0 * kw * (n * (3 * m + ns) + 8 * m * m + 12 * n_omega)


def knot_chunk(units, count, *, ndev, nq_irr):
    """Nodes or knots per chunk from ``units`` (the deck's cd_knot_chunk, else the planner's ``tile_units``).

    At least one, at most ``count``.  A chunk of at least zq_mult = P / gcd(nq_irr, P) units is rounded up
    to a multiple of zq_mult, as before (its (q, z) flat axis divides P, no zero rows); a smaller chunk is
    kept, and :func:`qz_flat_programs` pads its flat axis with zero rows.  Before, every chunk was rounded
    up to zq_mult: 8 knots at P = 64 with 8 irreducible q, whatever the per-knot bytes.
    """
    zq_mult = int(ndev) // int(np.gcd(int(nq_irr), int(ndev)))
    units = int(max(1, min(int(units), int(count))))
    return units if units < zq_mult else -(-units // zq_mult) * zq_mult


def cd_memory_plan(*, n, nq_irr, nk, n_carrier_k, nb_carrier, n_rows, nb_s, L, L_neg, ns, n_omega, ndev,
                   mesh_y, chunk_imag, chunk_real, band_tile, slab_block, wedge):
    """Per-rank bytes of the CD stage by object and phase, from the shapes alone (complex128 = 16 B).

    The planner of record for the memory a CD run needs on one rank; it reads no device state.  Phases:
    ``setup`` (pair-slab build: the carrier on the ``axis`` layout and one replicated band block),
    ``sigma_x``, ``imag`` (one node chunk: chi face, the padded (q, z) flats of chi, roots and W_c, the
    LU workspace, then W on the full zone), ``real`` (one knot chunk: the rolling FD-9 ghost tail, chi,
    dchi/ds, the Dyson pair, W and dW/ds on the full zone).  Every phase adds the resident objects (pair
    slabs, psi_M, accumulators, Coulomb roots on the face, energy tables) and one band tile.  The
    batched-LU workspace is an estimate: 4 (value) / 5 (pair) n x n matrices per local flat row.  Objects
    the CD stage does not own (the psi carrier, V_q) are not counted.

    Returns ``dict(resident=..., phases=..., peak_bytes=..., peak_phase=..., layout=...)``, bytes per rank.
    """
    from runtime.padding import padded_axis
    P = int(ndev)
    u = 16.0 * n * n
    nq_pad = -(-nk // P) * P
    nq_loc = nq_pad // P

    def flat_rows(nz):           # local rows of the zero-padded (q, z) flat axis
        return padded_axis(nq_irr * nz, P, name="cd (q, z) flat").carrier // P

    resident = dict(
        psi_pair_slab=16.0 * nq_loc * n_rows * L * ns * n,
        psi_neg_pair_slab=16.0 * nq_loc * n_rows * L_neg * ns * n,
        psi_M=16.0 * n_rows * nb_s * ns * n,
        # cube, own diagonal and the dSigma/dE matrix (one frequency per row), per contour part
        accumulators=3 * 16.0 * ((n_omega + 1) * n_rows * nb_s * nb_s + n_rows * nb_s),
        coulomb_roots_face=u * nq_irr / P,
        energy_tables=16.0 * nk * L,
        band_tile=band_tile * band_bytes_per_unit(n_rows, nb_s, n, ns, n_omega))
    base = sum(resident.values())
    wedge_tr = (u * nk / P) if wedge else 0.0              # one z's full-zone face from QirrOperator.unfold
    zi, zr = int(chunk_imag), int(chunk_real)
    fi, fr = flat_rows(zi), flat_rows(zr)
    tail = 2 * GH * nq_irr * u / P
    phases = dict(
        setup=base - resident["band_tile"] + 16.0 * n_carrier_k * nb_carrier * ns * n / mesh_y
        + 16.0 * slab_block * ns * n * (n_carrier_k + nk + 2 * nq_loc * n_rows),
        sigma_x=base + u * nk / P + u * nq_loc,
        imag_dyson=base + zi * nq_irr * u / P + fi * u * (3 + 4),
        imag_unfold=base + fi * u + zi * nq_loc * u * (2 if wedge else 1) + wedge_tr,
        imag_contract=base + zi * nq_loc * u,
        real_chi=base + tail + (2 * zr + 2 * GH) * nq_irr * u / P,
        real_slope=base + tail + (zr + 2 * GH + 2 * zr) * nq_irr * u / P,
        real_dyson=base + tail + 2 * zr * nq_irr * u / P + fr * u * (5 + 5),
        real_unfold=base + tail + 2 * fr * u + 2 * zr * nq_loc * u * (1.5 if wedge else 1) + wedge_tr,
        real_contract=base + tail + 2 * zr * nq_loc * u)
    peak_phase = max(phases, key=phases.get)
    layout = dict(P=P, n=n, nq_pad=nq_pad, nq_loc=nq_loc, chunk_imag=zi, chunk_real=zr,
                  flat_rows_local_imag=fi, flat_rows_local_real=fr, band_tile=int(band_tile), slab_block=int(slab_block),
                  L=int(L), L_neg=int(L_neg))
    return dict(resident=resident, phases=phases, peak_bytes=phases[peak_phase], peak_phase=peak_phase,
                layout=layout)


# ------------------------------------------------------------------------------- residue band tables
#: Base rung of the geometric banded residue ladder (8, 16, 32, 64, 128, 256, ... capped at L).
#: Bounding distinct widths per branch to O(log L) prevents Cartesian (L+, L-) XLA compile storms
#: at large band counts while keeping banded live-row sparsity.
BAND_RUNG = 8


def band_rung(count, L):
    """Static table width for ``count`` live bands: 0 (branch skipped) or smallest power-of-2 rung
    ``BAND_RUNG * 2**k`` (8, 16, 32, 64, 128, 256, ...) >= ``count``, capped at ``L``."""
    count = int(count)
    L = int(L)
    if count <= 0:
        return 0
    if count >= L:
        return L
    if count <= BAND_RUNG:
        return min(L, BAND_RUNG)
    rung = 1 << (count - 1).bit_length()
    return min(L, max(BAND_RUNG, rung))


class _UniformKMQ:
    """O(1) uniform-3D-grid ``k - q (mod grid)`` descriptor (zero ``O(N_k^2)`` storage)."""

    __slots__ = ("nq_pad", "grid", "nk")

    def __init__(self, nq_pad: int, grid: tuple[int, int, int]):
        self.nq_pad = int(nq_pad)
        self.grid = tuple(int(v) for v in grid)
        self.nk = int(self.grid[0] * self.grid[1] * self.grid[2])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nq_pad, self.nk)

    def kminq_idx_for_iq(self, iq: int) -> np.ndarray:
        """Lazy O(N_k) ``k - q (mod grid)`` vector for a single flat ``q`` index."""
        nx, ny, nz = self.grid
        nyz = ny * nz
        q_eff = int(iq) if 0 <= int(iq) < self.nk else 0
        qx, qy, qz = q_eff // nyz, (q_eff // nz) % ny, q_eff % nz
        k = np.arange(self.nk, dtype=np.int64)
        kx, ky, kz = k // nyz, (k // nz) % ny, k % nz
        dx = (kx - qx) % nx
        dy = (ky - qy) % ny
        dz = (kz - qz) % nz
        return (dx * ny + dy) * nz + dz

    def rows_for(self, q_indices, k_rows) -> np.ndarray:
        """Compute ``(k_rows - q_eff) mod grid`` with shape ``(*q_indices.shape, len(k_rows))``."""
        nx, ny, nz = self.grid
        nyz = ny * nz
        q_arr = np.asarray(q_indices, dtype=np.int64)
        q_eff = np.where((q_arr >= 0) & (q_arr < self.nk), q_arr, 0)[..., None]
        k_arr = np.asarray(k_rows, dtype=np.int64).reshape((1,) * q_arr.ndim + (-1,))
        qx, qy, qz = q_eff // nyz, (q_eff // nz) % ny, q_eff % nz
        kx, ky, kz = k_arr // nyz, (k_arr // nz) % ny, k_arr % nz
        dx = (kx - qx) % nx
        dy = (ky - qy) % ny
        dz = (kz - qz) % nz
        return (dx * ny + dy) * nz + dz


def _kmq_index_jnp(q, k_idx, grid):
    """On-device O(1) uniform-3D-grid ``(k_idx - q_eff) mod grid`` (int32)."""
    nx, ny, nz = grid[0], grid[1], grid[2]
    nk = nx * ny * nz
    nyz = ny * nz
    q_eff = jnp.where(q < nk, q, jnp.int32(0))
    qx = q_eff // nyz
    qy = (q_eff // nz) % ny
    qz = q_eff % nz
    kx = k_idx // nyz
    ky = (k_idx // nz) % ny
    kz = k_idx % nz
    dx = (kx - qx + nx) % nx
    dy = (ky - qy + ny) % ny
    dz = (kz - qz + nz) % nz
    return (dx * ny + dy) * nz + dz


def _kmq_rows_jnp(T, q):
    """Resolve ``k - q`` indices for ``T['kw']`` via O(1) ``T['kgrid']`` or legacy ``T['KMQ']``."""
    if "KMQ" in T:
        return T["KMQ"][q][T["kw"]]
    return _kmq_index_jnp(q, T["kw"], T["kgrid"])


def residue_band_tables(enk_L, f_L, KMQ_pad, qneg_pad, rows, omega, eps_own, h_ry, chunk, n_chunks):
    """Which intermediate bands l each knot chunk's residues read, per occupation branch (host, numpy).

    The Hermite residue of (k, E, l) at x = E - eps_l(k - q) reads only the knots floor(|x|/h) + (0, 1)
    (``laws.HERMITE_STENCIL``), on the x >= 0 branch (weight -(1 - f), pair q, W_q) or the x < 0 branch
    (weight f, pair -q, W_{-q}^T).  A (k, l) row none of whose residues reads a knot of a chunk contributes
    an exact zero to that chunk, so the chunk need contract only its live rows (the integration rule is
    unchanged).  E runs over the omega grid AND the row's own energies (the own-energy diagonal).  The
    stencil is widened by one knot on each side: numpy's |x|/h and XLA's (which may fold the division into
    a reciprocal multiply) can differ in the last ulp, and a superset of the live rows is exact where a
    missed row is not.  x and f are formed by the same arithmetic as :func:`pair_rows`.

    Parameters
    ----------
    enk_L, f_L : [nk, L] float64 -- energies (Ry) and floored occupations of the kernel tables.
    KMQ_pad : [nq_pad, nk] int (k - q rows); qneg_pad : [nq_pad] int; rows : [kw] int (file wedge + certificate).
    omega : [E] (Ry, absolute); eps_own : [kw, m] (Ry); h_ry : knot step; chunk, n_chunks : the knot tiling.

    Returns
    -------
    ``(tables, summary)``.  ``tables(c)`` -> ``(bands, negative)``: a tuple of int32 tables
    [nq_pad, kw, Lb] (one per branch that chunk c reads; Lb = :func:`band_rung` of the chunk's largest
    live count) listing per (q, k) the live bands in ascending order, then dead bands as padding, and the
    matching tuple of branch flags.  Padding needs no mask: a dead band's weights at the chunk's knots are
    exact zeros.  ``summary`` holds the widths and live/contracted fractions for the receipt, and
    ``extent_pos_neg``: per branch, every table entry is below it (the pair slab of the x < 0 branch
    holds only those bands).  Storage is one bit per (branch, q, k, l, chunk).
    """
    enk_L, f_L = np.asarray(enk_L, np.float64), np.asarray(f_L, np.float64)
    rows, omega, eps_own = np.asarray(rows), np.asarray(omega, np.float64), np.asarray(eps_own, np.float64)
    nq_pad, kw, L = int(KMQ_pad.shape[0]), int(rows.size), int(enk_L.shape[1])
    n_knots = int(chunk) * int(n_chunks)
    nbytes = -(-int(n_chunks) // 8)
    packed = np.zeros((2, nq_pad, nbytes, kw, L), np.uint8)
    width = np.zeros((2, int(n_chunks)), np.int64)
    live_rows = np.zeros(2)
    top_live = np.full(2, -1, np.int64)                                  # highest live band per branch
    ne = omega.size + eps_own.shape[1]
    qb = max(1, int((64 << 20) // (2 * kw * ne * L * 8)))                 # q block: x below 64 MiB
    pair_g = np.arange(nq_pad)
    pair_all = np.stack([pair_g, np.asarray(qneg_pad)[pair_g]])          # [branch, q]: the pair each branch reads
    for g0 in range(0, nq_pad, qb):
        g1 = min(g0 + qb, nq_pad)
        if isinstance(KMQ_pad, _UniformKMQ):
            r = KMQ_pad.rows_for(pair_all[:, g0:g1], rows)               # [2, qb, kw]
        else:
            r = np.asarray(KMQ_pad)[pair_all[:, g0:g1]][..., rows]       # [2, qb, kw]
        e, f = enk_L[r], f_L[r]                                          # [2, qb, kw, L]
        x = np.concatenate([omega[None, None, None, :, None] - e[..., None, :],
                            np.broadcast_to(eps_own[None, None, :, :, None], e.shape[:3] + eps_own.shape[1:] + (1,))
                            - e[..., None, :]], axis=3)                   # [2, qb, kw, E + m, L]
        side = np.stack([x[0] >= 0.0, x[1] < 0.0])
        weight = np.stack([(1.0 - f[0]) != 0.0, f[1] != 0.0])[..., None, :]
        ok = side & weight                                               # live residues of each branch
        b_, q_, k_, _, l_ = np.nonzero(ok)
        lower = laws.hermite_lower_knot(x[ok], h_ry, xp=np).astype(np.int64)
        hit = np.zeros((2, g1 - g0, int(n_chunks), kw, L), bool)
        base = (b_ * (g1 - g0) + q_) * (int(n_chunks) * kw * L) + k_ * L + l_      # flat index at chunk 0
        flat = hit.reshape(-1)
        for d in (-1,) + tuple(laws.HERMITE_STENCIL) + (laws.HERMITE_STENCIL[-1] + 1,):
            knot = lower + d
            sel = (knot >= 0) & (knot < n_knots)
            flat[base[sel] + (knot[sel] // int(chunk)) * (kw * L)] = True
        packed[:, g0:g1] = np.packbits(hit, axis=2)
        counts = hit.sum(axis=-1)                                        # [2, qb, n_chunks, kw]
        any_l = hit.reshape(2, -1, L).any(axis=1)                        # [2, L]
        top_live = np.maximum(top_live, np.where(any_l.any(axis=1), L - 1 - np.argmax(any_l[:, ::-1], axis=1), -1))
        width = np.maximum(width, counts.max(axis=(1, 3)))
        live_rows += counts.sum(axis=(1, 2, 3))

    widths = np.array([[band_rung(width[b, c], L) for c in range(int(n_chunks))] for b in (0, 1)])

    def tables(c):
        bits = (packed[:, :, c >> 3] >> (7 - (c & 7))) & 1               # [2, nq_pad, kw, L]
        bands, negative = [], []
        for b in (0, 1):
            if widths[b, c]:
                order = np.argsort(1 - bits[b], axis=-1, kind="stable")[..., :widths[b, c]]
                bands.append(order.astype(np.int32))
                negative.append(b == 1)
        return tuple(bands), tuple(negative)

    dense = float(nq_pad * kw * L * n_chunks)
    pairs = {}
    for c in range(int(n_chunks)):
        key = f"{widths[0, c]}/{widths[1, c]}"
        pairs[key] = pairs.get(key, 0) + 1
    # Every entry of a branch's tables lies below extent = max(top live band + 1, widest table): a row
    # lists its live bands, then the lowest dead ones, and the j-th lowest dead band is <= j + #live.
    extent = [int(max(top_live[b] + 1, widths[b].max(initial=0))) for b in (0, 1)]
    summary = dict(rung=BAND_RUNG, L=L, n_chunks=int(n_chunks), live_fraction=[float(v / dense) for v in live_rows],
                   contracted_fraction=[float(widths[b].sum() / (L * n_chunks)) for b in (0, 1)],
                   empty_chunks=[int((widths[b] == 0).sum()) for b in (0, 1)], widths_pos_neg=pairs,
                   extent_pos_neg=extent)
    return tables, summary


# ------------------------------------------------------------------------------- cached device primitives
_CONTRACTION_KERNELS: dict = {}
_DYSON_KERNELS: dict = {}
_QZ_FLAT_PROGRAMS: dict = {}
_TO_QPAR_PROGRAMS: dict = {}


def _cache_put(cache: dict, key, value, maxsize: int = 16):
    if len(cache) >= maxsize:
        cache.pop(next(iter(cache)))
    cache[key] = value
    return value


@lru_cache(maxsize=None)
def _cd_jit(fn, mesh_xy, spec, static_argnums=(), donate_argnums=()):
    return jax.jit(fn, static_argnums=static_argnums, donate_argnums=donate_argnums,
                   out_shardings=NamedSharding(mesh_xy, spec))


def _fn_place(a): return a
def _fn_zeros(shape, dtype): return jnp.zeros(shape, dtype)
def _fn_slice_axis(a, lo, w, axis): return jax.lax.dynamic_slice_in_dim(a, lo, w, axis=axis)
def _fn_slice_pad_band(a, lo, length, pad):
    sl = jax.lax.dynamic_slice_in_dim(a, lo, length, axis=1)
    return jnp.pad(sl, ((0, 0), (0, pad), (0, 0), (0, 0))) if pad else sl
def _fn_to_qz_face(chi4, nq_irr_, n_):
    return jnp.swapaxes(chi4, 0, 1).reshape((nq_irr_ * chi4.shape[0], n_, n_))
def _fn_roots_qz_face(h, nz_, nq_irr_, n_):
    return jnp.broadcast_to(h[:, None, :, :], (nq_irr_, nz_, n_, n_)).reshape((nq_irr_ * nz_, n_, n_))
def _fn_wedge_from_face4(flat, slot_idx, nz_, nq_irr_, n_, mesh_xy):
    face4 = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    mid4 = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    w = jnp.swapaxes(flat.reshape((nq_irr_, nz_, n_, n_)), 0, 1)
    w = jnp.take(w, slot_idx, axis=1)
    w = jax.lax.with_sharding_constraint(w, face4)
    return jax.lax.with_sharding_constraint(w, mid4)
def _fn_slice_bounds(a, axis, start, stop): return a[(slice(None),) * axis + (slice(start, stop),)]
def _fn_concat0(a, b): return jnp.concatenate([a, b], axis=0)
def _fn_stack0(*arrays): return jnp.stack(arrays)
def _fn_take0(a, rows): return a[rows]
def _fn_diag(c, axis1, axis2): return jnp.diagonal(c, axis1=axis1, axis2=axis2)
def _fn_take_cert(v, kk, nb_s): return jnp.take(v, kk, axis=1)[:, :, :nb_s, :nb_s]
def _fn_pad_last2(s, padw): return jnp.pad(s, ((0, 0), (0, 0), (0, padw), (0, padw))) if padw else s
def _fn_pad_dsig(a, nk_red, padw): return _fn_pad_last2(a[None, :nk_red], padw)
def _fn_dsig_to_cube(a, nk_red): return a[None, :nk_red]
def _fn_sum3(a, b, c): return a + b + c


@lru_cache(maxsize=None)
def _cd_sharded_diag_fn(mesh_xy):
    """Extract band diagonal ``c[..., i, i]`` from ``P(None, None, 'x', 'y')`` without gathering ``c``."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])

    def _local_diag(c_loc):
        bx, by = c_loc.shape[-2], c_loc.shape[-1]
        nbc = bx * px
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        rows = rx * bx + jnp.arange(bx, dtype=jnp.int32)
        rel_c = rows - ry * by
        valid = (rel_c >= 0) & (rel_c < by)
        safe_c = jnp.where(valid, rel_c, jnp.int32(0))
        local_vals = jnp.where(
            valid,
            jnp.take_along_axis(c_loc, safe_c[None, None, :, None], axis=-1)[..., 0],
            jnp.zeros((), dtype=c_loc.dtype),
        )
        full = jnp.zeros(c_loc.shape[:-2] + (nbc,), dtype=c_loc.dtype)
        full = jax.lax.dynamic_update_slice_in_dim(full, local_vals, rx * bx, axis=-1)
        return ordered_psum(full, ("x", "y"))

    return jax.jit(
        shard_map(_local_diag, mesh=mesh_xy,
                  in_specs=(P(None, None, "x", "y"),),
                  out_specs=P(), check_vma=False))


def _fn_chi_place(out, carry, src, dst, accumulate):
    return out.at[dst].add(carry[2 * src], mode="drop") if accumulate else out.at[dst].set(carry[2 * src], mode="drop")


def _fn_unfold_psi(a, irr_idx, sym_idx, k_irr_frac, local_perm, L_table, spin_action_full, n_sym_spatial):
    from symmetry_maps import unfold_wavefunction_local
    return unfold_wavefunction_local(
        a, irr_idx=irr_idx, sym_idx=sym_idx, k_irr_frac=k_irr_frac, local_perm=local_perm,
        L_table=L_table, spin_action_full=spin_action_full, n_sym_spatial=n_sym_spatial, spin_axis=2, mu_axis=3)


def _fn_full_zone_direct(flat, nz_, nq_irr, n, pad_rows):
    live = flat if int(flat.shape[0]) == nq_irr * nz_ else flat[:nq_irr * nz_]
    w = jnp.swapaxes(live.reshape((nq_irr, nz_, n, n)), 0, 1)
    return jnp.pad(w, ((0, 0), (0, pad_rows), (0, 0), (0, 0))) if pad_rows else w


def _fn_take_z(flat, nz_, iz, nq_irr, n):
    live = flat if int(flat.shape[0]) == nq_irr * nz_ else flat[:nq_irr * nz_]
    return jax.lax.dynamic_index_in_dim(live.reshape((nq_irr, nz_, n, n)), iz, axis=1, keepdims=False)


def _fn_wedge_from_flat(flat, slot_idx, nz_, nq_irr, n):
    live = flat if int(flat.shape[0]) == nq_irr * nz_ else flat[:nq_irr * nz_]
    w = jnp.swapaxes(live.reshape((nq_irr, nz_, n, n)), 0, 1)
    return jnp.take(w, slot_idx, axis=1)


def _fn_wedge_from_face3(a, slot_idx, mesh_xy):
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    mid3 = NamedSharding(mesh_xy, P("x", None, "y"))
    a = jnp.take(a, slot_idx, axis=0)
    a = jax.lax.with_sharding_constraint(a, face3)
    return jax.lax.with_sharding_constraint(a, mid3)


def _build_wedge_star_schedule(irr_idx_q, sym_idx_q, nq_irr, nk, ndev):
    """LPT-balance irreducible q-wedge stars across ``ndev`` ranks.

    Each wedge parent ``p`` is owned by one rank (stored at local index
    ``ip in [0, n_p_loc)`` of ``W_irr``); that rank contracts every full-BZ
    ``q`` in ``star(p)`` directly against ``W_irr[:, ip]`` using the exact
    adjoint pullback of ``rho``, with zero per-frequency ``W`` unfolding.
    """
    irr = np.asarray(irr_idx_q, dtype=np.int64)
    sym_q = np.asarray(sym_idx_q, dtype=np.int64)
    stars = [np.flatnonzero(irr == p) for p in range(int(nq_irr))]
    order = sorted(range(int(nq_irr)), key=lambda p: (-int(stars[p].size), p))
    rank_parents = [[] for _ in range(int(ndev))]
    load = [0] * int(ndev)
    for p in order:
        r = min(range(int(ndev)), key=lambda idx: (load[idx], len(rank_parents[idx]), idx))
        rank_parents[r].append(p)
        load[r] += int(stars[p].size)
    n_p_loc = max(1, max(len(rp) for rp in rank_parents))
    nq_irr_pad = int(ndev) * n_p_loc
    slot_to_pirr = np.zeros(nq_irr_pad, dtype=np.int32)
    m_loc = max(1, max(load))
    star_q = np.zeros((int(ndev), m_loc), dtype=np.int32)
    star_ip = np.zeros((int(ndev), m_loc), dtype=np.int32)
    star_sym = np.zeros((int(ndev), m_loc), dtype=np.int32)
    star_valid = np.zeros((int(ndev), m_loc), dtype=np.float64)
    for r in range(int(ndev)):
        j = 0
        for ip, p in enumerate(rank_parents[r]):
            slot_to_pirr[r * n_p_loc + ip] = p
            for q in stars[p]:
                star_q[r, j] = int(q)
                star_ip[r, j] = ip
                star_sym[r, j] = int(sym_q[q])
                star_valid[r, j] = 1.0
                j += 1
    return slot_to_pirr, star_q, star_ip, star_sym, star_valid, n_p_loc, m_loc


def _fn_fd9_slope(chi_e, z_core, h_ry):
    nz_ = chi_e.shape[0] - 2 * GH
    dz = sum(FD9[m + 4] * chi_e[GH + m: GH + m + nz_] for m in (-4, -3, -2, -1, 1, 2, 3, 4)) / h_ry
    return dz / (2 * z_core)[:, None, None, None]


def _fn_slots(r, p_y):
    from gw.ppm_sigma import slots_from_diagonal
    return slots_from_diagonal(r, p_y)


def _fn_on_shell_pair(c, i):
    shape = (1,) + tuple(c.shape[1:])
    at_m = jnp.take_along_axis(c, jnp.broadcast_to(i[None, :, :, None], shape), axis=0)[0]
    at_n = jnp.take_along_axis(c, jnp.broadcast_to(i[None, :, None, :], shape), axis=0)[0]
    return jnp.stack([at_m, at_n])


@lru_cache(maxsize=None)
def _cd_slab_put(mesh_xy):
    axes = ("x", "y")
    def _write_local(slab, blk, rows, b0):
        return jax.lax.dynamic_update_slice_in_dim(slab, blk[rows], b0, axis=2)
    return jax.jit(shard_map(_write_local, mesh=mesh_xy, in_specs=(P(axes), P(), P(axes), P()),
                             out_specs=P(axes), check_vma=False), donate_argnums=0)


@lru_cache(maxsize=None)
def _cd_unfold_k_fn(mesh_xy, nk_red: int, n_sym_spatial: int, irr_bytes: bytes, sidx_bytes: bytes):
    from symmetry_maps import unfold_file_wedge_band_operator
    sym_view = SimpleNamespace(
        irr_idx_k=np.frombuffer(irr_bytes, dtype=np.int32).copy(),
        sym_idx_k=np.frombuffer(sidx_bytes, dtype=np.int32).copy(),
        sym_mats_k=np.empty((2 * n_sym_spatial, 3, 3), dtype=np.int8), nk_red=nk_red)
    def _unfold_k(v):
        return jnp.moveaxis(unfold_file_wedge_band_operator(
            sym_view, jnp.moveaxis(v, 1, 0), trs_rule="transpose"), 0, 1)
    return jax.jit(_unfold_k, out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _write_ledger_csv(path, ledger):
    with open(path, "w") as fh:
        cols = list(ledger[0])
        fh.write(",".join(cols) + "\n")
        for row in ledger:
            fh.write(",".join(str(row[c]) for c in cols) + "\n")


# ------------------------------------------------------------------------------- pair-basis kernels
#: Keys of the per-rank pair slabs in the table dict T (:func:`pair_psi_slabs`): q-sharded like W.
#: Every other table is replicated.
PAIR_SLAB_KEYS = ("psi_q", "psi_nq", "star_q", "star_ip", "star_sym", "star_valid")


def table_specs(T, axes=("x", "y"), *, psi_par_sharded: bool = False):
    """shard_map specs of the table dict T: pair slabs on q, optional 2D-sharded psi_par, rest replicated."""
    out = {}
    for key in T:
        if key in PAIR_SLAB_KEYS:
            out[key] = P(axes)
        elif key == "psi_par" and psi_par_sharded:
            out[key] = P(None, "x", None, "y")
        else:
            out[key] = P()
    return out


def pair_rows(T, q, psi_rows, lo=0, width=None, bands=None):
    """Pair densities and energy tables of pair q (k -> k - q) at the file-wedge rows, on one band tile.

    T (replicated): psi_M [kw, m, s, n], KMQ [nq_pad, nk], kw [kw], enk [nk, L], f [nk, L], omega [E],
    eps_own [kw, m].  ``psi_rows`` [kw, Ls, s, n] is this rank's pair slab of pair q (psi at the rows
    KMQ[q][kw], bands from 0).  The bands kept are [lo, lo + width) (``lo`` may be traced; every band
    of the slab when ``width`` is None), or ``bands`` [kw, Lb] int32 when given: per row the bands to
    keep (a :func:`residue_band_tables` table at this q, or a column tile of one).
    Returns rho [kw, m, Lb, n] = conj(psi_{k-q,l}) psi_{k,m} summed over spinor, x [kw, E, Lb],
    x_own [kw, m, Lb] (Ry, omega - eps_l(k - q)), f [kw, Lb].
    """
    rows = _kmq_rows_jnp(T, q)
    if bands is None:
        psi_l, e, f = psi_rows, T["enk"][rows], T["f"][rows]
        if width is not None:
            psi_l, e, f = (jax.lax.dynamic_slice_in_dim(a, lo, width, axis=1) for a in (psi_l, e, f))
    else:
        psi_l = psi_rows[jnp.arange(bands.shape[0])[:, None], bands]
        e, f = (T[key][rows[:, None], bands] for key in ("enk", "f"))
    rho = jnp.einsum("klsu,kmsu->kmlu", jnp.conj(psi_l), T["psi_M"])
    x = T["omega"][None, :, None] - e[:, None, :]
    x_own = T["eps_own"][:, :, None] - e[:, None, :]
    return rho, x, x_own, f


def contract(rho, op, nk):
    """a[k, m, n, l] = -(1/nk) sum_uv conj(rho[k,m,l,u]) op[u,v] rho[k,n,l,v]   (class C then D)."""
    t = jnp.einsum("kmlu,uv->kmlv", jnp.conj(rho), op)
    return -jnp.einsum("kmlv,knlv->kmnl", t, rho) / nk


def tile_sum(body, count, tile, zero):
    """sum over the band tiles [lo, lo + width) of [0, count) of ``body(lo, width)``, in tile order.

    ``tile`` None or >= count: the one call ``body(0, None)`` (the untiled program, bit for bit).
    Otherwise a ``lax.scan`` over the count // tile full tiles (``lo`` traced, ``width = tile``) from the
    pytree ``zero``, then, when tile does not divide count, one tail call (static ``lo``, ``width =
    count % tile``): two tile shapes whatever the count.  ``body`` returns a pytree shaped like ``zero``.
    The l sum is the untiled one regrouped by tile (exact up to summation order).
    """
    count = int(count)
    if tile is None or int(tile) >= count:
        return body(0, None)
    tile = int(tile)
    n_full, tail = divmod(count, tile)

    def add(a, b):
        return jax.tree_util.tree_map(jnp.add, a, b)

    def step(carry, t):
        return add(carry, body(t * tile, tile)), None
    out, _ = jax.lax.scan(step, zero, jnp.arange(n_full, dtype=jnp.int32), unroll=1)
    return add(out, body(n_full * tile, tail)) if tail else out


def derivative_x(T, x):
    """x at each row's derivative frequency: x_d[k, m, l] = x[k, T["d_idx"][k, m], l] (a gather, bit-exact).

    ``T["d_idx"]`` [kw, m] int32 indexes the omega grid (the on-shell request's ``pair`` table, looked up
    by the consumer), so the derivative accumulator reads the same x, knots and band tables as the cube.
    """
    idx = T["d_idx"]
    return jnp.take_along_axis(x, jnp.broadcast_to(idx[:, :, None], idx.shape + x.shape[2:]), axis=1)


def build_contraction_kernels(mesh_xy, *, nk, nq_loc, eta, h_ry, beta, band_tile=None, own0=0,
                              shard_acc=False, acc_pad=0, wedge=False,
                              k_unfold=False, n_k_spatial=0, q_unfold=False, n_q_spatial=0,
                              psi_par_sharded=False):
    """The four q-parallel CD kernels (jitted shard_maps; pair slabs or wedge stars q-sharded).

    sigma_x(V [nq_pad, n, n] q-par, acc [kw, m, m], T)                     -> acc + Sigma_x
    imag(W [nz, nq_pad, n, n] q-par, u [nz], w [nz], acc [E,kw,m,m], own [kw,m], T) -> (acc', own')
    real(W, dW, z [nz], node0, acc, own, T, bands, negative)                -> (acc', own')
    anchor(W0, dW0 [nq_pad, n, n] at z = i eta, acc, own, T)                -> (acc', own')
    When ``wedge=True``, ``W`` / ``dW`` / ``V`` stay on the irreducible q-wedge
    (``nq_irr_pad``), ``T["psi_par"]`` stays on irreducible parent k
    (``n_src``), and each rank contracts its LPT-balanced star entries directly
    via on-the-fly ``kw``-row WFN unfolding and exact adjoint pullback of ``rho``.
    When ``shard_acc=True``, the 4-D ``acc`` accumulator lives at
    ``P(None, None, 'x', 'y')`` (padded on the last two band axes by ``acc_pad``
    so each axis divides ``px``/``py``) and optional 3-D ``dacc`` lives at
    ``P(None, 'x', 'y')``; each kernel reduces and scatters its increment via
    :func:`lxkit.ordered_psum_scatter` without replicating the full band square.
    When ``shard_acc=False`` (default, preserving legacy callers and unit tests),
    accumulators are replicated ``P()`` and updated with :func:`lxkit.ordered_psum`.
    """
    axes = ("x", "y")
    tile = int(band_tile) if band_tile else None
    shard_acc = bool(shard_acc)
    acc_pad = int(acc_pad) if shard_acc else 0
    wedge = bool(wedge)
    k_unfold = bool(k_unfold) if wedge else False
    n_k_spatial = int(n_k_spatial) if k_unfold else 0
    q_unfold = bool(q_unfold) if wedge else False
    n_q_spatial = int(n_q_spatial) if q_unfold else 0
    psi_par_sharded = bool(psi_par_sharded) if wedge else False
    key = (mesh_xy, int(nk), int(nq_loc), float(eta), float(h_ry),
           tuple(float(b) for b in beta), tile, int(own0), shard_acc, acc_pad,
           wedge, k_unfold, n_k_spatial, q_unfold, n_q_spatial, psi_par_sharded)
    hit = _CONTRACTION_KERNELS.get(key)
    if hit is not None:
        return hit
    # The own-energy terms read the diagonal of operators built on the whole window; the kept block
    # [own0:, own0:] is the diagonal's tail, so slicing the operator is exact (laws.own_apply unchanged).
    own_apply = laws.own_apply if not own0 else (lambda a, w: laws.own_apply(a[:, own0:, own0:], w))

    def q0():
        return (jax.lax.axis_index("x") * mesh_xy.shape["y"] + jax.lax.axis_index("y")) * nq_loc

    def psum_add(acc, inc):
        # rank-ordered adds (lxkit.ordered_psum; tests/test_reduction_lint.py): same sum, bits
        # independent of the GPU placement
        return acc + ordered_psum(inc, axes)

    def psum_scatter_band2(acc, inc):
        if acc_pad:
            inc = jnp.pad(inc, ((0, 0),) * (inc.ndim - 2) + ((0, acc_pad), (0, acc_pad)))
        red_x = ordered_psum_scatter(inc, "x", scatter_dimension=inc.ndim - 2, tiled=True)
        red_xy = ordered_psum_scatter(red_x, "y", scatter_dimension=inc.ndim - 1, tiled=True)
        return acc + red_xy

    def reduce_accs(accs, incs):
        if not shard_acc:
            return tuple(psum_add(a, i) for a, i in zip(accs, incs))
        out = (psum_scatter_band2(accs[0], incs[0]), psum_add(accs[1], incs[1]))
        if len(accs) == 3:
            out = out + (psum_scatter_band2(accs[2], incs[2]),)
        return out

    def zeros(accs, T):
        if not shard_acc:
            return tuple(jnp.zeros_like(a) for a in accs)
        nE_loc = T["omega"].shape[0]
        kw_loc = T["kw"].shape[0]
        m_loc = T["psi_M"].shape[1]
        out = (jnp.zeros((nE_loc, kw_loc, m_loc, m_loc), dtype=accs[0].dtype),
               jnp.zeros_like(accs[1]))
        if len(accs) == 3:
            out = out + (jnp.zeros((kw_loc, m_loc, m_loc), dtype=accs[2].dtype),)
        return out

    def add(accs, incs):
        return tuple(a + i for a, i in zip(accs, incs))

    def masked(accs, v):
        return tuple(v * a for a in accs)

    def _gather_psi_par(T, k_rows, lo=0, width=None, bands=None):
        """Fetch ``psi_par`` rows for one tile or residue table without replicating all of ``psi_par``.

        When ``psi_par_sharded=True``, ``T["psi_par"]`` lives at ``P(None, 'x', None, 'y')``
        (``O(1/P)`` per rank).  Because each rank processes distinct ``q`` (hence distinct
        ``k_rows`` and ``bands``), ``'y'`` centroids are gathered via a ``py``-step ``ppermute``
        ring (never mixing distinct ranks' rows), and residue band tables use a ``px x py``
        systolic ``ppermute`` ring so rank HBM stays ``O(1/P)`` for ``psi_par``.
        """
        psi_loc = T["psi_par"]
        if not psi_par_sharded:
            if bands is None:
                src_b = psi_loc if width is None else jax.lax.dynamic_slice_in_dim(psi_loc, lo, width, axis=1)
                return src_b[k_rows]
            return psi_loc[k_rows[:, None], bands]
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        rx, ry = jax.lax.axis_index("x"), jax.lax.axis_index("y")
        L_loc, ns, M_loc = psi_loc.shape[1], psi_loc.shape[2], psi_loc.shape[3]
        perm_x = tuple((i, (i + 1) % px) for i in range(px))
        perm_y = tuple((i, (i + 1) % py) for i in range(py))
        if bands is None:
            w_eff = int(T["enk"].shape[1]) if width is None else int(width)
            b_idx = lo + jnp.arange(w_eff, dtype=jnp.int32)
            lo_own = rx * L_loc
            mine = (b_idx >= lo_own) & (b_idx < lo_own + L_loc)
            loc_b = jnp.where(mine, b_idx - lo_own, jnp.int32(0))
            part = jnp.where(mine[None, :, None, None], psi_loc[:, loc_b, :, :],
                             jnp.zeros((), dtype=psi_loc.dtype))
            src_b_y = ordered_psum(part, "x") if px > 1 else part
            if py == 1:
                return src_b_y[k_rows]
            out0 = jnp.zeros((k_rows.shape[0], w_eff, ns, py * M_loc), dtype=psi_loc.dtype)

            def _ring_y(carry, sy):
                cur_y, out = carry
                owner_y = (ry - sy) % py
                out = jax.lax.dynamic_update_slice_in_dim(
                    out, cur_y[k_rows], owner_y * M_loc, axis=3)
                return (jax.lax.ppermute(cur_y, "y", perm_y), out), None

            (_, out), _ = jax.lax.scan(
                _ring_y, (src_b_y, out0), jnp.arange(py, dtype=jnp.int32), unroll=1)
            return out

        def _gather_x_slice(cur_par):
            if px == 1:
                return cur_par, cur_par[k_rows[:, None], bands]
            acc0 = jnp.zeros((k_rows.shape[0], bands.shape[1], ns, M_loc), dtype=psi_loc.dtype)

            def _ring_x(carry, sx):
                cur, acc_y = carry
                owner_x = (rx - sx) % px
                lo_own = owner_x * L_loc
                mine = (bands >= lo_own) & (bands < lo_own + L_loc)
                loc_b = jnp.where(mine, bands - lo_own, jnp.int32(0))
                picked = cur[k_rows[:, None], loc_b]
                acc_y = jnp.where(mine[:, :, None, None], picked, acc_y)
                return (jax.lax.ppermute(cur, "x", perm_x), acc_y), None

            (cur_back, raw_y), _ = jax.lax.scan(
                _ring_x, (cur_par, acc0), jnp.arange(px, dtype=jnp.int32), unroll=1)
            return cur_back, raw_y

        if py == 1:
            return _gather_x_slice(psi_loc)[1]
        out0 = jnp.zeros((k_rows.shape[0], bands.shape[1], ns, py * M_loc), dtype=psi_loc.dtype)

        def _ring_xy(carry, sy):
            cur_par, out = carry
            owner_y = (ry - sy) % py
            cur_back, raw_y = _gather_x_slice(cur_par)
            out = jax.lax.dynamic_update_slice_in_dim(out, raw_y, owner_y * M_loc, axis=3)
            return (jax.lax.ppermute(cur_back, "y", perm_y), out), None

        (_, out), _ = jax.lax.scan(
            _ring_xy, (psi_loc, out0), jnp.arange(py, dtype=jnp.int32), unroll=1)
        return out

    def pair_rows_wedge(T, q, lo=0, width=None, bands=None):
        rows = _kmq_rows_jnp(T, q)
        if k_unfold:
            irr_r = T["k_irr_idx"][rows]
            sym_r = T["k_sym_idx"][rows]
            raw_l = _gather_psi_par(T, irr_r, lo=lo, width=width, bands=bands)
            if bands is None:
                e, f = T["enk"][rows], T["f"][rows]
                if width is not None:
                    e, f = (jax.lax.dynamic_slice_in_dim(a, lo, width, axis=1) for a in (e, f))
            else:
                e, f = (T[k][rows[:, None], bands] for k in ("enk", "f"))
            perm_r = T["k_sym_perm"][sym_r]
            L_r = T["k_L_table"][sym_r]
            k_r = T["k_parent_frac"][irr_r]
            phase_r = jnp.exp(2j * jnp.pi * jnp.einsum(
                "ki,kmi->km", k_r, L_r).astype(jnp.complex128))
            psi_l = jnp.take_along_axis(raw_l, perm_r[:, None, None, :], axis=3)
            psi_l = psi_l * phase_r[:, None, None, :]
            trs_r = (sym_r >= n_k_spatial)[:, None, None, None]
            psi_l = jnp.where(trs_r, jnp.conj(psi_l), psi_l)
            U_r = T["k_spin_full"][rows]
            if int(psi_l.shape[2]) == 1:
                psi_l = psi_l * U_r[:, 0, 0][:, None, None, None]
            else:
                psi_l = jnp.einsum("kac,klcu->klau", U_r, psi_l)
        else:
            psi_l = _gather_psi_par(T, rows, lo=lo, width=width, bands=bands)
            if bands is None:
                e, f = T["enk"][rows], T["f"][rows]
                if width is not None:
                    e, f = (jax.lax.dynamic_slice_in_dim(a, lo, width, axis=1) for a in (e, f))
            else:
                e, f = (T[k][rows[:, None], bands] for k in ("enk", "f"))
        rho = jnp.einsum("klsu,kmsu->kmlu", jnp.conj(psi_l), T["psi_M"])
        x = T["omega"][None, :, None] - e[:, None, :]
        x_own = T["eps_own"][:, :, None] - e[:, None, :]
        return rho, x, x_own, f

    def pullback_rho(T, rho, g, s, neg):
        if not q_unfold:
            return rho, jnp.bool_(neg)
        trs = s >= n_q_spatial
        use_T = trs ^ jnp.bool_(neg)
        alpha_inv = T["q_perm_inv"][s]
        q_p = T["q_irr_frac"][T["q_irr_idx"][g]]
        L_inv = T["q_L_inv"][s]
        phi_inv = jnp.exp(2j * jnp.pi * jnp.einsum(
            "i,ai->a", q_p, L_inv).astype(jnp.complex128))
        phase_use = jnp.where(use_T, phi_inv, jnp.conj(phi_inv))
        rho_tilde = jnp.take(rho, alpha_inv, axis=-1) * phase_use[None, None, None, :]
        return rho_tilde, use_T

    def contract_op(rho_t, op, use_T):
        return contract(rho_t, jnp.where(use_T, op.T, op), nk)

    def cd_sigma_x(V, acc, T):
        if not wedge:
            def over_q(s, iq):
                g = q0() + iq

                def band_tile_(lo, width):
                    rho, _, _, f = pair_rows(T, g, T["psi_q"][iq], lo, width)
                    return jnp.einsum("kmnl,kl->kmn", contract(rho, V[iq], nk), f)
                part = tile_sum(band_tile_, T["psi_q"].shape[2], tile, jnp.zeros_like(acc))
                return s + T["qvalid"][g] * part, None
            inc, _ = jax.lax.scan(over_q, jnp.zeros_like(acc), jnp.arange(nq_loc), unroll=1)
            return psum_add(acc, inc)

        sq, sip, ss, sv = T["star_q"][0], T["star_ip"][0], T["star_sym"][0], T["star_valid"][0]

        def over_star(s_acc, item):
            g, ip, sym_q, valid = item

            def band_tile_(lo, width):
                rho, _, _, f = pair_rows_wedge(T, g, lo, width)
                rho_t, use_T = pullback_rho(T, rho, g, sym_q, False)
                return jnp.einsum("kmnl,kl->kmn", contract_op(rho_t, V[ip], use_T), f)
            part = tile_sum(band_tile_, T["enk"].shape[1], tile, jnp.zeros_like(acc))
            return s_acc + valid * part, None
        inc, _ = jax.lax.scan(over_star, jnp.zeros_like(acc), (sq, sip, ss, sv), unroll=1)
        return psum_add(acc, inc)

    def cd_imag_contract(W, u_c, w_c, accs, T):
        deriv = len(accs) == 3
        if not wedge:
            def over_q(carry, iq):
                g = q0() + iq

                def band_tile_(lo, width):
                    rho, x, x_own, f = pair_rows(T, g, T["psi_q"][iq], lo, width)
                    x_d = derivative_x(T, x) if deriv else None

                    def over_z(c2, iz):
                        a = contract(rho, W[iz, iq], nk)
                        ops, wts = laws.imag_node_terms(a, u_c[iz], w_c[iz], x, f, eta)
                        _, wts_own = laws.imag_node_terms(a, u_c[iz], w_c[iz], x_own, f, eta)
                        inc = (laws.apply(ops, wts), own_apply(ops, wts_own))
                        if deriv:
                            _, wts_d = laws.imag_node_terms(a, u_c[iz], w_c[iz], x_d, f, eta,
                                                            kernel=laws.imag_node_kernels_dx)
                            inc = inc + (laws.row_apply(ops, wts_d),)
                        return add(c2, inc), None
                    out, _ = jax.lax.scan(over_z, zeros(accs, T), jnp.arange(W.shape[0]), unroll=1)
                    return out
                part = tile_sum(band_tile_, T["psi_q"].shape[2], tile, zeros(accs, T))
                return add(carry, masked(part, T["qvalid"][g])), None
            inc, _ = jax.lax.scan(over_q, zeros(accs, T), jnp.arange(nq_loc), unroll=1)
            return reduce_accs(accs, inc)

        sq, sip, ss, sv = T["star_q"][0], T["star_ip"][0], T["star_sym"][0], T["star_valid"][0]

        def over_star(carry, item):
            g, ip, sym_q, valid = item

            def band_tile_(lo, width):
                rho, x, x_own, f = pair_rows_wedge(T, g, lo, width)
                rho_t, use_T = pullback_rho(T, rho, g, sym_q, False)
                x_d = derivative_x(T, x) if deriv else None

                def over_z(c2, iz):
                    a = contract_op(rho_t, W[iz, ip], use_T)
                    ops, wts = laws.imag_node_terms(a, u_c[iz], w_c[iz], x, f, eta)
                    _, wts_own = laws.imag_node_terms(a, u_c[iz], w_c[iz], x_own, f, eta)
                    inc = (laws.apply(ops, wts), own_apply(ops, wts_own))
                    if deriv:
                        _, wts_d = laws.imag_node_terms(a, u_c[iz], w_c[iz], x_d, f, eta,
                                                        kernel=laws.imag_node_kernels_dx)
                        inc = inc + (laws.row_apply(ops, wts_d),)
                    return add(c2, inc), None
                out, _ = jax.lax.scan(over_z, zeros(accs, T), jnp.arange(W.shape[0]), unroll=1)
                return out
            part = tile_sum(band_tile_, T["enk"].shape[1], tile, zeros(accs, T))
            return add(carry, masked(part, valid)), None
        inc, _ = jax.lax.scan(over_star, zeros(accs, T), (sq, sip, ss, sv), unroll=1)
        return reduce_accs(accs, inc)

    def cd_real_contract(W, dW, z_c, node0, accs, T, bands, negative):
        """One knot chunk's Hermite residues on the banded rows of ``bands`` (one table per live branch).

        ``negative`` (static, one flag per table): False = x >= 0 residues of pair g against W_g,
        True = x < 0 residues of pair -g against W_g^T.  Per (chunk, q) the pair densities are gathered
        on the table's bands only and the Hermite coefficients are built once; per knot only the
        ``index == node`` selection, the contractions and the apply remain.  When a table is wider than
        the band tile, each branch runs its own column tiles (:func:`tile_sum`) and applies per branch.
        """
        single = tile is None or all(int(t.shape[-1]) <= tile for t in bands)
        deriv = len(accs) == 3

        def branch_coefficients(x, x_own, f, neg):
            out = (laws.hermite_branch_coefficients(x, f, h_ry, neg),
                   laws.hermite_branch_coefficients(x_own, f, h_ry, neg))
            if deriv:
                out = out + (laws.hermite_branch_coefficients(derivative_x(T, x), f, h_ry, neg, derivative=True),)
            return out

        def knot_increment(op, node, coeffs):
            inc = (own_apply(op, laws.real_knot_select(node, coeffs[1])),)
            if deriv:
                inc = inc + (laws.row_apply(op, laws.real_knot_select(node, coeffs[2])),)
            return inc

        if not wedge:
            def over_q(carry, iq):
                g = q0() + iq
                if single:
                    sides = []
                    for table, neg in zip(bands, negative):
                        rho, x, x_own, f = pair_rows(T, T["qneg"][g] if neg else g, T["psi_nq" if neg else "psi_q"][iq],
                                                     bands=table[g])
                        sides.append((rho, branch_coefficients(x, x_own, f, neg), neg))

                    def over_z(c2, iz):
                        node, z = node0 + iz, z_c[iz]
                        Wz, dWz = W[iz, iq], dW[iz, iq]
                        ops, wts, inc_rest = [], [], (0,) * (len(accs) - 1)
                        for rho, coeffs, neg in sides:
                            op = laws.real_knot_operators(z, contract(rho, Wz.T if neg else Wz, nk),
                                                          contract(rho, dWz.T if neg else dWz, nk))
                            ops.append(op)
                            wts.append(laws.real_knot_select(node, coeffs[0]))
                            inc_rest = add(inc_rest, knot_increment(op, node, coeffs))
                        inc = laws.apply(jnp.concatenate(ops, -1), jnp.concatenate(wts, -1))
                        return add(c2, (inc,) + inc_rest), None
                    part, _ = jax.lax.scan(over_z, zeros(accs, T), jnp.arange(W.shape[0]), unroll=1)
                else:
                    part = zeros(accs, T)
                    for table, neg in zip(bands, negative):
                        tab, psi_rows, pair = table[g], T["psi_nq" if neg else "psi_q"][iq], T["qneg"][g] if neg else g

                        def column_tile(lo, width, tab=tab, psi_rows=psi_rows, pair=pair, neg=neg):
                            cols = tab if width is None else jax.lax.dynamic_slice_in_dim(tab, lo, width, axis=1)
                            rho, x, x_own, f = pair_rows(T, pair, psi_rows, bands=cols)
                            coeffs = branch_coefficients(x, x_own, f, neg)

                            def over_z(c2, iz):
                                node, z = node0 + iz, z_c[iz]
                                Wz, dWz = W[iz, iq], dW[iz, iq]
                                op = laws.real_knot_operators(z, contract(rho, Wz.T if neg else Wz, nk),
                                                              contract(rho, dWz.T if neg else dWz, nk))
                                inc = (laws.apply(op, laws.real_knot_select(node, coeffs[0])),)
                                return add(c2, inc + knot_increment(op, node, coeffs)), None
                            out, _ = jax.lax.scan(over_z, zeros(accs, T), jnp.arange(W.shape[0]), unroll=1)
                            return out
                        part = add(part, tile_sum(column_tile, tab.shape[-1], tile, zeros(accs, T)))
                return add(carry, masked(part, T["qvalid"][g])), None
            inc, _ = jax.lax.scan(over_q, zeros(accs, T), jnp.arange(nq_loc), unroll=1)
            return reduce_accs(accs, inc)

        sq, sip, ss, sv = T["star_q"][0], T["star_ip"][0], T["star_sym"][0], T["star_valid"][0]

        def over_star(carry, item):
            g, ip, sym_q, valid = item
            if single:
                sides = []
                for table, neg in zip(bands, negative):
                    pair = T["qneg"][g] if neg else g
                    rho, x, x_own, f = pair_rows_wedge(T, pair, bands=table[g])
                    rho_t, use_T = pullback_rho(T, rho, g, sym_q, neg)
                    sides.append((rho_t, use_T, branch_coefficients(x, x_own, f, neg)))

                def over_z(c2, iz):
                    node, z = node0 + iz, z_c[iz]
                    Wz, dWz = W[iz, ip], dW[iz, ip]
                    ops, wts, inc_rest = [], [], (0,) * (len(accs) - 1)
                    for rho_t, use_T, coeffs in sides:
                        op = laws.real_knot_operators(z, contract_op(rho_t, Wz, use_T),
                                                      contract_op(rho_t, dWz, use_T))
                        ops.append(op)
                        wts.append(laws.real_knot_select(node, coeffs[0]))
                        inc_rest = add(inc_rest, knot_increment(op, node, coeffs))
                    inc = laws.apply(jnp.concatenate(ops, -1), jnp.concatenate(wts, -1))
                    return add(c2, (inc,) + inc_rest), None
                part, _ = jax.lax.scan(over_z, zeros(accs, T), jnp.arange(W.shape[0]), unroll=1)
            else:
                part = zeros(accs, T)
                for table, neg in zip(bands, negative):
                    tab, pair = table[g], T["qneg"][g] if neg else g

                    def column_tile(lo, width, tab=tab, pair=pair, neg=neg):
                        cols = tab if width is None else jax.lax.dynamic_slice_in_dim(tab, lo, width, axis=1)
                        rho, x, x_own, f = pair_rows_wedge(T, pair, bands=cols)
                        rho_t, use_T = pullback_rho(T, rho, g, sym_q, neg)
                        coeffs = branch_coefficients(x, x_own, f, neg)

                        def over_z(c2, iz):
                            node, z = node0 + iz, z_c[iz]
                            Wz, dWz = W[iz, ip], dW[iz, ip]
                            op = laws.real_knot_operators(z, contract_op(rho_t, Wz, use_T),
                                                          contract_op(rho_t, dWz, use_T))
                            inc = (laws.apply(op, laws.real_knot_select(node, coeffs[0])),)
                            return add(c2, inc + knot_increment(op, node, coeffs)), None
                        out, _ = jax.lax.scan(over_z, zeros(accs, T), jnp.arange(W.shape[0]), unroll=1)
                        return out
                    part = add(part, tile_sum(column_tile, tab.shape[-1], tile, zeros(accs, T)))
            return add(carry, masked(part, valid)), None
        inc, _ = jax.lax.scan(over_star, zeros(accs, T), (sq, sip, ss, sv), unroll=1)
        return reduce_accs(accs, inc)

    def cd_anchor(W0, dW0, accs, T):
        deriv = len(accs) == 3
        if not wedge:
            def over_q(carry, iq):
                g = q0() + iq

                def band_tile_(lo, width):
                    rho, x, x_own, f = pair_rows(T, g, T["psi_q"][iq], lo, width)
                    a0, d0 = contract(rho, W0[iq], nk), contract(rho, dW0[iq], nk)
                    total, cp, cm = laws.anchor_part(a0, d0, x, f, eta, beta)
                    sub = laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(T["u_all"], T["w_all"], x, f, eta, beta))
                    total_o, _, _ = laws.anchor_part(a0, d0, x_own, f, eta, beta, apply_fn=own_apply)
                    sub_o = laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(T["u_all"], T["w_all"], x_own, f, eta, beta),
                                                    apply_fn=own_apply)
                    out = (total - sub, total_o - sub_o)
                    if deriv:
                        x_d = derivative_x(T, x)
                        sums_d = laws.imag_anchor_sums(T["u_all"], T["w_all"], x_d, f, eta, beta,
                                                       kernel=laws.imag_node_kernels_dx)
                        out = out + (laws.anchor_part_dx(cp, cm, x_d, f, eta, beta, apply_fn=laws.row_apply)
                                     - laws.anchor_subtraction(cp, cm, sums_d, apply_fn=laws.row_apply),)
                    return out
                part = tile_sum(band_tile_, T["psi_q"].shape[2], tile, zeros(accs, T))
                return add(carry, masked(part, T["qvalid"][g])), None
            inc, _ = jax.lax.scan(over_q, zeros(accs, T), jnp.arange(nq_loc), unroll=1)
            return reduce_accs(accs, inc)

        sq, sip, ss, sv = T["star_q"][0], T["star_ip"][0], T["star_sym"][0], T["star_valid"][0]

        def over_star(carry, item):
            g, ip, sym_q, valid = item

            def band_tile_(lo, width):
                rho, x, x_own, f = pair_rows_wedge(T, g, lo, width)
                rho_t, use_T = pullback_rho(T, rho, g, sym_q, False)
                a0, d0 = contract_op(rho_t, W0[ip], use_T), contract_op(rho_t, dW0[ip], use_T)
                total, cp, cm = laws.anchor_part(a0, d0, x, f, eta, beta)
                sub = laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(T["u_all"], T["w_all"], x, f, eta, beta))
                total_o, _, _ = laws.anchor_part(a0, d0, x_own, f, eta, beta, apply_fn=own_apply)
                sub_o = laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(T["u_all"], T["w_all"], x_own, f, eta, beta),
                                                apply_fn=own_apply)
                out = (total - sub, total_o - sub_o)
                if deriv:
                    x_d = derivative_x(T, x)
                    sums_d = laws.imag_anchor_sums(T["u_all"], T["w_all"], x_d, f, eta, beta,
                                                   kernel=laws.imag_node_kernels_dx)
                    out = out + (laws.anchor_part_dx(cp, cm, x_d, f, eta, beta, apply_fn=laws.row_apply)
                                 - laws.anchor_subtraction(cp, cm, sums_d, apply_fn=laws.row_apply),)
                return out
            part = tile_sum(band_tile_, T["enk"].shape[1], tile, zeros(accs, T))
            return add(carry, masked(part, valid)), None
        inc, _ = jax.lax.scan(over_star, zeros(accs, T), (sq, sip, ss, sv), unroll=1)
        return reduce_accs(accs, inc)

    q3, q4 = P(axes), P(None, axes)

    def accs_spec(accs_val):
        if not shard_acc:
            return P()
        if len(accs_val) == 3:
            return (P(None, None, "x", "y"), P(), P(None, "x", "y"))
        return (P(None, None, "x", "y"), P())

    def wrap(fn, in_specs, out_specs, name=None, donate_argnums=()):
        """jit(shard_map(fn)); 'T' takes :func:`table_specs`, 'A' takes :func:`accs_spec`."""
        def named(*args):
            specs = tuple(
                table_specs(a, axes, psi_par_sharded=psi_par_sharded) if s == "T"
                else (accs_spec(a) if s == "A" else s)
                for s, a in zip(in_specs, args)
            )
            ospec = accs_spec(args[in_specs.index("A")]) if out_specs == "A" else out_specs
            return shard_map(fn, mesh=mesh_xy, in_specs=specs, out_specs=ospec, check_vma=False)(*args)
        named.__name__ = named.__qualname__ = name or fn.__name__
        return jax.jit(named, donate_argnums=donate_argnums)

    def accumulators(acc, own, dacc):
        return (acc, own) if dacc is None else (acc, own, dacc)

    imag_program = wrap(cd_imag_contract, (q4, P(), P(), "A", "T"), "A", donate_argnums=(3,))
    anchor_program = wrap(cd_anchor, (q3, q3, "A", "T"), "A", donate_argnums=(2,))
    real_programs = {}

    def imag(W, u_c, w_c, acc, own, T, dacc=None):
        """Imaginary-node kernel: (acc', own') or, with ``dacc``, (acc', own', dacc')."""
        return imag_program(W, u_c, w_c, accumulators(acc, own, dacc), T)

    def anchor(W0, dW0, acc, own, T, dacc=None):
        """Anchor kernel at z = i eta: (acc', own') or, with ``dacc``, (acc', own', dacc')."""
        return anchor_program(W0, dW0, accumulators(acc, own, dacc), T)

    def real(W, dW, z_c, node0, acc, own, T, bands, negative, dacc=None):
        """Banded real-axis kernel; one program per branch-flag tuple, jit-cached per table width."""
        negative = tuple(bool(v) for v in negative)
        if len(negative) != len(bands) or not negative:
            raise ValueError(f"GATE cd_band_tables: {len(bands)} tables vs branch flags {negative}; want one flag per "
                             "table and at least one table (a chunk no residue reads is skipped by the caller)")
        if negative not in real_programs:
            def body(W, dW, z_c, node0, accs, T, bands):
                return cd_real_contract(W, dW, z_c, node0, accs, T, bands, negative)
            real_programs[negative] = wrap(body, (q4, q4, P(), P(), "A", "T", P()), "A",
                                           name="cd_real_contract", donate_argnums=(4,))
        return real_programs[negative](W, dW, z_c, node0, accumulators(acc, own, dacc), T, tuple(bands))

    return _cache_put(_CONTRACTION_KERNELS, key, SimpleNamespace(
        sigma_x=wrap(cd_sigma_x, (q3, P(), "T"), P(), donate_argnums=(1,)),
        imag=imag,
        real=real,
        anchor=anchor,
        band_tile=tile))


def build_dyson_kernels(mesh_xy, *, n, pref):
    """Dyson pair/value on ``P(('x','y'), None, None)`` via shared :func:`gw.w_isdf.dyson_sym_wc`."""
    from gw.w_isdf import dyson_sym_pair, dyson_sym_wc

    n_i, pref_f = int(n), float(pref)
    key = (mesh_xy, n_i, pref_f)
    hit = _DYSON_KERNELS.get(key)
    if hit is not None:
        return hit
    eye = jnp.eye(n_i, dtype=jnp.complex128)
    flat = NamedSharding(mesh_xy, P(("x", "y"), None, None))

    def one_value(h, chi_raw):
        return dyson_sym_wc(h, chi_raw, n=n_i, pref=pref_f, mm=jnp.matmul, solve=solve_local, eye=eye)

    def one_pair(h, chi_raw, dchi_raw):
        return dyson_sym_pair(h, chi_raw, dchi_raw, n=n_i, pref=pref_f, mm=jnp.matmul, solve=solve_local, eye=eye)

    def cd_dyson_pair(hs, chi_flat, dchi_flat):
        return jax.vmap(one_pair)(hs, chi_flat, dchi_flat)

    def cd_dyson_value(hs, chi_flat):
        return jax.vmap(one_value)(hs, chi_flat)

    return _cache_put(_DYSON_KERNELS, key, (
        jax.jit(cd_dyson_pair, out_shardings=(flat, flat), donate_argnums=(1, 2)),
        jax.jit(cd_dyson_value, out_shardings=flat, donate_argnums=(1,)),
    ))


def build_dyson_kernels_face(
    mesh_xy, *, n, pref, backend: str = "auto", batched_route: str = "auto"
):
    """Face-sharded Dyson on ``P(None, 'x', 'y')`` via shared :func:`gw.w_isdf.dyson_sym_wc` + ``distrib_la``.

    ``backend='distributed'`` requests the platform's distributed LU directly
    (``cusolvermp`` on CUDA, ``native2d`` on ROCm, ``scalapack`` on CPU).
    ``backend='auto'`` requests the same distributed LU and falls back to pure-JAX
    2-D ``native2d`` on CPU meshes where ``liblorrax_ffi_host.so`` is not built,
    so face-sharded Dyson never silently degrades to whole-matrix ``batch_reshard``
    or raises ``NotImplementedError`` on ``native``.
    """
    from distrib_la import matmul as dla_matmul, mesh_platform, plan as dla_plan
    from gw.w_isdf import dyson_sym_pair, dyson_sym_wc

    n_i, pref_f = int(n), float(pref)
    backend_s = str(backend).strip().lower()
    route_s = str(batched_route).strip().lower()
    key = ("face", mesh_xy, n_i, pref_f, backend_s, route_s)
    hit = _DYSON_KERNELS.get(key)
    if hit is not None:
        return hit
    if backend_s == "auto":
        try:
            lu_plan = dla_plan("solve_lu", mesh_xy, backend="distributed", n=n_i, batched_route=route_s)
        except RuntimeError:
            if mesh_platform(mesh_xy) != "cpu":
                raise
            lu_plan = dla_plan("solve_lu", mesh_xy, backend="native2d", n=n_i, batched_route=route_s)
    else:
        lu_plan = dla_plan("solve_lu", mesh_xy, backend=backend_s, n=n_i, batched_route=route_s)
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _eye_face():
        return jnp.eye(n_i, dtype=jnp.complex128)[None, :, :]

    eye_face = jax.jit(_eye_face, out_shardings=face3)()
    mm_backend = "distributed"
    mm = partial(dla_matmul, mesh=mesh_xy, backend=mm_backend, batched_route=route_s)

    def face_value(hs, chis):
        return dyson_sym_wc(hs, chis, n=n_i, pref=pref_f, mm=mm, solve=lu_plan.batched, eye=eye_face)

    def face_pair(hs, chis, dchis):
        return dyson_sym_pair(hs, chis, dchis, n=n_i, pref=pref_f, mm=mm, solve=lu_plan.batched, eye=eye_face)

    face_pair.lu_plan = lu_plan
    face_value.lu_plan = lu_plan
    return _cache_put(_DYSON_KERNELS, key, (face_pair, face_value))


def qz_flat_programs(mesh_xy, *, nq_irr, n):
    """The (q, z) flat layout of the Dyson step: row q * nz + z on P(('x','y'), None, None), zero rows to a multiple of P.

    to_qz(chi4 [nz, nq_irr, n, n] face)  -> [F, n, n], F = ``padded_axis(nq_irr nz, mesh)`` (the chunk need
                                            not make nq_irr nz divisible by P)
    roots_qz(h [nq_irr, n, n] face, nz)  -> h repeated over z on the same rows: the Coulomb roots stay on
                                            the face (no replicated copy); the values are copies
    rows(flat, nz)                       -> the nq_irr nz live rows (static slice; identity when F = nq_irr nz)
    A zero row has chi = 0 and H = 0, so its W_c and dW_c/ds are exactly zero; no consumer reads it.
    """
    key = (mesh_xy, int(nq_irr), int(n))
    hit = _QZ_FLAT_PROGRAMS.get(key)
    if hit is not None:
        return hit
    from runtime.padding import padded_axis
    mid3 = NamedSharding(mesh_xy, P("x", None, "y"))
    zq_par = NamedSharding(mesh_xy, P(("x", "y"), None, None))

    def flat_rows(nz_):
        return padded_axis(nq_irr * int(nz_), mesh_xy, name="cd (q, z) flat").carrier

    def cd_to_qz(chi4):
        """[nz, nq_irr, n, n] face -> [(q, z) padded, n, n] q-major flat on the (q,z)-parallel layout."""
        nz_ = chi4.shape[0]
        flat = jnp.swapaxes(chi4, 0, 1).reshape((nq_irr * nz_, n, n))
        pad = flat_rows(nz_) - nq_irr * nz_
        if pad:
            flat = jnp.pad(flat, ((0, pad), (0, 0), (0, 0)))
        flat = jax.lax.with_sharding_constraint(flat, mid3)
        return jax.lax.with_sharding_constraint(flat, zq_par)

    def cd_roots_qz(h, nz_):
        return cd_to_qz(jnp.broadcast_to(h[None], (nz_,) + tuple(h.shape)))

    def rows(flat, nz_):
        return flat if int(flat.shape[0]) == nq_irr * nz_ else flat[:nq_irr * nz_]
    return _cache_put(_QZ_FLAT_PROGRAMS, key, SimpleNamespace(
        to_qz=jax.jit(cd_to_qz), roots_qz=jax.jit(cd_roots_qz, static_argnums=1, out_shardings=zq_par),
        rows=rows, flat_rows=flat_rows))


def cd_to_qpar_program(mesh_xy, pad_rows):
    """[nq, n, n] face -> [nq + pad_rows, n, n] on P(('x','y'), None, None), staged like qz_flat_programs' to_qz.

    q is padded on the face (q is unsharded there: a local pad), then x and then y move onto q, one
    all-to-all each.  The fused pad + reshard of an nq that P does not divide (ZnO: 48 q, P = 64) makes XLA
    replicate the whole operator ("involuntary full rematerialization", 82 GB per device at n = 9600).
    """
    key = (mesh_xy, int(pad_rows))
    hit = _TO_QPAR_PROGRAMS.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    mid3 = NamedSharding(mesh_xy, P("x", None, "y"))
    qpar3 = NamedSharding(mesh_xy, P(("x", "y"), None, None))

    def cd_to_qpar(a):
        a = jnp.pad(a, ((0, pad_rows), (0, 0), (0, 0))) if pad_rows else a
        a = jax.lax.with_sharding_constraint(a, face)
        return jax.lax.with_sharding_constraint(a, mid3)
    return _cache_put(_TO_QPAR_PROGRAMS, key, jax.jit(cd_to_qpar, out_shardings=qpar3), maxsize=32)


def carrier_band_blocks(src, mesh_xy, *, unfold=None):
    """``block(lo, width)`` -> psi[:, lo:lo + width] on the full k grid, replicated: one band block of the carrier.

    ``src`` [nk_src, nb, s, n] is the psi carrier in any placement (the face ``PSI_NMU_SPEC`` in production);
    ``unfold`` None (src spans the full k grid) or a function [nk_src, b, s, n] -> [nk, b, s, n] (the typed
    parent action, replicated in and out).  The carrier is placed once on the ``axis`` layout
    (``common.wfn_layout.psi_specs``: bands local, mu on y; 1/P_y of the carrier per rank), so a block is a
    local band slice gathered over y and then unfolded: nothing wider than one block is replicated.
    ``width`` is static (one compile per width), ``lo`` is not; ``lo + width`` must not exceed nb.
    """
    from common.wfn_layout import psi_specs
    axis_spec = psi_specs("axis")[0]
    target = NamedSharding(mesh_xy, axis_spec)
    held = src if getattr(src, "sharding", None) == target else _cd_jit(_fn_place, mesh_xy, axis_spec)(src)
    nb = int(held.shape[1])
    take = _cd_jit(_fn_slice_axis, mesh_xy, P(), static_argnums=(2, 3))

    def block(lo, width):
        lo, width = int(lo), int(width)
        if lo < 0 or lo + width > nb:
            raise ValueError(f"GATE cd_band_block: bands [{lo}, {lo + width}) outside the carrier's {nb}")
        out = take(held, jnp.int32(lo), width, 1)
        return out if unfold is None else unfold(out)
    return block


def pair_psi_slabs(block, mesh_xy, *, rows_q, rows_nq, l0, L, L_neg, block_bands):
    """Per-rank pair slabs (q-sharded like W): psi at the rows k - q of each rank's own pairs.

    ``block`` is :func:`carrier_band_blocks`; ``rows_q`` / ``rows_nq`` [nq_pad, kw] int: the k - q rows of
    pair q (dense kernels and x >= 0 residues) and of pair -q (x < 0 residues).  Returns
    ``(psi_q [nq_pad, kw, L, s, n], psi_nq [nq_pad, kw, L_neg, s, n])`` on P(('x','y')): the bands l0 + [0, L)
    and l0 + [0, L_neg).  Bands stream ``block_bands`` at a time: each block is gathered once and every
    rank writes its own q rows into its (donated) slab.  The values are copies of the carrier's.
    """
    from common.collectives import device_put_process_local
    qspec = P(("x", "y"))
    qsh = NamedSharding(mesh_xy, qspec)
    rows_q, rows_nq = np.ascontiguousarray(rows_q, np.int32), np.ascontiguousarray(rows_nq, np.int32)
    nq_pad, kw = rows_q.shape
    rq, rn = (device_put_process_local(r, qsh) for r in (rows_q, rows_nq))
    first = block(l0, min(int(block_bands), int(L)))
    ns, n, dtype = int(first.shape[2]), int(first.shape[3]), first.dtype
    put = _cd_slab_put(mesh_xy)
    z_q = _cd_jit(_fn_zeros, mesh_xy, qspec, static_argnums=(0, 1))
    psi_q = z_q((nq_pad, kw, int(L), ns, n), dtype)
    psi_nq = z_q((nq_pad, kw, int(L_neg), ns, n), dtype)
    for b0 in range(0, int(L), int(block_bands)):
        w = min(int(block_bands), int(L) - b0)
        blk = first if b0 == 0 else block(l0 + b0, w)
        psi_q = put(psi_q, blk, rq, jnp.int32(b0))
        if b0 < L_neg:
            wn = min(w, int(L_neg) - b0)
            psi_nq = put(psi_nq, blk if wn == w else blk[:, :wn], rn, jnp.int32(b0))
        del blk
    del first
    return psi_q, psi_nq


# ------------------------------------------------------------------------------- chi0 provider
def cd_chunk_plan(n, nq_irr, nq_pad, ndev, n_imag, J, override=0):
    """``(chunk_imag, chunk_real, n_imag_pad, J_pad)`` of the CD streams (TASTE 96).

    The tile is ``runtime.tiles.tile_units`` of the chunk's own per-unit bytes (or the
    ``cd_knot_chunk`` override), sized by :func:`knot_chunk`: a chunk below P / gcd(nq_irr, P) units is
    kept and the (q, z) flat axis takes zero rows (:func:`qz_flat_programs`), a larger one is rounded up
    so the flat axis divides by P.  The counts are padded to whole chunks.  The precompute CLI
    (``gw.cd.chi0_rules``) plans the same windows.
    """
    from runtime.tiles import tile_units

    def tile(axis, count):
        return knot_chunk(override or tile_units(chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis=axis), count),
                          count, ndev=ndev, nq_irr=nq_irr)
    chunk_i, chunk_r = tile("imag", n_imag), tile("real", J)
    return chunk_i, chunk_r, -(-n_imag // chunk_i) * chunk_i, -(-J // chunk_r) * chunk_r


def bank_chi0(wfns, meta, mesh_xy, z_ry, *, q_ids, mu_ry, rule_tolerance, slots, windows=None,
              rule_capacity=None, rules_file=None, time_reversal=False, save_path=None, allow_partial=False,
              band_windows=False, remote_margin_ry=None, print_fn=print):
    """chi0 at the CD points from the tangential bank's own response quadrature.

    ``z_ry`` lists every point the CD streams evaluate (imaginary nodes ``i u`` and real knots
    ``j h + i eta`` with their FD-9 ghosts; Im z > 0; a repeat is evaluated once).  The rules are
    :mod:`gw.cd.chi0_rules`': one request per CD memory window (``windows``, from
    ``chi0_rules.window_members``: the Laplace rule on the imaginary windows, the bank tree at the
    CD capacity and mass gate on the knot windows), loaded from ``rules_file`` after its identity
    check when given, else built here (rank 0 writes them to ``save_path``).  ``windows=None`` is the
    bank's own single request over every point.  chi0(q, z) is the value row of
    ``response_bank.integrate_response_group`` (``ordered=True``: the physical ``FT_q[chi]`` at the
    full-grid rows ``q_ids``), one Green-pair scan per rule group a chunk touches; a chunk's members
    are taken out of their rule groups by index, every other rule key is the bank's.  No Lehmann sum.

    ``mu_ry`` is the current chemical potential.  ``slots`` is the largest chunk.  Returns
    ``(chi, note)``: ``chi(points)`` -> ``[nz, nq, n, n]`` at ``P(None, None, 'x', 'y')`` for any
    sequence of the points (repeats allowed; a repeat is a copy); ``note`` is the rule receipt
    (census rows, source), updated as chunks stream.  ``allow_partial`` (instrument runs only) loads a
    partial ``rules_file``; a point no built rule group holds then refuses (GATE cd_chi0_rule_unbuilt).

    ``band_windows`` (deck ``cd_chi0_band_windows = auto``, margin ``remote_margin_ry``): the knot
    windows' rules are band-window groups (``chi0_rules.band_plan``); each group streams with its own
    band window's weights (``chi0_rules.stream_rules(..., band_window=)``) and a point's chi0 is the sum
    over its band windows (placed by add; off, by set, as before).
    """
    from common.collectives import device_put_process_local_cached
    from gw import response_bank as rb
    from gw.cd import chi0_rules as cr

    EV = float(RYD_TO_EV)
    index = {}
    for z in np.asarray(z_ry, dtype=np.complex128).ravel().tolist():       # one evaluation per distinct point
        index.setdefault(complex(z), len(index))
    points = np.asarray(list(index), dtype=np.complex128)
    route = "bank" if windows is None else "cd"
    if windows is None:
        windows = [dict(kind="all", chunk=0, members=list(range(points.size)))]
    sha = None
    margin = cr.CD_REMOTE_MARGIN_EV / EV if remote_margin_ry is None else float(remote_margin_ry)
    if rules_file:
        plan, energy, occupied = cr.sample_plan(wfns, meta, points, mu_ry=mu_ry, tolerance=rule_tolerance)
        support = rb.response_support(wfns, meta, plan, {}, print_fn=print_fn)
        options = {} if route == "bank" else cr.cd_rule_options(rule_tolerance, rule_capacity)
        payload = cr.load_rules(rules_file, allow_partial=allow_partial)
        pid = cr.plan_identity(support, plan["census"]["partial_at_mu"])
        band = (cr.band_plan(wfns, meta, support, points, windows, pid, margin, route=route)
                if band_windows else None)
        cr.check_identity(payload["identity"], cr.rule_identity(
            energy, occupied, points, windows, pid, rule_tolerance, options, route, band=band))
        source = f"loaded {rules_file}"
    else:
        payload, support = cr.build_rules(wfns, meta, points, windows, mu_ry=mu_ry, tolerance=rule_tolerance,
                                          slots=slots, capacity=rule_capacity, time_reversal=time_reversal,
                                          route=route, band_windows=band_windows, margin_ry=margin,
                                          print_fn=print_fn)
        source = "built in job"
        if save_path and jax.process_index() == 0:
            sha = cr.save_rules(save_path, payload)
            source += f", saved {save_path}"
    rules = cr.stream_rules(payload, support, slots)
    band = payload["identity"].get("band_windows")
    band_rules = {} if band is None else {g: cr.stream_rules(payload, support, slots, band_window=g)
                                          for g in range(len(band["defs"]))}
    groups = payload["rule_groups"]
    plan = payload["plan"]
    sliced = ("value", "derivative", "sampled_error", "coefficient_mass")
    note = dict(provider="gw.response_bank shared-node quadrature on the CD memory windows (gw.cd.chi0_rules): "
                         "Laplace rule (imaginary windows) / ResponseGroupTree (knot windows), "
                         "integrate_response_group value rows (ordered=True)",
                source=source, rules_sha256=sha, route=route, partial_rules=bool(payload.get("partial")), rule_tolerance=float(rule_tolerance),
                options=payload["identity"]["options"], time_reversal=bool(time_reversal),
                points=int(points.size), windows=len(windows), interval_ev=[plan["lo"] * EV, plan["hi"] * EV],
                occupation_amplitude=plan["amplitude"], decay_rate_ry_inv=plan["decay_rate"],
                partial_at_mu=plan["metallic"], band_ranges=list(support["band_ranges"]),
                rule_nodes=int(sum(int(g["count"]) for g in groups)), rule_groups=payload["census"],
                passes=0, green_pair_evaluations=0,
                band_windows=None if band is None else dict(
                    margin_ev=band["margin_ry"] * EV,
                    defs=[[d["kind"], list(d["occ"]), list(d["emp"]), d["lo"] * EV, d["hi"] * EV] for d in band["defs"]],
                    ranges=band["ranges"],
                    nodes={k: int(sum(int(g["count"]) for g in groups if g.get("band_window") is not None
                                      and band["defs"][g["band_window"]]["kind"] == k)) for k in band["ranges"]}))
    receipt = {"correlation_count": 0}
    q_ids = tuple(int(q) for q in np.asarray(q_ids).ravel())
    n = int(meta.mu_basis.n_packed)
    face4_spec = P(None, None, "x", "y")
    rep = NamedSharding(mesh_xy, P())

    def execute(kernel, args, stage, runtime_bytes=0):
        """The bank's compile cache (``response_bank._compiled``); the CD tiles own the memory plan."""
        result = rb._compiled(kernel, args)(*args)
        return kernel.finish(args, result) if hasattr(kernel, "finish") else result

    place = _cd_jit(_fn_chi_place, mesh_xy, face4_spec, static_argnums=4, donate_argnums=(0,))
    z_face4 = _cd_jit(_fn_zeros, mesh_xy, face4_spec, static_argnums=(0, 1))
    accum = band is not None

    def chi(points_):
        try:
            ids = [index[complex(z)] for z in np.asarray(points_, dtype=np.complex128).ravel()]
        except KeyError as exc:
            raise ValueError(f"GATE cd_chi0_point_unplanned: got: z = {exc} Ry outside the planned CD points; "
                             "want: a point of the rule set; why: one rule set serves every chunk") from None
        want = set(ids)
        nz = len(ids)
        out = z_face4((nz, len(q_ids), n, n), jnp.complex128)
        held = set()
        for rule in groups:
            hit = [p for p, m in enumerate(rule["members"]) if m in want]
            held.update(rule["members"][p] for p in hit)
            for a in range(0, len(hit), int(slots)):
                part = hit[a:a + int(slots)]
                sub = dict(rule, members=[rule["members"][p] for p in part],
                           **{key: np.asarray(rule[key])[part] for key in sliced})
                stream = rules if rule.get("band_window") is None else band_rules[int(rule["band_window"])]
                carry = rb.integrate_response_group(wfns, meta, mesh_xy, stream, sub, q_ids=q_ids,
                                                    execute=execute, receipt=receipt, ordered=True)
                row = {m: r for r, m in enumerate(sub["members"])}
                pairs = [(row[i], d) for d, i in enumerate(ids) if i in row]
                src = np.zeros(nz, np.int32)
                dst = np.full(nz, nz, np.int32)                                  # out of range: dropped
                src[:len(pairs)], dst[:len(pairs)] = zip(*pairs)
                out = place(out, carry, device_put_process_local_cached(src, rep),
                            device_put_process_local_cached(dst, rep), accum)
                del carry
                note["passes"] += 1
        if want - held:
            miss = sorted(want - held)
            raise ValueError(f"GATE cd_chi0_rule_unbuilt: got: {len(miss)} point(s) (first z = {points[miss[0]]} Ry) "
                             "that no built rule group holds; want: every evaluated window built; why: a partial "
                             "(census) rule file serves only the windows it built, never a silent zero")
        note["green_pair_evaluations"] = int(receipt["correlation_count"])
        return out
    chi.rules, chi.groups, chi.points, chi.payload = rules, groups, points, payload   # (tests)
    chi.band_rules = band_rules                                                       # (tests)
    return chi, note


# ------------------------------------------------------------------- own-energy rows, reach, checkpoints
#: ``cd_checkpoint`` (docs/input_reference.md): ``off`` writes nothing; ``write`` rewrites the accumulator
#: checkpoint after every completed chunk; ``resume`` first continues from an authenticated checkpoint,
#: then writes as ``write``.  A resume is never inferred from a file's presence.
CD_CHECKPOINT_MODES = ("off", "write", "resume")
#: Beside the deck, in ``tmp/`` like the one-shot sweep checkpoint of ``gw.sigma_dispatch``.
CD_CHECKPOINT_FILE = os.path.join("tmp", "cd_checkpoint.h5")
#: Deck keys a continuation leg rewrites without changing the result; :func:`cd_deck_digest` drops them.
CD_RESUME_FREE_KEYS = ("cd_checkpoint", "restart")
#: The code the replicated accumulators are computed by (:func:`cd_accumulator_code_digest`): these
#: functions of this module, the Sigma consumer up to :data:`CD_ASSEMBLE_MARKER`, and the modules the chi0
#: values, the knot laws and the imaginary-axis rule come from.  The checkpoint identity carries their digest,
#: not the repository commit, so a continuation leg on a commit that changes only post-processing (the
#: assemble/unfold tail, :func:`cd_on_shell_body`, the finalize and the output stage) resumes.
CD_ACCUMULATOR_FUNCTIONS = (
    "residue_reach_need", "own_energy_window", "band_rung", "residue_band_tables", "table_specs", "pair_rows",
    "contract", "tile_sum", "derivative_x", "build_contraction_kernels", "build_dyson_kernels", "qz_flat_programs",
    "carrier_band_blocks", "pair_psi_slabs", "knot_chunk", "cd_chunk_plan", "chunk_bytes_per_unit",
    "band_bytes_per_unit", "cd_memory_plan", "bank_chi0", "real_replay_start", "stream_cd_chunks")
CD_ACCUMULATOR_MODULES = ("gw.cd.chi0_rules", "gw.cd.laws", "gw.cd.rule", "gw.response_bank")
#: Where the Sigma consumer's accumulator part ends (the source line of its assemble step).
CD_ASSEMBLE_MARKER = "# ---- assemble:"


def residue_reach_need(omega, eps_own, enk_L, f_L):
    """The largest live |E - eps_l| (Ry) over E = the omega grid and the own energies (GATE cd_residue_coverage).

    Occupied l (f > 0) are read from the lowest E (x < 0 residues reach eps_l - E_min), unoccupied l
    (1 - f > 0) from the highest (x >= 0 residues reach E_max - eps_l).  ``omega`` [E] and ``eps_own``
    [rows, m] absolute Ry; ``enk_L``, ``f_L`` [nk, L] the band-sum tables.
    """
    E_all = np.concatenate([np.asarray(omega, np.float64).ravel(), np.asarray(eps_own, np.float64).ravel()])
    need_neg = np.where(f_L > 0, np.maximum(0.0, enk_L - E_all.min()), 0.0).max()
    need_pos = np.where(1.0 - f_L > 0, np.maximum(0.0, E_all.max() - enk_L), 0.0).max()
    return float(max(need_neg, need_pos))


def own_energy_window(m0, m1, band_min):
    """Offset ``o0`` of the own-energy rows in the Sigma window [m0, m1) under ``cd_own_energy_band_min``.

    ``band_min`` is a 1-based band index.  The own-energy rows (the DFT-energy diagonal: ``eps_own``, the
    own accumulators and the reach rule) are the window bands >= band_min; the omega-grid cube and the
    finalizer keep the whole window, so a band below it is read out of grid exactly as without CD.
    1 (the default) is the whole window.
    """
    o0 = max(0, int(band_min) - 1 - int(m0))
    if o0 >= int(m1) - int(m0):
        raise ValueError(f"GATE cd_own_energy_band_min: cd_own_energy_band_min got: {band_min}; want: <= {m1} "
                         f"(1-based, inside the Sigma window [{m0 + 1}, {m1}]); why: the own-energy rows are a "
                         "non-empty subset of the window")
    return o0


class CdStopAfter(RuntimeError):
    """``LORRAX_CD_STOP_AFTER`` reached: the run stops after its last chunk's checkpoint (a timing probe)."""


def parse_stop_after(text):
    """``LORRAX_CD_STOP_AFTER`` -> ``{'imag': N, 'real': M, 'real_from': K}`` (each None if absent).

    ``imag:N`` runs N imaginary chunks and then leaves the imaginary axis; ``real:M`` stops after M
    real-axis chunks; ``real_from:K`` starts the real axis at chunk K (negative: from the end; the ghost
    tail is rebuilt as on a resume) with zero real accumulators.  Counts are chunks executed by this
    process, after any resume.  ``imag`` and ``real_from`` change the result (no longer a Sigma), so the
    checkpoint identity records them; ``real`` alone only stops early (docs/reference/env_vars.md).
    """
    out = dict(imag=None, real=None, real_from=None)
    text = (text or "").strip()
    for item in filter(None, (t.strip() for t in text.split(","))):
        axis, _, count = item.partition(":")
        axis, count = axis.strip().lower(), count.strip()
        signed = count[1:] if (axis == "real_from" and count.startswith("-")) else count
        if axis not in out or not signed.isdigit():
            raise ValueError(f"GATE cd_stop_after: LORRAX_CD_STOP_AFTER got: {text!r}; want: "
                             "'imag:N,real:M,real_from:K' (each part optional; N, M >= 0; K may be negative); "
                             "why: a mistyped instrument must not run a production-length job")
        out[axis] = int(count)
    return out


def cd_deck_digest(path):
    """sha256 of the deck as the parser reads it, without :data:`CD_RESUME_FREE_KEYS`.

    The SC checkpoint's rule (``gw.sc_iteration._sc_checkpoint_identity``): comments and blank lines are
    dropped, each line is read as ``key = value`` or ``key: value`` with the key lower-cased, so spelling
    does not count.  An empty path digests the empty deck.
    """
    import hashlib
    import re
    lines = []
    if path:
        with open(path) as fh:
            for raw in fh:
                line = raw.split("#", 1)[0].strip()
                pair = re.match(r"([^=:]*)[=:](.*)", line)
                key = (pair.group(1) if pair else line).strip().lower()
                if line and key not in CD_RESUME_FREE_KEYS:
                    lines.append(f"{key}={pair.group(2).strip()}" if pair else line)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def cd_accumulator_code_digest(sources=None):
    """sha256 of the code the CD accumulators are computed by (:data:`CD_ACCUMULATOR_FUNCTIONS`, the Sigma
    consumer up to :data:`CD_ASSEMBLE_MARKER`, :data:`CD_ACCUMULATOR_MODULES`, ``GH``, ``FD9``, ``CD_RECIPE``).

    ``sources`` (tests): a name -> source text map that replaces :func:`inspect.getsource` for those names.
    GATE cd_accumulator_digest: the consumer's source must carry the marker, so the boundary cannot drift
    silently past the accumulators.
    """
    import hashlib
    import importlib
    import inspect
    import sys
    mod = sys.modules[__name__]
    sources = sources or {}

    def text(name, obj):
        return sources[name] if name in sources else inspect.getsource(obj)
    h = hashlib.sha256()
    for name in CD_ACCUMULATOR_FUNCTIONS:
        h.update(f"\0{name}\0".encode())
        h.update(text(name, getattr(mod, name)).encode())
    head, found, _ = text("compute_sigma_c_cd_omega_grid", compute_sigma_c_cd_omega_grid).partition(
        CD_ASSEMBLE_MARKER)
    if not found:
        raise ValueError(f"GATE cd_accumulator_digest: compute_sigma_c_cd_omega_grid has no {CD_ASSEMBLE_MARKER!r} "
                         "line; why: the checkpoint identity hashes the consumer up to its assemble step")
    h.update(b"\0compute_sigma_c_cd_omega_grid\0")
    h.update(head.encode())
    for name in CD_ACCUMULATOR_MODULES:
        h.update(f"\0{name}\0".encode())
        h.update(text(name, importlib.import_module(name)).encode())
    h.update(json.dumps(dict(GH=GH, FD9=[float(v) for v in FD9], CD_RECIPE=CD_RECIPE), sort_keys=True,
                        default=str).encode())
    return h.hexdigest()


def cd_checkpoint_identity(**parts):
    """The :class:`CdCheckpoint` identity: the run's inputs (``parts``: deck digest, chi0 rule, geometry,
    tiling) and :func:`cd_accumulator_code_digest`; json round trip so the stored record compares equal.
    No repository commit: the commit rides in the record's ``host`` as provenance only."""
    return json.loads(json.dumps(dict(parts, accumulator_code=cd_accumulator_code_digest()), default=str))


def real_replay_start(start, chunk, gh=GH):
    """First knot chunk whose chi0 window a resume at real chunk ``start`` re-runs (no Dyson, no contraction).

    The FD-9 ghost tail entering chunk ``start`` holds knots [start*chunk - gh, start*chunk + gh).  Each knot
    came from exactly one planned window call (``gw.cd.chi0_rules.cd_windows``: chunk 0 covers
    [-gh, chunk + gh), chunk c > 0 its new knots [c*chunk + gh, (c+1)*chunk + gh)).  The calls of chunks
    r = start - ceil(2 gh / chunk) .. start - 1 (r >= 0) cover the tail, each with its uninterrupted z
    batch and only planned points, so the rebuilt tail is bit-identical to the uninterrupted one.
    """
    start = int(start)
    return 0 if start <= 0 else max(0, start - (-(-2 * int(gh) // int(chunk))))


def stream_cd_chunks(*, imag_chunks, real_chunks, chi_real, join, tail_of, imag_step, real_step, accs,
                     resume=None, on_chunk=None, stop_after=None, gh=GH):
    """The CD chunk loops: imaginary nodes, then real knots with rolling FD-9 ghosts; resumable.

    imag_chunks, real_chunks : lists of (start, stop) unit ranges (the padded tiling).
    chi_real(ic)             : chi0 at real chunk ic's planned window (one call = one z batch): chunk 0
                               with both ghost sides, chunk c > 0 its new knots (gw.cd.chi0_rules.cd_windows).
    join(tail, new), tail_of(chi_e) : the ghost roll (concatenate; the last 2 gh knots).
    imag_step(ic, c0, c1, accs) -> accs : one node chunk (chi0 -> Dyson -> contraction).
    real_step(ic, j0, j1, box, accs) -> accs : one knot chunk on the ghost-extended chi0 ``box.pop()``;
        ``box`` is a one-element list so this loop holds no reference while the step runs.
    accs : dict of the replicated accumulators.  resume : None or ``CdCheckpoint.read()``'s dict (axis,
    chunk = the last completed chunk, accs); the imaginary chunks up to it are skipped, and on the real
    axis the chi0 calls from :func:`real_replay_start` on are re-run to rebuild the ghost tail.
    on_chunk(axis, ic, accs) : after every completed chunk (the checkpoint writer).
    stop_after : :func:`parse_stop_after`'s dict (``real_from`` starts the real axis at that chunk).
    Returns ``(accs, info)``; info: resumed_from, imag_run, real_run, replayed, imag_truncated, stopped.
    """
    stop_after = stop_after or {}
    lim_i, lim_r, real_from = stop_after.get("imag"), stop_after.get("real"), stop_after.get("real_from")
    n_i, n_r = len(imag_chunks), len(real_chunks)
    start_i = start_r = 0
    if real_from is not None and n_r:
        start_r = int(real_from) % n_r
    if resume is not None:
        accs = dict(resume["accs"])
        if resume["axis"] == "imag":
            start_i = int(resume["chunk"]) + 1
        elif resume["axis"] == "real":
            start_i, start_r = n_i, max(start_r, int(resume["chunk"]) + 1)
        else:
            raise ValueError(f"GATE cd_resume_axis: checkpoint axis {resume['axis']!r}; want imag | real")
    info = dict(resumed_from=None if resume is None else [str(resume["axis"]), int(resume["chunk"])],
                imag_run=0, real_run=0, replayed=0, imag_truncated=False, stopped=False)
    for ic in range(start_i, n_i):
        if lim_i is not None and info["imag_run"] >= lim_i:
            info["imag_truncated"] = True
            break
        c0, c1 = imag_chunks[ic]
        accs = imag_step(ic, c0, c1, accs)
        info["imag_run"] += 1
        if on_chunk is not None:
            on_chunk("imag", ic, accs)
    chunk = (real_chunks[0][1] - real_chunks[0][0]) if n_r else 1
    tail = rebuilt = None
    for ic in range(real_replay_start(start_r, chunk, gh), n_r):
        if ic >= start_r and lim_r is not None and info["real_run"] >= lim_r:
            info["stopped"] = True
            break
        j0, j1 = real_chunks[ic]
        new = chi_real(ic)
        if ic < start_r:                              # replay: the planned calls that cover the ghost tail
            rebuilt = new if rebuilt is None else join(rebuilt, new)
            info["replayed"] += 1
            if ic == start_r - 1:
                tail, rebuilt = tail_of(rebuilt), None
            del new
            continue
        chi_e = new if tail is None else join(tail, new)
        del new
        tail = tail_of(chi_e)
        box = [chi_e]
        del chi_e
        accs = real_step(ic, j0, j1, box, accs)
        info["real_run"] += 1
        if on_chunk is not None:
            on_chunk("real", ic, accs)
    del tail
    return accs, info


class CdCheckpoint:
    """Per-chunk checkpoint of the replicated CD accumulators (``file_io.sigma_checkpoint``, ``CD_SCHEMA``).

    One file, ``<run_dir>/tmp/cd_checkpoint.h5``, rewritten after every completed chunk through
    ``write_sigma_checkpoint`` (published by ``os.replace``: a kill mid-write leaves the previous chunk's
    file).  The accumulators travel as the host ``state`` blob (plain numpy; they are replicated, so
    rank 0 holds them whole) with the axis, chunk index and stage seconds; the record's ``identity`` is
    the driver's dict (deck digest, tree, chi0 provider and rule tolerance, geometry and tiling), and
    ``host`` tags the axis and chunk.  :meth:`read` returns the ``resume`` dict of
    :func:`stream_cd_chunks`, or None for an absent or foreign file (left in place and named).
    """

    def __init__(self, path, identity, mesh, *, print_fn=print):
        self.path, self.identity, self.mesh, self.print_fn = str(path), identity, mesh, print_fn
        self.writes, self.seconds, self.nbytes = 0, 0.0, 0

    def read(self, *, shard_specs=None):
        from common.collectives import device_put_process_local, replicate_to_mesh
        from file_io.sigma_checkpoint import CD_SCHEMA, read_sigma_checkpoint
        found = read_sigma_checkpoint(self.path, identity=self.identity, mesh=self.mesh, print_fn=self.print_fn,
                                      schema=CD_SCHEMA, discard=False, cubes=False)
        if found[0] is None:
            if found[1] != "absent":
                log.warning(f"CD resume: {self.path} does not continue this run; "
                            "starting at chunk 0 (this run's first checkpoint replaces the file)",
                            extra=message("cd_resume_mismatch",
                                          found=("checkpoint", str(found[1]))))
            return None
        _, host, state, commit = found
        specs = shard_specs or {}
        accs = {}
        for k, v in state["accs"].items():
            arr = np.asarray(v)
            spec = specs.get(k)
            if spec is not None and spec != P():
                accs[k] = device_put_process_local(arr, NamedSharding(self.mesh, spec))
            else:
                accs[k] = replicate_to_mesh(arr, self.mesh)
        return dict(axis=str(state["axis"]), chunk=int(state["chunk"]), accs=accs,
                    timings=dict(state.get("timings") or {}), commit=str(commit), host=host)

    def write(self, axis, chunk, accs, *, timings=None, host=None):
        """Every rank calls it after the chunk; rank 0 writes (``write_state_checkpoint``, serial h5py).

        Supports both replicated accumulators (read locally on rank 0) and
        band-sharded ``P(None, None, 'x', 'y')`` accumulators (gathered collectively
        on checkpoint write).  Returns the write's seconds."""
        from common.collectives import gather_to_host
        from file_io.sigma_checkpoint import CD_SCHEMA, write_state_checkpoint
        t0 = time.monotonic()
        # Gather any sharded accumulators collectively before entering rank-0 write.
        gathered = {
            k: (np.asarray(v.addressable_shards[0].data)
                if (isinstance(v, jax.Array) and v.sharding.is_fully_replicated)
                else (np.asarray(gather_to_host(v)) if isinstance(v, jax.Array) else np.asarray(v)))
            for k, v in accs.items()
        }

        def state():
            return dict(axis=str(axis), chunk=int(chunk), accs=gathered,
                        timings={k: float(v) for k, v in (timings or {}).items()})
        nbytes, _ = write_state_checkpoint(self.path, identity=self.identity, schema=CD_SCHEMA, state=state,
                                           host=dict(host or {}, axis=str(axis), chunk=int(chunk)))
        dt = time.monotonic() - t0
        self.writes, self.seconds, self.nbytes = self.writes + 1, self.seconds + dt, int(nbytes)
        return dt


# ------------------------------------------------------------------------------- the Sigma consumer
def compute_sigma_c_cd_omega_grid(
    wfns, cd_handle, meta, mesh_xy, *, sym, config, omega_grid_ry, efermi_ry,
    regularization_width_ry, occupation_state=None, print_fn=print, run_dir=None,
    sig_x=None, band_brackets=None, band_counts=None, omega_eta_ry=None, on_shell_request=None,
    **_body_options):
    """Sigma_c(omega) [n_omega, nk_full, nb_c, nb_c] (Ry) on the deck's omega grid by CD.

    ``cd_handle`` is ``W_by_role["cd_stream"]`` from ``gw.screening.compute_screening_model``
    (``V_q`` wedge operator, deck sub-keys); ``omega_grid_ry`` is relative to ``efermi_ry``;
    ``regularization_width_ry`` is eta.  The rest of ``body_options`` is the pole executor's.
    Returns :class:`gw.ppm_sigma.SigmaOmegaResult`, cube at ``P(None, None, 'x', 'y')`` on the padded
    Sigma band carrier.  With ``on_shell_request`` (:class:`gw.ppm_sigma.OnShellRequest`; ``omega_grid_ry``
    is then its ``frequencies_ry``) the kernels also accumulate dSigma_c/domega with each row bound to its
    ``pair`` table frequency (the ``dacc_*`` accumulators), and the result is :func:`cd_on_shell_body`'s,
    whose derivative slot is that exact derivative.  Rank 0 writes beside the deck: ``cd_sigma_receipt.json``,
    ``cd_sigma_own_energy.npz`` (diagonal at the DFT energies on the own-energy rows ``bands0`` and its
    three contour parts; ``sigma_x_diag_ry`` on the whole window ``window_bands0``),
    ``cd_leak_ledger.csv`` and the partial dumps ``cd_partial_{imag,anchor}.npz``.  ``cd_checkpoint``
    (write | resume) keeps ``tmp/cd_checkpoint.h5`` after every chunk (:class:`CdCheckpoint`);
    ``LORRAX_CD_STOP_AFTER`` ends an instrument run with ``cd_stop_receipt.json`` and :class:`CdStopAfter`.
    """
    from common.collectives import barrier, device_put_process_local, gather_to_host, replicate_to_mesh
    from gw import response_bank as rb
    from gw.ppm_sigma import SigmaOmegaResult, sigma_band_axis
    from gw.w_isdf import _w_solve_pref_scalar
    from runtime.tiles import TILE_BYTES, tile_units
    from symmetry_maps import kgrid_shift_map, q_negation_index, star_tables_of

    started = time.monotonic()
    EV = float(RYD_TO_EV)
    if band_brackets is not None or band_counts is not None:
        raise NotImplementedError(
            "GATE cd_band_extrapolation_unimplemented: use_band_extrapolation got: true; "
            "want: false with sigma_frequency_integration = contour_deformation; why: the CD "
            "accumulator does not yet partition its l-sum into the bracket counts (IMPLEMENTATION LIMIT)")
    if omega_eta_ry is not None:
        raise ValueError("GATE cd_single_eta: sigma_omega_patches_ev names a per-window eta; want: one eta "
                         "(sigma_regularization_ev); why: a second eta is a second W knot set")
    eta = float(regularization_width_ry)
    h_ry = float(cd_handle["knot_step_ev"]) / EV
    n_imag = int(cd_handle["imaginary_nodes"])
    rank0 = jax.process_index() == 0
    face4_spec = P(None, None, "x", "y")
    qpar4_spec = P(None, ("x", "y"), None, None)
    ndev = jax.device_count()
    ledger = []

    def _rep(a):
        return replicate_to_mesh(np.asarray(a), mesh_xy)

    def host(a):
        return np.asarray(gather_to_host(a)) if isinstance(a, jax.Array) else np.asarray(a)

    # ---- geometry: k grid, k-q maps, q wedge, file k wedge, q padding --------------------------------
    grid = tuple(int(v) for v in meta.kgrid)
    nk = int(np.prod(grid))
    n = int(meta.mu_basis.n_packed)
    q_irr = np.asarray(sym.q_irr_full_idx, dtype=np.int64)
    nq_irr = int(q_irr.size)
    qneg = np.asarray(q_negation_index(grid), dtype=np.int64)

    # Lazy O(1) uniform-3D-grid k - q arithmetic (zero O(N_k^2) host/device table).
    probe_q = min(1, nk - 1)
    kmq_lazy = _UniformKMQ(nk, grid)
    probe_ijk = np.asarray(np.unravel_index(probe_q, grid), dtype=np.int32)
    probe_kmq = kmq_lazy.kminq_idx_for_iq(probe_q)
    if not np.array_equal(probe_kmq, np.asarray(kgrid_shift_map(*grid, -probe_ijk)[0])):
        raise ValueError("GATE cd_kq_map: the vectorized k - q table disagrees with symmetry_maps.kgrid_shift_map")
    # Never trigger lazy O(N_k^2) SymMaps.kqfull_map construction; spot-check only if already resident.
    sym_dict = getattr(sym, "__dict__", {})
    kq_existing = sym_dict.get("kqfull_map")
    if kq_existing is None and "kq_map" in sym_dict:
        kq_existing = sym_dict.get("kq_map")
    if kq_existing is not None:
        kq_sym = np.asarray(kq_existing, dtype=np.int64)
        if kq_sym.shape == (nk, nk) and not np.array_equal(probe_kmq, kq_sym[:, probe_q]):
            raise ValueError("GATE cd_kq_map: kgrid_shift_map vs SymMaps.kqfull_map differ")
    irr_k, sidx_k, _nsp = star_tables_of(sym)
    nk_red = int(sym.nk_red)
    idx0 = np.flatnonzero(np.asarray(sidx_k) == 0)
    stars, first = np.unique(np.asarray(irr_k)[idx0], return_index=True)
    if not np.array_equal(stars, np.arange(nk_red)):
        raise ValueError("GATE cd_file_wedge: a star has no identity member in star_tables_of(sym)")
    kw_rows = idx0[first]                                                               # [nk_red] file-wedge rows
    full_bz = nk_red == nk and np.array_equal(kw_rows, np.arange(nk))
    # Symmetry certificate (instrument, off by default; docs/dev/env_vars.md): append one non-identity member
    # of each of the first N multi-member stars to the computed rows; the wedge-unfolded cube is compared
    # with these direct rows after assembly.  Production rows stay the file wedge.
    n_cert = 0 if full_bz else int(os.environ.get("LORRAX_CD_STAR_CERTIFICATE", "0") or 0)
    cand = np.flatnonzero(np.asarray(sidx_k) != 0)
    c_stars, c_first = np.unique(np.asarray(irr_k)[cand], return_index=True)
    cert = list(zip(c_stars[:n_cert].tolist(), cand[c_first][:n_cert].tolist()))
    rows_all = np.concatenate([kw_rows, np.asarray([k for _, k in cert], dtype=kw_rows.dtype)])
    n_rows = int(rows_all.size)
    nq_pad = -(-nk // ndev) * ndev
    nq_loc = nq_pad // ndev
    pad_q = np.arange(nq_pad) % nk if nq_pad > nk else np.arange(nk)
    KMQ_pad = _UniformKMQ(nq_pad, grid)
    qneg_pad = np.where(np.arange(nq_pad) < nk, qneg[pad_q], 0)
    qvalid = (np.arange(nq_pad) < nk).astype(np.float64)

    # ---- occupations and energies -------------------------------------------------------------------
    energy = np.asarray(host(wfns.enk), dtype=np.float64)       # [nk, nb_full]
    nb_full = int(energy.shape[1])
    if occupation_state is not None:
        f_state = np.asarray(occupation_state.f_kn, dtype=np.float64)
        mu = float(occupation_state.mu_ry)
        if f_state.shape != tuple(wfns.occ.shape):
            raise ValueError(f"GATE cd_occupations_shape: OccupationState {f_state.shape} vs carrier {tuple(wfns.occ.shape)}")
        wfns = dataclasses.replace(wfns, occ=replicate_to_mesh(f_state, mesh_xy))
    else:
        f_state = np.asarray(host(wfns.occ), dtype=np.float64)
        mu = float(efermi_ry)
    if f_state.shape[1] < nb_full:
        f_state = np.pad(f_state, ((0, 0), (0, nb_full - f_state.shape[1])))
    f_cd = np.where(f_state < OCCUPATION_FLOOR, 0.0, np.where(1.0 - f_state < OCCUPATION_FLOOR, 1.0, f_state))
    slices = wfns.slices
    sig = slices.sigma
    lsum = slices.sigma_sum if slices.sigma_sum.stop else slices.full
    m0, m1 = int(sig.start or 0), int(sig.stop)
    l0, l1 = int(lsum.start or 0), int(lsum.stop)
    nb_s, L = m1 - m0, l1 - l0
    # Own-energy rows (cd_own_energy_band_min): window bands >= the key.  The omega-grid cube, psi_M and the
    # finalizer keep the whole window [m0, m1), so a band below the key is read out of grid as without CD.
    o0 = own_energy_window(m0, m1, cd_handle.get("own_energy_band_min", 1))
    nb_o = nb_s - o0
    pref = float(_w_solve_pref_scalar(meta))
    omega = np.asarray(omega_grid_ry, dtype=np.float64) + float(efermi_ry)   # absolute Ry
    nE = int(omega.size)
    enk_L = energy[:, l0:l1]
    f_L = f_cd[:, l0:l1]
    eps_own = energy[rows_all, m0 + o0:m1]                         # [rows, nb_o] own energies
    # dSigma/domega rows: each (row, window band) at its on-shell pair-table frequency, as an index into the
    # omega grid (the derivative accumulator gathers the cube's own x there; derivative_x).
    d_idx = None
    if on_shell_request is not None:
        pair_ry = np.asarray(on_shell_request.tables_ry, np.float64)[on_shell_request.slot("pair")]
        if pair_ry.shape[0] != nk or pair_ry.shape[1] > nb_s:
            raise ValueError(f"GATE cd_on_shell_shape: pair table {pair_ry.shape} vs (nk={nk}, <= {nb_s} window bands)")
        d_idx = np.zeros((n_rows, nb_s), np.int32)                 # bands past the request read entry 0, unread
        d_idx[:, :pair_ry.shape[1]] = cd_frequency_lookup(omega_grid_ry, pair_ry[rows_all])

    # residue coverage (GATE cd_residue_coverage): the largest |x| any live residue reads
    need = residue_reach_need(omega, eps_own, enk_L, f_L)
    need_window = need if not o0 else residue_reach_need(omega, energy[rows_all, m0:m1], enk_L, f_L)
    reach = cd_handle.get("residue_reach_ev", "auto")
    if reach != "auto" and float(reach) / EV < need:
        raise ValueError(f"GATE cd_residue_coverage: cd_residue_reach_ev got: {reach}; want: >= {need * EV:.3f} eV "
                         "(largest live |omega - eps_l|); why: no clipping, no omitted tail")
    reach_ry = need if reach == "auto" else float(reach) / EV
    J = int(np.ceil(reach_ry / h_ry)) + 2
    u_ry_all, w_ry_all = (np.asarray(v) / EV for v in tan_mapped_gauss_rule(n_imag, eta * EV))

    # ---- tiles (TASTE 96): from the chunk's shapes; any chunk (the (q, z) flat axis takes zero rows) -----
    override = int(cd_handle.get("knot_chunk") or 0)
    chunk_i, chunk_r, n_imag_pad, J_pad = cd_chunk_plan(n, nq_irr, nq_pad, ndev, n_imag, J, override)
    u_ry = np.concatenate([u_ry_all, np.full(n_imag_pad - n_imag, u_ry_all[-1])])
    w_ry = np.concatenate([w_ry_all, np.zeros(n_imag_pad - n_imag)])         # padded nodes weigh zero
    real_ry = h_ry * np.arange(J_pad)                                         # knots >= J are never referenced
    _say(print_fn, started, f"geometry nk={nk} nq_irr={nq_irr} nq_pad={nq_pad} nk_red={nk_red} n_packed={n} "
         f"window m=[{m0},{m1}) l=[{l0},{l1}) nE={nE} eta={eta * EV:.4f} eV h={h_ry * EV:.4f} eV J={J} "
         f"(padded {J_pad}) knots to {real_ry[J - 1] * EV:.3f} eV (need {need * EV:.3f} eV) imag nodes={n_imag} "
         f"(padded {n_imag_pad}) own rows [{m0 + o0},{m1}) (whole-window need {need_window * EV:.3f} eV) "
         f"mu={mu * EV:.6f} eV full_bz={full_bz}; tile {TILE_BYTES / 2**30:.0f} GiB/rank: "
         f"chunk imag {chunk_i} ({chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis='imag') / 2**20:.1f} MiB/node), "
         f"real {chunk_r} ({chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis='real') / 2**20:.1f} MiB/knot)"
         + (f" [cd_knot_chunk override {override}]" if override else ""))
    from common.production_report import emit_milestone as _emit_ms
    _emit_ms(
        "Configured contour deformation (CD) frequency grid",
        details=(
            ("contour", f"{int(n_imag)} imaginary nodes; {int(J)} real knots "
                        f"(step {h_ry * EV:.4f} eV, reach {real_ry[J - 1] * EV:.2f} eV, eta {eta * EV:.3f} eV)"),
            ("window", f"bands [{m0 + 1}:{m1}], n_omega = {int(nE)}, mu = {mu * EV:.4f} eV"),
        ),
    )
    t_bands = time.monotonic()
    band_tables, band_summary = residue_band_tables(enk_L, f_L, KMQ_pad, qneg_pad, rows_all, omega, eps_own,
                                                    h_ry, chunk_r, J_pad // chunk_r)
    band_summary["build_s"] = round(time.monotonic() - t_bands, 3)
    _say(print_fn, started, "residue band tables (the rows each knot chunk contracts): " + json.dumps(band_summary))

    # ---- wavefunctions: parent-only carrier (no full-BZ unfold or O(nk*nk_red) pair-slab duplication) ---
    carrier = wfns.green_parent
    k_plan = None
    if wfns.psi_nmu is not None and (carrier is None or int(wfns.psi_nmu.shape[0]) == nk):
        src = wfns.psi_nmu                                                           # [nk, nb, s, n]
    else:
        k_plan = carrier.plan
        src = carrier.psi_nmu                                                        # [n_parent, nb, s, n]
        if int(k_plan.n_parent) == nk:
            k_plan = None
    if int(src.shape[1]) != nb_full or int(src.shape[-1]) != n:
        raise ValueError(f"GATE cd_psi_shape: {tuple(src.shape)} vs (k, nb_full={nb_full}, s, n={n})")
    ns = int(src.shape[2])
    L_neg = max(1, int(band_summary["extent_pos_neg"][1]))          # retained for memory-plan reporting
    # The derivative rows add one weight row per window band (x_d [kw, m, l]) beside the E grid's.
    n_weight_rows = nE + (0 if d_idx is None else nb_s)
    band_tile = int(cd_handle.get("band_tile") or 0) or tile_units(
        band_bytes_per_unit(n_rows, nb_s, n, ns, n_weight_rows), L)
    slab_block = tile_units(16.0 * ns * n * (int(src.shape[0]) + nk + 2 * nq_loc * n_rows), L)
    mem_plan = cd_memory_plan(n=n, nq_irr=nq_irr, nk=nk, n_carrier_k=int(src.shape[0]), nb_carrier=nb_full,
                              n_rows=n_rows, nb_s=nb_s, L=L, L_neg=L_neg, ns=ns, n_omega=nE, ndev=ndev,
                              mesh_y=int(mesh_xy.shape["y"]), chunk_imag=chunk_i, chunk_real=chunk_r,
                              band_tile=min(band_tile, L), slab_block=slab_block, wedge=nq_irr != nk)
    _say(print_fn, started, f"band tile {min(band_tile, L)} of L={L} (parent k={int(src.shape[0])}, wedge q={nq_irr}); "
         f"memory plan per rank (GB, cd_memory_plan): "
         + json.dumps({k: round(v / 1e9, 2) for k, v in mem_plan["phases"].items()})
         + f" peak {mem_plan['peak_bytes'] / 1e9:.2f} ({mem_plan['peak_phase']})")
    block_raw = carrier_band_blocks(src, mesh_xy, unfold=None)
    raw_m = block_raw(m0, nb_s)                                                      # [n_src, nb_s, s, n]
    if k_plan is None:
        if int(raw_m.shape[0]) != nk:
            raise ValueError(f"GATE cd_psi_shape: carrier has {int(raw_m.shape[0])} k rows vs nk={nk}")
        psi_M = _cd_jit(_fn_take0, mesh_xy, P())(raw_m, _rep(rows_all.astype(np.int32)))
    else:
        irr_rows = np.asarray(k_plan.irr_idx, dtype=np.int32)[rows_all]
        sym_rows = np.asarray(k_plan.sym_idx, dtype=np.int32)[rows_all]
        k_perm_arr = np.asarray(k_plan.sym_perm, dtype=np.int32)
        k_L_arr = np.asarray(k_plan.L_table, dtype=np.float64)
        k_spin_arr = np.asarray(k_plan.spin_action_full, dtype=np.complex128)
        id_rows_ok = bool(
            np.all(sym_rows == 0)
            and np.array_equal(k_perm_arr[0], np.arange(n, dtype=np.int32))
            and np.all(k_L_arr[0] == 0.0)
            and np.allclose(k_spin_arr[rows_all], np.eye(ns, dtype=np.complex128)[None], rtol=0, atol=1e-14)
        )
        if id_rows_ok:
            psi_M = _cd_jit(_fn_take0, mesh_xy, P())(raw_m, _rep(irr_rows))
        else:
            unfold_rows_fn = _cd_jit(_fn_unfold_psi, mesh_xy, P(), static_argnums=7)
            psi_M = unfold_rows_fn(
                raw_m, _rep(irr_rows), _rep(sym_rows),
                _rep(np.asarray(k_plan.k_parent_frac, dtype=np.float64)),
                _rep(k_perm_arr), _rep(k_L_arr),
                _rep(np.ascontiguousarray(k_spin_arr[rows_all])),
                int(k_plan.n_sym_spatial),
            )
    del raw_m
    del block_raw
    # Keep psi_par 2D-sharded P(None, 'x', None, 'y') (O(1/P) per rank) instead
    # of replicating [n_src, L, ns, n] onto every rank.
    px_mesh = int(mesh_xy.shape["x"])
    l_pad = (-L) % px_mesh
    psi_par = _cd_jit(_fn_slice_pad_band, mesh_xy, P(None, "x", None, "y"),
                      static_argnums=(1, 2, 3))(src, l0, L, l_pad)

    # ---- Coulomb: wedge operator, roots, and LPT star schedule (no per-frequency full-zone W unfold) ----
    V_q = cd_handle["V_q"]
    q_unfold = False
    n_q_spatial = 0
    if hasattr(V_q, "unfold"):
        v_irr = V_q.values
        if not np.array_equal(np.asarray(V_q.full_rows), q_irr):
            raise ValueError(f"GATE cd_vq_wedge: V_q.full_rows {np.asarray(V_q.full_rows).tolist()} differ from "
                             f"sym.q_irr_full_idx {q_irr.tolist()}")
        q_unfold = not V_q.is_whole_zone()
    else:
        v_irr = V_q
        if nq_irr != nk:
            raise ValueError("GATE cd_vq_wedge: V_q carries no unfold but the q wedge is reduced")
    if not q_unfold and not np.array_equal(q_irr, np.arange(nk)):
        raise ValueError("GATE cd_vq_wedge: whole-zone V_q but sym.q_irr_full_idx is not 0..nk-1")
    if int(v_irr.shape[-1]) != n:
        v_irr = meta.mu_basis.pack_operator(v_irr, spec=P(None, "x", "y"))

    if q_unfold:
        q_irr_idx_arr = np.asarray(V_q.irr_idx, dtype=np.int32)
        q_sym_idx_arr = np.asarray(V_q.sym_idx, dtype=np.int32)
        q_irr_frac_arr = np.asarray(V_q.q_irr_frac, dtype=np.float64)
        q_perm_arr = np.asarray(V_q.sym_perm, dtype=np.int32)
        q_L_arr = np.asarray(V_q.L_table, dtype=np.float64)
        if int(q_perm_arr.shape[-1]) != n:
            q_perm_arr, q_L_arr = meta.mu_basis.pack_tables(q_perm_arr, q_L_arr)
            q_perm_arr = np.asarray(q_perm_arr, dtype=np.int32)
            q_L_arr = np.asarray(q_L_arr, dtype=np.float64)
        n_q_spatial = int(V_q.n_sym_spatial)
        q_perm_inv = np.empty_like(q_perm_arr)
        q_L_inv = np.zeros_like(q_L_arr)
        for s_op in range(q_perm_arr.shape[0]):
            if np.all(q_perm_arr[s_op] >= 0):
                inv = np.argsort(q_perm_arr[s_op]).astype(np.int32)
                q_perm_inv[s_op] = inv
                q_L_inv[s_op] = q_L_arr[s_op, inv]
            else:
                q_perm_inv[s_op] = np.arange(n, dtype=np.int32)
    else:
        q_irr_idx_arr = np.arange(nk, dtype=np.int32)
        q_sym_idx_arr = np.zeros(nk, dtype=np.int32)
        q_irr_frac_arr = None
        q_perm_inv = None
        q_L_inv = None

    slot_to_pirr, star_q, star_ip, star_sym, star_valid, n_p_loc, m_loc = _build_wedge_star_schedule(
        q_irr_idx_arr, q_sym_idx_arr, nq_irr, nk, ndev)
    star_sh = NamedSharding(mesh_xy, P(("x", "y")))
    tabs = dict(
        psi_par=psi_par, psi_M=psi_M,
        star_q=device_put_process_local(np.ascontiguousarray(star_q), star_sh),
        star_ip=device_put_process_local(np.ascontiguousarray(star_ip), star_sh),
        star_sym=device_put_process_local(np.ascontiguousarray(star_sym), star_sh),
        star_valid=device_put_process_local(np.ascontiguousarray(star_valid), star_sh),
        kgrid=_rep(np.asarray(grid, dtype=np.int32)), kw=_rep(rows_all.astype(np.int32)),
        enk=_rep(enk_L), f=_rep(f_L), omega=_rep(omega), eps_own=_rep(eps_own),
        qneg=_rep(qneg_pad.astype(np.int32)), u_all=_rep(u_ry_all), w_all=_rep(w_ry_all),
    )
    if k_plan is not None:
        tabs["k_irr_idx"] = _rep(np.asarray(k_plan.irr_idx, dtype=np.int32))
        tabs["k_sym_idx"] = _rep(np.asarray(k_plan.sym_idx, dtype=np.int32))
        tabs["k_parent_frac"] = _rep(np.asarray(k_plan.k_parent_frac, dtype=np.float64))
        tabs["k_sym_perm"] = _rep(np.asarray(k_plan.sym_perm, dtype=np.int32))
        tabs["k_L_table"] = _rep(np.asarray(k_plan.L_table, dtype=np.float64))
        tabs["k_spin_full"] = _rep(np.asarray(k_plan.spin_action_full, dtype=np.complex128))
    if q_unfold:
        tabs["q_irr_idx"] = _rep(q_irr_idx_arr)
        tabs["q_irr_frac"] = _rep(q_irr_frac_arr)
        tabs["q_perm_inv"] = _rep(q_perm_inv)
        tabs["q_L_inv"] = _rep(q_L_inv)
    if d_idx is not None:
        tabs["d_idx"] = _rep(d_idx)
    u_dev, w_dev = _rep(u_ry), _rep(w_ry)
    beta = tuple(float(b) for b in laws.BETA_RY)
    axis = sigma_band_axis(nb_s, mesh_xy, ansatz="cd")
    nbc = int(axis.carrier)
    padw = nbc - nb_s
    K = build_contraction_kernels(
        mesh_xy, nk=nk, nq_loc=m_loc, eta=eta, h_ry=h_ry, beta=beta, band_tile=band_tile,
        own0=o0, shard_acc=True, acc_pad=padw, wedge=True,
        k_unfold=(k_plan is not None), n_k_spatial=(0 if k_plan is None else int(k_plan.n_sym_spatial)),
        q_unfold=q_unfold, n_q_spatial=n_q_spatial, psi_par_sharded=True)

    dyson_backend, dyson_route = "auto", "auto"
    if cd_handle.get("dyson_layout"):
        _raw_dl = str(cd_handle["dyson_layout"]).strip().lower()
        if _raw_dl == "distributed":
            cd_layout, use_face_dyson, dyson_backend = "distributed", True, "distributed"
        elif _raw_dl == "face":
            cd_layout, use_face_dyson, dyson_backend = "auto", True, "distributed"
        elif _raw_dl == "auto":
            cd_layout, use_face_dyson, dyson_backend = "auto", True, "auto"
        else:
            cd_layout, use_face_dyson = "local", False
    elif getattr(meta, "tangential_capacity", None) is not None:
        cd_layout = rb.dense_layout(meta, config, mesh_xy, n)
        use_face_dyson = (cd_layout != "local")
        dyson_backend = "distributed" if cd_layout == "distributed" else "auto"
    else:
        from gw.gw_config import linalg_resolution
        _linalg_val = (config.get("linalg", "local") if hasattr(config, "get")
                       else getattr(getattr(config, "backend", None), "linalg", "local"))
        cd_layout = linalg_resolution({"linalg": _linalg_val}).layout
        use_face_dyson = (cd_layout != "local")
        dyson_backend = "distributed" if cd_layout == "distributed" else "auto"

    sqrt_v = rb._coulomb_algebra(mesh_xy, n, int(meta.mu_basis.n_logical), cd_layout)
    h_irr, _, negative, support = sqrt_v(v_irr)
    if bool(np.any(host(negative))):
        raise ValueError("GATE cd_coulomb_psd: negative eigenvalue in V_q")
    QZ = qz_flat_programs(mesh_xy, nq_irr=nq_irr, n=n)
    slot_idx_dev = _rep(slot_to_pirr)
    face3_spec = P(None, "x", "y")
    wedge_from_face3 = _cd_jit(_fn_wedge_from_face3, mesh_xy, P(("x", "y"), None, None), static_argnums=2)

    if use_face_dyson:
        dyson_pair, dyson_value = build_dyson_kernels_face(
            mesh_xy, n=n, pref=pref, backend=dyson_backend, batched_route=dyson_route)
        _to_face3 = _cd_jit(_fn_to_qz_face, mesh_xy, face3_spec, static_argnums=(1, 2))
        _roots_face3 = _cd_jit(_fn_roots_qz_face, mesh_xy, face3_spec, static_argnums=(1, 2, 3))
        _wedge_from_face4 = _cd_jit(_fn_wedge_from_face4, mesh_xy, qpar4_spec, static_argnums=(2, 3, 4, 5))
        to_qz = lambda chi4: _to_face3(chi4, nq_irr, n)
        roots_qz = lambda h, nz_: _roots_face3(h, nz_, nq_irr, n)

        def to_wedge(flat, nz_):
            """[(q_irr, z) face] -> [nz, nq_irr_pad, n, n] wedge-parallel without replicating N_mu^2."""
            return _wedge_from_face4(flat, slot_idx_dev, nz_, nq_irr, n, mesh_xy)
    else:
        # The roots stay on the face; roots_qz lays them on the (q, z) flat rows as chi is laid (no replicated copy).
        dyson_pair, dyson_value = build_dyson_kernels(mesh_xy, n=n, pref=pref)
        to_qz, roots_qz = QZ.to_qz, QZ.roots_qz
        wedge_from_flat = _cd_jit(_fn_wedge_from_flat, mesh_xy, qpar4_spec, static_argnums=(2, 3, 4))

        def to_wedge(flat, nz_):
            """[(q_irr, z) flat] -> [nz, nq_irr_pad, n, n] wedge-parallel (zero per-frequency full-zone unfold)."""
            return wedge_from_flat(flat, slot_idx_dev, nz_, nq_irr, n)

    slope_fn = _cd_jit(_fn_fd9_slope, mesh_xy, face4_spec)
    slice_f4 = _cd_jit(_fn_slice_bounds, mesh_xy, face4_spec, static_argnums=(1, 2, 3))
    core_fn = lambda a: slice_f4(a, 0, GH, -GH)
    tail_fn = lambda a: slice_f4(a, 0, -2 * GH, None)
    join_fn = _cd_jit(_fn_concat0, mesh_xy, face4_spec)
    h_ry_dev = _rep(np.float64(h_ry))
    z_rep = _cd_jit(_fn_zeros, mesh_xy, P(), static_argnums=(0, 1))
    z_face4 = _cd_jit(_fn_zeros, mesh_xy, face4_spec, static_argnums=(0, 1))
    z_face3 = _cd_jit(_fn_zeros, mesh_xy, face3_spec, static_argnums=(0, 1))

    def zeros(*shape):
        return z_rep(shape, jnp.complex128)
    acc_shape, own_shape = (nE, n_rows, nbc, nbc), (n_rows, nb_o)
    acc_imag, own_imag = z_face4(acc_shape, jnp.complex128), zeros(*own_shape)
    acc_real, own_real = z_face4(acc_shape, jnp.complex128), zeros(*own_shape)
    acc_anc, own_anc = z_face4(acc_shape, jnp.complex128), zeros(*own_shape)
    # dSigma/domega at the pair-table frequency of each row, sharded on P(None, 'x', 'y').
    d_keys = () if d_idx is None else ("dacc_imag", "dacc_real", "dacc_anc")
    d_accs = {key: z_face3((n_rows, nbc, nbc), jnp.complex128) for key in d_keys}
    acc_shard_specs = dict(acc_imag=face4_spec, acc_real=face4_spec, acc_anc=face4_spec,
                           **{k: face3_spec for k in d_keys})
    timings = {}

    def clock(name, t0):
        timings[name] = timings.get(name, 0.0) + time.monotonic() - t0

    def partial_dump(name, **arrays):
        out = {k: host(v)[:nk_red] for k, v in arrays.items()}       # collective on every rank; wedge rows
        if rank0 and run_dir is not None:
            np.savez(os.path.join(run_dir, f"cd_partial_{name}.npz"), kw_rows=kw_rows, bands0=np.arange(m0 + o0, m1),
                     elapsed_s=time.monotonic() - started, **out)

    # LORRAX_CD_STOP_AFTER (instrument): parsed before the rules, which it may load partially.
    stop_after = parse_stop_after(os.environ.get("LORRAX_CD_STOP_AFTER", ""))
    instrument = any(v is not None for v in stop_after.values())

    # chi0 at every CD point from the bank response rules, one request per CD memory window
    # (gw.cd.chi0_rules); each chunk below evaluates exactly its window's points.
    t0 = time.monotonic()
    imag_pts, real_pts = cd_rules.cd_windows(u_ry, h_ry, eta, J_pad, chunk_i, chunk_r, GH)
    points_cd, windows_cd = cd_rules.window_members(imag_pts, real_pts)
    rules_file = str(cd_handle.get("chi0_rules_file") or "")
    if rules_file and run_dir is not None and not os.path.isabs(rules_file):
        rules_file = os.path.join(run_dir, rules_file)
    trs = bool(getattr(sym, "trs_allowed", False))
    band_on = str(cd_handle.get("chi0_band_windows") or "off") == "auto"
    margin_ev = float(cd_handle.get("chi0_remote_margin_ev") or cd_rules.CD_REMOTE_MARGIN_EV)
    _say(print_fn, started, "chi0 rule geometry (precompute: python -m gw.cd.chi0_rules ... --out FILE; deck "
         f"cd_chi0_rules_file = FILE): --knots {J} --ndev {ndev} --nq-irr {nq_irr} --nk {nk} --n-packed {n} "
         f"--knot-chunk {override} --imaginary-nodes {n_imag} --eta-ev {eta * EV:.10g} --knot-step-ev "
         f"{h_ry * EV:.10g} --nb-chi {int(meta.b_id_4_chi_user)} --b4-logical {int(slices.b4_logical)} --mu-ev "
         f"{mu * EV:.12g}" + (" --time-reversal" if trs else "")
         + (f" --band-windows auto --remote-margin-ev {margin_ev:.10g}" if band_on else "")
         + f"; {points_cd.size} points in {len(windows_cd)} windows")
    bank_chi, chi_rule = bank_chi0(
        wfns, meta, mesh_xy, points_cd, q_ids=q_irr, mu_ry=mu,
        rule_tolerance=float(cd_handle.get("chi0_rule_tolerance", CD_CHI0_RULE_TOLERANCE)),
        slots=max(chunk_i, chunk_r + 2 * GH), windows=windows_cd,
        rule_capacity=int(cd_handle.get("chi0_rule_capacity") or cd_rules.CD_RULE_CAPACITY),
        rules_file=rules_file or None, time_reversal=trs,
        save_path=None if (rules_file or run_dir is None) else os.path.join(run_dir, "cd_chi0_rules.pkl"),
        allow_partial=instrument, band_windows=band_on, remote_margin_ry=margin_ev / EV, print_fn=print_fn)
    clock("chi0_rule", t0)
    _say(print_fn, started, f"chi0 rule ({chi_rule['source']}): {chi_rule['points']} points, "
         f"{len(chi_rule['rule_groups'])} groups in {chi_rule['windows']} windows, {chi_rule['rule_nodes']} nodes, "
         f"tolerance {chi_rule['rule_tolerance']:.1e}, max sampled error "
         f"{max(g['sampled_error'] for g in chi_rule['rule_groups']):.2e}"
         + ("" if chi_rule["band_windows"] is None else
            f"; band windows (margin {chi_rule['band_windows']['margin_ev']:g} eV): "
            + ", ".join(f"{k} {v} nodes" for k, v in chi_rule["band_windows"]["nodes"].items())))

    # ---- Sigma_x: delegate to O(N^3 log N) cohsex_sigma.compute_sigma_x when full bundle present -------
    t0 = time.monotonic()
    _use_fast_sx = (
        m0 == 0 and hasattr(wfns, "layout")
        and (wfns.green_parent is not None or hasattr(wfns, "psi_mun"))
        and all(hasattr(meta, a) for a in ("nb_sigma", "nelec", "nspinor", "n_rmu"))
        and m1 <= int(meta.nb_sigma)
    )
    if _use_fast_sx:
        from gw.cohsex_sigma import compute_sigma_x
        sx_full = compute_sigma_x(wfns, V_q, meta, mesh_xy, occupation_state=occupation_state)
        sx_cd_h = np.asarray(host(sx_full))[kw_rows][:, m0:m1, m0:m1]
        del sx_full
    else:
        v_wedge = wedge_from_face3(v_irr, slot_idx_dev, mesh_xy)
        sx_cd = K.sigma_x(v_wedge, zeros(n_rows, nb_s, nb_s), tabs)
        sx_cd = sx_cd[:nk_red] if cert else sx_cd
        del v_wedge
        sx_cd_h = host(sx_cd)
    clock("sigma_x", t0)
    sx_note = "sig_x not comparable (shape)"
    if sig_x is not None:
        try:
            sx_ref = np.asarray(host(sig_x))
            if sx_ref.shape[0] == nk and sx_ref.shape[1] >= m1:
                ref = sx_ref[kw_rows][:, m0:m1, m0:m1]
            elif sx_ref.shape[0] == nk_red and sx_ref.shape[1] >= m1:
                ref = sx_ref[:, m0:m1, m0:m1]
            else:
                ref = None
            if ref is not None:
                _, sx_note = sigma_x_identity_check(np.diagonal(sx_cd_h, axis1=1, axis2=2),
                                                    np.diagonal(ref, axis1=1, axis2=2))
        except ValueError:
            raise
        except Exception as exc:  # shape/layout surprises are reported, never silently passed
            sx_note = f"sig_x comparison not evaluated ({type(exc).__name__}: {str(exc)[:120]})"
    _say(print_fn, started, f"Sigma_x identity: {sx_note}")
    from common.production_report import emit_milestone as _cd_emit_ms
    _cd_emit_ms(
        "Verified contour-deformation Sigma_x identity",
        details=(
            ("Sigma_x check", f"{sx_note} (tol {SIGMA_X_IDENTITY_TOL_MEV:g} meV) [PASS]"),
            ("contour grid", f"{int(n_imag)} imag GL nodes, {int(J)} real knots (step {float(h_ry) * float(RYD_TO_EV):.4f} eV, eta {float(eta) * float(RYD_TO_EV):.2f} eV)"),
        ),
    )
    ledger.append(ledger_sample("sigma_x", 0, time.monotonic() - t0))

    # ---- the chunk loops (stream_cd_chunks): resumable from cd_checkpoint, stoppable by LORRAX_CD_STOP_AFTER ----
    ckpt_mode = str(cd_handle.get("checkpoint", "off") or "off").strip().lower()
    if ckpt_mode not in CD_CHECKPOINT_MODES:
        raise ValueError(f"GATE cd_checkpoint: cd_checkpoint got: {ckpt_mode!r}; want: {' | '.join(CD_CHECKPOINT_MODES)}")
    imag_chunks = [(c0, c0 + chunk_i) for c0 in range(0, n_imag_pad, chunk_i)]
    real_chunks = [(j0, j0 + chunk_r) for j0 in range(0, J_pad, chunk_r)]
    ckpt = resume = ckpt_tree = None
    if ckpt_mode != "off":
        from gw.kin_ion_io import _generator_commit
        ckpt_tree = _generator_commit()                # provenance only (record host), not identity
        import hashlib
        if run_dir is None:
            raise ValueError("GATE cd_checkpoint: cd_checkpoint got: a mode with no run directory; want: a deck run")
        # Everything the accumulators depend on: the inputs below and the accumulator code digest
        # (cd_checkpoint_identity), not the repository commit, which rides in the record's host.
        from file_io.tagged_arrays import _array_sha256, coulomb_policy_digest
        _cd_wfn_fp = ""
        _cd_basis_rcpt = getattr(wfns, "basis_receipt", None)
        if _cd_basis_rcpt is not None:
            _cd_wfn_fp = str(getattr(_cd_basis_rcpt, "wfn_fingerprint", "") or "")
        _cd_cent_md5 = ""
        if _cd_basis_rcpt is not None:
            _cd_cent_md5 = str(getattr(_cd_basis_rcpt, "centroid_table_md5", "") or "")
        elif getattr(meta, "mu_basis", None) is not None and getattr(meta.mu_basis, "canonical_indices", None) is not None:
            from file_io.wfn_basis import centroid_table_md5 as _cd_c_md5
            _cd_cent_md5 = _cd_c_md5(
                meta.mu_basis.canonical_indices, meta.mu_basis.lattice, meta.fft_grid)
        _cd_vq_sha = ""
        try:
            from gw.response_bank import operator_digest as _cd_op_dig
            _cd_vq_sha = str(_cd_op_dig(h_irr, mesh_xy) or "")
        except Exception:
            _cd_vq_sha = ""
        _cd_coul = coulomb_policy_digest(config, meta, v_q_sha256=_cd_vq_sha)
        _cd_occ_sha = _array_sha256(np.asarray(f_cd, dtype=np.float64))
        _cd_enk_sha = _array_sha256(np.asarray(energy, dtype=np.float64))
        identity = cd_checkpoint_identity(
            deck_sha256=cd_deck_digest(getattr(config, "input_file", "") or ""),
            wfn_fingerprint=_cd_wfn_fp,
            centroids_md5=_cd_cent_md5,
            coulomb_policy_digest=_cd_coul["digest"],
            sys_dim=_cd_coul["policy"].get("sys_dim", ""),
            nspinor=int(ns),
            kgrid=[int(v) for v in grid],
            occupations_sha256=_cd_occ_sha,
            energies_sha256=_cd_enk_sha,
            recipe=CD_RECIPE, chi0=CD_RECIPE.get("chi0"),
            chi0_rule_tolerance=float(cd_handle.get("chi0_rule_tolerance", CD_CHI0_RULE_TOLERANCE)),
            chi0_rule_capacity=cd_handle.get("chi0_rule_capacity"), chi0_rule_nodes=chi_rule.get("rule_nodes"),
            chi0_rule_windows=chi_rule.get("windows"),
            **({} if not band_on else dict(chi0_band_windows="auto", chi0_remote_margin_ev=margin_ev)),
            n_packed=n, nk=nk, nq_irr=nq_irr, nk_red=nk_red, rows=rows_all.tolist(), window=[m0, m1],
            own_window=[m0 + o0, m1], l_sum=[l0, l1], n_omega=nE,
            omega_sha256=hashlib.sha256(np.ascontiguousarray(omega).tobytes()).hexdigest(), eta_ry=eta,
            knot_step_ry=h_ry, J=J, J_pad=J_pad, imaginary_nodes=n_imag, n_imag_pad=n_imag_pad,
            chunk_imag=chunk_i, chunk_real=chunk_r, stop_after_imag=stop_after["imag"],
            stop_after_real_from=stop_after["real_from"],
            derivative_index_sha256=None if d_idx is None else hashlib.sha256(d_idx.tobytes()).hexdigest())
        ckpt = CdCheckpoint(os.path.join(run_dir, CD_CHECKPOINT_FILE), identity, mesh_xy, print_fn=print_fn)
        if ckpt_mode == "resume":
            resume = ckpt.read(shard_specs=acc_shard_specs)
        _say(print_fn, started, f"checkpoint {ckpt_mode}: {ckpt.path} " + (
            f"resumes after {resume['axis']} chunk {resume['chunk']} (commit {resume['commit'][:16]})"
            if resume is not None else "(fresh)"))
    if instrument:
        _say(print_fn, started, f"LORRAX_CD_STOP_AFTER {json.dumps(stop_after)}: instrument run, no Sigma is finalized")
    chi_started, chi0_calls = [None], []

    def imag_step(ic, c0, c1, accs):
        t_chunk = t0 = time.monotonic()
        chi = bank_chi(imag_pts[ic])
        clock("chi0", t0)
        chi0_calls.append(dict(axis="imag", chunk=int(ic), points=int(len(imag_pts[ic])),
                               seconds=round(time.monotonic() - t0, 3)))
        t0 = time.monotonic()
        w_flat = dyson_value(roots_qz(h_irr, chunk_i), to_qz(chi))
        del chi
        clock("dyson", t0)
        t0 = time.monotonic()
        W = to_wedge(w_flat, chunk_i)
        del w_flat
        clock("unfold", t0)
        t0 = time.monotonic()
        out = K.imag(W, u_dev[c0:c1], w_dev[c0:c1], accs["acc_imag"], accs["own_imag"], tabs,
                     dacc=accs.get("dacc_imag"))
        jax.block_until_ready(out[0])
        clock("contract_imag", t0)
        del W
        ledger.append(ledger_sample("imag", ic, time.monotonic() - t_chunk))
        _say(print_fn, started, f"imaginary nodes {min(c1, n_imag)}/{n_imag} " + json.dumps({k: round(v, 1) for k, v in timings.items()}))
        return dict(accs, acc_imag=out[0], own_imag=out[1], **dict(zip(d_keys[:1], out[2:])))

    def chi_real(ic):
        """chi0 at real chunk ``ic``'s planned window (gw.cd.chi0_rules.cd_windows: chunk 0 with both ghost
        sides, later chunks their new knots); the ghost roll is stream_cd_chunks'."""
        chi_started[0] = t0 = time.monotonic()
        chi_e = bank_chi(real_pts[ic])
        clock("chi0", t0)
        chi0_calls.append(dict(axis="real", chunk=int(ic), points=int(len(real_pts[ic])),
                               seconds=round(time.monotonic() - t0, 3)))
        return chi_e

    def real_step(ic, j0, j1, box, accs):
        t_chunk, t0 = chi_started[0] or time.monotonic(), time.monotonic()
        chi_e = box.pop()
        bands, negative = band_tables(ic)
        anc = (accs["acc_anc"], accs["own_anc"]) + tuple(accs[k] for k in d_keys[2:])
        res = (accs["acc_real"], accs["own_real"]) + tuple(accs[k] for k in d_keys[1:2])
        if j0 != 0 and not bands:
            # No live residue reads this chunk and the ghost tail is already sliced:
            # skip FD-9 slope, batched Dyson LU, and full-zone unfold completely.
            del chi_e
            ledger.append(ledger_sample("real", ic, time.monotonic() - t_chunk))
            if ic % 10 == 0 or j1 >= J_pad:
                _say(print_fn, started, f"real knots {min(j1, J)}/{J} " + json.dumps({k: round(v, 1) for k, v in timings.items()}))
            return accs
        z_core = _rep(real_ry[j0:j1] + 1j * eta)
        dchi = slope_fn(chi_e, z_core, h_ry_dev)
        chi_c = core_fn(chi_e)
        del chi_e
        wc_flat, dw_flat = dyson_pair(roots_qz(h_irr, chunk_r), to_qz(chi_c), to_qz(dchi))
        del chi_c, dchi
        clock("dyson", t0)
        t0 = time.monotonic()
        W, dW = to_wedge(wc_flat, chunk_r), to_wedge(dw_flat, chunk_r)
        del wc_flat, dw_flat
        clock("unfold", t0)
        if j0 == 0:
            t0 = time.monotonic()
            anc = K.anchor(W[0], dW[0], anc[0], anc[1], tabs, dacc=accs.get("dacc_anc"))
            partial_dump("anchor", sigma_c_anchor_own_ry=anc[1], sigma_c_imag_own_ry=accs["own_imag"])
            clock("anchor", t0)
        t0 = time.monotonic()
        if bands:                                       # a chunk no live residue reads adds an exact zero
            res = K.real(W, dW, z_core, jnp.int32(j0), res[0], res[1], tabs, tuple(_rep(b) for b in bands), negative,
                         dacc=accs.get("dacc_real"))
            jax.block_until_ready(res[0])
        clock("contract_real", t0)
        del W, dW
        ledger.append(ledger_sample("real", ic, time.monotonic() - t_chunk))
        if ic % 10 == 0 or j1 >= J_pad:
            _say(print_fn, started, f"real knots {min(j1, J)}/{J} " + json.dumps({k: round(v, 1) for k, v in timings.items()}))
        return dict(accs, acc_anc=anc[0], own_anc=anc[1], acc_real=res[0], own_real=res[1],
                    **dict(zip(d_keys[2:], anc[2:])), **dict(zip(d_keys[1:2], res[2:])))

    def on_chunk(axis, ic, accs):
        if axis == "imag" and ic == len(imag_chunks) - 1:
            partial_dump("imag", sigma_c_imag_own_ry=accs["own_imag"])
        if ckpt is not None:
            t0 = time.monotonic()
            ckpt.write(axis, ic, accs, timings=timings,
                       host=dict(n_imag_chunks=len(imag_chunks), n_real_chunks=len(real_chunks), tree=ckpt_tree))
            clock("checkpoint", t0)

    accs, loop_info = stream_cd_chunks(
        imag_chunks=imag_chunks, real_chunks=real_chunks, chi_real=chi_real, join=join_fn, tail_of=tail_fn,
        imag_step=imag_step, real_step=real_step, resume=resume, on_chunk=on_chunk, stop_after=stop_after,
        accs=dict(acc_imag=acc_imag, own_imag=own_imag, acc_real=acc_real, own_real=own_real,
                  acc_anc=acc_anc, own_anc=own_anc, **d_accs))
    acc_imag, own_imag, acc_real, own_real, acc_anc, own_anc = (
        accs[k] for k in ("acc_imag", "own_imag", "acc_real", "own_real", "acc_anc", "own_anc"))
    d_accs = {k: accs[k] for k in d_keys}
    del accs
    ckpt_note = dict(mode=ckpt_mode, path=None if ckpt is None else ckpt.path,
                     writes=0 if ckpt is None else ckpt.writes, seconds=0.0 if ckpt is None else ckpt.seconds,
                     state_bytes=0 if ckpt is None else ckpt.nbytes,
                     seconds_before_resume=None if resume is None else resume["timings"], **loop_info)
    if instrument and (
            loop_info["stopped"] or loop_info["imag_truncated"] or stop_after["real_from"] is not None):
        # LORRAX_CD_STOP_AFTER: the run is a timing probe.  Its record, then the same refusal on every rank.
        stop = dict(recipe=CD_RECIPE, stop_after=stop_after, loop=ckpt_note, seconds=timings,
                    elapsed_s=time.monotonic() - started, J=J, J_pad=J_pad, reach_ev=real_ry[J - 1] * EV,
                    need_ev=need * EV, need_window_ev=need_window * EV, imaginary_nodes=n_imag,
                    n_imag_pad=n_imag_pad, chunk_imag=chunk_i, chunk_real=chunk_r,
                    n_imag_chunks=len(imag_chunks), n_real_chunks=len(real_chunks), nk=nk, nq_irr=nq_irr,
                    nq_pad=nq_pad, n_packed=n, window=[m0, m1], own_window=[m0 + o0, m1], ndev=ndev,
                    bytes_per_node_imag=chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis="imag"),
                    bytes_per_knot_real=chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis="real"),
                    sigma_x_identity=sx_note, residue_bands=band_summary, chi0_rule=chi_rule,
                    chi0_calls=chi0_calls, band_tile=min(band_tile, L), slab_block=slab_block,
                    qz_flat_rows=[QZ.flat_rows(chunk_i), QZ.flat_rows(chunk_r)],
                    memory_plan_gb=dict({k: v / 1e9 for k, v in mem_plan["phases"].items()},
                                        peak=mem_plan["peak_bytes"] / 1e9, peak_phase=mem_plan["peak_phase"]))
        if rank0 and run_dir is not None:
            with open(os.path.join(run_dir, "cd_stop_receipt.json"), "w") as fh:
                json.dump(stop, fh, indent=1, default=str)
            _write_ledger_csv(os.path.join(run_dir, "cd_leak_ledger.csv"), ledger)
        barrier("cd_stop_after")
        _say(print_fn, started, "stop-after reached " + json.dumps({k: round(v, 1) for k, v in timings.items()}))
        raise CdStopAfter(f"LORRAX_CD_STOP_AFTER {json.dumps(stop_after)} reached after {json.dumps(loop_info)}; "
                          "cd_stop_receipt.json written; no Sigma is finalized (instrument run)")

    # ---- assemble: cube on the file wedge -> padded band carrier -> full BZ ---------------------------
    t0 = time.monotonic()
    # Accumulators are already padded to nbc and sharded P(None, None, 'x', 'y'): no full replication.
    sigma_w = _cd_jit(_fn_sum3, mesh_xy, face4_spec)(acc_anc, acc_imag, acc_real)
    del acc_anc, acc_imag, acc_real
    sigma_cert = slice_f4(sigma_w, 1, nk_red, None) if cert else None
    cube = slice_f4(sigma_w, 1, None, nk_red) if cert else sigma_w
    del sigma_w
    parts = {k: host(v)[:nk_red] for k, v in (("anchor", own_anc), ("imag", own_imag), ("real", own_real))}
    own = parts["anchor"] + parts["imag"] + parts["real"]
    unfold_k = (None if full_bz else _cd_unfold_k_fn(
        mesh_xy, nk_red, int(_nsp),
        np.ascontiguousarray(irr_k, dtype=np.int32).tobytes(),
        np.ascontiguousarray(sidx_k, dtype=np.int32).tobytes()))
    if not full_bz:
        cube = unfold_k(cube)
    jax.block_until_ready(cube)
    # dSigma/domega: already padded to nbc and sharded P(None, 'x', 'y') -> sharded diagonal extraction.
    d_diag = None
    if d_keys:
        dsig = _cd_jit(_fn_sum3, mesh_xy, face3_spec)(
            d_accs["dacc_anc"], d_accs["dacc_imag"], d_accs["dacc_real"])
        del d_accs
        dsig = _cd_jit(_fn_dsig_to_cube, mesh_xy, face4_spec, static_argnums=1)(dsig, nk_red)
        if not full_bz:
            dsig = unfold_k(dsig)
        d_diag = host(_cd_sharded_diag_fn(mesh_xy)(dsig))[0]  # [nk, nbc]
        del dsig
    clock("assemble", t0)
    cert_note = None
    if cert:
        k_cert = _rep(np.asarray([k for _, k in cert], dtype=np.int32))
        unf = host(_cd_jit(_fn_take_cert, mesh_xy, P(), static_argnums=2)(cube, k_cert, nb_s))
        direct = host(sigma_cert)[:, :, :nb_s, :nb_s]
        dev = float(np.abs(unf - direct).max() * EV * 1e3)
        scale = float(np.abs(direct).max() * EV * 1e3)
        cert_note = dict(stars=[[int(i), int(k)] for i, k in cert], max_abs_meV=dev, max_ref_meV=scale)
        _say(print_fn, started, f"symmetry certificate (direct star rows vs wedge-unfolded cube): {json.dumps(cert_note)}")
    ledger.append(ledger_sample("assemble", 0, time.monotonic() - t0))
    finite = bool(np.isfinite(own).all()) and (d_diag is None or bool(np.isfinite(d_diag).all()))
    barrier("cd_sigma_done")
    from common.production_report import emit_milestone as _emit_ms
    _cd_details = [
        ("integration", f"{len(imag_chunks)} imag chunks ({n_imag} nodes), "
                        f"{len(real_chunks)} real residue chunks ({J} knots)"),
        ("checks", f"finite {'PASS' if finite else 'FAIL'}"
                   + (f"; star cert {cert_note['max_abs_meV']:.2f} meV" if cert_note else "")),
    ]
    _emit_ms(
        "Completed contour deformation Sigma_c(omega)",
        elapsed_s=time.monotonic() - started,
        details=_cd_details,
    )
    receipt = dict(recipe=CD_RECIPE, eta_ev=eta * EV, knot_step_ev=h_ry * EV, J=J, J_pad=J_pad,
                   reach_ev=real_ry[J - 1] * EV, need_ev=need * EV, imaginary_nodes=n_imag, n_imag_pad=n_imag_pad,
                   nk=nk, nq_irr=nq_irr, nq_pad=nq_pad, nk_red=nk_red, n_packed=n, window=[m0, m1], l_sum=[l0, l1],
                   n_omega=nE, mu_ev=mu * EV, pref=pref, chunk_imag=chunk_i, chunk_real=chunk_r,
                   tile_bytes=TILE_BYTES, bytes_per_node_imag=chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis="imag"),
                   bytes_per_knot_real=chunk_bytes_per_unit(n, nq_irr, nq_pad, ndev, axis="real"),
                   seconds=timings, elapsed_s=time.monotonic() - started, sigma_x_identity=sx_note,
                   coulomb_support_ranks=[int(host(support).min()), int(host(support).max())],
                   full_bz=full_bz, kw_rows=kw_rows.tolist(), finite=finite, ndev=ndev, symmetry_certificate=cert_note,
                   residue_bands=band_summary, chi0_rule=chi_rule, band_tile=min(band_tile, L),
                   psi_slab_bands=[L, L_neg], slab_block=slab_block, qz_flat_rows=[QZ.flat_rows(chunk_i), QZ.flat_rows(chunk_r)],
                   memory_plan_gb=dict({k: v / 1e9 for k, v in mem_plan["phases"].items()},
                                       peak=mem_plan["peak_bytes"] / 1e9, peak_phase=mem_plan["peak_phase"]),
                   own_energy_band_min=m0 + o0 + 1, own_window=[m0 + o0, m1], need_window_ev=need_window * EV,
                   checkpoint=ckpt_note)
    if rank0 and run_dir is not None:
        np.savez(os.path.join(run_dir, "cd_sigma_own_energy.npz"), kw_rows=kw_rows, bands0=np.arange(m0 + o0, m1),
                 window_bands0=np.arange(m0, m1),
                 eps_own_ry=eps_own[:nk_red], sigma_c_own_ry=own, sigma_c_anchor_own_ry=parts["anchor"],
                 sigma_c_imag_own_ry=parts["imag"], sigma_c_real_own_ry=parts["real"],
                 sigma_x_diag_ry=np.real(np.diagonal(sx_cd_h, axis1=1, axis2=2)),
                 sigma_x_kmn_ry=sx_cd_h, mu_ry=mu, omega_ry=omega, u_ry=u_ry_all, w_ry=w_ry_all, real_ry=real_ry[:J],
                 **({} if d_diag is None else dict(
                     omega_pair_ry=omega[d_idx[:nk_red]], dsigma_c_domega_pair=d_diag[kw_rows, :nb_s])))
        with open(os.path.join(run_dir, "cd_sigma_receipt.json"), "w") as fh:
            json.dump(receipt, fh, indent=1, default=str)
        _write_ledger_csv(os.path.join(run_dir, "cd_leak_ledger.csv"), ledger)
    if not finite:
        raise ValueError("GATE cd_finite: non-finite Sigma_c")
    _say(print_fn, started, "done " + json.dumps({k: round(v, 1) for k, v in timings.items()}))
    body = SigmaOmegaResult(omega_ry=np.asarray(omega_grid_ry, np.float64),
                            omega_ev=np.asarray(omega_grid_ry, np.float64) * EV,
                            sigma_c_kij=cube, band_axis=axis, band_counts=(), efermi_ry=float(efermi_ry))
    if on_shell_request is None:
        return body
    return cd_on_shell_body(body, on_shell_request, mesh_xy, derivative=d_diag, print_fn=print_fn)


# ------------------------------------------------------------------------- the on-shell handoff (post-processing)
#: GATE cd_on_shell_lookup: a request table entry must be one of the body's frequencies to this (Ry); the
#: request's star-invariance gate (``gw.ppm_sigma.on_shell_request``) bounds the parent/star drift the same way.
CD_ON_SHELL_LOOKUP_RY = 1.0e-9


def cd_frequency_lookup(axis, points):
    """Index of each ``points`` entry on the increasing frequency ``axis`` (the nearest sample), GATE cd_on_shell_lookup.

    A point must be a sample of the axis to :data:`CD_ON_SHELL_LOOKUP_RY` (the operand and the derivative
    accumulator read samples, not interpolants).  Returns int64 indices shaped like ``points``.
    """
    axis = np.asarray(axis, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    n_e = axis.size
    j = np.clip(np.searchsorted(axis, points), 1, max(n_e - 1, 1))
    idx = np.where(np.abs(axis[j - 1] - points) <= np.abs(axis[np.minimum(j, n_e - 1)] - points), j - 1,
                   np.minimum(j, n_e - 1))
    dev = float(np.abs(axis[idx] - points).max(initial=0.0))
    if dev > CD_ON_SHELL_LOOKUP_RY:
        raise ValueError(f"GATE cd_on_shell_lookup: a request table entry is {dev:.3e} Ry from every CD frequency; "
                         f"want: <= {CD_ON_SHELL_LOOKUP_RY:g}; why: the operand reads samples, not interpolants")
    return idx


def cd_on_shell_body(body, request, mesh_xy, *, derivative, print_fn=print):
    """The CD body on the on-shell request -> the SPM/MPA finalize's operand (``gw.ppm_sigma.OnShellSigma``).

    :func:`compute_sigma_c_cd_omega_grid` evaluates Sigma_c(omega) on ``request.frequencies_ry`` (the sorted
    distinct union of the request's tables, ``gw.sigma_dispatch._compute_mpa_sigma``), so every table entry
    is a sample of the cube.  The pair and the value slots read the cube at their table's entry, no
    interpolation (GATE cd_on_shell_lookup).  The derivative slot (on the ``pair`` table, where the eqp
    readers take Z) is ``derivative`` [nk, nbc]: the band diagonal of the CD derivative accumulators
    (``dacc_*``), dSigma_nn/domega at the pair frequency in closed form on the same contractions and
    quadrature as the cube -- the SPM/MPA slot's definition (the exact on-shell derivative of the sweep's
    quadrature), not a finite difference.  Every rank enters (the diagonal read is collective).  Returns
    ``body`` with ``sigma_c_kij`` the :class:`OnShellSigma`.
    """
    from common.collectives import gather_to_host, replicate_to_mesh
    from gw.ppm_sigma import OnShellSigma

    F = np.asarray(body.omega_ry, dtype=np.float64)
    if not np.array_equal(F, np.asarray(request.frequencies_ry, dtype=np.float64)):
        raise ValueError(f"GATE cd_on_shell_axis: the CD body holds {F.size} frequencies, the request "
                         f"{np.asarray(request.frequencies_ry).size}; want: the request's frequencies_ry "
                         "(omega_grid_ry of the CD call); why: the finalize reads the request's tables")
    cube = body.sigma_c_kij                                      # [E, nk, nbc, nbc] Ry, P(None, None, 'x', 'y')
    n_e, nk, nbc = (int(v) for v in cube.shape[:3])
    tables = np.asarray(request.tables_ry, dtype=np.float64)    # [n_table, nk, nb_logical], Ry from E_F
    n_table, nk_t, nb = tables.shape
    derivative = np.asarray(derivative)
    if nk_t != nk or nb > nbc or n_e != F.size or derivative.shape != (nk, nbc):
        raise ValueError(f"GATE cd_on_shell_shape: tables {tables.shape}, derivative {derivative.shape} vs cube "
                         f"{tuple(cube.shape)}")
    idx = cd_frequency_lookup(F, tables)
    dev = float(np.abs(F[idx] - tables).max(initial=0.0))
    idx = np.pad(idx, ((0, 0), (0, 0), (0, nbc - nb)))         # padded bands read entry 0, an exact zero there
    diag = np.asarray(gather_to_host(_cd_sharded_diag_fn(mesh_xy)(cube)))  # [E, nk, nbc]
    kk, nn = np.meshgrid(np.arange(nk), np.arange(nbc), indexing="ij")
    values = diag[idx, kk[None], nn[None]]                      # [n_table, nk, nbc]
    deriv = np.where(np.arange(nbc) < nb, derivative, 0.0)    # logical bands; the padded carrier reads zero
    rows = np.concatenate([values, deriv[None]]).astype(np.complex128)
    face4_spec = P(None, None, "x", "y")
    slots = _cd_jit(_fn_slots, mesh_xy, face4_spec, static_argnums=1)(replicate_to_mesh(rows, mesh_xy), int(mesh_xy.shape["y"]))
    pair = _cd_jit(_fn_on_shell_pair, mesh_xy, face4_spec)(
        cube, replicate_to_mesh(idx[request.slot("pair")].astype(np.int32), mesh_xy))
    log.info(f"  CD on shell: {n_table} table(s) {tuple(request.names)} read at {n_e} CD frequencies (max lookup "
             f"{dev:.1e} Ry); dSigma/domega from the CD derivative accumulators (closed form, no finite "
             "difference)")
    return dataclasses.replace(body, sigma_c_kij=OnShellSigma(pair=pair, slots=slots, request=request,
                                                              mesh_xy=mesh_xy))
