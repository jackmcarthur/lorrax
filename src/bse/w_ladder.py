"""Physical non-TDA ladder density response, W_BSE(z)-v = C (z-H)^-1 B.

At stored +q the two branches are R=(c[k+q],v[k]) and
A=(v[k+q],c[k]), with distinct vertices F_R and F_A. The injection
is [F_R; -F_A]v and the readout is v[F_R^dag,F_A^dag]. Their outer
product supplies all four Hartree blocks. Each statically screened direct
block uses the same physical encode/W-convolution/decode contraction.
No TRS sewing, real-orbital assumption or projection of W(z) is used.

The historical folded RPA representation remains the unchanged default
when include_w=False. A physical payload can also use a zero direct rung
to test the explicit-branch RPA/Dyson identity. Both representations use the
same GMRES, FFT, seed and readout owners and keep pair/centroid arrays
sharded over all processors.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable, Iterable, Optional

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la import lstsq_hessenberg_local
from .bse_gmres import (ensure_W_R, build_preconditioner_diagonal_sharded,
                        ladder_matvec_operands, matvec_operands,
                        _apply_shifted_matvec, _gmres_solve_core,
                        _get_deflation_arnoldi)
from .bse_io import load_bse_data_from_restart_sharded
from .bse_ring_comm import (
    build_bse_ring_matvec_full,
    build_realspace_random_transition_generator,
    build_density_snapshot_operator,
    make_bse_shardings,
)
from .bse_w_exact import (
    _build_rpa_resolvent,
    apply_screening_resolvent_block,
    build_probe_rhs,
    build_finite_q_data,
    _symmetry_tables,
    _get_block_moment_actions,
    _project_screening_actions,
    _get_block_gmres_solver,
    _get_probe_rhs_program,
    _get_branch_projection_program,
)
from common.collectives import gather_to_host
from common.log import get_logger

log = get_logger(__name__)

LADDER_RESPONSE_CONVENTION = "physical-ra-charge-spin-static-head-v3"
LADDER_INTERNAL_HEAD_POLICY = "screened-transfer-gamma-exact-diagonal-v1"


def ladder_static_head_identity(restart_path, input_file, *, cell_volume):
    """Bind the exact internal rung head, separate from the dense W0 body.

    Uses the loader's scalar/override and optical-diagonal owners. Head
    values are Ry bohr^3, volume is bohr^3, and the applied shift is Ry.
    Only the small G=0 vector is hashed on the host; no W/psi is loaded.
    """
    import hashlib
    from file_io.restart_bundle import read_head_metadata
    from .bse_head import _resolve_head_params, q0_head_diagonal

    header = read_head_metadata(restart_path)
    _, whead, volume, _ = _resolve_head_params(
        input_file, header["bare_head"], header["screened_head"], cell_volume)
    if whead is None or volume is None or header["head_vector"] is None:
        raise ValueError("GATE ladder_static_head_identity: missing screened head, volume or G=0 vector")
    value = complex(np.asarray(whead).reshape(-1)[0])
    volume = float(volume)
    grid = tuple(map(int, np.asarray(header["grid"]).reshape(-1)))
    if (not np.isfinite((value.real, value.imag, volume)).all()
            or volume <= 0 or len(grid) != 3 or min(grid) <= 0):
        raise ValueError("GATE ladder_static_head_identity: invalid head, volume or k grid")
    g0 = np.ascontiguousarray(header["head_vector"], dtype=np.complex128)
    return dict(policy=LADDER_INTERNAL_HEAD_POLICY, q0_head="diagonal",
                whead_ry_bohr3=[value.real, value.imag], cell_volume_bohr3=volume,
                kgrid=list(grid), q0_head_ry=q0_head_diagonal(value, volume, np.prod(grid)),
                g0_shape=list(g0.shape), g0_sha256=hashlib.sha256(g0.tobytes()).hexdigest())


def ladder_static_head_identity_live(whead_ry_bohr3, *, cell_volume, kgrid,
                                     head_source: str = "live_rpa_static"):
    """Live in-memory counterpart to :func:`ladder_static_head_identity`."""
    from .bse_head import q0_head_diagonal

    if whead_ry_bohr3 is None or cell_volume is None:
        raise ValueError(
            "GATE ladder_static_head_identity: missing live screened head or cell volume")
    value = complex(whead_ry_bohr3)
    volume = float(cell_volume)
    grid = tuple(map(int, np.asarray(kgrid).reshape(-1)))
    if (not np.isfinite((value.real, value.imag, volume)).all()
            or volume <= 0 or len(grid) != 3 or min(grid) <= 0):
        raise ValueError(
            "GATE ladder_static_head_identity: invalid live head, volume or k grid")
    return dict(policy=LADDER_INTERNAL_HEAD_POLICY, q0_head="diagonal",
                whead_ry_bohr3=[value.real, value.imag], cell_volume_bohr3=volume,
                kgrid=list(grid), q0_head_ry=q0_head_diagonal(value, volume, np.prod(grid)),
                head_source=str(head_source))


@lru_cache(maxsize=16)
def _live_dipole_extract_fn(mesh_xy: Mesh, v_shape: tuple, v0: int, nv: int,
                            c0: int, nc: int, nvp: int, ncp: int):
    v_in_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    v_out_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    e_in_sh = NamedSharding(mesh_xy, P())
    d_out_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _extract(v_full, ec, ev):
        sub = v_full[:, :, c0:c1, v0:v1]
        if ncp > nc or nvp > nv:
            sub = jnp.pad(sub, ((0, 0), (0, 0), (0, ncp - nc), (0, nvp - nv)))
        d = ec[:, :, None] - ev[:, None, :]
        live = ((jnp.arange(ncp)[None, :, None] < nc)
                & (jnp.arange(nvp)[None, None, :] < nv))
        delta = jnp.where(live, d, jnp.inf)
        return sub.astype(jnp.complex128), delta.astype(jnp.float64)

    c1, v1 = c0 + nc, v0 + nv
    return jax.jit(
        _extract,
        in_shardings=(v_in_sh, e_in_sh, e_in_sh),
        out_shardings=(v_out_sh, d_out_sh),
    )


def extract_live_head_dipole(
    v_qp_cart,
    eps_c_pad,
    eps_v_pad,
    *,
    n_occ: int,
    n_val: int,
    n_cond: int,
    n_val_pad: int,
    n_cond_pad: int,
    mesh_xy: Mesh,
):
    """Extract sharded ``(velocity_cv, delta_cv)`` from a live QP velocity matrix.

    ``v_qp_cart`` is ``(3, nk, nb_storage, nb_storage)`` at ``P(None, None, 'x', 'y')``
    (as produced by ``qsgw_head.rotate_velocity_active_to_qp``). Returns
    ``(velocity_cv, delta_cv)`` matching ``load_dipole_h5`` bit-for-bit:
    ``velocity_cv`` ``(3, nk, n_cond_pad, n_val_pad)`` at ``P(None, None, 'x', 'y')``
    with zero padding and ``delta_cv`` ``(nk, n_cond_pad, n_val_pad)`` at
    ``P(None, 'x', 'y')`` with ``+inf`` padding.
    """
    no, nv, nc = int(n_occ), int(n_val), int(n_cond)
    nvp, ncp = int(n_val_pad), int(n_cond_pad)
    v0, v1 = no - nv, no
    c0, c1 = no, no + nc
    if v0 < 0 or c1 > int(v_qp_cart.shape[-2]) or v1 > int(v_qp_cart.shape[-1]):
        raise ValueError(
            f"extract_live_head_dipole: requested rows [{c0},{c1}) x cols [{v0},{v1}) "
            f"exceed live velocity shape {tuple(v_qp_cart.shape)}")
    fn = _live_dipole_extract_fn(
        mesh_xy, tuple(int(s) for s in v_qp_cart.shape), v0, nv, c0, nc, nvp, ncp)
    return fn(v_qp_cart, eps_c_pad, eps_v_pad)


def require_rpa_rung(restart_path, *, print_fn=None) -> dict:
    """``GATE w0_series`` for the ladder's direct rung: its W_R must be the RPA W(0).

    ``W_BSE`` is the screened interaction of the particle-hole Hamiltonian
    whose direct rung is ``-W_RPA(0)`` of the same reference (the Cunningham
    et al. 2023 ``W-hat``).  The rung is read from ``W0_qmunu``; a W0 of any
    other series (a stored ladder W, a future self-consistent ladder map)
    would be a different, unaudited diagram set, and the identity binds only a
    digest of the array, not its series.  So the series stamp is checked
    before the restart read (``file_io.restart_bundle.require_w0_series``).
    """
    from file_io.restart_bundle import require_w0_series
    return require_w0_series(restart_path, "w_rpa",
                             consumer="the ladder's direct rung W_R", print_fn=print_fn)


#: Structural cache for the ladder screening matvec: avoids recompiling the
#: block-GMRES / Arnoldi / moment executables on every SC map or repeated sweep.
_LADDER_MATVEC_CACHE: dict[tuple, Callable] = {}


def check_wbse_memory_limit(
    data: dict,
    mesh_xy: Mesh,
    *,
    include_w: bool,
    max_krylov_vecs: int,
    deflation_rank: int = 0,
    room_bytes: Optional[int] = None,
    budget_bytes: Optional[int] = None,
) -> dict:
    """Upfront resident-GPU memory check for ``W_BSE`` (``GATE w_bse_memory_limit``).

    ``W_BSE`` intentionally keeps ``W_R(R, mu, nu)`` resident in GPU HBM across
    all GMRES iterations (PCIe H2D streaming or out-of-core ``(mu, nu)`` chunking
    per matvec is unsupported).  When a system's resident ``W_R`` + per-``q``
    ring ``psi`` + Krylov workspace exceeds available device room, refuse upfront
    with an exact GiB breakdown and concrete remediation rather than OOMing
    mid-solve.
    """
    from lxkit import memory as _lx_memory

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    p = max(1, px * py)
    nk = int(data["nkx"]) * int(data["nky"]) * int(data["nkz"])
    nc = int(data["n_cond_pad"])
    nv = int(data["n_val_pad"])
    ns = int(data["psi_c_X"].shape[2])
    n_mu = int(data["V_q0"].shape[0])

    w_arr = data.get("W_R") if include_w else None
    if include_w and w_arr is not None:
        w_itemsize = int(jnp.dtype(w_arr.dtype).itemsize)
        w_r_bytes = (int(w_arr.size) * w_itemsize) // p
        w_dtype_str = str(jnp.dtype(w_arr.dtype))
    elif include_w:
        w_itemsize = 16
        w_r_bytes = (n_mu * n_mu * nk * w_itemsize) // p
        w_dtype_str = "complex128"
    else:
        w_r_bytes = 0
        w_dtype_str = "none"

    # Active per-q ring psi (4 rolled + 4 unrolled at finite q; 1/sqrt(P) per array).
    psi_one_side = 16 * nk * (nc + nv) * ns * n_mu
    psi_ring_bytes = 2 * (psi_one_side // px + psi_one_side // py)
    pair_vec_bytes = (32 * nc * nv * nk) // p
    krylov_vecs = max(1, int(max_krylov_vecs)) + 2 * max(0, int(deflation_rank)) + 4
    krylov_bytes = krylov_vecs * pair_vec_bytes
    required_bytes = w_r_bytes + psi_ring_bytes + krylov_bytes

    if room_bytes is None:
        run_state = _lx_memory.run()
        if "budget" not in run_state:
            return dict(
                w_r_bytes=w_r_bytes, psi_ring_bytes=psi_ring_bytes,
                krylov_bytes=krylov_bytes, required_bytes=required_bytes,
                room_bytes=None,
            )
        room_bytes = int(_lx_memory.room(bucketed=False))
        if budget_bytes is None:
            budget_bytes = int(run_state.get("budget", room_bytes))
    else:
        room_bytes = int(room_bytes)
        if budget_bytes is None:
            budget_bytes = room_bytes

    cap_bytes = int(0.92 * max(0, room_bytes))
    if room_bytes > 0 and required_bytes > cap_bytes:
        import math
        s_next = math.isqrt(p) + 1
        p_next = s_next * s_next
        next_w_r = (w_r_bytes * p) / p_next
        next_psi = 2 * (2 * psi_one_side / s_next)
        next_kry = (krylov_bytes * p) / p_next
        next_tot = next_w_r + next_psi + next_kry
        gib = 1024.0 ** 3
        raise ValueError(
            "GATE w_bse_memory_limit: this system exceeds the GPU-resident memory "
            "envelope of W_BSE.\n"
            f"  got:  {required_bytes / gib:.2f} GiB/rank required vs "
            f"{room_bytes / gib:.2f} GiB/rank available room "
            f"(budget {budget_bytes / gib:.2f} GiB/rank, P = {px}x{py} = {p} GPUs)\n"
            f"        breakdown: resident W_R ({w_dtype_str}, {n_mu}x{n_mu}x{nk}) = "
            f"{w_r_bytes / gib:.2f} GiB/rank, per-q ring psi ({nc}c+{nv}v, ns={ns}) = "
            f"{psi_ring_bytes / gib:.2f} GiB/rank, Krylov/deflation ({krylov_vecs} vecs) = "
            f"{krylov_bytes / gib:.2f} GiB/rank\n"
            f"  want: total <= {cap_bytes / gib:.2f} GiB/rank (92% of free device room)\n"
            f"  why:  W_BSE executes thousands of BSE matvecs per map and requires W_R "
            f"to stay resident in GPU HBM (PCIe H2D streaming or out-of-core (mu, nu) "
            f"chunking is intentionally unsupported; W_BSE targets modestly sized "
            f"correlated systems, not 100-atom supercells)\n"
            f"  fix:  (1) run on the next square GPU grid P = {s_next}x{s_next} = {p_next} "
            f"(~{next_tot / gib:.2f} GiB/rank), (2) reduce n_rmu with automatic centroid "
            f"selection or narrow the chi0/BSE band window, or (3) use "
            f"screening_diagrams = w_rpa."
        )
    return dict(
        w_r_bytes=w_r_bytes, psi_ring_bytes=psi_ring_bytes,
        krylov_bytes=krylov_bytes, required_bytes=required_bytes,
        room_bytes=room_bytes,
    )


def build_ladder_resolvent(mesh_xy: Mesh, data: dict, *, include_w: bool = True,
                           include_v: bool = True, fuse_ladder_rung: bool = True):
    """Build (or reuse structurally) the physical R/A operator and seed/solve/readout stack.

    The bare RPA default retains its original representation; explicit
    physical payloads also permit include_w=False for the RPA identity gate.
    W_R depends on k-k' only and is prepared once, outside the q sweep.
    """
    if not include_w and not data.get("physical_branches", False):
        return _build_rpa_resolvent(mesh_xy, data)
    from distrib_la import mesh_key
    from .bse_stack_matvec import _w_route_tag

    nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
    if not data.get("physical_branches", False):
        data.update(build_finite_q_data(
            data, (0, 0, 0), mesh_xy, physical_branches=True, omit_M=True))
    ensure_W_R(data, include_W=include_w, mesh_xy=mesh_xy)
    # Cache the matvec structurally (like head_resolvent._HEAD_MATVEC_CACHE)
    # so SC maps and repeated sweeps reuse ONE compiled GMRES/Arnoldi/moment
    # executable instead of recompiling on every map.
    key = (
        "bse.w_ladder",
        bool(include_w),
        bool(include_v),
        True,
        bool(fuse_ladder_rung),
        "singlet",
        (nkx, nky, nkz),
        (int(data["n_cond_pad"]), int(data["n_val_pad"]), int(data["psi_c_X"].shape[2])),
        mesh_key(mesh_xy),
        _w_route_tag(mesh_xy, (nkx, nky, nkz)),
    )
    matvec = _LADDER_MATVEC_CACHE.get(key)
    if matvec is None:
        matvec = build_bse_ring_matvec_full(
            mesh_xy, nkx, nky, nkz, include_W=include_w, include_V=include_v,
            screening=True, physical_branches=True,
            fuse_ladder_rung=fuse_ladder_rung, exchange_channel="singlet")
        _LADDER_MATVEC_CACHE[key] = matvec
    diag_h = build_preconditioner_diagonal_sharded(
        data, mesh_xy, include_W=include_w, use_tda=False, exchange_channel="singlet")
    gen = build_realspace_random_transition_generator(
        mesh_xy, nkx, nky, nkz, int(data["n_cond_pad"]), int(data["n_val_pad"]))
    snapshot = build_density_snapshot_operator(
        mesh_xy, nkx, nky, nkz, scatter_nu_on_y=True, exchange_channel="singlet")
    return matvec, diag_h, gen, snapshot, make_bse_shardings(mesh_xy)


@dataclass(frozen=True)
class WLadderWedge:
    """The ladder ``W(z) - v`` bodies on the irreducible q-wedge.

    ``wc``
        complex128 ``(nz, nq_irr, mu_pad, mu_pad)`` on the PADDED centroid
        extent, sharded ``NamedSharding(mesh_xy, P(None, None, 'x', 'y'))`` —
        the same class as the existing full-BZ ``W_q``, so no rank ever holds a
        whole mu^2 tile.  ``wc[iz, iq, mu, nu]`` is ``W_q(z) - v_q`` for
        ``z = z_list_ry[iz]``, ``q = q_irr_kgrid_int[iq]``. The external
        macroscopic Hartree head is omitted; with ``include_w=True`` the
        operator retains the internal static screened transfer-Gamma head
        through the shared exact optical diagonal. The loader selects these
        channels independently. The bodies use the GW ``chi_0(q)`` vertex
        convention. Pad rows/columns are ZERO: the probe block is the identity
        in the padded basis and the loader's psi pad is zero, so a pad column
        solves to zero rather than to noise.

        PADDED, NOT PAD-STRIPPED — a deviation from DESIGN_2026-08-15 section 4,
        stated loudly because that document says "pad stripped".  The two halves
        of the design's own sentence are incompatible: ``n_rmu`` is a physical
        centroid count with no divisibility (399 on the gnppm fixture) and
        ``P(None, None, 'x', 'y')`` requires the last two axes to divide the
        mesh, so a stripped tile CANNOT carry the documented sharding on any
        mesh wider than 1x1.  MEASURED 2026-08-15 (JID 57064957, the
        wiring-closure gate's first 2x2 run): ``ValueError: ... global size of
        its dimension 2 should be divisible by 2, but it is equal to 399``.
        Padding wins over sharding-by-slice because the alternative — dropping
        the constraint and letting XLA pick a layout for a 399-wide axis — is a
        replicated mu^2 object per rank, the one thing the scaling doctrine
        forbids.  Nothing downstream loses: the GW consumer's ``_pad_mu``
        re-pads to exactly this extent, ``V_q`` and the unfold tables already
        live there, and ``n_rmu`` below carries the logical count.
    ``n_rmu``
        the LOGICAL centroid count, i.e. where the pad begins.  Carried so a
        consumer that needs the physical sub-tile can slice it on the host side
        of a gather instead of inferring it from a shape.
    ``z_list_ry``
        the complex frequencies in Rydberg, as passed.
    ``q_irr_kgrid_int``
        ``(nq_irr, 3)`` integer kgrid steps, row 0 = Gamma — the SAME canonical
        ``SymMaps`` table the GW producer uses.
    ``irr_idx_q`` / ``sym_idx_q`` / ``q_irr_full_idx``
        the full-BZ unfold tables from ``SymMaps``, carried so the caller can
        hand them straight to ``symmetry_maps.unfold_isdf_operator`` without a
        second symmetry pass.
    ``gmres_resid`` / ``gmres_iters``
        ``(nz, nq_irr, n_probe)`` host arrays — per-COLUMN relative residual and
        while-loop exit index.  The caller gates on these, never on a return
        code: ``iters == gmres_max_iter`` means the column was TRUNCATED at the
        cap, not converged (the rc=0 class, QUALITY_PATTERNS 7).
    ``include_w``
        which operator produced the tiles; stamp it on any artifact these enter
        (QUALITY_PATTERNS 10 — provenance).
    """

    wc: jax.Array
    n_rmu: int
    z_list_ry: np.ndarray
    q_irr_kgrid_int: np.ndarray
    irr_idx_q: np.ndarray
    sym_idx_q: np.ndarray
    q_irr_full_idx: np.ndarray
    gmres_resid: np.ndarray
    gmres_iters: np.ndarray
    include_w: bool
    #: Optional q->0 tensor from the SAME transition manifold and operator.
    #: It is micro-reducible (finite-G Hartree/local fields are already in
    #: the resolvent), so consumers must restore only the omitted macroscopic
    #: v head and must not apply a head/body Schur fold again.
    head_result: object | None = None
    #: Optional materialized exact response fields (None when streamed).
    #: Slopes/reflected values have the wc shape; M0..M3 have only a q axis.
    response_fields: dict | None = None


def _identity_probe_blocks(n_logical: int, n_pad: int, chunk: int):
    """Yield unit-column probes with only one ``(chunk, n_pad)`` host block.

    Rows above the logical centroid count remain zero in the final block.
    Constructing the full identity, or retaining all chunks, would each cost
    ``8 * n_pad**2`` host bytes on every rank even with a small probe chunk.
    """
    for c0 in range(0, n_logical, chunk):
        n_real = min(chunk, n_logical - c0)
        rows = np.arange(n_real)
        probes = np.zeros((chunk, n_pad), dtype=np.float64)
        probes[rows, c0 + rows] = 1.0
        yield c0, n_real, probes


class ResolventProgress:
    """One INFO line per solved (z, q, probe block) of the screening resolvent.

    The stage is ``n_z * n_q * n_blocks`` independent block-GMRES solves
    (``sweep_q_wedge``); without this a 30-60 min ladder solve cannot be told
    from a stall.  Each line gives the block's GMRES iteration mean/max (the
    cost unit: one iteration is one ring matvec per probe column), its
    largest true residual, the block's wall time, the elapsed time and a
    linear estimate of the time left.  The first block carries the compile,
    so the estimate is taken from the later blocks once one exists.  Inputs
    are host arrays the caller already gathered; nothing here touches a
    device.  ``clock`` is injectable for the unit cell.
    """

    def __init__(self, *, label, nz, nq, n_logical, tol, max_iter,
                 clock=None, emit=None):
        import time
        self.label, self.nz, self.nq, self.n_logical = label, int(nz), int(nq), int(n_logical)
        self.tol, self.max_iter = float(tol), int(max_iter)
        self._clock = clock or time.perf_counter
        self._emit = emit or log.info
        self.t0 = self.t_last = self._clock()
        self.done = 0
        self.first_wall = None
        self.chunk = None

    @property
    def total(self):
        """Blocks in the whole sweep, once the probe width is known."""
        n_blocks = -(-self.n_logical // self.chunk) if self.chunk else 0
        return self.nz * self.nq * n_blocks

    def update(self, iz, iq, c0, n_real, iters, resids, chunk):
        """Record one solved block; returns the line it emitted."""
        now = self._clock()
        wall, self.t_last = now - self.t_last, now
        if self.chunk is None:
            self.chunk = int(chunk)
        self.done += 1
        if self.first_wall is None:
            self.first_wall = wall
        it = np.asarray(iters)[:n_real]
        res = np.asarray(resids)[:n_real]
        elapsed = now - self.t0
        left = self.total - self.done
        rate = ((elapsed - self.first_wall) / (self.done - 1) if self.done > 1
                else self.first_wall)
        n_blocks = -(-self.n_logical // self.chunk)
        line = (f"  {self.label}: z {iz + 1}/{self.nz}, q {iq + 1}/{self.nq}, "
                f"block {c0 // self.chunk + 1}/{n_blocks} ({n_real} columns): "
                f"GMRES iters mean {float(it.mean()) if it.size else 0.0:.1f} "
                f"max {int(it.max()) if it.size else 0}/{self.max_iter}, max residual "
                f"{float(res.max()) if res.size else 0.0:.2e} (tol {self.tol:.0e}); "
                f"block {wall:.1f} s; done {self.done}/{self.total} in {elapsed:.0f} s"
                + (f", ~{left * rate:.0f} s left" if left > 0 else ""))
        self._emit(line)
        return line


def _resolvent_progress(data, *, include_w, nz, nq, n_logical, tol, max_iter):
    """Announce the resolvent stage's size once, and return its progress meter."""
    label = "ladder W (w_bse)" if include_w else "RPA resolvent W (w_rpa_resolvent)"
    nk_tot = int(data["nkx"]) * int(data["nky"]) * int(data["nkz"])
    n_v, n_c = int(data["n_val"]), int(data["n_cond"])
    log.info(
        f"  {label}: {nq} irreducible q x {nz} z; pair space 2 x {n_v} v x {n_c} c x "
        f"{nk_tot} k = {2 * n_v * n_c * nk_tot} transitions per q; {n_logical} probe "
        f"columns (N_mu) per (q, z); GMRES tol {float(tol):.0e}, cap {int(max_iter)}; "
        f"one iteration is one ring matvec per column, ~ N_k N_mu^2 (n_v + n_c) + "
        f"N_mu^2 N_k log N_k (manual: Ladder vertex corrections, 2.1).  Progress: "
        f"one line per solved probe block.")
    return ResolventProgress(label=label, nz=nz, nq=nq, n_logical=n_logical,
                             tol=tol, max_iter=max_iter)


def _probe_scaling_bytes(data, mesh):
    """Shape-only proposal per probe; the executed programs admit the choice."""
    nc, nv = int(data["n_cond_pad"]), int(data["n_val_pad"])
    nk = int(data["nkx"] * data["nky"] * data["nkz"])
    n, ns = int(data["V_q0"].shape[0]), int(data["psi_c_X"].shape[2])
    px, py, p = int(mesh.shape["x"]), int(mesh.shape["y"]), int(mesh.size)
    pair = nc * nv * nk / p
    # Seed decode and snapshot ring panels scale in the probe axis, whereas
    # GMRES/Arnoldi themselves scan one probe and keep one Krylov workspace.
    return max(8*n*nk/py + 32*nc*nv*nk/py + 32*pair,
               32*nc*n*nk*(ns+1)/p + 32*n*nk/px + 96*pair)


def _plan_probe_chunk(context, requested, *, n_pad, carry_bytes, stack_bytes):
    """Compile the real seed/solve/project/harvest at a bounded proposed width.

    ``carry_bytes`` reserves the facade's not-yet-built response bank. The
    current payload is already resident. Positive requests are priced and
    honored; automatic proposals use the common tile bound, then at most a
    minimum-width and one adjusted-width check. All planning operands are abstract.
    """
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, check_chunk, compiled_new_bytes
    from runtime.tiles import tile_units
    dq, sh, mesh = context["data"], context["sh"], context["mesh"]
    py, p = int(mesh.shape["y"]), int(mesh.size)
    nc, nv = int(dq["n_cond_pad"]), int(dq["n_val_pad"])
    nk = int(dq["nkx"] * dq["nky"] * dq["nkz"])
    rank = int(context["deflation_rank"])
    slope, moments = bool(context["with_slope"]), bool(context["with_moments"])
    abstract = lambda a: (jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=a.sharding)
                          if isinstance(a, jax.Array) else a)
    args = jax.tree.map(abstract, context["operands"])
    diag = abstract(context["diag"])
    scalar = jax.ShapeDtypeStruct((), jnp.complex128)
    pair_shape = (nc, nv, nk)
    one = jax.ShapeDtypeStruct((2, 1, *pair_shape), jnp.complex128, sharding=sh.X_full)
    physical = bool(dq.get("physical_branches", False))
    seed_program = _get_probe_rhs_program(context["gen"], sh, nk, physical_branches=physical)
    solver = _get_block_gmres_solver(context["matvec"], sh,
        context["max_iter"], context["tol"], jnp.complex128, with_slope=slope,
        retain_branches=physical)
    psi = lambda key, layout: jax.ShapeDtypeStruct(
        dq[key].shape, dq[key].dtype, sharding=layout)
    v = abstract(dq["V_q0"] if context["snapshot_v"] is None else context["snapshot_v"])
    deflation, deflation_bytes, harvest_bytes = None, 0, 0
    if rank:
        u = jax.ShapeDtypeStruct((rank, *one.shape), jnp.complex128,
            sharding=NamedSharding(mesh, P(None, *sh.X_full.spec)))
        c = jax.ShapeDtypeStruct((rank, rank), jnp.complex128,
                                sharding=NamedSharding(mesh, P()))
        deflation = (u, c)
        deflation_bytes = 16*(2*rank*nc*nv*nk//p + rank*rank)
        arnoldi = max(LADDER_DEFLATION_ARNOLDI, 2*rank)
        ex = _get_deflation_arnoldi(context["matvec"], one, n_arnoldi=arnoldi).lower(
            one, diag, scalar, args).compile()
        # Include the subsequent V[:m] -> U contraction and uploaded host
        # factors beside the returned Arnoldi basis, not just its workspace.
        harvest_bytes = compiled_new_bytes(ex) + deflation_bytes + 16*arnoldi*rank
    ndefl = 1 if context["z_outer"] else context["nz"]
    deflation_bytes *= ndefl
    # Eager seed/project callers reuse the already-ring-layout per-q psi carriers
    # (no per-matvec 2D->ring reshard); ring_bytes is 0 additional here.
    ring_bytes = 0
    figures = {}

    def build(units):
        chunk = int(units)*py
        rhs = jax.ShapeDtypeStruct((2, chunk, *pair_shape), jnp.complex128,
                                   sharding=sh.X_full)
        readout = (rhs if physical else jax.ShapeDtypeStruct(
            (chunk, *pair_shape), jnp.complex128, sharding=sh.X))
        probes = jax.ShapeDtypeStruct((chunk, n_pad), jnp.float64, sharding=sh.S_k0)
        seed_args = ((psi("psi_c_A_X", sh.psi_x), psi("psi_v_A_X", sh.psi_x))
                     if physical else ())
        seed = seed_program.lower(probes, psi("psi_c_X", sh.psi_x),
                                  psi("psi_v_X", sh.psi_x), abstract(dq["V_q0"]),
                                  *seed_args).compile()
        solve = solver.lower(rhs, diag, scalar, args, deflation).compile()
        project = (_get_branch_projection_program(context["snapshot"], sh)
                   if physical else context["snapshot"])
        project_args = ((psi("psi_c_A_Y", sh.psi_y), psi("psi_v_A_Y", sh.psi_y))
                        if physical else ())
        snap = project.lower(readout, psi("psi_c_Y", sh.psi_y),
                             psi("psi_v_Y", sh.psi_y), v, *project_args).compile()
        rhs_bytes = 32*chunk*nc*nv*nk//p
        readout_bytes, tile_bytes = rhs_bytes if physical else rhs_bytes//2, 16*n_pad*chunk//p
        snap_new = compiled_new_bytes(snap)
        nread = 3 if slope else 1
        moment_carry = 4*tile_bytes if moments else 0
        costs = [8*chunk*n_pad//py + compiled_new_bytes(seed) + ring_bytes,
                 rhs_bytes + moment_carry + compiled_new_bytes(solve),
                 rhs_bytes + moment_carry + nread*readout_bytes +
                 (nread-1)*tile_bytes + snap_new + ring_bytes]
        if moments:
            moment = context["moment_actions"].lower(rhs, args).compile()
            costs.extend([rhs_bytes + compiled_new_bytes(moment),
                          rhs_bytes + 4*readout_bytes + 3*tile_bytes + snap_new + ring_bytes])
        if rank:
            costs.append(rhs_bytes + moment_carry + one.size*16//p + harvest_bytes)
        # All response matrices remain face-sharded. The facade also holds
        # future completed rows and one non-donated column-placement output.
        figures[int(units)] = max(int(stack_bytes),
            int(carry_bytes + deflation_bytes + max(costs)))
        return solve

    per_probe = _probe_scaling_bytes(dq, mesh)
    top = n_pad//py
    units = min(top, int(requested)//py) if requested else tile_units(per_probe*py, top)
    room = memory.room() if memory.run() else (1 << 30) + int(carry_bytes)
    compiled = build(units)
    extra = lambda count, ex: max(0, figures[count] - compiled_new_bytes(ex))
    if requested:
        price = -agreed_chunk(-figures[units])
        memory.admit("BSE requested probe block", memory.priced(price,
            "compiled seed/GMRES/snapshot/moments/Arnoldi and live carries"), room)
    else:
        price = -agreed_chunk(-figures[units])
        fixed = max(int(stack_bytes), int(carry_bytes)+deflation_bytes)
        per_unit = py*per_probe
        if price > room and units > 1:
            # A single wide-block price cannot separate its fixed Krylov
            # workspace from its scaling outputs. Read the executable at the
            # irreducible width only when needed, then fit that affine floor;
            # otherwise check_chunk would wrongly scale the fixed workspace
            # and could choose another over-budget width when a smaller fits.
            minimum_compiled = build(1)
            floor = -agreed_chunk(-figures[1])
            if floor > room:
                units, compiled, price = 1, minimum_compiled, floor
            else:
                measured_slope = max(0., (price-floor)/(units-1))
                fixed, per_unit = max(fixed, floor-measured_slope), max(per_unit, measured_slope)
                proposed = max(1, min(units-1, int((room-fixed)//max(per_unit, 1.))))
                proposed_compiled = minimum_compiled if proposed == 1 else build(proposed)
                proposed_price = -agreed_chunk(-figures[proposed])
                if proposed_price <= room:
                    units, compiled, price = proposed, proposed_compiled, proposed_price
                else:
                    # XLA can change schedules between widths: its temporary
                    # size need not be affine. Never execute an over-budget
                    # interpolation when an already-compiled width fits.
                    memory.record_route("BSE automatic probe block", "mesh-y minimum",
                        f"compiled width {proposed*py} exceeds room; measured minimum fits")
                    units, compiled, price = 1, minimum_compiled, floor
        choice = check_chunk(units, build=build, compiled=compiled,
            fixed=fixed, per_unit=per_unit, room=room, extra=extra,
            minimum=1, stage="BSE automatic probe block")
        units, price = choice.chunk, choice.price
    memory.book(memory.priced(price, "compiled ladder block and response carries", increment=True),
                stage="bse.probe_block")
    print(f"[w_ladder] {'requested' if requested else 'automatic'} probe chunk {units*py}/{n_pad}; "
          f"compiled block+carry {price/1e9:.3f} GB/rank, room {room/1e9:.3f} GB/rank", flush=True)
    return units*py


_MULTISHIFT_GMRES_CACHE: dict = {}


def _get_multishift_gmres_solver(matvec, sh, max_iter: int, dtype,
                                 *, retain_branches: bool = False):
    """Cached multi-shift Arnoldi-GMRES solver reusing ONE Krylov basis across all shifts ``z_s``.

    By Krylov shift-invariance, ``K_m(z_s I - H, b) = K_m(H, b)`` is identical for
    every shift ``z_s``.  One active-prefix CGS2 Arnoldi sweep builds
    ``H V_m = V_{m+1} H_arn`` once per probe column and solves all ``nz`` shifted
    projected problems ``(z_s I_{m+1,m} - H_arn) y_s = beta e_0`` simultaneously
    via vmapped incremental Givens QR + ``O(k^2)`` triangular back-substitution.
    Any shift whose true residual still exceeds ``tol`` after the shared Arnoldi
    sweep is automatically refined with preconditioned ``_gmres_solve_core`` from
    the warm start ``x_s = V_m y_s``, guaranteeing exact parity (``<= tol``) while
    cutting matvecs by 2-4x+ across multi-frequency sweeps.
    """
    max_iter = int(max_iter)
    key = (id(matvec), max_iter, str(dtype), bool(retain_branches))
    hit = _MULTISHIFT_GMRES_CACHE.get(key)
    if hit is not None:
        return hit[1]

    cap = max_iter + 1

    def _prefix_buckets(limit):
        out, bw = [], min(8, limit)
        while bw < limit:
            out.append(bw)
            bw *= 2
        out.append(limit)
        return tuple(out)

    v_buckets = _prefix_buckets(cap)
    z_buckets = _prefix_buckets(max_iter) if max_iter > 0 else (0,)

    @jax.jit
    def _solve_multishift(rhs, diag_h, z_shifts, operands, tol_rt):
        # rhs: (2, nu, c, v, k), z_shifts: (nz,) complex128
        rhs_scan = jnp.moveaxis(rhs, 1, 0)  # (nu, 2, c, v, k)
        z_arr = jnp.asarray(z_shifts, dtype=rhs.dtype)
        nz = int(z_arr.shape[0])
        real_dtype = jnp.finfo(rhs.dtype).dtype
        zero = jnp.asarray(0.0, dtype=real_dtype)

        def _solve_col(carry, rhs_col):
            rhs_i = rhs_col[:, None]  # (2, 1, c, v, k)
            beta = jnp.linalg.norm(rhs_i).astype(real_dtype)
            v0 = jnp.where(beta == zero, rhs_i, rhs_i / beta)

            krylov_axes = tuple(range(1, 1 + rhs_i.ndim))
            b_axes = tuple(range(rhs_i.ndim))

            def _cgs2_branch(bsize):
                def _run(args):
                    w_in, V_in = args
                    Vs = V_in[:bsize]
                    h1 = jnp.tensordot(jnp.conj(Vs), w_in, axes=(krylov_axes, b_axes))
                    w1 = w_in - jnp.tensordot(h1, Vs, axes=(0, 0))
                    h2 = jnp.tensordot(jnp.conj(Vs), w1, axes=(krylov_axes, b_axes))
                    w2 = w1 - jnp.tensordot(h2, Vs, axes=(0, 0))
                    return w2, jnp.pad(h1 + h2, (0, cap - bsize))
                return _run

            def _givens_one_shift_branch(bsize):
                def _run_shift(k_in, h_shift, Q_in, g_in):
                    h_act = h_shift[:bsize]
                    Q_act = Q_in[:bsize, :bsize]
                    hrot = Q_act @ h_act
                    a, bb = hrot[k_in], hrot[k_in + 1]
                    r = jnp.sqrt(jnp.abs(a) ** 2 + jnp.abs(bb) ** 2).astype(rhs_i.dtype)
                    safe = jnp.where(r == 0, jnp.ones_like(r), r)
                    c_k = jnp.where(r == 0, jnp.ones_like(r), jnp.conj(a) / safe)
                    s_k = jnp.where(r == 0, jnp.zeros_like(r), jnp.conj(bb) / safe)
                    hrot = hrot.at[k_in].set(r).at[k_in + 1].set(jnp.asarray(0.0, dtype=rhs_i.dtype))
                    q_k, q_k1 = Q_act[k_in], Q_act[k_in + 1]
                    Q_new = Q_in.at[k_in, :bsize].set(c_k * q_k + s_k * q_k1)
                    Q_new = Q_new.at[k_in + 1, :bsize].set(
                        -jnp.conj(s_k) * q_k + jnp.conj(c_k) * q_k1)
                    g_k, g_k1 = g_in[k_in], g_in[k_in + 1]
                    g_new = g_in.at[k_in].set(c_k * g_k + s_k * g_k1)
                    g_new = g_new.at[k_in + 1].set(
                        -jnp.conj(s_k) * g_k + jnp.conj(c_k) * g_k1)
                    return jnp.pad(hrot, (0, cap - bsize)), Q_new, g_new

                def _run(args):
                    k_in, h_shifts, Qs, gs = args
                    return jax.vmap(_run_shift, in_axes=(None, 0, 0, 0))(k_in, h_shifts, Qs, gs)
                return _run

            cgs2_branches = tuple(_cgs2_branch(bs) for bs in v_buckets)
            givens_branches = tuple(_givens_one_shift_branch(bs) for bs in v_buckets)

            V = jnp.zeros((cap,) + rhs_i.shape, dtype=rhs_i.dtype).at[0].set(v0)
            H_arn = jnp.zeros((cap, max_iter), dtype=rhs_i.dtype)
            R_s = jnp.zeros((nz, cap, max_iter), dtype=rhs_i.dtype)
            Q_s = jnp.broadcast_to(jnp.eye(cap, dtype=rhs_i.dtype)[None], (nz, cap, cap)).copy()
            g0 = jnp.zeros((cap,), dtype=rhs_i.dtype).at[0].set(beta.astype(rhs_i.dtype))
            g_s = jnp.broadcast_to(g0[None], (nz, cap)).copy()

            def cond(state):
                k, rel_max, *_ = state
                return jnp.logical_and(k < max_iter, rel_max > tol_rt)

            def body(state):
                k, _rel_max, V_, H_, R_, g_, Q_ = state
                w = matvec(V_[k], *operands).astype(rhs_i.dtype)
                if len(cgs2_branches) == 1:
                    w, h_col = cgs2_branches[0]((w, V_))
                else:
                    bidx_cgs = sum(((k + 1) > bs).astype(jnp.int32) for bs in v_buckets[:-1])
                    w, h_col = jax.lax.switch(bidx_cgs, cgs2_branches, (w, V_))

                h_next = jnp.linalg.norm(w)
                h_col = h_col.at[k + 1].set(h_next)
                H_ = H_.at[:, k].set(h_col)
                v_next = jnp.where(h_next == 0.0, w, w / h_next)
                V_ = V_.at[k + 1].set(v_next)

                # Shifted Hessenberg column for every shift z_s: (z_s I - H_arn)[:, k].
                h_shifts = jnp.broadcast_to((-h_col)[None, :], (nz, cap)).at[:, k].add(z_arr)
                if len(givens_branches) == 1:
                    r_cols, Q_, g_ = givens_branches[0]((k, h_shifts, Q_, g_))
                else:
                    bidx_g = sum(((k + 2) > bs).astype(jnp.int32) for bs in v_buckets[:-1])
                    r_cols, Q_, g_ = jax.lax.switch(bidx_g, givens_branches, (k, h_shifts, Q_, g_))

                R_ = R_.at[:, :, k].set(r_cols)
                resids_s = jnp.abs(g_[:, k + 1]).astype(real_dtype)
                rel_s = jnp.where(beta == zero, zero, resids_s / jnp.where(beta == zero, jnp.asarray(1.0, dtype=real_dtype), beta))
                return k + 1, jnp.max(rel_s), V_, H_, R_, g_, Q_

            rel0 = jnp.where(beta == zero, zero, jnp.asarray(jnp.inf, dtype=real_dtype))
            k_final, _, V, H_arn, R_s, g_s, Q_s = jax.lax.while_loop(
                cond, body, (jnp.int32(0), rel0, V, H_arn, R_s, g_s, Q_s))

            # Solve all nz shifted triangular systems R_s[s, :k_final, :k_final] y_s = g_s[s, :k_final].
            def _tri_one(R_one, gr_one, z_one):
                def _tri_branch(bsize):
                    def _solve(args):
                        r_in, g_in, kf = args
                        act = jnp.arange(bsize) < kf
                        r_sub = jnp.where(act[:, None] & act[None, :],
                                          r_in[:bsize, :bsize], jnp.eye(bsize, dtype=rhs_i.dtype))
                        rhs_sub = jnp.where(act, g_in[:bsize], jnp.asarray(0.0, dtype=rhs_i.dtype))
                        y_sub = jax.scipy.linalg.solve_triangular(r_sub, rhs_sub, lower=False)
                        return jnp.pad(y_sub, (0, max_iter - bsize))
                    return _solve

                tri_branches = tuple(_tri_branch(bs) for bs in z_buckets)
                z_bidx = (jnp.int32(0) if len(z_buckets) == 1
                          else sum((k_final > bs).astype(jnp.int32) for bs in z_buckets[:-1]))
                diag_r = jnp.abs(jnp.diag(R_one[:max_iter, :max_iter])).astype(real_dtype)
                act_f = jnp.arange(max_iter) < k_final
                max_d = jnp.max(jnp.where(act_f, diag_r, zero))
                min_d = jnp.min(jnp.where(act_f, diag_r, jnp.asarray(jnp.inf, dtype=real_dtype)))
                is_zero = (k_final == 0) | (max_d == zero)
                well_cond = (~is_zero) & (min_d > jnp.asarray(1e-13, dtype=real_dtype) * max_d)

                def _fast(_):
                    if len(tri_branches) == 1:
                        return tri_branches[0]((R_one, gr_one, k_final))
                    return jax.lax.switch(z_bidx, tri_branches, (R_one, gr_one, k_final))

                def _fb(_):
                    def _ls(_op):
                        eye_rect = jnp.eye(cap, max_iter, dtype=rhs_i.dtype)
                        H_sh = z_one * eye_rect - H_arn
                        act_cols = jnp.arange(max_iter)[None, :] < k_final
                        H_sh = jnp.where(act_cols, H_sh, jnp.asarray(0.0, dtype=rhs_i.dtype))
                        return lstsq_hessenberg_local(H_sh, g0, k_final)
                    return jax.lax.cond(
                        is_zero,
                        lambda _: jnp.zeros((max_iter,), dtype=rhs_i.dtype),
                        _ls, None)

                return jax.lax.cond(well_cond, _fast, _fb, None)

            Y_all = jax.vmap(_tri_one)(R_s, g_s, z_arr)  # (nz, max_iter)

            def _comb_branch(bsize):
                def _comb(args):
                    Y_in, V_in = args
                    return jnp.tensordot(Y_in[:, :bsize], V_in[:bsize], axes=(1, 0))
                return _comb

            comb_branches = tuple(_comb_branch(bs) for bs in z_buckets)
            z_bidx = (jnp.int32(0) if len(z_buckets) == 1
                      else sum((k_final > bs).astype(jnp.int32) for bs in z_buckets[:-1]))
            if len(comb_branches) == 1:
                X_init = comb_branches[0]((Y_all, V))
            else:
                X_init = jax.lax.switch(z_bidx, comb_branches, (Y_all, V))

            # Verify true residual per shift and warm-start preconditioned GMRES
            # only for shifts that did not converge within the shared basis.
            def _verify_or_refine(carry_s, item):
                z_s, x_s = item
                r_true = rhs_i - _apply_shifted_matvec(matvec, x_s, z_s, operands)
                res_s = jnp.where(
                    beta == zero, zero,
                    jnp.linalg.norm(r_true).astype(real_dtype) / jnp.where(beta == zero, jnp.asarray(1.0, dtype=real_dtype), beta),
                )

                def _keep(_):
                    return x_s, res_s, k_final

                def _refine(_):
                    x_ref, k_ref = _gmres_solve_core(
                        matvec, rhs_i, diag_h, z_s, operands,
                        max_iter, tol_rt, x0=x_s, resid_relative_to="b")
                    r_ref = rhs_i - _apply_shifted_matvec(matvec, x_ref, z_s, operands)
                    res_ref = jnp.where(
                        beta == zero, zero,
                        jnp.linalg.norm(r_ref).astype(real_dtype) / jnp.where(beta == zero, jnp.asarray(1.0, dtype=real_dtype), beta),
                    )
                    return x_ref, res_ref, k_final + k_ref

                x_out, res_out, it_out = jax.lax.cond(res_s <= tol_rt, _keep, _refine, None)
                read_out = x_out[:, 0] if retain_branches else (x_out[0] + x_out[1])[0]
                return carry_s, (read_out, res_out, it_out)

            _, (s_z, res_z, it_z) = jax.lax.scan(_verify_or_refine, None, (z_arr, X_init), unroll=1)
            return carry, (s_z, res_z, it_z)

        _, (s_nu_z, res_nu_z, it_nu_z) = jax.lax.scan(_solve_col, None, rhs_scan, unroll=1)
        # Transpose from (nu, nz, ...) -> (nz, nu, ...) (or (nz, 2, nu, ...) for retain_branches).
        res_all = jnp.moveaxis(res_nu_z, 0, 1)
        it_all = jnp.moveaxis(it_nu_z, 0, 1)
        if retain_branches:
            # s_nu_z: (nu, nz, 2, c, v, k) -> (nz, 2, nu, c, v, k)
            s_all = jnp.transpose(s_nu_z, (1, 2, 0, 3, 4, 5))
        else:
            # s_nu_z: (nu, nz, c, v, k) -> (nz, nu, c, v, k)
            s_all = jnp.moveaxis(s_nu_z, 0, 1)
        return s_all, res_all, it_all

    _MULTISHIFT_GMRES_CACHE[key] = (matvec, _solve_multishift)
    return _solve_multishift


def apply_multishift_screening_resolvent_block(
    G_zeta, z_list, data, matvec, diag_h, gen, snapshot, sh, *,
    max_iter: int, tol: float, operands_fn=matvec_operands, rhs=None,
    solve_data=None, snapshot_v=None, view=None,
):
    """Solve ``(z_s I - H) x_s = B`` across all shifts ``z_list`` reusing one Arnoldi basis.

    Returns ``(W_tiles, resids_list, iters_list)`` matching per-shift
    :func:`apply_screening_resolvent_block` outputs to ``<= tol`` while using
    2-4x fewer matvecs when ``len(z_list) > 1``.
    """
    z_arr = np.asarray(z_list, dtype=np.complex128)
    sdata = data if solve_data is None else solve_data
    physical = bool(data.get("physical_branches", False))
    if rhs is None:
        rhs = build_probe_rhs(G_zeta, data if view is None else view(data), gen, sh)
    solver = _get_multishift_gmres_solver(
        matvec, sh, int(max_iter), rhs.dtype, retain_branches=physical)
    s_all, res_all, it_all = solver(
        rhs, diag_h, z_arr, operands_fn(sdata), jnp.asarray(float(tol), dtype=jnp.float64))
    res_host = np.asarray(gather_to_host(res_all))
    it_host = np.asarray(gather_to_host(it_all))
    W_tiles = []
    for iz in range(len(z_arr)):
        s_iz = jax.lax.with_sharding_constraint(
            s_all[iz], sh.X_full if physical else sh.X)
        proj = _project_screening_actions(
            {"wc": s_iz}, data, snapshot, view=view, snapshot_v=snapshot_v)
        W_tiles.append(proj["wc"])
    return W_tiles, [res_host[iz] for iz in range(len(z_arr))], [it_host[iz] for iz in range(len(z_arr))]


def sweep_q_wedge(
    data: dict,
    mesh_xy: Mesh,
    q_list,
    z_list_ry,
    *,
    include_w: bool,
    probe_blocks_for_q: Callable[[int, tuple], Iterable],
    gmres_tol: float,
    gmres_max_iter: int,
    on_result: Callable,
    build_hook: Optional[Callable] = None,
    route: str = "plain",
    deflation_rank: Optional[int] = None,
    z_outer: bool = False,
    on_z_done: Optional[Callable] = None,
    with_slope: bool = False,
    with_moments: bool = False,
    probe_chunk_plan: Optional[Callable] = None,
):
    """Walk the q-wedge x probe-chunk x z-list with ONE compiled engine.

    This is the single per-q loop of the screening resolvent — the one
    ``bse_w_exact.main --compare-wq`` used to carry inline and now calls.  There
    is no second loop: ``--compare-wq`` differs only in
    ``probe_blocks_for_q`` (it probes the largest-``|W0-V|`` columns of each q's
    own disk tile, one block) and in ``on_result`` (it prints a comparison row
    instead of placing a chunk into a tile).

    The engine (``matvec``, ``gen``, ``snapshot``) depends on mesh and k-grid
    ONLY, so it is built ONCE here, outside every loop; the q-dependent operands
    (rolled ``psi_c``/``eps_c``, the ``V_q`` tile, the hoisted ``M``s, the
    preconditioner diagonal) and ``z`` flow into the cached block-GMRES engine
    as runtime arguments.  The first (q, chunk, z) point carries the compile;
    every later one is dispatch.  Rebuilding the engine per q — or per chunk —
    silently pays one full compile each time, because the block-GMRES cache is
    keyed on ``id(matvec)``.

    ``probe_blocks_for_q(iq, q)`` returns an iterable of ``(c0, n_real, G)``:
    ``G`` is the ``(n_probe, n_rmu)`` probe block (``n_probe % py == 0``),
    ``n_real`` how many of its rows are live (the rest are zero pad), and ``c0``
    the caller's own offset, passed back untouched.
    ``on_result(iq, q, iz, z, c0, n_real, W_tile, resids, iters)`` gets the
    DEVICE tile still sharded ``P('x','y')``; ``build_hook(iq, q, dq)`` is
    called once per q after the q-shifted payload exists.

    ``route='lift'`` runs route A — the Hartree ring removed from the Krylov
    problem by Woodbury — and then the tile ``on_result`` receives is
    ``T = Pi v``, NOT ``W - v``: the caller must close it with
    :func:`dyson_close_tile` (``compute_wc_qwedge`` does).  The
    sweep does not close it itself because the close is once per (q, z) over
    the whole assembled tile, i.e. after the probe chunks have been placed.

    ``deflation_rank`` — recycled eigenvectors per ``(q, z)`` (None = the
    measured default for this operator, :data:`LADDER_DEFLATION_RANK` on the
    ladder and 0 on the RPA operator; 0 = the diagonal-only engine).  See
    :func:`_deflation_for`.

    ``z_outer`` walks z OUTSIDE the q wedge (one z at a time: every q of z[0],
    then every q of z[1], ...) and calls ``on_z_done(iz, z)`` after the last q
    of each z, so a caller can hand that z's wedge off and free it before the
    next z starts.  The engine is still built once; the q-shifted payload, the
    preconditioner and the seed are rebuilt per (z, q), which is small next to
    the solve.  Every (q, z) solve sees the same operands either way, so the
    tiles do not depend on the order.  ``False`` is the historical order.

    PSI RESTS 2-D: every psi array is held with the band axis on one mesh
    axis and mu on the other (1/P per rank, :func:`_psi_at_rest_2d`), never
    band-whole and replicated over a sqrt(P) axis.  The jitted GMRES engine
    takes the 2-D operands and its matvec reshards to the ring layout inside
    the program, so the band-whole panels exist only transiently per matvec;
    the eager seed, preconditioner and snapshot get a transient ring view
    (:func:`_psi_ring_view`).  MEASURED against the replicated layout on Si 4^3
    SOC (480 mu, 8v x 20c, 8 q, 64 columns, P4, z = 0): wall +5.0 % warm /
    +1.0 % cold, W bitwise identical (claim 2861).  Chunked band-panel gathers
    inside the ring steps (transient 2/sqrt(P) of the band axis) are the
    matvec owner's follow-on.
    """
    # ``build_ladder_resolvent`` -> ``ensure_W_R(data, ...)`` populates
    # ``data['W_R']`` ONCE, here, OUTSIDE the q loop.  That is a correctness-
    # neutral, cost-material distinction:
    #
    #   * ``W_R = ifft_k(W_q)`` is a function of the INTERNAL momentum k - k'
    #     and of nothing else.  ``build_finite_q_data`` returns ``dict(data)``
    #     with only the conduction slots and ``V_q0`` swapped — it never
    #     touches ``W_q`` — so every q's ``W_R`` is the SAME array, and the
    #     shallow copy already carries it.
    #   * calling ``ensure_W_R`` per q was not merely recomputing it: it goes
    #     through ``bse_io.make_w_densifier``, which builds a FRESH ``@jax.jit``
    #     each call (``bse_densify.py:195``), so the tracing cache missed on
    #     "never seen function: _densify" at every q and the wedge paid n_q + 1
    #     trace+compiles.  MEASURED 2026-08-16 by the HLO/dispatch audit
    #     (``jax_explain_cache_misses``, evidence/hlo_audit/FINDINGS.md F1):
    #     4 jit__densify modules for a 2-q sweep, and exactly one cache miss,
    #     at the second q.
    #
    # This is what makes the module docstring's "the whole q x z sweep
    # dispatches ONE compiled program" true rather than aspirational.  The
    # PRECONDITIONER stays inside the loop: it reads the rolled ``eps_c`` and
    # the finite-q ``V_q0``, so it genuinely is per-q.
    if route not in ("plain", "lift"):
        raise ValueError(f"route must be 'plain' or 'lift', got {route!r}")
    lift = (route == "lift")
    # Explicit physical R/A states require no TRS gauge construction or
    # host gathering. The old folded RPA path remains the control.
    data = _psi_ring_view(data)
    # Build the matvec with include_v=False on route='lift' (when no full-H
    # moments are needed) so the zero-V Hartree ring is skipped at trace time;
    # moments still require the full-H matvec with include_v=True.
    skip_v_in_matvec = bool(lift and not with_moments and (include_w or data.get("physical_branches", False)))
    matvec, _, gen, snapshot, sh = build_ladder_resolvent(
        mesh_xy, data, include_w=include_w, include_v=(not skip_v_in_matvec))
    # ROUTE A (the Woodbury ring lift), as two constant tiles and nothing else.
    if lift:
        n_pad = int(data["V_q0"].shape[0])
        zero_v = jnp.zeros((n_pad, n_pad), dtype=data["V_q0"].dtype, device=sh.V)
        eye_v = _eye_sharded(n_pad, data["V_q0"].dtype, sh.V)
    if "W_R" not in data:                              # pragma: no cover
        raise RuntimeError(
            "sweep_q_wedge: build_ladder_resolvent did not populate "
            "data['W_R'].  The per-q loop below relies on the shallow copy "
            "build_finite_q_data returns carrying it; re-adding an in-loop "
            "ensure_W_R would restore the per-q densifier retrace instead.")
    z_list_ry = np.asarray(z_list_ry, dtype=np.complex128)
    if deflation_rank is None:
        deflation_rank = LADDER_DEFLATION_RANK if include_w else 0
    check_wbse_memory_limit(
        data, mesh_xy, include_w=include_w,
        max_krylov_vecs=min(int(gmres_max_iter), 64),
        deflation_rank=int(deflation_rank),
    )
    physical = bool(data.get("physical_branches", False))
    op_fn = partial(ladder_matvec_operands if physical else matvec_operands,
                    include_W=include_w)
    moment_actions = (_get_block_moment_actions(matvec, sh, jnp.complex128,
                                               retain_branches=physical)
                      if with_moments else None)
    data = _psi_at_rest_2d(data, mesh_xy)
    probe_planned = False

    def _q_payload(iq, qv):
        q = (int(qv[0]), int(qv[1]), int(qv[2]))
        # Gather ring-layout psi ONCE per q (never per matvec): eliminates
        # 4 psi AllGathers per GMRES iteration while keeping base `data` 2-D
        # at rest and releasing per-q ring psi immediately when q finishes.
        dq = build_finite_q_data(
            _psi_ring_view(data), q, mesh_xy,
            physical_branches=physical, omit_M=physical)
        # Each physical branch has its own exact diagonal. The lifted
        # solve removes only the Hartree tile from that same operator.
        solve_dq = dict(dq)
        if lift:
            solve_dq["V_q0"] = zero_v
        diag_hq = build_preconditioner_diagonal_sharded(
            solve_dq, mesh_xy,
            include_W=include_w, use_tda=False, exchange_channel="singlet")
        if build_hook is not None:
            build_hook(iq, q, dq)
        return q, dq, solve_dq, diag_hq

    def _solve_blocks(iq, q, dq, solve_dq, diag_hq, z_items):
        nonlocal probe_planned
        if probe_chunk_plan is not None and not probe_planned:
            probe_chunk_plan(dict(data=dq, sh=sh, mesh=mesh_xy, matvec=matvec,
                gen=gen, snapshot=snapshot, diag=diag_hq, operands=op_fn(solve_dq),
                snapshot_v=(eye_v if lift else None), deflation_rank=deflation_rank,
                max_iter=gmres_max_iter, tol=gmres_tol, with_slope=with_slope,
                with_moments=with_moments, moment_actions=moment_actions,
                z_outer=z_outer, nz=len(z_list_ry)))
            probe_planned = True
        # One deflation space per (q, z), harvested on the first probe block
        # and reused by every later block: the operator does not depend on
        # the probe, so the eigenvectors every column pays for are found once.
        defl_by_z: dict = {}
        for c0, n_real, G in probe_blocks_for_q(iq, q):
            rhs = build_probe_rhs(G, dq, gen, sh)
            moments = {}
            if with_moments and any(iz == 0 for iz, _z in z_items):
                moments = _project_screening_actions(
                    moment_actions(rhs, op_fn(dq)), dq, snapshot, view=None)
            # Multi-shift Krylov reuse: when solving multiple shifts at the same
            # (q, probe block) without slope actions or per-shift deflation, share
            # ONE Arnoldi basis across all shifts (2-4x fewer matvecs, exact parity).
            if len(z_items) > 1 and not with_slope and deflation_rank == 0:
                z_vals = [complex(z) for _iz, z in z_items]
                W_tiles, res_list, it_list = apply_multishift_screening_resolvent_block(
                    G, z_vals, dq, matvec, diag_hq, gen, snapshot, sh,
                    max_iter=gmres_max_iter, tol=gmres_tol, rhs=rhs,
                    solve_data=(solve_dq if lift else None),
                    snapshot_v=(eye_v if lift else None),
                    operands_fn=op_fn, view=None)
                for (iz, z), W_tile, resids, iters in zip(z_items, W_tiles, res_list, it_list):
                    if with_moments:
                        fields = dict(moments) if iz == 0 else {}
                        on_result(iq, q, iz, complex(z), c0, n_real,
                                  W_tile, resids, iters, fields)
                    else:
                        on_result(iq, q, iz, complex(z), c0, n_real,
                                  W_tile, resids, iters)
                continue
            for iz, z in z_items:
                if deflation_rank > 0 and iz not in defl_by_z:
                    defl_by_z[iz] = _deflation_for(
                        matvec, diag_hq, complex(z),
                        op_fn(solve_dq if lift else dq), rhs,
                        rank=int(deflation_rank))
                result = apply_screening_resolvent_block(
                    G, complex(z), dq, matvec, diag_hq, gen, snapshot, sh,
                    max_iter=gmres_max_iter, tol=gmres_tol, return_iters=True,
                    rhs=rhs,
                    solve_data=(solve_dq if lift else None),
                    snapshot_v=(eye_v if lift else None),
                    operands_fn=op_fn,
                    deflation=defl_by_z.get(iz),
                    view=None, with_slope=with_slope)
                W_tile, resids, iters = result[:3]
                if with_slope or with_moments:
                    fields = dict(result[3]) if with_slope else {}
                    if iz == 0:
                        fields.update(moments)
                    on_result(iq, q, iz, complex(z), c0, n_real,
                              W_tile, resids, iters, fields)
                else:
                    on_result(iq, q, iz, complex(z), c0, n_real,
                              W_tile, resids, iters)

    if z_outer:
        for iz, z in enumerate(z_list_ry):
            for iq, qv in enumerate(q_list):
                q, dq, solve_dq, diag_hq = _q_payload(iq, qv)
                _solve_blocks(iq, q, dq, solve_dq, diag_hq, [(iz, z)])
                del dq, solve_dq, diag_hq
            if on_z_done is not None:
                on_z_done(iz, complex(z))
        return
    for iq, qv in enumerate(q_list):
        q, dq, solve_dq, diag_hq = _q_payload(iq, qv)
        _solve_blocks(iq, q, dq, solve_dq, diag_hq, list(enumerate(z_list_ry)))


#: The psi carriers of the ring matvec payload: band axis 1, mu last.
_PSI_KEYS = ("psi_c_X", "psi_c_Y", "psi_v_X", "psi_v_Y",
             "psi_c_W_X", "psi_c_W_Y", "psi_v_W_X", "psi_v_W_Y",
             "psi_c_A_X", "psi_c_A_Y", "psi_v_A_X", "psi_v_A_Y")


def _psi_at_rest_2d(d: dict, mesh_xy: Mesh) -> dict:
    """Shallow copy of ``d`` with every psi carrier at 1/P per rank.

    The ring layout keeps the band axis whole and mu on one mesh axis
    (``*_X``: mu on x; ``*_Y``: mu on y), i.e. replicated over the other
    sqrt(P) axis.  At rest the band axis takes that other axis instead:
    ``*_X`` -> ``P(None, 'y', None, 'x')``, ``*_Y`` -> ``P(None, 'x', None,
    'y')``.  The band extent must divide that axis; the loader pads it to the
    mesh (``pad_bands``), and an extent that does not divide is refused by
    ``runtime.padding.authenticate_padded_axis`` rather than replicated.
    """
    from runtime.padding import authenticate_padded_axis
    out = dict(d)
    for key in _PSI_KEYS:
        a = d.get(key)
        if a is None:
            continue
        mu_axis = "x" if key.endswith("_X") else "y"
        band_axis = "y" if mu_axis == "x" else "x"
        # The loader pads the band window to the mesh (pad_bands); the
        # padding owner refuses a band carrier that is not already padded.
        n_band = int(a.shape[1])
        authenticate_padded_axis(n_band, n_band, int(mesh_xy.shape[band_axis]),
                                 name=f"ladder psi {key} band carrier")
        out[key] = _reshard(
            a, NamedSharding(mesh_xy, P(None, band_axis, None, mu_axis)))
    return out


def _psi_ring_view(d: dict) -> dict:
    """Transient ring-layout view of a 2-D payload, for the eager stages.

    The seed generator, preconditioner and snapshot are jits with explicit
    ring ``in_shardings``, which refuse a committed argument of another
    layout.  The view lives only for the one eager call it feeds.
    """
    out = dict(d)
    for key in _PSI_KEYS:
        a = d.get(key)
        if a is None:
            continue
        mu_axis = a.sharding.spec[3] if len(a.sharding.spec) > 3 else None
        out[key] = _reshard(
            a, NamedSharding(a.sharding.mesh, P(None, None, None, mu_axis)))
    return out


_RESHARD_CACHE: dict = {}
_EYE_CACHE: dict = {}


def _identity(t):
    return t


def _reshard(a: jax.Array, sharding: NamedSharding) -> jax.Array:
    """On-device relayout of a sharded array (a jitted identity)."""
    if a.sharding == sharding:
        return a
    fn = _RESHARD_CACHE.get(sharding)
    if fn is None:
        fn = jax.jit(_identity, out_shardings=sharding)
        _RESHARD_CACHE[sharding] = fn
    return fn(a)


def _eye_sharded(n: int, dtype, sharding: NamedSharding) -> jax.Array:
    """Sharded identity matrix allocated directly in ``sharding``."""
    key = (int(n), jnp.dtype(dtype), sharding)
    fn = _EYE_CACHE.get(key)
    if fn is None:
        n_i, dt = int(n), jnp.dtype(dtype)

        def _make_eye():
            return jnp.eye(n_i, dtype=dt)

        fn = jax.jit(_make_eye, out_shardings=sharding)
        _EYE_CACHE[key] = fn
    return fn()


#: Recycled eigenvectors per (q, z) on the LADDER operator, and the Arnoldi
#: length that finds them.  MEASURED on Si 4x4x4 SOC (480 centroids, 8v x 20c,
#: P4; ``runs/Si/106_bsew_20260926``): the ladder's diagonally preconditioned
#: resolvent has eigenvalues far from 1 at finite q -- on BOTH sides of zero
#: ([-0.78, 4.22] at the third wedge q) -- and every probe column paid for
#: them separately: 9 / 22 / 98 GMRES iterations at the first three wedge q,
#: against 7-9 on the RPA operator of the same payload, whose preconditioned
#: spectrum sits in [1, 2.15].  Through this engine, iterations per column at
#: (rank, Arnoldi) = 0, (32, 64), (48, 96), (64, 128): 22.4 / 11.5 / 9.3 / 8.3
#: at q1 and 97.8 / 53.8 / 41.3 / 23.1 at q2; one warm harvest at (64, 128)
#: costs 1.44 s = 128 matvecs, once per (q, z).  A harvest reused at a
#: neighbouring q is WORSE than none (111 iterations at q2), so it is per q.
#: The RPA operator gets no deflation.
LADDER_DEFLATION_RANK = 64
LADDER_DEFLATION_ARNOLDI = 128


def _deflation_for(matvec, diag_h, z, operands, rhs, *, rank: int):
    """Harvest the ``(U, C)`` spectral deflation for one ``(q, z)`` operator.

    Seeded with the sum of the block's right-hand sides (every probe column's
    content, deterministic and rank-consistent).  ``LADDER_DEFLATION_ARNOLDI``
    matvecs, once per ``(q, z)``; the solve reuses the result for every probe
    chunk.
    """
    from .bse_gmres import harvest_spectral_deflation
    seed = jnp.sum(rhs, axis=1, keepdims=True)
    defl, _ritz = harvest_spectral_deflation(
        matvec, diag_h, z, operands, seed,
        n_arnoldi=max(LADDER_DEFLATION_ARNOLDI, 2 * int(rank)),
        rank=int(rank))
    return defl


def prepare_ladder_head(restart_path, mesh_xy, *, input_file, head_dipole_path=None,
                        head_n_occ=None, include_w=True, data=None,
                        live_head_dipole=None):
    """Prepare the one Gamma operator and dipole for a streamed head solve.

    Returns the existing operator, runtime payload, dipole and its transition
    energies. A caller refining frequency supports retains these locally,
    instead of loading/rebuilding the same wavefunctions and W_R per batch.
    No payload is placed in a module cache. A no-rung RPA operator requests
    bare interactions only; it never reads or rebuilds a screened W0.

    When ``live_head_dipole`` is given as ``(velocity_cv, delta_cv)`` (the
    self-consistent live path), ``data`` must also be supplied in memory and
    neither ``restart_path`` nor ``head_dipole_path`` is opened on disk.
    """
    if data is None:
        if live_head_dipole is not None:
            raise ValueError(
                "prepare_ladder_head: live_head_dipole requires an in-memory data payload")
        if include_w:
            require_rpa_rung(restart_path)
        data = load_bse_data_from_restart_sharded(
            restart_path, n_val=None, n_cond=None, mesh_xy=mesh_xy,
            input_file=input_file, inject_head=False, inject_w_head=include_w,
            q0_head="diagonal", load_v_full=False, native_grid_only=True,
            need_W=include_w, hoist_m=False, exchange_channel="singlet", w_series="w_rpa")
        # This Gamma-only payload is owned here. Supplied data is borrowed,
        # including a body's already prepared W_R, and is never donated here.
        if include_w:
            ensure_W_R(data, True, mesh_xy, consume_W_q=True)
    elif include_w and "W_R" not in data:
        ensure_W_R(data, True, mesh_xy, consume_W_q=True)
    from .head_resolvent import build_head_dipole, build_head_operator

    if live_head_dipole is not None:
        velocity_cv, delta_cv = live_head_dipole
    else:
        from file_io.restart_bundle import load_dipole_h5
        from .bse_window import _parse_wfn_path
        n_val, n_cond = int(data["n_val"]), int(data["n_cond"])
        velocity_cv, delta_cv, _ = load_dipole_h5(
            head_dipole_path, wfn_path=_parse_wfn_path(input_file), mesh_xy=mesh_xy,
            band_rows=(int(head_n_occ), int(head_n_occ) + n_cond),
            band_cols=(int(head_n_occ) - n_val, int(head_n_occ)),
            band_shape=(int(data["n_cond_pad"]), int(data["n_val_pad"])))
    d_pair = build_head_dipole(
        velocity_cv, delta_cv,
        n_cond_pad=int(data["n_cond_pad"]),
        n_val_pad=int(data["n_val_pad"]))
    head_data = build_finite_q_data(_psi_ring_view(data), (0, 0, 0), mesh_xy,
                                    physical_branches=True, omit_M=True)
    head_op = build_head_operator(mesh_xy, head_data, include_w=include_w)
    return head_op, head_data, d_pair, delta_cv


def compute_ladder_head(
    restart_path, z_list_ry, mesh_xy, *, input_file, head_dipole_path=None,
    head_n_occ=None, head_pref, gmres_tol, gmres_max_iter, include_w=True, data=None,
    live_head_dipole=None, with_slope=False, with_moments=False,
):
    """Gamma-only micro-reducible tensor on the body's exact H backend.

    The same full transition-window loader supplies the operator; a prepared
    head can instead be retained across refinements by the head-fit owner.
    """
    from .head_resolvent import solve_head_tensor
    head_op, head_data, d_pair, delta_cv = prepare_ladder_head(
        restart_path, mesh_xy, input_file=input_file,
        head_dipole_path=head_dipole_path, head_n_occ=head_n_occ,
        include_w=include_w, data=data, live_head_dipole=live_head_dipole)
    return solve_head_tensor(
        head_op, head_data, d_pair, z_list_ry, pref=float(head_pref),
        max_iter=int(gmres_max_iter), tol=float(gmres_tol),
        arm=("micro_reducible_bse" if include_w
             else "micro_reducible_rpa_resolvent"),
        delta_cvk=delta_cv, with_slope=with_slope, with_moments=with_moments)


def compute_wc_qwedge(
    restart_path: Optional[str],
    z_list_ry,
    mesh_xy: Mesh,
    *,
    include_w: bool = True,
    gmres_tol: float,
    gmres_max_iter: int,
    probe_chunk: Optional[int] = None,
    input_file: Optional[str] = None,
    route: str = "auto",
    head_dipole_path: Optional[str] = None,
    head_n_occ: Optional[int] = None,
    head_pref: Optional[float] = None,
    deflation_rank: Optional[int] = None,
    on_z: Optional[Callable] = None,
    with_slope: bool = False,
    with_moments: bool = False,
    live_data: Optional[dict] = None,
    live_sym=None,
    live_head_dipole=None,
) -> WLadderWedge:
    """Ladder ``W(z) - v`` bodies for every irreducible q and every requested z.

    ``on_z`` (optional) switches the facade to ONE z AT A TIME: the sweep walks
    z outside the q wedge, and after the last q of each z it calls
    ``on_z(iz, z, wc_z, resid_z, iters_z)`` with that z's
    ``(nq_irr, mu_pad, mu_pad)`` wedge at ``P(None, 'x', 'y')`` and its
    ``(nq_irr, n_pad)`` host residuals and iteration counts, then drops the
    tile.  The resident set is one z's wedge instead of the
    ``(nz, nq, mu, mu)`` stack, and the returned wedge carries ``wc=None``.
    psi rests 2-D (:func:`sweep_q_wedge`).

    ``with_slope`` supplies exact ``dWc_ds`` (Ry^-1, s=z_Ry^2) and
    ``Wc_minus_z`` (Ry) for an independent evenness check. ``with_moments``
    computes M0..M3 once per q through the same full H (units Ry^(j+2));
    M0/M2 certify vanishing odd-in-z coefficients and M1/M3 feed the model.
    The caller must check these raw fields; none is Hermitized or projected.
    With either flag, ``on_z`` receives a sixth dictionary of face-sharded
    ``(nq_irr, mu_pad, mu_pad)`` fields. M0..M3 are supplied at the first z
    only and then released. Without streaming the
    returned ``response_fields`` carries all requested values (slopes and
    reflected values have a leading z axis). Streaming retains no response
    matrices in the return. Residual/iteration outputs cover every shifted solve.
    These actions require the full operator, so ``route='auto'`` chooses
    ``plain`` and an explicitly requested ring lift refuses.

    The facade the GW stage helper calls.  ``z_list_ry`` are complex Rydberg
    frequencies (cohsex: ``{0}``; gn_ppm: ``{0, i w_p}``; mpa: its sample plan);
    the result is a :class:`WLadderWedge`.

    ``probe_chunk`` is the memory knob: columns of the mu^2 tile solved per
    block. None chooses a bounded width from the common tile policy, then
    checks the executed programs and carries against the run's memory room.
    A positive request is honored and priced. The carrier must be a
    multiple of ``py`` because the reduce-scatter snapshot tiles the probe axis
    over ``y``. Chunking trades stage dispatches for memory; the operator and
    solver tolerance are unchanged. The compiled engine is shared, since ``n_probe`` is the only shape that
    changes and a chunked sweep uses ONE ``n_probe`` for all chunks except a
    final short one (which is zero-padded up, not re-shaped).

    CONTRACT NOTE (deviation, stated loudly): the frozen facade in
    DESIGN_2026-08-15 section 4 takes ``restart_path`` alone.  The symmetry
    wedge cannot be derived from the restart — ``SymMaps`` needs the WFN, which
    is named by the INPUT DECK — and the sharded loader needs the same deck to
    resolve the k-grid for flat-q restart layouts.  ``input_file`` is therefore
    an ADDITIVE keyword; every call in the frozen contract's shape still type-
    checks, and omitting it raises naming exactly what is missing rather than
    guessing a deck path next to the restart.

    ``route`` — which resolvent the solve runs.

    * ``"lift"`` — route A: the Hartree ring is removed from the Krylov
      problem by Woodbury and put back with ONE dense ``N_mu`` Dyson,
      ``W - v = v T (I - T)^{-1}``.  Fewer iterations (14.5 -> 11.1 at z=0,
      measured) at unchanged per-iteration cost, and a strictly SMALLER true
      residual at the same nominal tolerance.
    * ``"plain"`` — the full operator with the in-tree diagonal
      preconditioner: the historical path, kept selectable for A/B and used
      wherever the closing Dyson cannot run.
    * ``"auto"`` (default) retains ``"lift"`` on one device and ``"plain"``
      on a mesh. Explicit ``"lift"`` uses the shared room-resolved dense
      solve and face GEMM for its closing Dyson. Slopes and moments require
      the full operator and continue to use ``"plain"``.
    """
    if live_data is None and input_file is None:
        raise ValueError(
            "compute_wc_qwedge needs input_file= (the COHSEX/GW input deck) in "
            "addition to restart_path: the irreducible q-wedge comes from "
            "SymMaps, which is built from the WFN named by the deck, and the "
            "sharded BSE loader resolves the k-grid from it for flat-q restart "
            "layouts. Pass the same deck the GW driver was run with.")
    if live_data is not None and live_sym is None:
        raise ValueError(
            "compute_wc_qwedge(live_data=...) requires live_sym= (the run's SymMaps)")
    px, py = mesh_xy.devices.shape
    z_list_ry = np.asarray(z_list_ry, dtype=np.complex128)
    if z_list_ry.ndim != 1 or z_list_ry.size == 0:
        raise ValueError(
            f"z_list_ry must be a non-empty 1-D list of complex Rydberg "
            f"frequencies; got shape {z_list_ry.shape}.")
    # Argument checks BEFORE the restart read: a caller that got probe_chunk
    # wrong should learn it in milliseconds, not after a multi-GB sharded load.
    if probe_chunk is not None:
        if int(probe_chunk) <= 0:
            raise ValueError(f"probe_chunk must be positive; got {probe_chunk}")
        from runtime.padding import padded_axis
        probe_chunk = padded_axis(
            int(probe_chunk), mesh_xy, name="BSE ladder probe chunk",
            spec=P("y"), axis=0).carrier

    if live_data is not None:
        data = live_data
        if include_w and "W_R" not in data:
            ensure_W_R(data, True, mesh_xy, consume_W_q=True)
        data = _psi_at_rest_2d(data, mesh_xy)
        sym = live_sym
    else:
        # The rung is the RPA W(0) by construction (W_BSE = W[chi of H with
        # -W_RPA(0)]); a ladder-stamped W0 would count the ladder twice.
        if include_w:
            require_rpa_rung(restart_path)
        # FULL chi0 band window on both legs — the pair basis must span exactly the
        # window the GW chi0 consumed, or the ladder resolvent is solving a smaller
        # problem than the W_R kernel it is fed (band-window parity, bse_w_exact.main).
        data = load_bse_data_from_restart_sharded(
            restart_path, n_val=None, n_cond=None, mesh_xy=mesh_xy,
            input_file=input_file, inject_head=False, inject_w_head=include_w,
            q0_head="diagonal", load_v_full=False, load_v_qirr=True,
            native_grid_only=True, need_W=include_w, hoist_m=False,
            exchange_channel="singlet", w_series="w_rpa")
        # The public facade owns this restart read; no caller can retain W_q.
        # Per-q diagonals and the optional later head share the small saved q=0
        # slice and this one W_R instead of keeping both all-q representations.
        if include_w:
            ensure_W_R(data, True, mesh_xy, consume_W_q=True)
        data = _psi_at_rest_2d(data, mesh_xy)
        sym = _symmetry_tables(input_file)

    if live_head_dipole is not None:
        if head_pref is None:
            raise ValueError(
                "ladder head with live_head_dipole requires head_pref")
    else:
        head_args = (head_dipole_path, head_n_occ, head_pref)
        if any(value is not None for value in head_args) and not all(
                value is not None for value in head_args):
            raise ValueError(
                "ladder head requires head_dipole_path, head_n_occ, and "
                "head_pref together; a partial request cannot identify the "
                "transition manifold or normalization.")

    q_list = np.asarray(sym.q_irr_kgrid_int, dtype=int)
    n_pad = int(data["V_q0"].shape[0])
    nlog = int(data["n_rmu"])
    chunk = n_pad if probe_chunk is None else min(int(probe_chunk), n_pad)

    # Probe block ROWS are the probe columns (apply_screening_resolvent_block
    # takes (n_probe, n_rmu) with row i the density-space probe vector), so the
    # full basis enters as the identity and a chunk as a row slice of it.  A
    # short final chunk is zero-PADDED up to `chunk` rather than reshaped, so
    # every chunk hits the same compiled engine.
    #
    # THE WALK STOPS AT ``nlog``, NOT AT ``n_pad``, and that is a correctness
    # requirement rather than a saved solve.  A probe on a PAD centroid has an
    # identically zero right-hand side (the loader zero-pads psi, so
    # ``f = M^dag (v g_pad) = 0``), and the shifted GMRES normalises by
    # ``||r0||``: 0/0 makes the whole column NaN, which then survives every
    # later step because ``0 * NaN`` is NaN, not 0.  MEASURED 2026-08-15 (JID
    # 57064957, the wiring-closure gate at 2x2): with the identity taken over
    # all 400 padded columns the assembled tile carried ``nan+nanj`` at every
    # pad entry while all 399 logical columns were correct.  The pad columns of
    # ``W - v`` are ZERO by construction — there is no such centroid — and the
    # accumulator is allocated zero, so not solving them IS the right value.
    # The same reasoning covers the zero ROWS of a short final chunk: their
    # columns are NaN inside ``W_tile`` and ``_accumulate_columns`` takes only
    # the first ``n_real``.
    nz, nq = int(z_list_ry.size), int(len(q_list))
    tiles = [[None] * nq for _ in range(nz)]
    resid = np.zeros((nz, nq, n_pad), dtype=np.float64)
    iters = np.zeros((nz, nq, n_pad), dtype=np.int32)
    response_tiles = ({name: [[None] * nq for _ in range(nz)]
                       for name in ("dWc_ds", "Wc_minus_z")} if with_slope else {})
    moment_tiles = ({name: [None] * nq for name in ("M0", "M1", "M2", "M3")}
                    if with_moments else {})
    moment_fields = {}
    progress = _resolvent_progress(data, include_w=include_w, nz=nz, nq=nq,
                                   n_logical=nlog, tol=gmres_tol, max_iter=gmres_max_iter)

    if route not in ("auto", "plain", "lift"):
        raise ValueError(
            f"route must be 'auto', 'plain' or 'lift', got {route!r}")
    n_dev = int(np.prod(mesh_xy.devices.shape))
    if route == "auto":
        route = ("lift" if not (with_slope or with_moments)
                 and n_dev == 1 else "plain")
    if route == "lift" and (with_slope or with_moments):
        raise ValueError("Response slopes/moments require route='plain': they are "
                         "actions of the full H, including its Hartree ring.")

    def plan_probes(context):
        nonlocal chunk
        # Reserve the full future result even though first-q planning happens
        # before any of its rows exist. Stack/placement copies are separate
        # lifetimes; do not sum their peaks with a live GMRES workspace.
        face = 16*n_pad*n_pad//n_dev
        bank_fields = nq*((1+2*int(with_slope))*(1 if on_z is not None else nz)
                          + 4*int(with_moments) + int(route == "lift"))
        chunk = _plan_probe_chunk(context, probe_chunk, n_pad=n_pad,
            carry_bytes=(bank_fields+1)*face,
            stack_bytes=((bank_fields+nq) if on_z is not None else 3*bank_fields)*face)

    def _on_result(iq, q, iz, z, c0, n_real, W_tile, resids, its, fields=None):
        tiles[iz][iq] = _accumulate_columns(
            tiles[iz][iq], W_tile, c0, n_real, n_pad, mesh_xy)
        resid[iz, iq, c0:c0 + n_real] = np.asarray(gather_to_host(resids))[:n_real]
        iters[iz, iq, c0:c0 + n_real] = np.asarray(gather_to_host(its))[:n_real]
        progress.update(iz, iq, c0, n_real, iters[iz, iq, c0:c0 + n_real],
                        resid[iz, iq, c0:c0 + n_real], chunk)
        for name, value in (fields or {}).items():
            if name in moment_tiles:
                moment_tiles[name][iq] = _accumulate_columns(
                    moment_tiles[name][iq], value, c0, n_real, n_pad, mesh_xy)
            else:
                response_tiles[name][iz][iq] = _accumulate_columns(
                    response_tiles[name][iz][iq], value, c0, n_real, n_pad, mesh_xy)

    # The lift's closing Dyson needs each q's OWN ``v`` tile, which only the
    # q-shifted payload carries; ``build_hook`` is the sweep's existing seam
    # for exactly that and costs nothing on the plain route.
    v_by_q: dict = {}

    wedge_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _stack_rows(rows):
        value = jax.lax.with_sharding_constraint(
            jnp.stack(rows, axis=0).astype(jnp.complex128),
            NamedSharding(mesh_xy, P(None, "x", "y")))
        _assert_pad_block_is_zero(value, nlog)
        return value

    def _on_z_done(iz, z):
        row = tiles[iz]
        if route == "lift":
            row = [dyson_close_tile(row[iq], v_by_q[iq])
                   for iq in range(nq)]
        wc_z = jax.lax.with_sharding_constraint(
            jnp.stack(row, axis=0).astype(jnp.complex128),
            NamedSharding(mesh_xy, P(None, "x", "y")))
        tiles[iz] = None
        del row
        _assert_pad_block_is_zero(wc_z, nlog)
        if with_slope or with_moments:
            fields = {}
            for name, by_z in response_tiles.items():
                fields[name] = _stack_rows(by_z[iz])
                by_z[iz] = None
            if iz == 0:
                for name in tuple(moment_tiles):
                    rows = moment_tiles.pop(name)
                    moment_fields[name] = _stack_rows(rows)
                    del rows
            fields.update(moment_fields)
            on_z(iz, z, wc_z, resid[iz], iters[iz], fields)
            if iz == 0:
                moment_fields.clear()
        else:
            on_z(iz, z, wc_z, resid[iz], iters[iz])

    sweep_q_wedge(
        data, mesh_xy, q_list, z_list_ry, include_w=include_w,
        probe_blocks_for_q=lambda _iq, _q: _identity_probe_blocks(nlog, n_pad, chunk),
        gmres_tol=gmres_tol, gmres_max_iter=gmres_max_iter,
        on_result=_on_result, route=route, deflation_rank=deflation_rank,
        build_hook=((lambda iq, q, dq: v_by_q.__setitem__(iq, dq["V_q0"]))
                    if route == "lift" else None),
        z_outer=on_z is not None,
        on_z_done=(_on_z_done if on_z is not None else None),
        with_slope=with_slope, with_moments=with_moments,
        probe_chunk_plan=plan_probes)

    if on_z is not None:
        wc = None
    elif route == "lift":
        # Every accumulated tile is ``T = Pi v``; the ring goes back in here,
        # ONCE per (q, z), through the closing Dyson.
        tiles = [[dyson_close_tile(tiles[iz][iq], v_by_q[iq])
                  for iq in range(nq)] for iz in range(nz)]

    # Stack (nz, nq, mu_pad, nu_pad) and KEEP the pad — see WLadderWedge.wc.
    # The pad rows/columns are already zero (identity probe on a zero-psi pad
    # centroid), and stripping them here would make the tile's last two axes
    # n_rmu-wide, which the documented P(None, None, 'x', 'y') sharding cannot
    # express for an n_rmu that does not divide the mesh (399 on a 2x2 —
    # measured, JID 57064957).  The logical extent travels as `n_rmu`.
    if on_z is None:
        stacked = jnp.stack([jnp.stack(row, axis=0) for row in tiles], axis=0)
        wc = jax.lax.with_sharding_constraint(
            stacked.astype(jnp.complex128), wedge_sh)
        _assert_pad_block_is_zero(wc, nlog)
    response_fields = None
    if (with_slope or with_moments) and on_z is None:
        response_fields = {name: _stack_rows(rows) for name, rows in moment_tiles.items()}
        for name, by_z in response_tiles.items():
            response_fields[name] = jax.lax.with_sharding_constraint(
                jnp.stack([_stack_rows(rows) for rows in by_z], axis=0), wedge_sh)
    head_result = None
    if head_dipole_path is not None or live_head_dipole is not None:
        head_result = compute_ladder_head(
            restart_path, z_list_ry, mesh_xy, input_file=input_file,
            head_dipole_path=head_dipole_path, head_n_occ=head_n_occ,
            head_pref=head_pref, gmres_tol=gmres_tol,
            gmres_max_iter=gmres_max_iter, include_w=include_w, data=data,
            live_head_dipole=live_head_dipole)
    return WLadderWedge(
        wc=wc,
        n_rmu=nlog,
        z_list_ry=z_list_ry,
        q_irr_kgrid_int=q_list,
        irr_idx_q=np.asarray(sym.irr_idx_q),
        sym_idx_q=np.asarray(sym.sym_idx_q),
        q_irr_full_idx=np.asarray(sym.q_irr_full_idx),
        gmres_resid=resid,
        gmres_iters=iters,
        include_w=bool(include_w),
        head_result=head_result,
        response_fields=response_fields,
    )


#: Checked executables by operand signature and shared LU decision, never room or data.
_DYSON_CACHE: dict = {}


def _dyson_close_program(mesh, linear, n):
    """The complete right-Dyson body, shared by pricing and execution."""
    from common.collectives import transpose_xy
    from distrib_la import checked_program, matmul
    face = NamedSharding(mesh, P("x", "y"))
    def close(t, v):
        b = transpose_xy(t, mesh)
        a = jnp.eye(n, dtype=t.dtype) - b
        yt = linear.batched(a[None], b[None])[0]
        y = transpose_xy(yt, mesh)
        return matmul(v.astype(t.dtype), y, mesh=mesh, batched_route="auto")
    return checked_program(close, mesh, face, in_shardings=(face, face))


def dyson_close_tile(T: jax.Array, V_q0: jax.Array) -> jax.Array:
    """Close ``Wc = v T (I-T)^-1`` on the input centroid face.

    Zero padded rows/columns of T and v give an identity pad in I-T and exactly
    zero Wc padding. The right solve is implemented literally by transposing
    both operands through the shared face mover; no commutation, Hermitian
    projection or normal equations are used. The complete checked program
    and matching native workspace are admitted beside the live operands.
    """
    from dataclasses import replace
    from common.collectives import single_device_mesh
    from common.gpu_utils import device_budget_bytes
    from distrib_la import (plan, lu_workspace_query,
                            room_or_exhausted, local_lu_workspace,
                            mesh_platform, resolve_backend, provider_contexts)
    from lxkit import memory
    from runtime.aot_memory import compiled_price

    if T.ndim != 2 or T.shape[0] != T.shape[1] or V_q0.shape != T.shape:
        raise ValueError("ring-lift close requires equal square T and v")
    mesh = getattr(T.sharding, "mesh", None)
    if mesh is None:
        mesh = single_device_mesh()
    face = NamedSharding(mesh, P("x", "y"))
    n = int(T.shape[0])
    budget = int(device_budget_bytes())
    room = memory.room(bucketed=False)
    available = room_or_exhausted(room, stage="BSE ring-lift close",
                                 priced_bytes=max(0, budget-room), available_bytes=budget)
    linear = plan("solve_lu", mesh, backend="distributed", n=n,
                  batched_route="auto", budget_bytes=available)
    operands = (T, V_q0)
    abstract = jax.ShapeDtypeStruct((1, n, n), T.dtype)
    held = {}

    def build(linear, label=None):
        key = (tuple(T.shape), str(T.dtype), str(V_q0.dtype), face,
               linear.decision(abstract, abstract))
        if key not in _DYSON_CACHE:
            call = _dyson_close_program(mesh, linear, n)
            executable = call.lower(*operands).compile()
            extra = 0
            if mesh_platform(mesh) == "CUDA":
                extra = (local_lu_workspace(mesh, n, T.dtype) if linear.backend == "one_device"
                         else lu_workspace_query(mesh, n, n, T.dtype, 0, linear.budget_bytes))
            price = compiled_price(compiled=executable, extra=extra,
                ranks=int(mesh.size), face=linear.backend != "one_device", source="BSE ring-lift close",
                contexts=False)
            price = replace(price, whole=n if linear.backend == "one_device" else 0)
            _DYSON_CACHE[key] = call, executable, price
        call, executable, price = _DYSON_CACHE[key]
        price = price + memory.Price(outside=provider_contexts(linear))
        held[linear.backend if label is None else label] = call, executable, price
        return price

    price = build(linear)
    routes = [(linear.backend, price)]
    if linear.backend == "one_device":
        def backup():
            backend = resolve_backend("solve_lu", "distributed", mesh, n=n, size_route=False)
            return build(plan("solve_lu", mesh, backend=backend, n=n, batched_route="auto"),
                         label="distributed face")
        routes = ([("distributed face", backup())] if price.bytes() > room else
                  [(linear.backend, price), ("distributed face", backup)])
    chosen = memory.admit("BSE ring-lift close", routes, room)
    call, executable, price = held[chosen]
    memory.book(memory.priced(price.bytes(), "compiled ring-lift close and native workspace",
                              increment=True), stage="bse.ladder_close")
    return call.finish(operands, executable(*operands))


#: ``(shape, dtype, sharding, nlog) -> jitted worst-pad reduction``.  Cached
#: for the reason every other jit in this file is: ``jax.jit`` keys on function
#: identity, so building one per call re-traces every time (the F1 defect, in
#: miniature).
_PAD_CHECK_CACHE: dict = {}


def _assert_pad_block_is_zero(wc: jax.Array, nlog: int) -> None:
    """The pad rows and columns of the wedge are EXACTLY zero, checked here.

    The producer owns this guarantee (design amendment 2026-08-15): a
    consumer cannot tell "the pad is zero because there is no such centroid"
    from "the pad is zero because nothing was written there", and every
    downstream contraction multiplies the pad by a zero ζ row, where a NaN or
    an inf would NOT be inert (``0 * NaN`` is NaN).

    A MASKED REDUCTION UNDER ``jax.jit``, NOT A SLICE, and the difference is
    the whole μ²-class question.  The obvious spelling —
    ``max(|wc[..., nlog:, :]|), max(|wc[..., :, nlog:]|)`` evaluated eagerly —
    slices a ``P(None, None, 'x', 'y')`` array on the axes it is sharded on,
    and each eager slice ALL-GATHERS that axis: measured
    ``c128[nz, nq, N_mu, N_mu/p]`` per rank, ~4.0 GB/rank at N_mu = 1e4,
    p = 32, nz = 8, nq = 10, on the return path of every wedge whose n_rmu is
    not a multiple of p_x·p_y — i.e. essentially every real deck (HLO audit
    2026-08-16, FINDINGS.md F3; it is the same hazard as the
    ``stacked[:, :, :nlog, :nlog]`` return this file already lost once).
    Masking is elementwise, so GSPMD keeps the operand exactly where it is and
    the only collectives are the volume-preserving ones the reduction itself
    needs; the two scalars come back replicated.
    """
    n_pad = int(wc.shape[-1])
    if n_pad == nlog:
        return
    key = (tuple(wc.shape), str(wc.dtype), wc.sharding, int(nlog))
    fn = _PAD_CHECK_CACHE.get(key)
    if fn is None:
        sharding, n_logical = wc.sharding, int(nlog)

        def _worst(a):
            a = jax.lax.with_sharding_constraint(a, sharding)
            is_pad = jnp.arange(a.shape[-1]) >= n_logical
            mag = jnp.abs(a)
            return jnp.max(jnp.where(is_pad[:, None] | is_pad[None, :],
                                     mag, jnp.zeros((), mag.dtype)))

        fn = jax.jit(_worst)
        _PAD_CHECK_CACHE[key] = fn
    worst = float(jax.device_get(fn(wc)))
    if not (worst == 0.0):
        raise RuntimeError(
            f"w_ladder: the padded block of the returned wedge is not zero "
            f"(max |.| = {worst!r} over rows/cols {nlog}:{n_pad}).  Pad "
            f"centroids do not exist, so their W - v must be identically "
            f"zero; a NaN here is the zero-rhs GMRES signature (0/0 in the "
            f"Arnoldi normalisation) and a finite value means a pad column "
            f"was solved as if it were physical.")


#: ``(tile_sh, n_pad, tile_shape, tile_dtype) -> jitted placement``.
#: Neither ``c0`` nor ``n_real`` is in the cache key: both are traced inside
#: ``shard_map``, so one compiled executable serves every chunk offset and
#: short tail without all-gathering the ``n_pad`` accumulator.
_ACCUMULATE_CACHE: dict = {}


def _accumulate_columns(acc, W_tile, c0: int, n_real: int, n_pad: int,
                        mesh_xy: Mesh):
    """Place a probe chunk's ``(mu_X, probe_Y)`` tile into the ``(mu_X, nu_Y)`` tile.

    ``acc`` stays sharded ``P('x','y')`` throughout and ``None`` on the first
    chunk allocates.  ``c0`` and ``n_real`` are TRACED inside ``shard_map``:
    only the small incoming ``chunk``-wide probe tile is gathered along ``'y'``
    (never the full ``n_pad`` accumulator), so ALL chunk offsets and short
    final tails reuse ONE compiled executable with zero per-offset recompile
    and zero ``acc`` all-gather.
    """
    tile_sh = NamedSharding(mesh_xy, P("x", "y"))
    if acc is None:
        acc = jnp.zeros((n_pad, n_pad), dtype=jnp.complex128, device=tile_sh)
    key = (tile_sh, int(n_pad), tuple(W_tile.shape), str(W_tile.dtype))
    fn = _ACCUMULATE_CACHE.get(key)
    if fn is None:
        def _place_local(acc_loc, tile_loc, start, width):
            tile_y = jax.lax.all_gather(tile_loc, "y", axis=1, tiled=True).astype(jnp.complex128)
            ry = jax.lax.axis_index("y")
            nu_loc = acc_loc.shape[1]
            cols = ry * nu_loc + jnp.arange(nu_loc, dtype=jnp.int32)
            rel = cols - start
            in_chunk = (rel >= 0) & (rel < width)
            safe_rel = jnp.where(in_chunk, rel, jnp.int32(0))
            gathered = tile_y[:, safe_rel]
            return jnp.where(in_chunk[None, :], gathered, acc_loc)

        _mapped = jax.shard_map(
            _place_local,
            mesh=mesh_xy,
            in_specs=(P("x", "y"), P("x", "y"), P(), P()),
            out_specs=P("x", "y"),
            check_vma=False,
        )

        def _place(acc_, tile_, start_, width_):
            acc_ = jax.lax.with_sharding_constraint(acc_, tile_sh)
            tile_ = jax.lax.with_sharding_constraint(tile_, tile_sh)
            return jax.lax.with_sharding_constraint(
                _mapped(acc_, tile_, start_, width_), tile_sh)

        fn = jax.jit(_place)
        _ACCUMULATE_CACHE[key] = fn
    return fn(acc, W_tile, jnp.int32(c0), jnp.int32(n_real))
