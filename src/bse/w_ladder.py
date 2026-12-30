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
import math
from typing import Callable, Iterable, Optional

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .bse_gmres import (ensure_W_R, build_preconditioner_diagonal_sharded,
                        ladder_matvec_operands, matvec_operands,
                        _gmres_solve_core, _get_deflation_arnoldi)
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
    # 3*deflation_rank covers (U_q, K_q, hoisted C_z_conj).
    krylov_vecs = max(1, int(max_krylov_vecs)) + 3 * max(0, int(deflation_rank)) + 4
    krylov_bytes = krylov_vecs * pair_vec_bytes
    w_r_already_resident = bool(
        room_bytes is None and include_w and isinstance(w_arr, jax.Array)
    )
    # When room_bytes comes from live _lx_memory.room(), an already-allocated W_R
    # is already deducted from room_bytes; do not double-count it against free room.
    required_bytes = (
        (psi_ring_bytes + krylov_bytes) if w_r_already_resident
        else (w_r_bytes + psi_ring_bytes + krylov_bytes)
    )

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
            data, (0, 0, 0), mesh_xy, physical_branches=True))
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
    """Announce the resolvent stage's size at DEBUG and return its block meter."""
    label = "ladder W (w_bse)" if include_w else "RPA resolvent W (w_rpa_resolvent)"
    nk_tot = int(data["nkx"]) * int(data["nky"]) * int(data["nkz"])
    n_v, n_c = int(data["n_val"]), int(data["n_cond"])
    log.debug(
        f"  {label}: {nq} irreducible q x {nz} z; pair space 2 x {n_v} v x {n_c} c x "
        f"{nk_tot} k = {2 * n_v * n_c * nk_tot} transitions per q; {n_logical} probe "
        f"columns (N_mu) per (q, z); GMRES tol {float(tol):.0e}, cap {int(max_iter)}.")
    return ResolventProgress(label=label, nz=nz, nq=nq, n_logical=n_logical,
                             tol=tol, max_iter=max_iter, emit=log.debug)


def _probe_scaling_bytes(data, mesh):
    """Shape-only proposal per probe; the executed programs admit the choice."""
    nc, nv = int(data["n_cond_pad"]), int(data["n_val_pad"])
    nk = int(data["nkx"] * data["nky"] * data["nkz"])
    n = int(data["V_q0"].shape[0])
    px, py, p = int(mesh.shape["x"]), int(mesh.shape["y"]), int(mesh.size)
    pair = nc * nv * nk / p
    # Both seed (gen) and snapshot (_encode_V_density) tile mu <= 128 MiB/rank
    # (never materializing an untiled (b, c, k, ns, mu) buffer), so per-probe
    # scaling is only the pair-space RHS/readouts plus the (b, mu, k) density slab.
    return max(8*n*nk/py + 32*pair, 16*n*nk/px + 96*pair)


def _choose_gmres_batch_size(dq: dict, mesh_xy: Mesh, chunk: int,
                             *, m_restart: int = 48, cap: int = 96,
                             room_bytes: int | None = None) -> int:
    """Choose batched-GMRES trial width ``B in [1, cap]`` from agreed GPU room.

    Keeps the Z-free restarted Krylov workspace ``(m_restart + 5) * B`` pair
    vectors within ``min(4 GiB, 20% of agreed room)`` per rank, preferring a
    clean divisor of ``chunk`` to minimize tail padding, amortize per-iteration
    NCCL collective latency, and saturate all GPU SMs.
    """
    from lxkit import memory as _lx_memory
    chunk = max(1, int(chunk))
    if chunk == 1:
        return 1
    p = max(1, int(mesh_xy.size))
    nc = int(dq["n_cond_pad"])
    nv = int(dq["n_val_pad"])
    nk = int(dq["nkx"]) * int(dq["nky"]) * int(dq["nkz"])
    pair_vec_bytes = max(1, (32 * nc * nv * nk) // p)
    per_b_bytes = (int(m_restart) + 5) * pair_vec_bytes
    if room_bytes is not None:
        budget_b = min(4 << 30, max(per_b_bytes, int(room_bytes) // 5))
    elif _lx_memory.run():
        from runtime.aot_memory import agreed_chunk
        room_b = int(agreed_chunk(int(_lx_memory.room(bucketed=False))))
        budget_b = min(4 << 30, max(per_b_bytes, room_b // 5))
    else:
        budget_b = 4 << 30
    b_max = max(1, min(int(cap), chunk, budget_b // per_b_bytes))
    cands = tuple(c for c in (96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1) if c <= b_max)
    if not cands:
        return 1
    # Prefer an exact divisor of chunk only when it stays >= half of b_max;
    # otherwise pick the candidate in [b_max//2, b_max] with minimal padded
    # work so awkward tile_units widths (266, 714, 1064) never collapse B by 10-30x.
    floor_b = max(1, (b_max + 1) // 2)
    for cand in cands:
        if cand >= floor_b and chunk % cand == 0:
            return cand
    high = [c for c in cands if c >= floor_b]
    if high:
        return min(high, key=lambda c: (((chunk + c - 1) // c) * c, -c))
    return cands[0]


_HERM_CHECK_CACHE: dict = {}
_RAD_APPLY_CACHE: dict = {}


def _hermitian_diff_ratio(wc_z: jax.Array, mesh_xy: Mesh) -> float:
    """Exact 0-solve evenness ``max|Wc(i xi) - Wc(i xi)^H| / max|Wc(i xi)|``."""
    return float(_hermitian_diff_ratio_batch(wc_z[None] if wc_z.ndim == 2 else wc_z, mesh_xy).max())


def _hermitian_diff_ratio_batch(wc_stack: jax.Array, mesh_xy: Mesh) -> np.ndarray:
    """Exact 0-solve evenness per slice of ``(B, mu_X, nu_Y)`` in ONE sync."""
    from common.collectives import transpose_xy
    sh = wc_stack.sharding
    key = ("batch", tuple(int(s) for s in wc_stack.shape), str(wc_stack.dtype), sh)
    fn = _HERM_CHECK_CACHE.get(key)
    if fn is None:
        tiny = jnp.finfo(jnp.float64).tiny

        def _check(arr):
            arr_h = jnp.conj(transpose_xy(arr, mesh_xy))
            num = jnp.max(jnp.abs(arr - arr_h), axis=(-2, -1))
            scale = jnp.max(jnp.abs(arr), axis=(-2, -1))
            return jnp.where(scale == 0.0, 0.0, num / jnp.maximum(scale, tiny))

        fn = jax.jit(_check, out_shardings=NamedSharding(mesh_xy, P()))
        _HERM_CHECK_CACHE[key] = fn
    return np.asarray(gather_to_host(fn(wc_stack)), dtype=np.float64)


def _rademacher_probes(nlog: int, n_pad: int, py: int, *, n_vec: int = 4) -> np.ndarray:
    """Deterministic rank-identical Rademacher probes ``(n_rad, n_pad)``."""
    n_live = max(1, min(int(n_vec), int(nlog)))
    n_rad = ((-max(n_live, int(py))) // int(py)) * (-int(py))
    rng = np.random.default_rng(20261213)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_live, int(nlog)))
    G = np.zeros((n_rad, int(n_pad)), dtype=np.float64)
    G[:n_live, :int(nlog)] = signs
    return G


def _rademacher_diff_ratio(tile_pos: jax.Array, g_rad: np.ndarray,
                           y_neg: jax.Array, mesh_xy: Mesh) -> float:
    """Relative difference ``max|tile_pos @ g_rad^T - y_neg| / max|tile_pos @ g_rad^T|``."""
    from common.collectives import device_put_process_local, ordered_psum_scatter
    py = int(mesh_xy.shape["y"])
    sh_v = NamedSharding(mesh_xy, P("x", "y"))
    sh_g = NamedSharding(mesh_xy, P(None, "y"))
    g_dev = device_put_process_local(np.ascontiguousarray(g_rad, dtype=np.float64), sh_g)
    key = (tuple(int(s) for s in tile_pos.shape), tuple(int(s) for s in g_rad.shape),
           str(tile_pos.dtype), sh_v)
    fn = _RAD_APPLY_CACHE.get(key)
    if fn is None:
        tiny = jnp.finfo(jnp.float64).tiny

        def _local_apply(t_loc, g_loc):
            part = t_loc @ g_loc.T.astype(t_loc.dtype)
            return (ordered_psum_scatter(part, axis_name="y", scatter_dimension=1, tiled=True)
                    if py > 1 else part)

        _mapped = jax.shard_map(
            _local_apply, mesh=mesh_xy,
            in_specs=(P("x", "y"), P(None, "y")),
            out_specs=P("x", "y"), check_vma=False,
        )

        def _ratio(t_pos, g_in, y_n):
            y_pos = _mapped(t_pos, g_in)
            scale = jnp.max(jnp.abs(y_pos))
            num = jnp.max(jnp.abs(y_pos - y_n))
            return jnp.where(scale == 0.0, jnp.where(num == 0.0, 0.0, jnp.inf),
                             num / jnp.maximum(scale, tiny))

        fn = jax.jit(_ratio, in_shardings=(sh_v, sh_g, sh_v),
                     out_shardings=NamedSharding(mesh_xy, P()))
        _RAD_APPLY_CACHE[key] = fn
    return float(gather_to_host(fn(tile_pos, g_dev, y_neg)))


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
    with_reflection = bool(context.get("with_reflection", True))
    omit_z0_req = bool(context.get("omit_z0_cubed", False))
    req_batch = context.get("gmres_batch_size")
    abstract = lambda a: (jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=a.sharding)
                          if isinstance(a, jax.Array) else a)
    args = jax.tree.map(abstract, context["operands"])
    diag = abstract(context["diag"])
    scalar = jax.ShapeDtypeStruct((), jnp.complex128)
    pair_shape = (nc, nv, nk)
    one = jax.ShapeDtypeStruct((2, 1, *pair_shape), jnp.complex128, sharding=sh.X_full)
    physical = bool(dq.get("physical_branches", False))
    seed_program = _get_probe_rhs_program(context["gen"], sh, nk, physical_branches=physical)
    psi = lambda key, layout: jax.ShapeDtypeStruct(
        dq[key].shape, dq[key].dtype, sharding=layout)
    v = abstract(dq["V_q0"] if context["snapshot_v"] is None else context["snapshot_v"])
    deflation, deflation_bytes, harvest_bytes = None, 0, 0
    use_2level = bool(context.get("use_z_independent_deflation", False)
                      and not context["z_outer"] and int(context["nz"]) > 1)
    use_rk_x0 = bool(context.get("use_rational_x0", False)
                     and not context["z_outer"] and int(context["nz"]) > 1 and physical)
    if use_rk_x0:
        if memory.run():
            room_rk = int(agreed_chunk(int(memory.room(bucketed=True))))
            rk_budget = min(1 << 30, max(0, room_rk // 6))
        else:
            rk_budget = 1 << 30
    else:
        rk_budget = 0
    rk_anchors_by_units: dict[int, int] = {}
    if rank:
        if use_2level:
            from .bse_gmres import _get_block_deflation_arnoldi
            u = jax.ShapeDtypeStruct((rank, 2, *pair_shape), jnp.complex128,
                sharding=NamedSharding(mesh, P(None, None, "x", "y", None)))
            c = jax.ShapeDtypeStruct((rank, rank), jnp.complex128,
                                     sharding=NamedSharding(mesh, P()))
            deflation = (u, u, c, c)
            deflation_bytes = 2 * 16 * (2 * rank * nc * nv * nk // p + rank * rank)
            b_seed = 8
            seeds_s = jax.ShapeDtypeStruct((2, b_seed, *pair_shape), jnp.complex128, sharding=sh.X_full)
            m_tgt = min(max(LADDER_DEFLATION_ARNOLDI, 2 * rank, b_seed), max(b_seed, 2 * nc * nv * nk))
            n_steps = max(1, (m_tgt + b_seed - 1) // b_seed)
            ex = _get_block_deflation_arnoldi(context["matvec"], seeds_s, n_steps=n_steps).lower(
                seeds_s, diag, args).compile()
            harvest_bytes = compiled_new_bytes(ex) + deflation_bytes + 16 * (n_steps * b_seed) * rank
        else:
            r_plan = min(rank, 2 * nc * nv * nk)
            u = jax.ShapeDtypeStruct((r_plan, *one.shape), jnp.complex128,
                sharding=NamedSharding(mesh, P(None, *sh.X_full.spec)))
            c = jax.ShapeDtypeStruct((r_plan, r_plan), jnp.complex128,
                                     sharding=NamedSharding(mesh, P()))
            deflation = (u, c)
            deflation_bytes = 16 * (2 * r_plan * nc * nv * nk // p + r_plan * r_plan)
            arnoldi = min(max(LADDER_DEFLATION_ARNOLDI, 2 * rank), 2 * nc * nv * nk)
            ex = _get_deflation_arnoldi(context["matvec"], one, n_arnoldi=arnoldi).lower(
                one, diag, scalar, args).compile()
            harvest_bytes = compiled_new_bytes(ex) + deflation_bytes + 16 * arnoldi * r_plan
    ndefl = 1 if (context["z_outer"] or use_2level) else context["nz"]
    deflation_bytes *= ndefl
    # Eager seed/project callers reuse the already-ring-layout per-q psi carriers
    # (no per-matvec 2D->ring reshard); ring_bytes is 0 additional here.
    ring_bytes = 0
    figures = {}
    batch_by_units = {}

    def build(units):
        chunk = int(units)*py
        b_u = (int(req_batch) if req_batch is not None
               else (_choose_gmres_batch_size(dq, mesh, chunk)
                     if "_choose_gmres_batch_size" in globals() else 1))
        batch_by_units[int(units)] = b_u
        omit_z0_u = bool(omit_z0_req and slope and physical and chunk == n_pad
                         and (16 * n_pad * n_pad <= (128 << 20)))
        solver = _get_block_gmres_solver(
            context["matvec"], sh,
            context["max_iter"], context["tol"], jnp.complex128,
            with_slope=slope, retain_branches=physical,
            batch_size=b_u, with_reflection=with_reflection,
            omit_z0_cubed=omit_z0_u)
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
        # Match runtime (x0, r0, r0_valid[, x0_sq]) pytree when Rational-Krylov x0 is active,
        # locking max_anc with the same room_rk // 6 budget used in _solve_blocks so runtime
        # never flips between RK and non-RK pytrees across chunks/q.
        rhs_bytes = max(1, (32 * chunk * nc * nv * nk) // p)
        max_anc_u = min(6, rk_budget // rhs_bytes) if use_rk_x0 else 0
        rk_anchors_by_units[int(units)] = int(max_anc_u)
        rk_fits = bool(use_rk_x0 and max_anc_u >= 1)
        if rk_fits:
            r0_valid_s = jax.ShapeDtypeStruct((), jnp.bool_, sharding=NamedSharding(mesh, P()))
            x0_sq_s = rhs if slope else None
            solve = solver.lower(rhs, diag, scalar, args, deflation,
                                 rhs, rhs, r0_valid_s, x0_sq_s).compile()
        else:
            solve = solver.lower(rhs, diag, scalar, args, deflation).compile()
        project = (_get_branch_projection_program(context["snapshot"], sh)
                   if physical else context["snapshot"])
        project_args = ((psi("psi_c_A_Y", sh.psi_y), psi("psi_v_A_Y", sh.psi_y))
                        if physical else ())
        snap = project.lower(readout, psi("psi_c_Y", sh.psi_y),
                             psi("psi_v_Y", sh.psi_y), v, *project_args).compile()
        readout_bytes, tile_bytes = rhs_bytes if physical else rhs_bytes//2, 16*n_pad*chunk//p
        snap_new = compiled_new_bytes(snap)
        nread = (3 if with_reflection else 2) if slope else 1
        moment_carry = 4*tile_bytes if moments else 0
        costs = [8*chunk*n_pad//py + compiled_new_bytes(seed) + ring_bytes,
                 rhs_bytes + moment_carry + compiled_new_bytes(solve),
                 rhs_bytes + moment_carry + nread*readout_bytes +
                 (nread-1)*tile_bytes + snap_new + ring_bytes]
        if moments:
            m_fn = context["moment_actions"]
            if context.get("matvec_moments") is not None:
                m_fn = _get_block_moment_actions(
                    context["matvec_moments"], sh, jnp.complex128,
                    retain_branches=physical, batch_size=b_u)
            moment = m_fn.lower(rhs, args).compile()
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
    context["locked_batch_size"] = int(batch_by_units.get(int(units), 1))
    context["locked_rk_max_anchors"] = int(rk_anchors_by_units.get(int(units), 0))
    memory.book(memory.priced(price, "compiled ladder block and response carries", increment=True),
                stage="bse.probe_block")
    from common.log import get_logger as _get_logger
    _get_logger(__name__).debug(
        f"[w_ladder] {'requested' if requested else 'automatic'} probe chunk {units*py}/{n_pad} "
        f"(GMRES batch B={context['locked_batch_size']}); "
        f"compiled block+carry {price/1e9:.3f} GB/rank, room {room/1e9:.3f} GB/rank")
    return units*py


@partial(jax.jit, static_argnames=("mv", "mi"))
def _ms_chunk_jit(mv, mi, rhs_c, diag_, z_c, ops_, tol_, defl_):
    x_c, it_c = _gmres_solve_core(
        mv, rhs_c, diag_, z_c, ops_, mi, tol_,
        deflation=defl_, independent_batch_axis=1)
    col_axes = (0,) + tuple(range(2, rhs_c.ndim))
    z_bc = z_c.reshape((1, int(rhs_c.shape[1])) + (1,) * (rhs_c.ndim - 2))
    nr = jnp.sqrt(jnp.maximum(jnp.real(jnp.sum(jnp.conj(rhs_c) * rhs_c, axis=col_axes)), 0.0))
    r_true = jax.lax.cond(
        jnp.any(nr > 0.0),
        lambda _: rhs_c - (z_bc * x_c - mv(x_c, *ops_)).astype(rhs_c.dtype),
        lambda _: jnp.zeros_like(rhs_c),
        None,
    )
    er = jnp.sqrt(jnp.maximum(jnp.real(jnp.sum(jnp.conj(r_true) * r_true, axis=col_axes)), 0.0))
    res_c = jnp.where(nr == 0.0, 0.0, er / jnp.where(nr == 0.0, 1.0, nr))
    return x_c, res_c, it_c


def apply_multishift_screening_resolvent_block(
    G_zeta, z_list, data, matvec, diag_h, gen, snapshot, sh, *,
    max_iter: int, tol: float, operands_fn=matvec_operands, rhs=None,
    solve_data=None, snapshot_v=None, view=None, deflation=None,
    batch_size: Optional[int] = None,
):
    """Solve ``(z_s I - H) x_s = B`` across all shifts ``z_list`` via batched multi-shift GMRES.

    Reuses :func:`bse_gmres._gmres_solve_core` with ``independent_batch_axis=1``
    and a per-column shift vector ``z_vec`` so all ``(z_s, probe)`` solves share
    one preconditioned batched matvec per iteration — zero duplicated Krylov code.
    """
    z_arr = np.asarray(z_list, dtype=np.complex128)
    nz = int(z_arr.size)
    sdata = data if solve_data is None else solve_data
    physical = bool(data.get("physical_branches", False))
    if rhs is None:
        rhs = build_probe_rhs(G_zeta, data if view is None else view(data), gen, sh)
    from .bse_gmres import _put_replicated
    nu = int(rhs.shape[1])
    total = nz * nu
    rhs_all = jnp.tile(rhs, (1, nz, 1, 1, 1))
    z_vec_all = _put_replicated(np.repeat(z_arr, nu).astype(np.complex128), rhs)
    ops = operands_fn(sdata)
    b_w = (int(batch_size) if batch_size is not None
           else _choose_gmres_batch_size(data, sh.V.mesh, total))
    b_w = max(1, min(b_w, total))
    pad = (b_w - (total % b_w)) % b_w
    n_chunks = (total + pad) // b_w
    tol_rt = _put_replicated(np.asarray(float(tol), dtype=np.float64), rhs)

    x_chunks, r_chunks, it_chunks = [], [], []
    for ic in range(n_chunks):
        c0, c1 = ic * b_w, min(total, (ic + 1) * b_w)
        rhs_c = rhs_all[:, c0:c1]
        z_c = z_vec_all[c0:c1]
        if c1 - c0 < b_w:
            dp = b_w - (c1 - c0)
            rhs_c = jnp.pad(rhs_c, ((0, 0), (0, dp)) + ((0, 0),) * (rhs.ndim - 2))
            z_c = jnp.pad(z_c, ((0, dp),), constant_values=z_arr[0])
        x_c, res_c, it_c = _ms_chunk_jit(
            matvec, int(max_iter), rhs_c, diag_h, z_c, ops, tol_rt, deflation)
        live = c1 - c0
        x_chunks.append(x_c[:, :live])
        r_chunks.append(res_c[:live])
        it_chunks.append(it_c[:live])

    x_all = jnp.concatenate(x_chunks, axis=1)
    res_host = np.asarray(gather_to_host(jnp.concatenate(r_chunks, axis=0))).reshape(nz, nu)
    it_host = np.asarray(gather_to_host(jnp.concatenate(it_chunks, axis=0))).reshape(nz, nu)
    W_tiles = []
    for iz in range(nz):
        x_iz = x_all[:, iz * nu:(iz + 1) * nu]
        s_iz = jax.lax.with_sharding_constraint(
            x_iz if physical else (x_iz[0] + x_iz[1]),
            sh.X_full if physical else sh.X)
        proj = _project_screening_actions(
            {"wc": s_iz}, data, snapshot, view=view, snapshot_v=snapshot_v)
        W_tiles.append(proj["wc"])
    return W_tiles, [res_host[iz] for iz in range(nz)], [it_host[iz] for iz in range(nz)]


_LINE_EXTRACT_CACHE: dict = {}
_LINE_PANEL5_CACHE: dict = {}
_LINE_SVD_ALIGN_CACHE: dict = {}
_LINE_MASK_G2_CACHE: dict = {}
_LINE_SLICE_COL_CACHE: dict = {}
_PAD_MASK_STACK_CACHE: dict = {}
_RAD_PAIR_DIFF_CACHE: dict = {}
_TRANSPOSE_DEFECT_CACHE: dict = {}
_SYM_TRANSPOSE_STACK_CACHE: dict = {}


def _close_surr_probe_count(
    sigma_surr: np.ndarray, *, r_min: int, r_max: int, multiplet_tol: float = 1e-4,
) -> int:
    """Trim ``r_max`` down to a multiplet-closed boundary of ``W_surr``.

    Ensures the Solve-1 surrogate subspace ``span(Q_1[:, :c])`` never splits an
    exact crystal-symmetry multiplet (e.g. a C_4v doublet or O_h triplet) of
    the pure-diagonal ``W_surr``, preserving exact little-group invariance
    during Rayleigh-Ritz SVD alignment.
    """
    sig = np.asarray(sigma_surr, dtype=np.float64).reshape(-1)
    n = int(sig.size)
    c = min(int(r_max), n)
    floor = max(1, min(int(r_min), c))
    while c > floor and c < n:
        a, b = float(sig[c - 1]), float(sig[c])
        if abs(a - b) > float(multiplet_tol) * max(abs(a), abs(b), 1e-30):
            break
        c -= 1
    return int(c)


def _line_active_count(
    sigma: np.ndarray, *, cutoff: float, multiplet_tol: float, r_cap: int,
) -> int:
    """Count active line directions from exact singular values with multiplet closure."""
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)[:int(r_cap)]
    s0 = float(sig[0]) if sig.size else 0.0
    if s0 <= 0.0:
        return 1
    above = int(np.count_nonzero(sig > float(cutoff) * s0))
    c = max(1, min(above, int(r_cap)))
    while 0 < c < int(r_cap):
        a, b = float(sig[c - 1]), float(sig[c])
        if abs(a - b) > float(multiplet_tol) * max(abs(a), abs(b)):
            break
        c += 1
    return int(c)


def _slice_panel_cols(arr: jax.Array, col0: int, width: int, out_sh) -> jax.Array:
    """Slice ``arr[:, col0:col0+width]`` with explicit ``P('x','y')`` output sharding."""
    key = (arr.sharding, out_sh, tuple(int(s) for s in arr.shape), int(col0), int(width), str(arr.dtype))
    fn = _LINE_SLICE_COL_CACHE.get(key)
    if fn is None:
        c0, w = int(col0), int(width)
        @jax.jit(out_shardings=out_sh)
        def _sl(a):
            return a[:, c0:c0 + w]
        fn = _sl
        _LINE_SLICE_COL_CACHE[key] = fn
    return fn(arr)


def _svd_align_line_panel(
    q1: jax.Array,
    o1: jax.Array,
    nlog: int,
    r_cap: int,
    mesh_xy: Mesh,
    sh,
    *,
    r_surr_active: Optional[int] = None,
    r_pad_out: Optional[int] = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Rayleigh-Ritz thin SVD alignment of ``(Q_1, O_1 = W Q_1)`` at zero extra solves.

    Diagonalizes the small ``(r_probe_pad, r_probe_pad)`` Gram matrix
    ``O_1^H O_1 = V_R Sigma^2 V_R^H`` over the ``r_surr_active`` multiplet-closed
    Solve-1 probes (in descending singular-value order) and rotates the leading
    ``r_cap`` directions ``Q_1_rot = Q_1 V_R[:, :r_pad_out]``,
    ``O_1_rot = O_1 V_R[:, :r_pad_out] = U_1 diag(sigma)``.
    Eliminates both in-subspace plasmon leakage and ``W_surr`` boundary-mode
    swaps / split symmetry multiplets, while supplying exact singular values
    ``sigma`` for direction cutoff / multiplet closure.
    Returns ``(Q_1_rot, O_1_rot, U_1_rot, V_R [r_probe_pad, r_pad_out], sigma [r_pad_out])``.
    """
    import distrib_la
    from common.collectives import ordered_psum
    from .bse_gmres import _put_replicated

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_pad, r_probe_pad = int(o1.shape[0]), int(o1.shape[1])
    r_out = int(r_probe_pad if r_pad_out is None else r_pad_out)
    r_s_act = int(r_cap if r_surr_active is None else r_surr_active)
    n_loc = n_pad // px
    r_out_loc = r_out // py
    rc = int(r_cap)
    sh_v = NamedSharding(mesh_xy, P("x", "y"))
    sh_rep = NamedSharding(mesh_xy, P())
    key = (sh_v, n_pad, r_probe_pad, r_out, int(nlog), rc)
    fn = _LINE_SVD_ALIGN_CACHE.get(key)
    if fn is None:
        def _local_svd_align(q1_l, o1_l, r_s):
            x_idx = jax.lax.axis_index("x")
            y_idx = jax.lax.axis_index("y")
            row_g = x_idx * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
            col_out_g = y_idx * r_out_loc + jnp.arange(r_out_loc, dtype=jnp.int32)
            idx_p = jnp.arange(r_probe_pad, dtype=jnp.int32)
            idx_o = jnp.arange(r_out, dtype=jnp.int32)
            zero_c = jnp.zeros((), dtype=jnp.complex128)
            q1_x = jax.lax.all_gather(q1_l.T, "y", axis=0, tiled=True).T if py > 1 else q1_l
            o1_x = jax.lax.all_gather(o1_l.T, "y", axis=0, tiled=True).T if py > 1 else o1_l
            mask_x = (row_g[:, None] < int(nlog)) & (idx_p[None, :] < r_s)
            q1_x = jnp.where(mask_x, q1_x, zero_c)
            o1_x = jnp.where(mask_x, o1_x, zero_c)
            g_part = jnp.conj(o1_x).T @ o1_x
            g_o = ordered_psum(g_part, axis_name="x") if px > 1 else g_part
            g_o = 0.5 * (g_o + jnp.conj(g_o.T))
            evals, vecs = distrib_la.eigh_local(g_o)
            evals_d = jnp.maximum(evals[::-1], jnp.asarray(0.0, dtype=jnp.float64))
            vr_full = vecs[:, ::-1].astype(jnp.complex128)
            evals_o = jnp.where(idx_o < rc, evals_d[:r_out], jnp.asarray(0.0, dtype=jnp.float64))
            vr = jnp.where(
                (idx_p[:, None] < r_s) & (idx_o[None, :] < rc),
                vr_full[:, :r_out],
                zero_c,
            )
            smax = jnp.maximum(evals_o[0], jnp.asarray(1e-30, dtype=jnp.float64))
            keep = (idx_o < rc) & (evals_o > (jnp.asarray(1e-24, dtype=jnp.float64) * smax))
            safe_e = jnp.where(keep, evals_o, jnp.asarray(1.0, dtype=jnp.float64))
            sigma = jnp.where(keep, jnp.sqrt(safe_e), jnp.asarray(0.0, dtype=jnp.float64))
            inv_s = jnp.where(keep, 1.0 / jnp.sqrt(safe_e), jnp.asarray(0.0, dtype=jnp.float64))
            vr_col = jax.lax.dynamic_slice_in_dim(vr, y_idx * r_out_loc, r_out_loc, axis=1)
            inv_s_col = jax.lax.dynamic_slice_in_dim(inv_s, y_idx * r_out_loc, r_out_loc, axis=0)
            q1_rot_l = q1_x @ vr_col
            o1_rot_l = o1_x @ vr_col
            u1_rot_l = o1_rot_l * inv_s_col[None, :].astype(jnp.complex128)
            mask_l = (row_g[:, None] < int(nlog)) & (col_out_g[None, :] < rc)
            return (
                jnp.where(mask_l, q1_rot_l, zero_c),
                jnp.where(mask_l, o1_rot_l, zero_c),
                jnp.where(mask_l, u1_rot_l, zero_c),
                vr,
                sigma,
            )

        _mapped = jax.shard_map(
            _local_svd_align,
            mesh=mesh_xy,
            in_specs=(P("x", "y"), P("x", "y"), P()),
            out_specs=(P("x", "y"), P("x", "y"), P("x", "y"), P(), P()),
            check_vma=False,
        )
        fn = jax.jit(
            _mapped,
            in_shardings=(sh_v, sh_v, sh_rep),
            out_shardings=(sh_v, sh_v, sh_v, sh_rep, sh_rep),
        )
        _LINE_SVD_ALIGN_CACHE[key] = fn
    return fn(q1, o1, _put_replicated(np.asarray(r_s_act, dtype=np.int32), o1))


def _mask_panel_g2(
    panel: jax.Array,
    r_active: int,
    *,
    conj: bool,
    nlog: int,
    sh,
) -> tuple[jax.Array, jax.Array]:
    """Zero rows ``>= nlog`` and cols ``>= r_active`` and form probe block ``G_2``."""
    from .bse_gmres import _put_replicated
    n_pad, r_pad = int(panel.shape[0]), int(panel.shape[1])
    sh_v = panel.sharding
    key = (sh_v, sh.S_k0, n_pad, r_pad, int(nlog), bool(conj))
    fn = _LINE_MASK_G2_CACHE.get(key)
    if fn is None:
        do_conj = bool(conj)

        @jax.jit(out_shardings=(sh_v, sh.S_k0))
        def _mask(a, r_act):
            keep = (jnp.arange(n_pad)[:, None] < int(nlog)) & (jnp.arange(r_pad)[None, :] < r_act)
            m = jnp.where(keep, a, jnp.zeros((), dtype=a.dtype))
            g = jnp.conj(m).T if do_conj else m.T
            return m, g

        fn = _mask
        _LINE_MASK_G2_CACHE[key] = fn
    return fn(panel, _put_replicated(np.asarray(int(r_active), dtype=np.int32), panel))


def _transpose_defect_tile(mat: jax.Array, mesh_xy: Mesh) -> float:
    """Relative Frobenius transpose defect ``||M - M^T||_F / ||M||_F`` on ``P('x','y')``."""
    from common.collectives import gather_to_host, ordered_psum, to_transpose_partner
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if px != py:
        return float("inf")
    sh = mat.sharding
    key = (sh, tuple(int(s) for s in mat.shape), str(mat.dtype))
    fn = _TRANSPOSE_DEFECT_CACHE.get(key)
    if fn is None:
        def _local(t):
            diff = t - to_transpose_partner(jnp.swapaxes(t, -1, -2), px)
            sums = jnp.stack((
                jnp.sum(jnp.real(diff * jnp.conj(diff))),
                jnp.sum(jnp.real(t * jnp.conj(t))),
            ))
            num2, den2 = ordered_psum(sums, ("x", "y"))
            return jnp.sqrt(jnp.maximum(num2, 0.0)) / jnp.maximum(
                jnp.sqrt(jnp.maximum(den2, 0.0)), 1e-30)

        fn = jax.jit(
            jax.shard_map(
                _local, mesh=mesh_xy,
                in_specs=(P("x", "y"),), out_specs=P(), check_vma=False,
            ),
            in_shardings=(sh,), out_shardings=NamedSharding(mesh_xy, P()),
        )
        _TRANSPOSE_DEFECT_CACHE[key] = fn
    return float(np.asarray(gather_to_host(fn(mat))))


def _symmetrize_transpose_stack(stack: jax.Array, mesh_xy: Mesh) -> jax.Array:
    """Project ``(nb, n_pad, n_pad)`` on ``P(None,'x','y')`` onto ``0.5 * (A + A^T)``."""
    from common.collectives import to_transpose_partner
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if px != py or int(stack.shape[0]) == 0:
        return stack
    sh = stack.sharding
    key = (sh, tuple(int(s) for s in stack.shape), str(stack.dtype))
    fn = _SYM_TRANSPOSE_STACK_CACHE.get(key)
    if fn is None:
        def _local(t):
            return 0.5 * (t + to_transpose_partner(jnp.swapaxes(t, -1, -2), px))

        fn = jax.jit(
            jax.shard_map(
                _local, mesh=mesh_xy,
                in_specs=(P(None, "x", "y"),), out_specs=P(None, "x", "y"),
                check_vma=False,
            ),
            in_shardings=(sh,), out_shardings=sh,
        )
        _SYM_TRANSPOSE_STACK_CACHE[key] = fn
    return fn(stack)


def _mask_canonical_pad_stack(stack: jax.Array, nlog: int) -> jax.Array:
    """Zero canonical pad rows/cols ``>= nlog`` on ``(nb, n_pad, n_pad)`` face stack."""
    n_pad = int(stack.shape[-1])
    if nlog >= n_pad:
        return stack
    sh = stack.sharding
    key = (int(nlog), n_pad, sh)
    fn = _PAD_MASK_STACK_CACHE.get(key)
    if fn is None:
        @jax.jit(out_shardings=sh)
        def _mask(a):
            keep = jnp.arange(n_pad) < int(nlog)
            return jnp.where(keep[None, :, None] & keep[None, None, :], a,
                             jnp.zeros((), dtype=a.dtype))
        fn = _mask
        _PAD_MASK_STACK_CACHE[key] = fn
    return fn(stack)


def _extract_line_q1_probes(
    evecs_li: jax.Array,
    nlog: int,
    r_cap: int,
    r_pad: int,
    r_active: int,
    sh,
) -> tuple[jax.Array, jax.Array]:
    """Slice top ``r_cap`` right singular vectors of ``W_surr`` into ``(Q_1, G_1)``.

    ``evecs_li`` is ``(n_pad, n_cols)`` (full ``n_pad`` or thin rSVD ``ell >= r_cap``)
    on ``P('x','y')`` in ascending singular-value order. Returns ``Q_1`` on
    ``P('x','y')`` ``(n_pad, r_pad)`` and probe block ``G_1 = Q_1.T`` on
    ``sh.S_k0`` ``(r_pad, n_pad)``.
    """
    n_pad = int(evecs_li.shape[0])
    n_cols = int(evecs_li.shape[1])
    key = (n_pad, n_cols, int(nlog), int(r_cap), int(r_pad), sh.V, sh.S_k0)
    fn = _LINE_EXTRACT_CACHE.get(key)
    if fn is None:
        @jax.jit(out_shardings=(sh.V, sh.S_k0))
        def _extract(ev, r_act):
            q_top = ev[:, n_cols - int(r_cap):][:, ::-1]
            if int(r_pad) > int(r_cap):
                q_raw = jnp.pad(q_top, ((0, 0), (0, int(r_pad) - int(r_cap))))
            else:
                q_raw = q_top
            row_keep = jnp.arange(n_pad) < int(nlog)
            col_keep = jnp.arange(int(r_pad)) < r_act
            q1 = jnp.where(row_keep[:, None] & col_keep[None, :],
                           q_raw.astype(jnp.complex128),
                           jnp.zeros((), dtype=jnp.complex128))
            return q1, q1.T
        fn = _extract
        _LINE_EXTRACT_CACHE[key] = fn
    from .bse_gmres import _put_replicated
    return fn(evecs_li, _put_replicated(np.asarray(int(r_active), dtype=np.int32), evecs_li))


def _build_surrogate_eigh_plan(mesh_xy: Mesh, n_dim: int, nb: int):
    """Route surrogate ``eigh`` via ``distrib_la.decide_route`` (zero hardcoded batch_reshard)."""
    import distrib_la
    from lxkit import memory as _lx_mem

    run_state = _lx_mem.run()
    room_val = int(_lx_mem.room(bucketed=False)) if (run_state and "budget" in run_state) else None
    room_budget = (
        room_val
        if (room_val is not None and room_val > 0)
        else (
            distrib_la.room_or_exhausted(
                0, stage="w_ladder.line_surrogate_eigh",
                priced_bytes=int(run_state.get("budget", 0)),
                available_bytes=int(run_state.get("budget", 0)),
            )
            if room_val is not None else None
        )
    )
    dec = distrib_la.decide_route(
        "eigh",
        nb=max(1, int(nb)),
        n=int(n_dim),
        dtype=np.complex128,
        mesh=mesh_xy,
        room=room_val,
        whole_mesh_available=(int(mesh_xy.size) > 1),
        stage="w_ladder.line_surrogate",
        record=True,
    )
    if dec.local_batch:
        return distrib_la.plan(
            "eigh", mesh_xy, backend="auto", n=int(n_dim),
            batched_route="batch_reshard", budget_bytes=room_budget,
        )
    try:
        return distrib_la.plan(
            "eigh", mesh_xy, backend="distributed", n=int(n_dim),
            batched_route="auto", budget_bytes=room_budget,
        )
    except (ValueError, RuntimeError) as exc:
        if "GATE " in str(exc):
            raise
        return distrib_la.plan(
            "eigh", mesh_xy, backend="auto", n=int(n_dim),
            batched_route="auto", budget_bytes=room_budget,
        )


@lru_cache(maxsize=32)
def _line_surrogate_rsvd_basis_fn(
    mesh_xy: Mesh, n_li: int, n_pad: int, ell: int, nlog: int,
):
    """2-power-iteration distributed face rSVD subspace ``(Q_R, H_R = Y_R^H Y_R)``."""
    import distrib_la

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    m_loc = int(n_pad) // px
    c_loc = int(ell) // py
    face_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    panel_cap = max(
        16 << 20,
        min(256 << 20, 16 * int(n_li) * 512 * (m_loc + max(m_loc, c_loc))),
    )

    @partial(jax.shard_map, mesh=mesh_xy, in_specs=(),
             out_specs=P(None, "x", "y"), check_vma=False)
    def _omega():
        rx = jax.lax.axis_index("x")
        ry = jax.lax.axis_index("y")
        key = jax.random.fold_in(jax.random.PRNGKey(0x574C4144), rx * py + ry)
        kr, ki = jax.random.split(key)
        re = jax.random.normal(kr, (int(n_li), m_loc, c_loc), dtype=jnp.float64)
        im = jax.random.normal(ki, (int(n_li), m_loc, c_loc), dtype=jnp.float64)
        om = (re + 1j * im).astype(jnp.complex128)
        rows = rx * m_loc + jnp.arange(m_loc, dtype=jnp.int32)
        return jnp.where((rows < int(nlog))[None, :, None], om, jnp.zeros((), jnp.complex128))

    @distrib_la.cuda_lhs_jit(mesh_xy, out_shardings=(face_sh, face_sh))
    def _rsvd_basis(w_stack):
        om = _omega()
        z0 = distrib_la.panel_matmul(w_stack, om, mesh=mesh_xy, panel_bytes=panel_cap)
        q0 = distrib_la.face_chol_qr2(
            distrib_la.panel_matmul(w_stack, z0, mesh=mesh_xy, panel_bytes=panel_cap, transa="C"),
            mesh_xy,
        )
        z1 = distrib_la.panel_matmul(w_stack, q0, mesh=mesh_xy, panel_bytes=panel_cap)
        q_r = distrib_la.face_chol_qr2(
            distrib_la.panel_matmul(w_stack, z1, mesh=mesh_xy, panel_bytes=panel_cap, transa="C"),
            mesh_xy,
        )
        y_r = distrib_la.panel_matmul(w_stack, q_r, mesh=mesh_xy, panel_bytes=panel_cap)
        h_r = distrib_la.hermitian_part(
            distrib_la.panel_matmul(y_r, y_r, mesh=mesh_xy, panel_bytes=panel_cap, transa="C")
        )
        return q_r, h_r

    return _rsvd_basis


def _assemble_line_panel5(
    q1: jax.Array,
    o1: jax.Array,
    o2: jax.Array,
    m12: jax.Array,
    nlog: int,
    r_active: int,
    mesh_xy: Mesh,
    *,
    symmetrize_trim: bool = False,
    u1: Optional[jax.Array] = None,
    sigma: Optional[jax.Array] = None,
    vr: Optional[jax.Array] = None,
) -> jax.Array:
    """Assemble ``[Q_1, O_1, D_1, O_2, D_2]`` ``(5, n_pad, r_pad)`` on ``P(None,'x','y')``.

    Supports both exact zero-Solve-2 conjugate-port routes after Rayleigh-Ritz
    SVD alignment ``Q_1_rot = Q_1_raw V_R``, ``O_1_rot = U_1 diag(sigma)``:
    - **TRIM ``conj_q``** (``u1 is None``): ``Q_2 = conj(Q_1)``,
      ``M = V_R^H M_raw``, ``D_2 = Q_1 M``, ``D_1 = conj(Q_1) M^H``
      (symmetrized when ``symmetrize_trim=True`` for machine-precision TRIM
      reciprocity).
    - **Non-TRIM ``output``** (``u1, sigma`` from ``O_1 = U_1 diag(sigma)``):
      ``Q_2 = O_1``, ``O_2 = O_u diag(sigma) = W(conj(z)) O_1`` (elementwise
      column scaling, zero extra collective), ``M = V_R^H M_raw``,
      ``D_2 = Q_1 (M diag(sigma))``, ``D_1 = U_1 M^H`` — exact Bloch phase
      ``e^{+iq.r}``, exact orthogonal columns in ``O_1``, and exact confluent
      contractions ``Q_1^H D_2 = Q_1^H dW(conj(s))/ds O_1`` and
      ``O_1^H D_1 = O_1^H dW(s)/ds Q_1``.
    """
    from common.collectives import ordered_psum_scatter
    from .bse_gmres import _put_replicated
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_pad, r_pad = int(q1.shape[0]), int(q1.shape[1])
    n_loc, r_loc = n_pad // px, r_pad // py
    sh_v = NamedSharding(mesh_xy, P("x", "y"))
    sh_p5 = NamedSharding(mesh_xy, P(None, "x", "y"))
    sh_rep = NamedSharding(mesh_xy, P())
    sym_flag = bool(symmetrize_trim)
    use_output_port = (u1 is not None and sigma is not None)
    has_vr = (vr is not None)
    vr_rows = int(vr.shape[0]) if has_vr else r_pad
    key = (sh_v, sh_p5, n_pad, r_pad, int(nlog), sym_flag, use_output_port, has_vr, vr_rows)
    fn = _LINE_PANEL5_CACHE.get(key)
    if fn is None:
        if use_output_port:
            def _local_build_out(q_l, o1_l, ou_l, u1_l, m_all, sig_all, r_act, *opt_vr):
                x_idx = jax.lax.axis_index("x")
                y_idx = jax.lax.axis_index("y")
                row_g = x_idx * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
                col_g = y_idx * r_loc + jnp.arange(r_loc, dtype=jnp.int32)
                idx_r = jnp.arange(r_pad, dtype=jnp.int32)
                m_rot = (jnp.conj(opt_vr[0].T) @ m_all) if has_vr else m_all
                m_keep = (idx_r[:, None] < r_act) & (idx_r[None, :] < r_act)
                m_clean = jnp.where(m_keep, m_rot, jnp.zeros((), dtype=m_rot.dtype))
                sig_clean = jnp.where(idx_r < r_act, sig_all, jnp.asarray(0.0, dtype=jnp.float64)).astype(jnp.complex128)
                sig_y = jax.lax.dynamic_slice_in_dim(sig_clean, y_idx * r_loc, r_loc, axis=0)
                o2_l = ou_l * sig_y[None, :]
                m_eff = m_clean * sig_clean[None, :]
                meff_y = jax.lax.dynamic_slice_in_dim(m_eff, y_idx * r_loc, r_loc, axis=0)
                mh_y = jax.lax.dynamic_slice_in_dim(jnp.conj(m_clean.T), y_idx * r_loc, r_loc, axis=0)
                d2_part = q_l @ meff_y
                d1_part = u1_l @ mh_y
                d2_l = (ordered_psum_scatter(d2_part, axis_name="y", scatter_dimension=1, tiled=True)
                        if py > 1 else d2_part)
                d1_l = (ordered_psum_scatter(d1_part, axis_name="y", scatter_dimension=1, tiled=True)
                        if py > 1 else d1_part)
                p5 = jnp.stack([q_l, o1_l, d1_l, o2_l, d2_l], axis=0)
                mask = (row_g[:, None] < int(nlog)) & (col_g[None, :] < r_act)
                return jnp.where(mask[None, :, :], p5, jnp.zeros((), dtype=p5.dtype))

            in_sp = (P("x", "y"), P("x", "y"), P("x", "y"), P("x", "y"), P(), P(), P()) + ((P(),) if has_vr else ())
            in_sh = (sh_v, sh_v, sh_v, sh_v, sh_rep, sh_rep, sh_rep) + ((sh_rep,) if has_vr else ())
            _mapped = jax.shard_map(
                _local_build_out, mesh=mesh_xy, in_specs=in_sp,
                out_specs=P(None, "x", "y"), check_vma=False,
            )
            fn = jax.jit(_mapped, in_shardings=in_sh, out_shardings=sh_p5)
        else:
            def _local_build(q_l, o1_l, o2_l, m_all, r_act, *opt_vr):
                x_idx = jax.lax.axis_index("x")
                y_idx = jax.lax.axis_index("y")
                row_g = x_idx * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
                col_g = y_idx * r_loc + jnp.arange(r_loc, dtype=jnp.int32)
                idx_r = jnp.arange(r_pad, dtype=jnp.int32)
                m_rot = (jnp.conj(opt_vr[0].T) @ m_all) if has_vr else m_all
                m_keep = (idx_r[:, None] < r_act) & (idx_r[None, :] < r_act)
                m_clean = jnp.where(m_keep, m_rot, jnp.zeros((), dtype=m_rot.dtype))
                if sym_flag:
                    o1_l = 0.5 * (o1_l + jnp.conj(o2_l))
                    o2_l = jnp.conj(o1_l)
                    m_clean = 0.5 * (m_clean + m_clean.T)
                m_y = jax.lax.dynamic_slice_in_dim(m_clean, y_idx * r_loc, r_loc, axis=0)
                mh_y = jax.lax.dynamic_slice_in_dim(jnp.conj(m_clean.T), y_idx * r_loc, r_loc, axis=0)
                d2_part = q_l @ m_y
                d1_part = jnp.conj(q_l) @ mh_y
                d2_l = (ordered_psum_scatter(d2_part, axis_name="y", scatter_dimension=1, tiled=True)
                        if py > 1 else d2_part)
                d1_l = (ordered_psum_scatter(d1_part, axis_name="y", scatter_dimension=1, tiled=True)
                        if py > 1 else d1_part)
                p5 = jnp.stack([q_l, o1_l, d1_l, o2_l, d2_l], axis=0)
                mask = (row_g[:, None] < int(nlog)) & (col_g[None, :] < r_act)
                return jnp.where(mask[None, :, :], p5, jnp.zeros((), dtype=p5.dtype))

            in_sp = (P("x", "y"), P("x", "y"), P("x", "y"), P(), P()) + ((P(),) if has_vr else ())
            in_sh = (sh_v, sh_v, sh_v, sh_rep, sh_rep) + ((sh_rep,) if has_vr else ())
            _mapped = jax.shard_map(
                _local_build, mesh=mesh_xy, in_specs=in_sp,
                out_specs=P(None, "x", "y"), check_vma=False,
            )
            fn = jax.jit(_mapped, in_shardings=in_sh, out_shardings=sh_p5)
        _LINE_PANEL5_CACHE[key] = fn
    r_dev = _put_replicated(np.asarray(int(r_active), dtype=np.int32), q1)
    vr_tail = (vr,) if has_vr else ()
    if use_output_port:
        return fn(q1, o1, o2, u1, m12, sigma, r_dev, *vr_tail)
    return fn(q1, o1, o2, m12, r_dev, *vr_tail)


def _rademacher_pair_diff_ratio(
    y_pos: jax.Array, y_neg: jax.Array, mesh_xy: Mesh, *, conj_second: bool = False,
) -> float:
    """``||Y_a - Y_b||_F / max(||Y_a||_F, 1e-30)`` on ``P('x','y')``."""
    from common.collectives import gather_to_host
    sh = y_pos.sharding
    key = (sh, tuple(int(s) for s in y_pos.shape), str(y_pos.dtype), bool(conj_second))
    fn = _RAD_PAIR_DIFF_CACHE.get(key)
    if fn is None:
        @jax.jit
        def _ratio(a, b):
            b_eff = jnp.conj(b) if conj_second else b
            num = jnp.sqrt(jnp.maximum(jnp.real(jnp.sum(jnp.conj(a - b_eff) * (a - b_eff))), 0.0))
            den = jnp.sqrt(jnp.maximum(jnp.real(jnp.sum(jnp.conj(a) * a)), 0.0))
            return num / jnp.maximum(den, 1e-30)
        fn = _ratio
        _RAD_PAIR_DIFF_CACHE[key] = fn
    return float(np.asarray(gather_to_host(fn(y_pos, y_neg))))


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
    on_q_done: Optional[Callable] = None,
    with_slope: bool = False,
    with_moments: bool = False,
    probe_chunk_plan: Optional[Callable] = None,
    with_reflection: bool = True,
    gmres_batch_size: Optional[int] = None,
    omit_z0_cubed: bool = False,
    on_rademacher: Optional[Callable] = None,
    use_z_independent_deflation: bool = True,
    use_rational_x0: bool = True,
    telemetry: Optional[dict] = None,
    dense_z_indices: Optional[tuple[int, ...]] = None,
    line_panel_spec: Optional[dict] = None,
    on_line_panel: Optional[Callable] = None,
    dyson_close_fn: Optional[Callable] = None,
    on_line_even: Optional[Callable] = None,
    get_m1_q: Optional[Callable] = None,
    room_bytes: int | None = None,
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
    # Build the solve matvec with include_v=False on route='lift' so the Hartree
    # V-ring is omitted at trace time during GMRES (zero V-ring FLOPs/collectives).
    # When with_moments=True on route='lift', a separate cached full-H matvec
    # (include_v=True) runs only the 3 H-power actions at iz == 0.
    skip_v_in_matvec = bool(lift and (include_w or data.get("physical_branches", False)))
    matvec, _, gen, snapshot, sh = build_ladder_resolvent(
        mesh_xy, data, include_w=include_w, include_v=(not skip_v_in_matvec))
    if (with_moments or line_panel_spec is not None) and skip_v_in_matvec:
        matvec_moments, *_ = build_ladder_resolvent(
            mesh_xy, data, include_w=include_w, include_v=True)
    else:
        matvec_moments = matvec
    eigh_plan_surr_cache: dict[tuple[int, int], object] = {}
    eigh_plan_rsvd_cache: dict[tuple[int, int], object] = {}
    dense_z_set = None if dense_z_indices is None else set(int(i) for i in dense_z_indices)
    line_p0, line_p1 = (
        tuple(int(v) for v in line_panel_spec["sample_span"])
        if line_panel_spec is not None else (0, 0)
    )
    # ROUTE A (the Woodbury ring lift), as two constant tiles and nothing else.
    n_pad = int(data["V_q0"].shape[0])
    if lift:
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
    physical = bool(data.get("physical_branches", False))
    op_fn = partial(ladder_matvec_operands if physical else matvec_operands,
                    include_W=include_w)
    moment_actions = None
    locked_b_size = int(gmres_batch_size) if gmres_batch_size is not None else None
    locked_rk_max_anchors: int | None = None
    data = _psi_at_rest_2d(data, mesh_xy)
    check_wbse_memory_limit(
        data, mesh_xy, include_w=include_w,
        max_krylov_vecs=min(int(gmres_max_iter), 64),
        deflation_rank=int(deflation_rank),
    )
    probe_planned = False

    import time as _time
    from common import timing as _timing
    tel = telemetry if telemetry is not None else {}
    tel.setdefault("times", {"precond": 0.0, "deflation": 0.0, "moments": 0.0,
                             "gmres": 0.0, "rademacher": 0.0, "dyson": 0.0})
    tel.setdefault("r_keep_by_q", {})
    tel["deflation_rank"] = int(deflation_rank)
    tel["w_r_dtype"] = str(data["W_R"].dtype)
    from lxkit import memory as _lx_mem_sweep
    if room_bytes is not None:
        _sweep_room_bytes: int | None = int(room_bytes)
    elif _lx_mem_sweep.run():
        from runtime.aot_memory import agreed_chunk as _agreed_sweep
        _sweep_room_bytes = int(_agreed_sweep(int(_lx_mem_sweep.room(bucketed=True))))
    else:
        _sweep_room_bytes = None

    def _q_payload(iq, qv):
        q = (int(qv[0]), int(qv[1]), int(qv[2]))
        # Gather ring-layout psi ONCE per q (never per matvec): eliminates
        # 4 psi AllGathers per GMRES iteration while keeping base `data` 2-D
        # at rest and releasing per-q ring psi immediately when q finishes.
        _t0 = _time.perf_counter()
        with _timing.section("w_ladder.precond_diag"):
            dq = build_finite_q_data(
                _psi_ring_view(data), q, mesh_xy,
                physical_branches=physical)
            # Each physical branch has its own exact diagonal. The lifted
            # solve removes only the Hartree tile from that same operator.
            solve_dq = dict(dq)
            if lift:
                solve_dq["V_q0"] = zero_v
            diag_hq = build_preconditioner_diagonal_sharded(
                solve_dq, mesh_xy,
                include_W=include_w, use_tda=False, exchange_channel="singlet")
        tel["times"]["precond"] += _time.perf_counter() - _t0
        if build_hook is not None:
            build_hook(iq, q, dq)
        return q, dq, solve_dq, diag_hq

    def _solve_blocks(iq, q, dq, solve_dq, diag_hq, z_items):
        nonlocal probe_planned, locked_b_size, locked_rk_max_anchors, moment_actions
        from .bse_gmres import (
            RationalKrylovPredictor, _broadcast_rank0_host, _put_replicated,
            apply_2level_deflated_precond, build_ra_split_block_seeds,
            farthest_first_z_order, harvest_z_independent_deflation,
        )
        from .bse_w_exact import bilinear_confluent_block
        from .bse_preconditioner import exchange_spin_weight

        if line_panel_spec is not None and not z_outer:
            line_items = [(iz, z) for iz, z in z_items if line_p0 <= iz < line_p1]
            dense_items = [(iz, z) for iz, z in z_items
                           if (dense_z_set is None or iz in dense_z_set)
                           and not (line_p0 <= iz < line_p1)]
        else:
            line_items = []
            dense_items = (
                [(iz, z) for iz, z in z_items if iz in dense_z_set]
                if dense_z_set is not None else list(z_items)
            )
        n_active_z = len(dense_items) + len(line_items)
        use_2level = bool(use_z_independent_deflation and not z_outer
                          and deflation_rank > 0 and n_active_z > 1)
        if probe_chunk_plan is not None and not probe_planned:
            plan_ctx = dict(
                data=dq, sh=sh, mesh=mesh_xy, matvec=matvec,
                matvec_moments=matvec_moments,
                gen=gen, snapshot=snapshot, diag=diag_hq, operands=op_fn(solve_dq),
                snapshot_v=(eye_v if lift else None), deflation_rank=deflation_rank,
                max_iter=gmres_max_iter, tol=gmres_tol, with_slope=with_slope,
                with_moments=with_moments, moment_actions=moment_actions,
                z_outer=z_outer, nz=max(1, n_active_z),
                with_reflection=with_reflection,
                omit_z0_cubed=omit_z0_cubed,
                gmres_batch_size=gmres_batch_size,
                use_z_independent_deflation=use_2level,
                use_rational_x0=use_rational_x0,
            )
            probe_chunk_plan(plan_ctx)
            if locked_b_size is None and "locked_batch_size" in plan_ctx:
                locked_b_size = int(plan_ctx["locked_batch_size"])
            if locked_rk_max_anchors is None and "locked_rk_max_anchors" in plan_ctx:
                locked_rk_max_anchors = int(plan_ctx["locked_rk_max_anchors"])
            probe_planned = True
        # Walk dense z in farthest-first anchor order on q_outer multi-z sweeps so
        # Rational-Krylov x0 recycling gets well-spread anchors immediately.
        if not z_outer and len(dense_items) > 1:
            z_ord = farthest_first_z_order([z for _iz, z in dense_items])
            z_walk = [dense_items[idx] for idx in z_ord]
        else:
            z_walk = list(dense_items)

        # Deflation: when q_outer with multiple z, harvest ONE z-independent
        # two-level basis (U_q, K_q, T_q, S_q) per q via R/A-split Block-Arnoldi
        # (16 batched steps per q instead of nz * 128 sequential steps).
        defl_q = None
        defl_q_built = False
        defl_by_z: dict = {}
        seeds_plain = None
        t_surr_q = [None] * len(line_items) if line_items else []
        nlog_q = int(dq.get("n_rmu", n_pad))
        py_mesh = int(mesh_xy.shape["y"])
        p_tot = max(1, int(mesh_xy.size))
        nc_q, nv_q = int(dq["n_cond_pad"]), int(dq["n_val_pad"])
        nk_q = int(dq["nkx"]) * int(dq["nky"]) * int(dq["nkz"])
        for c0, n_real, G in probe_blocks_for_q(iq, q):
            rhs = build_probe_rhs(G, dq, gen, sh)
            block_w = int(G.shape[0])
            if locked_b_size is None:
                locked_b_size = _choose_gmres_batch_size(
                    dq, mesh_xy, block_w, room_bytes=_sweep_room_bytes)
            b_size = int(locked_b_size)
            tel["batch_size"] = b_size
            if with_moments and moment_actions is None:
                moment_actions = _get_block_moment_actions(
                    matvec_moments, sh, jnp.complex128,
                    retain_branches=physical, batch_size=b_size)
            use_z0_bilin = bool(omit_z0_cubed and with_slope and physical
                                and block_w == n_pad
                                and (16 * n_pad * n_pad <= (128 << 20)))
            moments = {}
            need_moments_here = bool(
                with_moments
                and ((z_outer and any(iz == 0 for iz, _z in z_walk)) or (not z_outer))
            )
            if need_moments_here:
                _tm0 = _time.perf_counter()
                with _timing.section("w_ladder.moments"):
                    moments = _project_screening_actions(
                        moment_actions(rhs, op_fn(dq)), dq, snapshot, view=None)
                tel["times"]["moments"] += _time.perf_counter() - _tm0
            if use_2level and not defl_q_built:
                _td0 = _time.perf_counter()
                with _timing.section("w_ladder.deflation_harvest"):
                    seeds = build_ra_split_block_seeds(rhs, n_pairs=4, n_live=n_real)
                    if line_items:
                        seeds_plain = seeds
                    defl_q, _, d_info = harvest_z_independent_deflation(
                        matvec, diag_hq, op_fn(solve_dq if lift else dq), seeds,
                        n_arnoldi=max(LADDER_DEFLATION_ARNOLDI, 2 * int(deflation_rank)),
                        rank=int(deflation_rank), return_info=True)
                tel["times"]["deflation"] += _time.perf_counter() - _td0
                tel["r_keep_by_q"][iq] = int(d_info["r_keep"])
                defl_q_built = True
            elif line_items and deflation_rank > 0 and seeds_plain is None:
                seeds_plain = build_ra_split_block_seeds(rhs, n_pairs=4, n_live=n_real)
            # Zero-GMRES diagonal-preconditioner surrogate T_surr(z_a) for direct
            # line-support direction selection while ``rhs`` is already resident.
            # Uses pure ``diag_hq`` (deflation=None) so the surrogate is strictly
            # invariant under the little group G_q (preserving degenerate O_h / C_4v
            # boundary multiplets without seed-induced symmetry breaking) and faster.
            if line_items:
                _ts0 = _time.perf_counter()
                with _timing.section("w_ladder.line_surrogate"):
                    for li, (_liz, lz) in enumerate(line_items):
                        x_surr = apply_2level_deflated_precond(
                            rhs, diag_hq, complex(lz), None)
                        t_blk = _project_screening_actions(
                            {"T": x_surr}, dq, snapshot, view=None,
                            snapshot_v=(eye_v if lift else None))["T"]
                        t_surr_q[li] = _accumulate_columns(
                            t_surr_q[li], t_blk, c0, n_real, n_pad, mesh_xy)
                tel["times"]["precond"] += _time.perf_counter() - _ts0
            # Multi-shift batched GMRES when solving multiple shifts without
            # slopes or deflation.
            if len(z_walk) > 1 and not with_slope and deflation_rank == 0:
                z_vals = [complex(z) for _iz, z in z_walk]
                _tg0 = _time.perf_counter()
                with _timing.section("w_ladder.gmres_body"):
                    W_tiles, res_list, it_list = apply_multishift_screening_resolvent_block(
                        G, z_vals, dq, matvec, diag_hq, gen, snapshot, sh,
                        max_iter=gmres_max_iter, tol=gmres_tol, rhs=rhs,
                        solve_data=(solve_dq if lift else None),
                        snapshot_v=(eye_v if lift else None),
                        operands_fn=op_fn, view=None, batch_size=b_size)
                tel["times"]["gmres"] += _time.perf_counter() - _tg0
                for wi, ((iz, z), W_tile, resids, iters) in enumerate(
                        zip(z_walk, W_tiles, res_list, it_list)):
                    if with_moments:
                        fields = dict(moments) if wi == 0 else {}
                        on_result(iq, q, iz, complex(z), c0, n_real,
                                  W_tile, resids, iters, fields)
                    else:
                        on_result(iq, q, iz, complex(z), c0, n_real,
                                  W_tile, resids, iters)
                continue
            # Memory-guarded Rational-Krylov x0 + analytic-r0 predictor for multi-z q_outer solves.
            # Lock max_anc once (or reuse plan_probes' decision) so room drift across chunks/q
            # never flips the GMRES input pytree and triggers redundant recompilations.
            rk_pred = None
            if use_rational_x0 and not z_outer and len(z_walk) > 1 and physical:
                if locked_rk_max_anchors is None:
                    rhs_bytes = max(1, (32 * block_w * nc_q * nv_q * nk_q) // p_tot)
                    if _sweep_room_bytes is not None:
                        budget_rk = min(1 << 30, max(0, int(_sweep_room_bytes) // 6))
                    else:
                        budget_rk = 1 << 30
                    locked_rk_max_anchors = int(min(6, budget_rk // rhs_bytes))
                if locked_rk_max_anchors >= 1:
                    rk_pred = RationalKrylovPredictor(rhs, max_anchors=locked_rk_max_anchors)
            for wi, (iz, z) in enumerate(z_walk):
                if use_2level:
                    defl_cur = defl_q
                elif deflation_rank > 0:
                    if iz not in defl_by_z:
                        _td0 = _time.perf_counter()
                        with _timing.section("w_ladder.deflation_harvest"):
                            defl_by_z[iz] = _deflation_for(
                                matvec, diag_hq, complex(z),
                                op_fn(solve_dq if lift else dq), rhs,
                                rank=int(deflation_rank))
                        tel["times"]["deflation"] += _time.perf_counter() - _td0
                    defl_cur = defl_by_z.get(iz)
                else:
                    defl_cur = None
                if rk_pred is not None:
                    x0_p, r0_p, rel_pred, x0_sq_p = rk_pred.predict_x0_and_slope_x0(
                        complex(z), solver_tol=gmres_tol, with_slope=with_slope)
                    if x0_p is None:
                        x0_cur = jnp.zeros_like(rhs)
                        r0_cur = rhs
                        r0_valid_cur = _put_replicated(np.bool_(True), rhs)
                    elif r0_p is not None:
                        x0_cur, r0_cur = x0_p, r0_p
                        r0_valid_cur = _put_replicated(np.bool_(True), rhs)
                    else:
                        x0_cur, r0_cur = x0_p, rhs
                        r0_valid_cur = _put_replicated(np.bool_(False), rhs)
                    x0_sq_cur = (
                        (jnp.zeros_like(rhs) if x0_sq_p is None else x0_sq_p)
                        if with_slope else None
                    )
                else:
                    x0_cur, r0_cur, r0_valid_cur, x0_sq_cur, rel_pred = None, None, None, None, None
                want_pair = bool(rk_pred is not None and len(rk_pred) < rk_pred.max_anchors)
                _tg0 = _time.perf_counter()
                with _timing.section("w_ladder.gmres_body"):
                    result = apply_screening_resolvent_block(
                        G, complex(z), dq, matvec, diag_hq, gen, snapshot, sh,
                        max_iter=gmres_max_iter, tol=gmres_tol, return_iters=True,
                        rhs=rhs,
                        solve_data=(solve_dq if lift else None),
                        snapshot_v=(eye_v if lift else None),
                        operands_fn=op_fn,
                        deflation=defl_cur,
                        view=None, with_slope=with_slope,
                        batch_size=b_size,
                        with_reflection=with_reflection,
                        omit_z0_cubed=use_z0_bilin,
                        x0=x0_cur,
                        r0=r0_cur,
                        r0_valid=r0_valid_cur,
                        x0_sq=x0_sq_cur,
                        return_pair_solution=want_pair)
                tel["times"]["gmres"] += _time.perf_counter() - _tg0
                W_tile, resids, iters = result[:3]
                if want_pair:
                    x_sol = result[4] if with_slope else result[3]
                    anc_res = float(np.max(np.asarray(gather_to_host(resids))[:n_real]))
                    rk_pred.add(complex(z), x_sol, r_pred_ratio=rel_pred, anchor_resid=anc_res)
                if with_slope or with_moments:
                    fields = dict(result[3]) if with_slope else {}
                    if wi == 0 and moments:
                        fields.update(moments)
                    on_result(iq, q, iz, complex(z), c0, n_real,
                              W_tile, resids, iters, fields)
                else:
                    on_result(iq, q, iz, complex(z), c0, n_real,
                              W_tile, resids, iters)
            if rk_pred is not None:
                rk_pred.clear()
            del rhs

        # Direct tangential line-panel probing: select r_line = ceil(N_mu/16)
        # orthonormal directions Q_1 from dense eigh(W_surr^H W_surr), solve ONLY
        # Q_1 at z and conj(Q_1) at conj(z) on route='plain', and recover the
        # exact confluent derivative block via Sigma_z-bilinear contraction
        # (ZERO Solve 2, exact 1e-15 TRIM reciprocity).
        if line_items and on_line_panel is not None:
            import distrib_la
            r_cap_q = max(1, min(int(line_panel_spec["cap"]), nlog_q))
            r_pad = int(line_panel_spec["width"])
            cutoff = float(line_panel_spec["cutoff"])
            multiplet_tol = float(line_panel_spec.get("multiplet_tol", 1e-3))
            w_x = exchange_spin_weight(int(dq["psi_c_X"].shape[2]), "singlet")

            # Oversample Solve 1 by r_ov = 12..16 (asymptotically O(1) extra
            # cols on large N_mu) and trim down to a clean multiplet-closed
            # boundary of W_surr so Q_1_raw spans an exact little-group
            # G_q-invariant subspace capturing the true top-r_cap singular
            # vectors & singular values to ~1e-4 across SC iterations. Solve 2
            # stays strictly r_pad.
            r_ov = min(16, max(12, r_cap_q // 2)) if r_cap_q < nlog_q else 0
            r_probe_cap = min(nlog_q, r_cap_q + r_ov)
            r_probe_pad = max(
                r_pad,
                min(n_pad, ((r_probe_cap + py_mesh - 1) // py_mesh) * py_mesh),
            )
            n_li = len(line_items)
            px_surr, py_surr = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            tile_ell = math.lcm(px_surr, py_surr)
            r_over_rsvd = min(64, max(16, r_probe_cap // 2))
            ell_rsvd = ((r_probe_cap + r_over_rsvd + tile_ell - 1) // tile_ell) * tile_ell
            use_rsvd = (
                px_surr == py_surr
                and n_pad % px_surr == 0
                and ell_rsvd < n_pad // 2
                and ell_rsvd >= r_probe_cap + 1
            )

            _ts1 = _time.perf_counter()
            with _timing.section("w_ladder.line_surrogate"):
                t_surr_stack = jax.lax.with_sharding_constraint(
                    jnp.stack(t_surr_q, axis=0).astype(jnp.complex128),
                    NamedSharding(mesh_xy, P(None, "x", "y")))
                del t_surr_q
                if lift and dyson_close_fn is not None:
                    w_surr_stack = dyson_close_fn(t_surr_stack, dq["V_q0"])
                else:
                    w_surr_stack = t_surr_stack
                del t_surr_stack
                w_surr_stack = _mask_canonical_pad_stack(w_surr_stack, nlog_q)
                evecs_surr = None
                s_surr_host = None
                if use_rsvd:
                    q_r, h_r = _line_surrogate_rsvd_basis_fn(
                        mesh_xy, n_li, n_pad, ell_rsvd, nlog_q,
                    )(w_surr_stack)
                    rsvd_key = (int(ell_rsvd), int(n_li))
                    rsvd_plan = eigh_plan_rsvd_cache.get(rsvd_key)
                    if rsvd_plan is None:
                        rsvd_plan = _build_surrogate_eigh_plan(mesh_xy, ell_rsvd, n_li)
                        eigh_plan_rsvd_cache[rsvd_key] = rsvd_plan
                    evals_r, u_r = rsvd_plan.batched(h_r)
                    del h_r
                    s_cand = _broadcast_rank0_host(
                        np.sqrt(np.maximum(np.asarray(gather_to_host(evals_r), dtype=np.float64), 0.0)))
                    del evals_r
                    if np.all(np.isfinite(s_cand)):
                        evecs_surr = distrib_la.matmul(
                            q_r, u_r, mesh=mesh_xy, batched_route="auto",
                        )
                        s_surr_host = s_cand
                    del q_r, u_r
                if evecs_surr is None:
                    surr_key = (int(n_pad), int(n_li))
                    surr_plan = eigh_plan_surr_cache.get(surr_key)
                    if surr_plan is None:
                        surr_plan = _build_surrogate_eigh_plan(mesh_xy, n_pad, n_li)
                        eigh_plan_surr_cache[surr_key] = surr_plan
                    g_surr = distrib_la.hermitian_part(
                        distrib_la.matmul(w_surr_stack, w_surr_stack, transa="C",
                                          mesh=mesh_xy, batched_route="auto"))
                    evals_surr, evecs_surr = surr_plan.batched(g_surr)
                    del g_surr
                    s_surr_host = _broadcast_rank0_host(
                        np.sqrt(np.maximum(np.asarray(gather_to_host(evals_surr), dtype=np.float64), 0.0)))
                    del evals_surr
                del w_surr_stack
            tel["times"]["precond"] += _time.perf_counter() - _ts1

            r_surr_list = [
                _close_surr_probe_count(
                    s_surr_host[li, ::-1][:min(nlog_q, s_surr_host.shape[1])],
                    r_min=r_cap_q,
                    r_max=r_probe_cap,
                    multiplet_tol=max(multiplet_tol, 1e-4),
                )
                for li in range(n_li)
            ]

            # Build full-H (route='plain') diagonal + 2-level deflation ONCE per q.
            _tp0 = _time.perf_counter()
            with _timing.section("w_ladder.precond_diag"):
                diag_hq_plain = (
                    build_preconditioner_diagonal_sharded(
                        dq, mesh_xy, include_W=include_w, use_tda=False,
                        exchange_channel="singlet")
                    if lift else diag_hq
                )
            tel["times"]["precond"] += _time.perf_counter() - _tp0

            defl_q_plain = None
            if deflation_rank > 0 and seeds_plain is not None:
                _tdp0 = _time.perf_counter()
                with _timing.section("w_ladder.deflation_harvest"):
                    defl_q_plain, _, _ = harvest_z_independent_deflation(
                        matvec_moments, diag_hq_plain, op_fn(dq), seeds_plain,
                        n_arnoldi=max(LADDER_DEFLATION_ARNOLDI, 2 * int(deflation_rank)),
                        rank=int(deflation_rank), return_info=True)
                tel["times"]["deflation"] += _time.perf_counter() - _tdp0
            del seeds_plain

            sym_trim_q = False
            if get_m1_q is not None:
                m1_q = get_m1_q(iq)
                if m1_q is not None:
                    sym_trim_q = bool(_transpose_defect_tile(m1_q, mesh_xy) <= 1e-11)
            else:
                sym_trim_q = bool(_transpose_defect_tile(dq["V_q0"], mesh_xy) <= 1e-11)

            # Cross-frequency multi-shift batching: pack up to g_sz line
            # frequencies into a single static-width _ms_chunk_jit call while
            # keeping live Solve-1 solutions bounded by <= b_line columns.
            b_line = max(1, int(locked_b_size or r_probe_pad))
            g_sz = max(1, min(n_li, b_line // r_probe_pad))
            chunk_w1 = (g_sz * r_probe_pad) if g_sz >= 2 else min(b_line, r_probe_pad)
            chunk_w2 = (g_sz * r_pad) if g_sz >= 2 else min(b_line, r_pad)
            ops_plain = op_fn(dq)

            def _solve_probe_group(g_list_in, z_list_in, col_w: int, chunk_w_in: int):
                k_grp = len(g_list_in)
                n_live = k_grp * col_w
                g_cat = jnp.concatenate(g_list_in, axis=0) if k_grp > 1 else g_list_in[0]
                if g_sz >= 2 and n_live < chunk_w_in:
                    g_cat = jax.lax.with_sharding_constraint(
                        jnp.pad(g_cat, ((0, chunk_w_in - n_live), (0, 0))),
                        sh.S_k0,
                    )
                n_eff = int(g_cat.shape[0])
                rhs_all = build_probe_rhs(g_cat, dq, gen, sh)
                z_np = np.repeat(np.asarray(z_list_in, dtype=np.complex128), col_w)
                if n_eff > n_live:
                    z_np = np.pad(z_np, (0, n_eff - n_live), constant_values=z_np[0])
                z_dev = _put_replicated(z_np, rhs_all)
                tol_rt = _put_replicated(np.asarray(float(gmres_tol), dtype=np.float64), rhs_all)
                if n_eff == chunk_w_in:
                    x_all, res_all, it_all = _ms_chunk_jit(
                        matvec_moments, int(gmres_max_iter), rhs_all,
                        diag_hq_plain, z_dev, ops_plain, tol_rt, defl_q_plain)
                else:
                    n_ch = (n_eff + chunk_w_in - 1) // chunk_w_in
                    x_ch, r_ch, it_ch = [], [], []
                    for ic in range(n_ch):
                        s0, s1 = ic * chunk_w_in, min(n_eff, (ic + 1) * chunk_w_in)
                        rc = rhs_all[:, s0:s1]
                        zc_sl = z_dev[s0:s1]
                        if s1 - s0 < chunk_w_in:
                            dp = chunk_w_in - (s1 - s0)
                            rc = jnp.pad(rc, ((0, 0), (0, dp)) + ((0, 0),) * (rhs_all.ndim - 2))
                            zc_sl = jnp.pad(zc_sl, ((0, dp),), constant_values=z_np[0])
                        xc, resc, itc = _ms_chunk_jit(
                            matvec_moments, int(gmres_max_iter), rc,
                            diag_hq_plain, zc_sl, ops_plain, tol_rt, defl_q_plain)
                        live = s1 - s0
                        x_ch.append(xc[:, :live])
                        r_ch.append(resc[:live])
                        it_ch.append(itc[:live])
                    x_all = jnp.concatenate(x_ch, axis=1)
                    res_all = jnp.concatenate(r_ch, axis=0)
                    it_all = jnp.concatenate(it_ch, axis=0)
                del rhs_all
                o_all = _project_screening_actions(
                    {"wc": x_all}, dq, snapshot, view=None)["wc"]
                out = []
                for j in range(k_grp):
                    a0, a1 = j * col_w, (j + 1) * col_w
                    o_j = o_all if (k_grp == 1 and n_eff == col_w) else _slice_panel_cols(o_all, a0, col_w, sh.V)
                    out.append((o_j, res_all[a0:a1], it_all[a0:a1], x_all[:, a0:a1]))
                del x_all, o_all
                return out

            for g0 in range(0, n_li, g_sz):
                grp_idx = list(range(g0, min(n_li, g0 + g_sz)))
                q1_raw_grp, g1_grp, z1_grp, rs_grp = [], [], [], []
                for li in grp_idx:
                    _iz, lz = line_items[li]
                    r_s = r_surr_list[li]
                    q1_l, g1_l = _extract_line_q1_probes(
                        evecs_surr[li], nlog_q, r_probe_cap, r_probe_pad, r_s, sh)
                    q1_raw_grp.append(q1_l)
                    g1_grp.append(g1_l)
                    z1_grp.append(complex(lz))
                    rs_grp.append(r_s)
                _tg0 = _time.perf_counter()
                with _timing.section("w_ladder.gmres_body"):
                    sol1_grp = _solve_probe_group(g1_grp, z1_grp, r_probe_pad, chunk_w1)
                    del g1_grp
                    # Free Rayleigh-Ritz thin SVD alignment of (Q_1, O_1 = W Q_1)
                    # inside the multiplet-closed Solve-1 subspace: recovers the
                    # exact top-r_cap singular vectors of W(z) with intact
                    # little-group symmetry and exact singular values for cutoff.
                    q1_rot_grp, o1_rot_grp, u1_grp, vr_grp, sig_grp = [], [], [], [], []
                    for j in range(len(grp_idx)):
                        q1_r, o1_r, u1_r, vr_r, sig_r = _svd_align_line_panel(
                            q1_raw_grp[j], sol1_grp[j][0], nlog_q, r_cap_q, mesh_xy, sh,
                            r_surr_active=rs_grp[j], r_pad_out=r_pad)
                        q1_rot_grp.append(q1_r)
                        o1_rot_grp.append(o1_r)
                        u1_grp.append(u1_r)
                        vr_grp.append(vr_r)
                        sig_grp.append(sig_r)
                    del q1_raw_grp
                    sig_host = _broadcast_rank0_host(
                        np.asarray(gather_to_host(jnp.stack(sig_grp, axis=0)), dtype=np.float64))
                    r_act_grp = [
                        _line_active_count(sig_host[j], cutoff=cutoff,
                                           multiplet_tol=multiplet_tol, r_cap=r_cap_q)
                        for j in range(len(grp_idx))
                    ]
                    g2_grp = []
                    for j, r_act in enumerate(r_act_grp):
                        src_j = q1_rot_grp[j] if sym_trim_q else u1_grp[j]
                        _, g2_j = _mask_panel_g2(
                            src_j, r_act, conj=sym_trim_q, nlog=nlog_q, sh=sh)
                        g2_grp.append(g2_j)
                    z2_grp = [zc.conjugate() for zc in z1_grp]
                    sol2_grp = _solve_probe_group(g2_grp, z2_grp, r_pad, chunk_w2)
                    del g2_grp
                    panels_out = []
                    for j, li in enumerate(grp_idx):
                        iz, _lz = line_items[li]
                        zc = z1_grp[j]
                        r_act = r_act_grp[j]
                        _o1_raw, res1, it1, x1 = sol1_grp[j]
                        o2, res2, it2, x2 = sol2_grp[j]
                        if sym_trim_q:
                            o1_chk, _ = _mask_panel_g2(
                                o1_rot_grp[j], r_act, conj=False, nlog=nlog_q, sh=sh)
                            o_rec = _rademacher_pair_diff_ratio(
                                o1_chk, o2, mesh_xy, conj_second=True)
                            del o1_chk
                            if not np.isfinite(o_rec) or o_rec > max(1e3 * float(gmres_tol), 1e-5):
                                raise ValueError(
                                    f"GATE ladder_tangential_reciprocity: TRIM q={iq} z={zc} "
                                    f"||O1 - conj(O2)||/||O1||={o_rec:.3e}")
                        m12 = bilinear_confluent_block(
                            x1, x2, zc.conjugate(), spin_weight=w_x, mesh_xy=mesh_xy)
                        panel_5 = _assemble_line_panel5(
                            q1_rot_grp[j], o1_rot_grp[j], o2, m12, nlog_q, r_act, mesh_xy,
                            symmetrize_trim=sym_trim_q,
                            u1=(None if sym_trim_q else u1_grp[j]),
                            sigma=(None if sym_trim_q else sig_grp[j]),
                            vr=vr_grp[j])
                        panels_out.append((iz, panel_5, r_act,
                                           jnp.maximum(jnp.max(res1), res2),
                                           jnp.maximum(jnp.max(it1), it2)))
                tel["times"]["gmres"] += _time.perf_counter() - _tg0
                del q1_rot_grp, o1_rot_grp, sol1_grp, sol2_grp, u1_grp, vr_grp, sig_grp
                for iz, panel_5, r_act, r_max_l, it_max_l in panels_out:
                    on_line_panel(iq, iz, panel_5, r_act, r_max_l, it_max_l, sym_trim_q)
                del panels_out
            del evecs_surr

            # Rademacher -z evenness check across line frequencies on route='plain'.
            if with_slope and not with_reflection and on_line_even is not None:
                _tr0 = _time.perf_counter()
                with _timing.section("w_ladder.rademacher_check"):
                    g_rad = _rademacher_probes(nlog_q, n_pad, py_mesh, n_vec=4)
                    rhs_rad = build_probe_rhs(g_rad, dq, gen, sh)
                    z_both = [complex(z) for _iz, z in line_items] + [
                        -complex(z) for _iz, z in line_items]
                    tot_rad = len(z_both) * int(g_rad.shape[0])
                    rad_batch = chunk_w1 if chunk_w1 <= tot_rad else min(b_line, tot_rad)
                    y_both, r_both, it_both = apply_multishift_screening_resolvent_block(
                        g_rad, z_both, dq, matvec_moments, diag_hq_plain,
                        gen, snapshot, sh, max_iter=gmres_max_iter, tol=gmres_tol,
                        rhs=rhs_rad, operands_fn=op_fn, deflation=defl_q_plain,
                        view=None, batch_size=rad_batch)
                tel["times"]["rademacher"] += _time.perf_counter() - _tr0
                n_li = len(line_items)
                for li, (iz, lz) in enumerate(line_items):
                    r_max = float(max(
                        np.max(np.asarray(r_both[li])),
                        np.max(np.asarray(r_both[n_li + li])),
                    ))
                    it_max = int(max(
                        np.max(np.asarray(it_both[li])),
                        np.max(np.asarray(it_both[n_li + li])),
                    ))
                    if not np.isfinite(r_max) or r_max > gmres_tol or it_max >= gmres_max_iter:
                        raise ValueError(
                            f"GATE ladder_tangential_solve: Rademacher -z check iq={iq} z={complex(lz)}: "
                            f"residual {r_max:.3e} (tol {gmres_tol:.3e}), iters {it_max}/{gmres_max_iter}")
                    on_line_even(iq, iz, _rademacher_pair_diff_ratio(
                        y_both[li], y_both[n_li + li], mesh_xy))
                del rhs_rad, y_both
            del defl_q_plain
            if lift:
                del diag_hq_plain

        if with_slope and not with_reflection and on_rademacher is not None:
            rad_items = [(iz, complex(z)) for iz, z in z_walk if complex(z).real != 0.0]
            if rad_items:
                _tr0 = _time.perf_counter()
                with _timing.section("w_ladder.rademacher_check"):
                    g_rad = _rademacher_probes(nlog_q, n_pad, py_mesh, n_vec=4)
                    rhs_rad = build_probe_rhs(g_rad, dq, gen, sh)
                    defl_neg = defl_q if (use_2level and defl_q is not None and len(defl_q) == 4) else None
                    rad_batch = min(int(locked_b_size or 16), len(rad_items) * int(g_rad.shape[0]))
                    y_list, r_list, it_list = apply_multishift_screening_resolvent_block(
                        g_rad, [-zc for _iz, zc in rad_items], dq, matvec, diag_hq,
                        gen, snapshot, sh, max_iter=gmres_max_iter, tol=gmres_tol,
                        rhs=rhs_rad, solve_data=(solve_dq if lift else None),
                        snapshot_v=(eye_v if lift else None), operands_fn=op_fn,
                        deflation=defl_neg, view=None, batch_size=rad_batch)
                tel["times"]["rademacher"] += _time.perf_counter() - _tr0
                for (iz, zc), y_neg, rad_res, rad_its in zip(rad_items, y_list, r_list, it_list):
                    on_rademacher(iq, iz, zc, g_rad, y_neg, rad_res, rad_its)
                del rhs_rad
        del defl_q, defl_by_z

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
        del dq, solve_dq, diag_hq
        if on_q_done is not None:
            on_q_done(iq, q)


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
            need_W=include_w, exchange_channel="singlet", w_series="w_rpa")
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
                                    physical_branches=True)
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
    on_q: Optional[Callable] = None,
    with_slope: bool = False,
    with_moments: bool = False,
    live_data: Optional[dict] = None,
    live_sym=None,
    live_head_dipole=None,
    with_reflection: bool = True,
    gmres_batch_size: Optional[int] = None,
    line_panel_spec: Optional[dict] = None,
    skip_z_indices: Optional[tuple[int, ...]] = None,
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
            native_grid_only=True, need_W=include_w,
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
    if line_panel_spec is not None and on_q is None:
        raise ValueError("compute_wc_qwedge(line_panel_spec=...) requires on_q=")
    line_p0, line_p1 = (
        tuple(int(v) for v in line_panel_spec["sample_span"])
        if line_panel_spec is not None else (0, 0)
    )
    line_set = set(range(line_p0, line_p1))
    skip_set = set(int(i) for i in (skip_z_indices or ()))
    dense_z_indices = tuple(
        iz for iz in range(nz) if iz not in line_set and iz not in skip_set
    )
    solved_z_indices = tuple(iz for iz in range(nz) if iz not in skip_set)
    line_panels_by_q: dict[int, dict[int, tuple[jax.Array, int]]] = {}
    line_sym_trim_by_q: dict[int, bool] = {}
    tiles = [[None] * nq for _ in range(nz)]
    resid = np.zeros((nz, nq, n_pad), dtype=np.float64)
    iters = np.zeros((nz, nq, n_pad), dtype=np.int32)
    solved_cols_mask = np.zeros((nz, nq, n_pad), dtype=bool)
    slope_names = (("dWc_ds", "Wc_minus_z") if with_reflection else ("dWc_ds",))
    response_tiles = ({name: [[None] * nq for _ in range(nz)]
                       for name in slope_names} if with_slope else {})
    moment_tiles = ({name: [None] * nq for name in ("M0", "M1", "M2", "M3")}
                    if with_moments else {})
    moment_fields = {}
    rad_even = np.zeros((nz, nq), dtype=np.float64)
    progress = _resolvent_progress(data, include_w=include_w, nz=nz, nq=nq,
                                   n_logical=nlog, tol=gmres_tol, max_iter=gmres_max_iter)

    if on_z is not None and on_q is not None:
        raise ValueError("compute_wc_qwedge: pass at most one of on_z or on_q")
    streaming = (on_z is not None or on_q is not None)
    if route not in ("auto", "plain", "lift"):
        raise ValueError(
            f"route must be 'auto', 'plain' or 'lift', got {route!r}")
    n_dev = int(np.prod(mesh_xy.devices.shape))
    if route == "auto":
        route = "lift"
    is_physical = bool(include_w or data.get("physical_branches", False))
    omit_z0_req = bool(with_slope and not with_reflection and is_physical)

    def _is_z0_bilinear(z_val) -> bool:
        return bool(omit_z0_req and complex(z_val) == 0.0
                    and chunk == n_pad and (16 * n_pad * n_pad <= (128 << 20)))

    def _total_solve_units(c_width: int) -> int:
        n_blk = max(1, (nlog + max(1, int(c_width)) - 1) // max(1, int(c_width)))
        return max(1, nq * (n_blk * len(dense_z_indices) + len(line_set)))

    import time as _time
    from functools import partial as _partial
    from common import timing as _timing
    from common.gpu_utils import device_budget_bytes as _wlad_budget_b
    from common.progress import LoopProgress
    from lxkit import memory as _wlad_mem
    _wlad_budget_b()
    _wlad_room_bytes = int(_wlad_mem.room(bucketed=False))

    tel = {"times": {"precond": 0.0, "deflation": 0.0, "moments": 0.0,
                     "gmres": 0.0, "rademacher": 0.0, "dyson": 0.0},
           "r_keep_by_q": {}}
    n_solved_z = len(solved_z_indices)
    z_desc = (
        f"{len(dense_z_indices)} dense + {len(line_set)} line z"
        if line_set else f"{n_solved_z} z"
    )
    stage_title = (
        f"ladder W_BSE body ({nq} q x {z_desc}, N_mu={nlog})" if include_w
        else f"RPA resolvent W body ({nq} q x {z_desc}, N_mu={nlog})"
    )
    bar_steps = _total_solve_units(chunk)
    lp = LoopProgress(bar_steps, title=stage_title, item_name="solve",
                      max_updates=min(12, max(bar_steps, 1)),
                      max_interval_s=20.0).start()

    def plan_probes(context):
        nonlocal chunk
        # Reserve the full future result even though first-q planning happens
        # before any of its rows exist. Stack/placement copies are separate
        # lifetimes; do not sum their peaks with a live GMRES workspace.
        face = 16*n_pad*n_pad//n_dev
        slope_slots = (2 if with_reflection else 1) * int(with_slope)
        if on_q is not None:
            n_dense_q = max(1, len(dense_z_indices))
            bank_fields = (1 + slope_slots) * n_dense_q + 4 * int(with_moments) + int(route == "lift")
            stack_fields = bank_fields + n_dense_q
        else:
            bank_fields = nq*((1 + slope_slots)*(1 if on_z is not None else nz)
                              + 4*int(with_moments) + int(route == "lift"))
            stack_fields = (bank_fields+nq) if on_z is not None else 3*bank_fields
        chunk = _plan_probe_chunk(context, probe_chunk, n_pad=n_pad,
            carry_bytes=(bank_fields+1)*face,
            stack_bytes=stack_fields*face)
        if hasattr(lp, "retarget"):
            lp.retarget(_total_solve_units(chunk))

    def _on_result(iq, q, iz, z, c0, n_real, W_tile, resids, its, fields=None):
        tiles[iz][iq] = _accumulate_columns(
            tiles[iz][iq], W_tile, c0, n_real, n_pad, mesh_xy)
        resid[iz, iq, c0:c0 + n_real] = np.asarray(gather_to_host(resids))[:n_real]
        iters[iz, iq, c0:c0 + n_real] = np.asarray(gather_to_host(its))[:n_real]
        solved_cols_mask[iz, iq, c0:c0 + n_real] = True
        it_blk = iters[iz, iq, c0:c0 + n_real]
        res_blk = resid[iz, iq, c0:c0 + n_real]
        progress.update(iz, iq, c0, n_real, it_blk, res_blk, chunk)
        n_blk = max(1, (nlog + max(1, int(chunk)) - 1) // max(1, int(chunk)))
        blk_tag = f" blk {int(c0) // max(1, int(chunk)) + 1}/{n_blk}" if n_blk > 1 else ""
        lp.step(note=(f"q {iq + 1}/{nq} z {iz + 1}/{nz}{blk_tag} · "
                      f"it {float(it_blk.mean()):.1f}/{int(it_blk.max())} · "
                      f"{float(res_blk.max()):.1e}"))
        for name, value in (fields or {}).items():
            if name in moment_tiles:
                moment_tiles[name][iq] = _accumulate_columns(
                    moment_tiles[name][iq], value, c0, n_real, n_pad, mesh_xy)
            elif name in response_tiles:
                response_tiles[name][iz][iq] = _accumulate_columns(
                    response_tiles[name][iz][iq], value, c0, n_real, n_pad, mesh_xy)

    def _on_line_panel(iq, iz, panel_5, r_active, res_l, it_l, sym_trim_q=False):
        line_panels_by_q.setdefault(iq, {})[iz] = (panel_5, int(r_active))
        line_sym_trim_by_q[iq] = bool(sym_trim_q)
        res_h = np.asarray(gather_to_host(res_l))[:r_active]
        it_h = np.asarray(gather_to_host(it_l))[:r_active]
        resid[iz, iq, :r_active] = res_h
        iters[iz, iq, :r_active] = it_h
        solved_cols_mask[iz, iq, :r_active] = True
        lp.step(note=(f"q {iq + 1}/{nq} line z {iz + 1}/{nz} r={int(r_active)} · "
                      f"it {float(it_h.mean()):.1f}/{int(it_h.max())} · "
                      f"{float(res_h.max()):.1e}"))

    def _on_line_even(iq, iz, even_ratio):
        rad_even[iz, iq] = float(even_ratio)

    def _on_rademacher(iq, iz, zc, g_rad, y_neg, rad_res, rad_its):
        rad_res_h = np.asarray(gather_to_host(rad_res))
        rad_its_h = np.asarray(gather_to_host(rad_its))
        worst_r = float(np.max(rad_res_h))
        hot_i = int(np.max(rad_its_h))
        if not np.isfinite(worst_r) or worst_r > gmres_tol or hot_i >= gmres_max_iter:
            raise ValueError(
                f"GATE ladder_tangential_solve: Rademacher -z check iq={iq} z={zc}: "
                f"residual {worst_r:.3e} (tol {gmres_tol:.3e}), iters {hot_i}/{gmres_max_iter}")
        rad_even[iz, iq] = _rademacher_diff_ratio(tiles[iz][iq], g_rad, y_neg, mesh_xy)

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

    def _close_z_row(iz, z_val):
        row = tiles[iz]
        if route == "lift":
            _tdy0 = _time.perf_counter()
            with _timing.section("w_ladder.dyson_close"):
                if with_slope:
                    z0_bilin = _is_z0_bilinear(z_val)
                    closed_w, closed_s = [], []
                    for iq in range(nq):
                        s_in = response_tiles["dWc_ds"][iz][iq]
                        if z0_bilin:
                            wq, sq = dyson_close_tile(
                                row[iq], v_by_q[iq], v_dT_ds=s_in,
                                room_bytes=_wlad_room_bytes)
                        else:
                            wq, sq = dyson_close_tile(
                                row[iq], v_by_q[iq], dT_ds=s_in,
                                room_bytes=_wlad_room_bytes)
                        closed_w.append(wq)
                        closed_s.append(sq)
                    row = closed_w
                    response_tiles["dWc_ds"][iz] = closed_s
                    if "Wc_minus_z" in response_tiles:
                        response_tiles["Wc_minus_z"][iz] = [
                            dyson_close_tile(
                                response_tiles["Wc_minus_z"][iz][iq], v_by_q[iq],
                                room_bytes=_wlad_room_bytes)
                            for iq in range(nq)
                        ]
                else:
                    row = [
                        dyson_close_tile(row[iq], v_by_q[iq], room_bytes=_wlad_room_bytes)
                        for iq in range(nq)
                    ]
            tel["times"]["dyson"] += _time.perf_counter() - _tdy0
        return row

    def _on_z_done(iz, z):
        row = _close_z_row(iz, z)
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
            if with_slope and not with_reflection:
                zc = complex(z)
                if zc == 0.0:
                    even_z = 0.0
                elif zc.real == 0.0:
                    even_z = _hermitian_diff_ratio(wc_z, mesh_xy)
                else:
                    even_z = float(np.max(rad_even[iz]))
                fields["reflection_evenness"] = even_z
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

    def _step_q_bar(iq):
        m_q = solved_cols_mask[:, iq, :]
        it_q = iters[:, iq, :][m_q] if np.any(m_q) else iters[:, iq, :nlog]
        res_q = resid[:, iq, :][m_q] if np.any(m_q) else resid[:, iq, :nlog]
        rk = tel["r_keep_by_q"].get(iq)
        dr = int(tel.get("deflation_rank", 0))
        d_txt = f" · defl {rk}/{dr}" if (rk is not None and dr > 0) else ""
        if "log" in globals():
            log.debug(
                f"  q {iq + 1}/{nq} done{d_txt} · iters "
                f"{float(it_q.mean()):.1f}/{int(it_q.max())} · res {float(res_q.max()):.2e}"
            )

    def _on_q_done(iq, q):
        v_q = v_by_q.pop(iq, None) if route == "lift" else None
        d_ids = dense_z_indices
        slope_q = {}
        if d_ids:
            t_rows = [tiles[iz][iq] for iz in d_ids]
            for iz in d_ids:
                tiles[iz][iq] = None
            t_q = jax.lax.with_sharding_constraint(
                jnp.stack(t_rows, axis=0).astype(jnp.complex128),
                NamedSharding(mesh_xy, P(None, "x", "y")))
            del t_rows
            if route == "lift":
                _tdy0 = _time.perf_counter()
                with _timing.section("w_ladder.dyson_close"):
                    if with_slope:
                        s_rows = [response_tiles["dWc_ds"][iz][iq] for iz in d_ids]
                        for iz in d_ids:
                            response_tiles["dWc_ds"][iz][iq] = None
                        s_in = jax.lax.with_sharding_constraint(
                            jnp.stack(s_rows, axis=0).astype(jnp.complex128),
                            NamedSharding(mesh_xy, P(None, "x", "y")))
                        del s_rows
                        v_mask = np.asarray([_is_z0_bilinear(z_list_ry[iz]) for iz in d_ids], dtype=bool)
                        wc_q, ds_q = dyson_close_q(
                            t_q, v_q, slope_q=s_in, v_dT_mask=v_mask,
                            room_bytes=_wlad_room_bytes)
                        del s_in
                        slope_q["dWc_ds"] = ds_q
                        if "Wc_minus_z" in response_tiles:
                            wn_rows = [response_tiles["Wc_minus_z"][iz][iq] for iz in d_ids]
                            for iz in d_ids:
                                response_tiles["Wc_minus_z"][iz][iq] = None
                            wn_in = jax.lax.with_sharding_constraint(
                                jnp.stack(wn_rows, axis=0).astype(jnp.complex128),
                                NamedSharding(mesh_xy, P(None, "x", "y")))
                            del wn_rows
                            slope_q["Wc_minus_z"] = dyson_close_q(
                                wn_in, v_q, room_bytes=_wlad_room_bytes)
                            del wn_in
                    else:
                        wc_q = dyson_close_q(t_q, v_q, room_bytes=_wlad_room_bytes)
                tel["times"]["dyson"] += _time.perf_counter() - _tdy0
                del t_q
            else:
                wc_q = t_q
                for name in response_tiles:
                    rows = [response_tiles[name][iz][iq] for iz in d_ids]
                    for iz in d_ids:
                        response_tiles[name][iz][iq] = None
                    slope_q[name] = _stack_rows(rows)
                    del rows
            _assert_pad_block_is_zero(wc_q, nlog)
            if line_panel_spec is not None and with_moments:
                m1_chk = moment_tiles.get("M1", [None] * nq)[iq]
                if m1_chk is not None and _transpose_defect_tile(m1_chk, mesh_xy) <= 1e-11:
                    wc_q = _symmetrize_transpose_stack(wc_q, mesh_xy)
                    if "dWc_ds" in slope_q:
                        slope_q["dWc_ds"] = _symmetrize_transpose_stack(slope_q["dWc_ds"], mesh_xy)
        else:
            wc_q = jax.lax.with_sharding_constraint(
                jnp.zeros((0, n_pad, n_pad), dtype=jnp.complex128),
                NamedSharding(mesh_xy, P(None, "x", "y")))
            if with_slope:
                slope_q["dWc_ds"] = wc_q
        del v_q
        if with_slope or with_moments or line_panel_spec is not None:
            fields_q = {}
            for name, arr in slope_q.items():
                if int(arr.shape[0]) > 0:
                    _assert_pad_block_is_zero(arr, nlog)
                fields_q[name] = arr
            del slope_q
            if line_panel_spec is not None or skip_set:
                fields_q["dense_z_indices"] = d_ids
            if line_panel_spec is not None:
                fields_q["line_panels"] = line_panels_by_q.pop(iq, {})
                fields_q["line_sym_trim"] = bool(line_sym_trim_by_q.pop(iq, False))
            if with_slope and not with_reflection:
                evens_q = np.zeros((nz,), dtype=np.float64)
                imag_pos = [(pos, iz) for pos, iz in enumerate(d_ids)
                            if complex(z_list_ry[iz]) != 0.0 and complex(z_list_ry[iz]).real == 0.0]
                if imag_pos:
                    imag_stack = jnp.stack([wc_q[pos] for pos, _iz in imag_pos], axis=0)
                    imag_vals = _hermitian_diff_ratio_batch(imag_stack, mesh_xy)
                    for (_pos, iz), val in zip(imag_pos, imag_vals):
                        evens_q[iz] = float(val)
                for iz in solved_z_indices:
                    zc = complex(z_list_ry[iz])
                    if zc != 0.0 and zc.real != 0.0:
                        evens_q[iz] = float(rad_even[iz, iq])
                fields_q["reflection_evenness"] = evens_q
            if with_moments:
                for name in tuple(moment_tiles):
                    m_q = moment_tiles[name][iq]
                    moment_tiles[name][iq] = None
                    _assert_pad_block_is_zero(m_q, nlog)
                    fields_q[name] = m_q
            on_q(iq, q, wc_q, resid[:, iq], iters[:, iq], fields_q)
        else:
            on_q(iq, q, wc_q, resid[:, iq], iters[:, iq])
        _step_q_bar(iq)

    sweep_kwargs = dict(
        probe_blocks_for_q=lambda _iq, _q: _identity_probe_blocks(nlog, n_pad, chunk),
        gmres_tol=gmres_tol, gmres_max_iter=gmres_max_iter,
        on_result=_on_result, route=route, deflation_rank=deflation_rank,
        build_hook=((lambda iq, q, dq: v_by_q.__setitem__(iq, dq["V_q0"]))
                    if route == "lift" else None),
        z_outer=on_z is not None,
        on_z_done=(_on_z_done if on_z is not None else None),
        on_q_done=(_on_q_done if on_q is not None
                   else (lambda iq, _q: _step_q_bar(iq)) if on_z is None else None),
        with_slope=with_slope, with_moments=with_moments,
        probe_chunk_plan=plan_probes,
        telemetry=tel,
        dense_z_indices=(dense_z_indices if (line_set or skip_set) else None),
        line_panel_spec=line_panel_spec,
        on_line_panel=(_on_line_panel if line_panel_spec is not None else None),
        dyson_close_fn=(
            _partial(dyson_close_q, room_bytes=_wlad_room_bytes)
            if (line_panel_spec is not None and route == "lift") else None
        ),
        on_line_even=(_on_line_even if (line_panel_spec is not None and not with_reflection) else None),
        get_m1_q=((lambda iq: moment_tiles["M1"][iq])
                  if (line_panel_spec is not None and with_moments) else None),
        room_bytes=_wlad_room_bytes,
    )
    if not with_reflection:
        sweep_kwargs["with_reflection"] = False
        sweep_kwargs["omit_z0_cubed"] = omit_z0_req
        sweep_kwargs["on_rademacher"] = _on_rademacher
    if gmres_batch_size is not None:
        sweep_kwargs["gmres_batch_size"] = int(gmres_batch_size)
    sweep_q_wedge(data, mesh_xy, q_list, z_list_ry, include_w=include_w, **sweep_kwargs)

    if streaming:
        wc = None
    elif route == "lift":
        # Every accumulated tile is ``T = Pi v``; the ring goes back in here,
        # ONCE per (q, z), through the closing Dyson (and exact zero-extra-LU
        # Woodbury slope when with_slope=True).
        tiles = [_close_z_row(iz, z_list_ry[iz]) for iz in range(nz)]

    it_log = iters[solved_cols_mask] if np.any(solved_cols_mask) else iters[:, :, :nlog]
    res_log = resid[solved_cols_mask] if np.any(solved_cols_mask) else resid[:, :, :nlog]
    ts = tel["times"]
    rk_vals = list(tel["r_keep_by_q"].values())
    dr = int(tel.get("deflation_rank", 0))
    line_note = (
        f", line_probe=r<={int(line_panel_spec['cap'])} (TRIM conj_q / non-TRIM O1, bilinear slope)"
        if line_panel_spec is not None else ""
    )
    held_note = f", skipped={len(skip_set)} held" if skip_set else ""
    details_body = [
        ("solver", f"route={route}, chunk={chunk}/{n_pad}, GMRES batch B={tel.get('batch_size', 1)}, "
                   f"W_R={tel.get('w_r_dtype', 'n/a')}{line_note}{held_note}"),
        ("GMRES", f"tol {float(gmres_tol):.0e}, iters mean {float(it_log.mean()) if it_log.size else 0.0:.1f} "
                  f"max {int(it_log.max()) if it_log.size else 0}/{int(gmres_max_iter)}, "
                  f"max rel res {float(res_log.max()) if res_log.size else 0.0:.2e}"),
    ]
    if rk_vals and dr > 0:
        details_body.append(
            ("deflation", f"2-level R/A Block-Arnoldi, r_keep {min(rk_vals)}-{max(rk_vals)}/{dr} "
                          f"({ts['deflation']:.2f} s)"))
    parts_t = [f"precond {ts['precond']:.2f} s"]
    if ts["deflation"] > 0:
        parts_t.append(f"defl {ts['deflation']:.2f} s")
    parts_t.append(f"GMRES {ts['gmres']:.2f} s")
    if ts["moments"] > 0:
        parts_t.append(f"moments {ts['moments']:.2f} s")
    if ts["rademacher"] > 0:
        parts_t.append(f"Rademacher {ts['rademacher']:.2f} s")
    if ts["dyson"] > 0:
        parts_t.append(f"Dyson {ts['dyson']:.2f} s")
    details_body.append(("breakdown", " | ".join(parts_t)))
    lp.finish(details=details_body)

    # Stack (nz, nq, mu_pad, nu_pad) and KEEP the pad — see WLadderWedge.wc.
    if not streaming:
        stacked = jnp.stack([jnp.stack(row, axis=0) for row in tiles], axis=0)
        wc = jax.lax.with_sharding_constraint(
            stacked.astype(jnp.complex128), wedge_sh)
        _assert_pad_block_is_zero(wc, nlog)
    response_fields = None
    if (with_slope or with_moments) and not streaming:
        response_fields = {name: _stack_rows(rows) for name, rows in moment_tiles.items()}
        for name, by_z in response_tiles.items():
            response_fields[name] = jax.lax.with_sharding_constraint(
                jnp.stack([_stack_rows(rows) for rows in by_z], axis=0), wedge_sh)
        if with_slope and not with_reflection:
            evens = []
            for iz, z in enumerate(z_list_ry):
                zc = complex(z)
                if zc == 0.0:
                    evens.append(0.0)
                elif zc.real == 0.0:
                    evens.append(_hermitian_diff_ratio(wc[iz], mesh_xy))
                else:
                    evens.append(float(np.max(rad_even[iz])))
            response_fields["reflection_evenness"] = np.asarray(evens, dtype=np.float64)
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


def _dyson_close_program(mesh, linear, n, *, slope_mode: str = "none"):
    """The complete right-Dyson body (with optional zero-extra-LU slope), shared by pricing and execution."""
    from common.collectives import transpose_xy
    from distrib_la import checked_program, matmul
    face = NamedSharding(mesh, P("x", "y"))
    if slope_mode == "none":
        def close(t, v):
            b = transpose_xy(t, mesh)
            a = jnp.eye(n, dtype=t.dtype) - b
            yt = linear.batched(a[None], b[None])[0]
            y = transpose_xy(yt, mesh)
            return matmul(v.astype(t.dtype), y, mesh=mesh, batched_route="auto")
        return checked_program(close, mesh, face, in_shardings=(face, face))
    if slope_mode == "dT":
        def close_dt(t, v, dt_ds):
            b = transpose_xy(t, mesh)
            eye = jnp.eye(n, dtype=t.dtype)
            a = eye - b
            yt = linear.batched(a[None], b[None])[0]
            y = transpose_xy(yt, mesh)
            vc = v.astype(t.dtype)
            wc = matmul(vc, y, mesh=mesh, batched_route="auto")
            # Exact for ALL complex z: dWc/ds = (V + Wc) @ (dT/ds) @ (I + Y).
            tmp = matmul(vc + wc, dt_ds.astype(t.dtype), mesh=mesh, batched_route="auto")
            dwc = matmul(tmp, eye + y, mesh=mesh, batched_route="auto")
            return wc, dwc
        return checked_program(close_dt, mesh, (face, face), in_shardings=(face, face, face))
    if slope_mode == "v_dT":
        def close_vdt(t, v, v_dt_ds):
            b = transpose_xy(t, mesh)
            eye = jnp.eye(n, dtype=t.dtype)
            a = eye - b
            yt = linear.batched(a[None], b[None])[0]
            y = transpose_xy(yt, mesh)
            vc = v.astype(t.dtype)
            wc = matmul(vc, y, mesh=mesh, batched_route="auto")
            # At z=0: Pi_0(0)^H = Pi_0(0), V^H = V => (I + Y^H) V = V + Wc.
            # yt = Y^T is already in hand, so conj(yt) == Y^H with zero extra transpose!
            tmp = matmul(eye + jnp.conj(yt), v_dt_ds.astype(t.dtype), mesh=mesh, batched_route="auto")
            dwc = matmul(tmp, eye + y, mesh=mesh, batched_route="auto")
            return wc, dwc
        return checked_program(close_vdt, mesh, (face, face), in_shardings=(face, face, face))
    raise ValueError(f"Unknown slope_mode: {slope_mode!r}")


def _dyson_close_q_program(mesh, linear, n, *, with_slope: bool, matmul_budget: int | None):
    """Batched right-Dyson across all ``nz`` shifts of one ``q`` in parallel across ``mesh``."""
    from common.collectives import transpose_xy
    from distrib_la import checked_program, matmul
    stack = NamedSharding(mesh, P(None, "x", "y"))
    face = NamedSharding(mesh, P("x", "y"))
    rep = NamedSharding(mesh, P())
    if not with_slope:
        def close_q(t_q, v):
            b = transpose_xy(t_q, mesh)
            eye = jnp.eye(n, dtype=t_q.dtype)[None, :, :]
            a = eye - b
            yt = linear.batched(a, b)
            y = transpose_xy(yt, mesh)
            vc = jnp.broadcast_to(v.astype(t_q.dtype)[None, :, :], t_q.shape)
            return matmul(vc, y, mesh=mesh, batched_route="auto", budget_bytes=matmul_budget)
        return checked_program(close_q, mesh, stack, in_shardings=(stack, face))

    def close_q_slope(t_q, v, s_q, v_mask):
        b = transpose_xy(t_q, mesh)
        eye = jnp.eye(n, dtype=t_q.dtype)[None, :, :]
        a = eye - b
        yt = linear.batched(a, b)
        y = transpose_xy(yt, mesh)
        vc = jnp.broadcast_to(v.astype(t_q.dtype)[None, :, :], t_q.shape)
        wc = matmul(vc, y, mesh=mesh, batched_route="auto", budget_bytes=matmul_budget)
        left = jnp.where(v_mask[:, None, None], eye + jnp.conj(yt), vc + wc)
        tmp = matmul(left, s_q.astype(t_q.dtype), mesh=mesh,
                     batched_route="auto", budget_bytes=matmul_budget)
        dwc = matmul(tmp, eye + y, mesh=mesh,
                     batched_route="auto", budget_bytes=matmul_budget)
        return wc, dwc

    return checked_program(close_q_slope, mesh, (stack, stack),
                           in_shardings=(stack, face, stack, rep))


def dyson_close_q(
    T_q: jax.Array,
    V_q0: jax.Array,
    *,
    slope_q: Optional[jax.Array] = None,
    v_dT_mask=None,
    room_bytes: int | None = None,
):
    """Batched right-Dyson ``Wc[iz] = V T[iz] (I - T[iz])^-1`` (and optional slope) over ``nz``.

    Uses ``distrib_la`` ``batch_reshard`` when whole ``(n, n)`` matrices fit on
    each rank (solving all ``nz`` shifts in parallel across all ``P`` GPUs in
    one ``all_to_all``), falling back gracefully to distributed face LU/GEMM
    when ``n`` is large.
    """
    from common.collectives import single_device_mesh
    from common.gpu_utils import device_budget_bytes
    from distrib_la import (plan, lu_workspace_query,
                            room_or_exhausted, local_lu_workspace,
                            mesh_platform, provider_contexts)
    from lxkit import memory
    from runtime.aot_memory import compiled_price
    from .bse_gmres import _put_replicated

    if T_q.ndim != 3 or T_q.shape[1] != T_q.shape[2] or V_q0.shape != T_q.shape[1:]:
        raise ValueError("dyson_close_q requires (nz, n, n) T_q and (n, n) V_q0")
    nz, n = int(T_q.shape[0]), int(T_q.shape[1])
    with_slope = slope_q is not None
    if with_slope and slope_q.shape != T_q.shape:
        raise ValueError("dyson_close_q slope_q must match T_q shape")
    mesh = getattr(T_q.sharding, "mesh", None)
    if mesh is None:
        mesh = single_device_mesh()
    stack = NamedSharding(mesh, P(None, "x", "y"))
    budget = int(device_budget_bytes())
    room = int(room_bytes) if room_bytes is not None else memory.room(bucketed=False)
    available = room_or_exhausted(room, stage="BSE batched ring-lift close",
                                 priced_bytes=max(0, budget - room), available_bytes=budget)
    p_tot = max(1, int(mesh.size))
    per_rank_mats = (nz + p_tot - 1) // p_tot
    reshard_est = per_rank_mats * 5 * int(T_q.dtype.itemsize) * n * n
    lu_route = "batch_reshard" if (nz > 1 and reshard_est <= max(1, int(available) // 3)) else "auto"
    linear = plan("solve_lu", mesh, backend="distributed", n=n,
                  batched_route=lu_route, budget_bytes=available,
                  cpu_absent_fallback=True)

    if with_slope:
        mask_host = (np.zeros((nz,), dtype=bool) if v_dT_mask is None
                     else np.asarray(v_dT_mask, dtype=bool))
        mask_dev = _put_replicated(mask_host, T_q)
        operands = (T_q, V_q0, slope_q, mask_dev)
    else:
        operands = (T_q, V_q0)
    abstract = jax.ShapeDtypeStruct((nz, n, n), T_q.dtype)
    key = ("batched_q", tuple(T_q.shape), str(T_q.dtype), str(V_q0.dtype), stack,
           linear.decision(abstract, abstract), with_slope, lu_route)
    if key not in _DYSON_CACHE:
        call = _dyson_close_q_program(mesh, linear, n, with_slope=with_slope,
                                      matmul_budget=int(available))
        executable = call.lower(*operands).compile()
        extra = (0 if lu_route == "batch_reshard"
                 else linear.external_lu_workspace(n, T_q.dtype, nrhs=n, cap=0))
        price = compiled_price(compiled=executable, extra=extra,
            ranks=int(mesh.size), face=True, source="BSE batched ring-lift close",
            contexts=False)
        _DYSON_CACHE[key] = call, executable, price
    call, executable, price = _DYSON_CACHE[key]
    outside_ctx = memory.Term() if lu_route == "batch_reshard" else provider_contexts(linear)
    total_price = price + memory.Price(outside=outside_ctx)
    memory.admit("BSE batched ring-lift close", [(linear.backend, total_price)], room)
    memory.book(memory.priced(total_price.bytes(), "compiled batched ring-lift close",
                              increment=True), stage="bse.ladder_close")
    return call.finish(operands, executable(*operands))


def _dyson_close_local_floor_bytes(mesh, n: int, dtype, *, slope_mode: str) -> int:
    """Zero-compile analytic lower bound on ``one_device`` ``dyson_close_tile`` bytes per rank."""
    from distrib_la import local_lu_workspace
    ranks = max(1, int(mesh.size))
    item = int(np.dtype(dtype).itemsize)
    face_b = (int(n) * int(n) * item) // ranks
    n_out = 1 if slope_mode == "none" else 2
    local_lu_ws = int(local_lu_workspace(mesh, int(n), dtype))
    return n_out * face_b + 2 * int(n) * int(n) * item + local_lu_ws


def dyson_close_tile(
    T: jax.Array,
    V_q0: jax.Array,
    *,
    dT_ds: Optional[jax.Array] = None,
    v_dT_ds: Optional[jax.Array] = None,
    room_bytes: int | None = None,
):
    """Close ``Wc = v T (I-T)^-1`` (and optional exact zero-extra-LU ``dWc/ds``) on the input face.

    Zero padded rows/columns of T and v give an identity pad in I-T and exactly
    zero Wc/dWc padding.  When ``dT_ds`` is provided, returns ``(Wc, dWc_ds)``
    with ``dWc/ds = (V + Wc) @ dT_ds @ (I + Y)`` (exact for all complex ``z``).
    When ``v_dT_ds = V @ dT_ds(0)`` is provided (the exact ``z = 0`` bilinear
    slope ``w_x X_0(0)^H Sigma_z X_0^(2)(0)``), returns ``(Wc, dWc_ds)`` via
    ``(I + Y^H) @ v_dT_ds @ (I + Y)`` (exact even on singular/padded ``V``).
    """
    from dataclasses import replace
    from common.collectives import single_device_mesh
    from common.gpu_utils import device_budget_bytes
    from distrib_la import (plan, room_or_exhausted,
                            resolve_backend, provider_contexts)
    from lxkit import memory
    from runtime.aot_memory import compiled_price

    if dT_ds is not None and v_dT_ds is not None:
        raise ValueError("dyson_close_tile: pass at most one of dT_ds or v_dT_ds")
    if T.ndim != 2 or T.shape[0] != T.shape[1] or V_q0.shape != T.shape:
        raise ValueError("ring-lift close requires equal square T and v")
    slope_arg = dT_ds if dT_ds is not None else v_dT_ds
    slope_mode = "dT" if dT_ds is not None else ("v_dT" if v_dT_ds is not None else "none")
    if slope_arg is not None and slope_arg.shape != T.shape:
        raise ValueError("ring-lift close slope must match T shape")
    mesh = getattr(T.sharding, "mesh", None)
    if mesh is None:
        mesh = single_device_mesh()
    face = NamedSharding(mesh, P("x", "y"))
    n = int(T.shape[0])
    budget = int(device_budget_bytes())
    room = int(room_bytes) if room_bytes is not None else memory.room(bucketed=False)
    available = room_or_exhausted(room, stage="BSE ring-lift close",
                                 priced_bytes=max(0, budget-room), available_bytes=budget)
    import inspect as _inspect
    _plan_params = _inspect.signature(plan).parameters
    _plan_accepts_nb = (
        "nb" in _plan_params
        or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _plan_params.values())
    )
    if _plan_accepts_nb:
        linear = plan("solve_lu", mesh, backend="distributed", n=n,
                      batched_route="auto", budget_bytes=available,
                      cpu_absent_fallback=True, nb=1)
    else:
        from distrib_la import mesh_platform as _mesh_platform
        _req_be = (
            resolve_backend("solve_lu", "distributed", mesh, n=n, room=available, nb=1)
            if str(_mesh_platform(mesh) or "").strip().upper() in ("CUDA", "ROCM")
            else "distributed"
        )
        linear = plan("solve_lu", mesh, backend=_req_be, n=n,
                      batched_route="auto", budget_bytes=available,
                      cpu_absent_fallback=True)
    operands = (T, V_q0) if slope_arg is None else (T, V_q0, slope_arg)
    abstract = jax.ShapeDtypeStruct((1, n, n), T.dtype)
    held = {}

    def build(linear, label=None):
        key = (tuple(T.shape), str(T.dtype), str(V_q0.dtype), face,
               linear.decision(abstract, abstract), slope_mode)
        if key not in _DYSON_CACHE:
            call = _dyson_close_program(mesh, linear, n, slope_mode=slope_mode)
            executable = call.lower(*operands).compile()
            extra = linear.external_lu_workspace(n, T.dtype, nrhs=n, cap=0)
            price = compiled_price(compiled=executable, extra=extra,
                ranks=int(mesh.size), face=linear.backend != "one_device", source="BSE ring-lift close",
                contexts=False)
            price = replace(price, whole=n if linear.backend == "one_device" else 0)
            _DYSON_CACHE[key] = call, executable, price
        call, executable, price = _DYSON_CACHE[key]
        price = price + memory.Price(outside=provider_contexts(linear))
        held[linear.backend if label is None else label] = call, executable, price
        return price

    if linear.backend == "one_device":
        def backup():
            backend = resolve_backend("solve_lu", "distributed", mesh, n=n, size_route=False)
            return build(plan("solve_lu", mesh, backend=backend, n=n, batched_route="auto"),
                         label="distributed face")
        if (
            int(mesh.size) > 1
            and _dyson_close_local_floor_bytes(mesh, n, T.dtype, slope_mode=slope_mode) > room
        ):
            routes = [("distributed face", backup())]
        else:
            price = build(linear)
            routes = ([("distributed face", backup())] if price.bytes() > room else
                      [(linear.backend, price), ("distributed face", backup)])
    else:
        price = build(linear)
        routes = [(linear.backend, price)]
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
    worst = float(gather_to_host(fn(wc)))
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
    # Zero-collective rank-local fast path when the single chunk covers the full n_pad width.
    if acc is None and int(c0) == 0 and int(W_tile.shape[1]) == int(n_pad):
        key_fast = ("full_mask", tile_sh, int(n_pad), tuple(W_tile.shape), str(W_tile.dtype))
        fn_fast = _ACCUMULATE_CACHE.get(key_fast)
        if fn_fast is None:
            def _mask_local(tile_loc, width):
                ry = jax.lax.axis_index("y")
                nu_loc = tile_loc.shape[1]
                cols = ry * nu_loc + jnp.arange(nu_loc, dtype=jnp.int32)
                t_c = tile_loc.astype(jnp.complex128)
                return jnp.where((cols < width)[None, :], t_c, jnp.zeros_like(t_c))

            _mapped_fast = jax.shard_map(
                _mask_local, mesh=mesh_xy,
                in_specs=(P("x", "y"), P()), out_specs=P("x", "y"), check_vma=False,
            )

            def _place_fast(tile_, width_):
                tile_ = jax.lax.with_sharding_constraint(tile_, tile_sh)
                return jax.lax.with_sharding_constraint(_mapped_fast(tile_, width_), tile_sh)

            fn_fast = jax.jit(_place_fast)
            _ACCUMULATE_CACHE[key_fast] = fn_fast
        return fn_fast(W_tile, jnp.int32(n_real))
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
