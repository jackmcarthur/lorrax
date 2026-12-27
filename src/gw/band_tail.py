"""Bands above ``number_bands`` in the screened interaction ("the tail").

chi0 is summed over the stored bands ``a <= P``.  The transitions into the other bands
start at the edge ``Delta = eps_P - eps_VBM`` (tens of eV), so they respond almost
statically.  They are added here without empty states, without a second ISDF fit and
without new poles in the W model.  Theory: docs/theory/band-tail.md.

1.  Closure moments ``M_kappa`` (kappa = 0..3) of ALL transitions between the Coulomb
    potentials of the interpolation vectors (:mod:`gw.band_tail_moments`,
    :mod:`gw.band_tail_fields`), minus the stored bands
    (:func:`gw._bank_moments.stored_band_moments`).
2.  Four moments give the static response of the tail ``K_t(0)`` and its value on the
    imaginary axis (:mod:`solvers.moment_tail`, :mod:`gw.band_tail_algebra`).
3.  The static part goes into the Coulomb matrix the W model is built with,
    ``V~ = h [1 + K_t(0)]^-1 h^+`` with ``V = h h^+``.  Nothing else in that stage changes.
4.  What is left, ``W - V - (W_A - V~)``, decays on the scale of the edge.  One Dyson
    inverse at each of two imaginary frequencies fixes it as three poles at universal
    energies with matrix residues.  They are Hermitian, not positive, and enter Sigma_c
    as a :class:`gw.mpa.sigma_pole_source.SharedPoleSource` in a second, short sweep.

Both stages go through the q points in groups (:func:`gw.band_tail_algebra.group_width`):
many small q at a time as whole matrices, one per device, or one large q split over the
mesh.  Between the stages everything is in host memory.  Where ``q = -q`` all matrices are
real, a quarter of the work: that is every matrix of a supercell at Gamma.

Scope: one-shot scalar charge RPA with ``compute_mode = tangential``, time-reversal
symmetry, a nonmagnetic semilocal DFT start.  Everything else refuses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
import dataclasses
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import collectives, timing
from common.gpu_utils import record_host_hold
from common.log import get_logger
from common.units import RYD_TO_EV
from solvers.moment_tail import COMMON_POLES

from . import band_tail_algebra as algebra, band_tail_fields as btf
from .band_tail_crystal import Crystal, build_crystal, read_levels

log = get_logger(__name__)

_FACE = P(None, "x", "y")
_BY_MU = P(None, ("x", "y"), None)
#: Fields whose part odd under ``q = -q`` is smaller than this are treated as real.
_REAL_TOL = 1.0e-6


def band_tail_enabled(config) -> bool:
    """Whether the deck asks for the tail (``w_band_tail = true``)."""
    return bool(getattr(getattr(config, "screening", None), "w_band_tail", False))


def internal_electrons_enabled(config) -> bool:
    """Whether the band sum of G is closed as well (``sigma_band_tail = true``)."""
    return bool(getattr(getattr(config, "sigma", None), "band_tail", False))


def validate_band_tail(meta, sym) -> None:
    """Refuse a WFN the closure is not derived for.

    What the deck alone decides is refused when it is read
    (:func:`gw.gw_config.refuse_unsupported_band_tail`).
    """
    def refuse(got, want, why):
        raise ValueError(f"GATE w_band_tail_scope: got: {got}; want: {want}; why: {why}; "
                         "fix: set w_band_tail = false.")
    if not bool(sym.trs_allowed):
        refuse("a crystal without time-reversal symmetry", "time reversal",
               "the closure tables average k and -k")
    if int(getattr(meta, "nspin", 1)) != 1:
        refuse(f"nspin = {meta.nspin}", "one spin channel",
               "the occupied tables are built for one")


# ---------------------------------------------------------------------------
# What is kept between the stages
# ---------------------------------------------------------------------------

@dataclass
class _Group:
    """Some consecutive q and what the second stage needs of them, in host memory."""

    rows: range
    real: bool = False                  # its matrices are real
    #: ``h``, ``h_inv``, ``weak`` = C = [1 + K_t(0)]^-1, ``change`` = K_t(i nu_s) - K_t(0) for
    #: s = 1, 2, and the ``trials`` of the internal electrons.
    held: dict = field(default_factory=dict)
    fields: list = field(default_factory=list)     # (rows of F, paired) per q

    @property
    def span(self) -> tuple:
        return self.rows.start, self.rows.stop


@dataclass
class BandTail:
    """The tail of one run, between the screening stage and Sigma_c."""

    edge_ry: float
    wedge: object                       # the container of V without values
    v_screen: object = None             # V~ in that container (a store while it is built)
    groups: list = field(default_factory=list)
    residues: object = None             # host store (3 nq, mu, mu) Ry: W ~ 2 B g / (z^2 - g^2)
    crystal: Crystal | None = None      # kept, with ``potentials``, for the internal electrons
    potentials: object = None
    electrons: object = None            # their Sigma_c (band_tail_electrons.ElectronTail)
    n_external: int = 0
    receipt: dict = field(default_factory=lambda: dict(seconds={}))

    @property
    def poles_ry(self) -> np.ndarray:
        return self.edge_ry * np.asarray(COMMON_POLES)

    def release_work(self) -> None:
        self.groups, self.crystal, self.potentials = [], None, None
        record_host_hold("band tail", 0.0)


class Laps:
    """Wall time by name, summed over the groups."""

    def __init__(self, walls: dict):
        self.walls, self.last = walls, time.monotonic()

    def __call__(self, name: str, *arrays) -> None:
        jax.block_until_ready(arrays)
        now = time.monotonic()
        self.walls[name] = self.walls.get(name, 0.0) + now - self.last
        self.last = now


def _to_host(tree):
    return jax.tree.map(collectives.spill_to_host, tree)


def _is_spill(x) -> bool:
    return isinstance(x, collectives.HostSpill)


def _to_device(tree):
    return jax.tree.map(partial(collectives.restore_from_host, consume=True), tree,
                        is_leaf=_is_spill)


def matrix_store(n_rows: int, n: int, mesh_xy, *, waits: bool):
    """An empty stack ``(n_rows, n, n)`` of complex faces.

    In host memory if it ``waits`` for another stage or is larger than a few tiles.
    """
    from common.q_store import allocate_q_store
    from runtime.tiles import static_cap_bytes
    host = waits or 16 * n_rows * n * n > int(mesh_xy.size) * static_cap_bytes(0.06)
    return allocate_q_store((n_rows, n, n), np.complex128, NamedSharding(mesh_xy, _FACE),
                            tier="host" if host else "device", tag="band_tail")


# ---------------------------------------------------------------------------
# The potentials of the interpolation vectors
# ---------------------------------------------------------------------------

def _zeta_reader(zeta_source, meta, mesh_xy):
    """``read(iq) -> zeta (1, mu_packed, n_G)`` at ``P(None, ('x','y'), None)``, and its G lists."""
    if hasattr(zeta_source, "materialize_1q_zeta"):
        return (zeta_source.materialize_1q_zeta, np.asarray(zeta_source.gvec_components),
                np.asarray(zeta_source.ngk_per_q), lambda: None)
    from file_io.isdf_header import off_box_lattice
    from file_io.restart_bundle import open_zeta
    loader = open_zeta(str(zeta_source), mesh=mesh_xy,
                       centroid_lattice=off_box_lattice(meta.mu_basis.lattice, meta.fft_grid))
    loader.__enter__()

    def read(iq):
        z = loader.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                    mu_count=int(meta.mu_basis.n_canonical))
        # A collective read must not wait for a collective of the device queue.
        return jax.block_until_ready(meta.mu_basis.pack_axis(z, 1, spec=_BY_MU, consume=True))
    return (read, np.asarray(loader.gvec_components), np.asarray(loader.ngk_per_q),
            lambda: loader.__exit__(None, None, None))


def _wedge_q(op, meta) -> np.ndarray:
    """Crystal q of V's rows, in the convention of the zeta sphere."""
    if op.is_whole_zone():
        kg = np.asarray(meta.kgrid, int)
        q = np.stack(np.unravel_index(np.arange(int(op.values.shape[0])), kg), -1) / kg
        return np.where(q > 0.5 + 1e-9, q - 1.0, q)
    return np.asarray(op.q_irr_frac, dtype=np.float64)


class Potentials:
    """``F_nu = v sum_mu zeta_mu (h^-1)^+_(mu nu)`` for the rows of V, against the tables.

    ``zeta`` is read once per q; the fields are then passed around as rows split over all
    ranks, ``(1, nu, n_G)``.
    """

    def __init__(self, crystal: Crystal, op, wfn, meta, config, *, zeta_source, mesh_xy):
        from common.fft_helpers import SphereBoxPlan
        from runtime.tiles import static_cap_bytes, tile_units
        from vcoul import CoulombGeometry
        from .compute_vcoul import compute_v_q_per_G
        from .v_q_g_flat import v_head_fn_in_V
        self.crystal, self.mesh, self.n_q = crystal, mesh_xy, int(op.values.shape[0])
        self._read, g_all, ngk, self.close = _zeta_reader(zeta_source, meta, mesh_xy)
        if int(g_all.shape[0]) != self.n_q:
            raise ValueError(
                f"GATE w_band_tail_zeta_rows: got: {g_all.shape[0]} zeta rows for {self.n_q} rows "
                "of V; want: one per q; why: fields and Coulomb matrix must share q; fix: rebuild "
                "zeta.")
        self.q = _wedge_q(op, meta)
        geometry = CoulombGeometry.from_wfn(wfn)
        self._cart = np.asarray(geometry.bvec, float)
        bare = config.head.bare_coulomb_cutoff
        v = np.asarray(compute_v_q_per_G(
            self.q, g_all, bvec=geometry.bvec, cell_volume=float(meta.cell_volume),
            sys_dim=int(meta.sys_dim),
            vcoul_cutoff_ry=float(wfn.ecutwfc if bare is None else bare),
            bdot=np.asarray(wfn.bdot, float) if int(meta.sys_dim) == 0 else None,
            fft_grid=np.asarray(meta.fft_grid, np.int32),
            v_head_fn=v_head_fn_in_V(
                mc_average_vcoul_body=bool(getattr(config.head, "mc_average_vcoul_body", False)),
                sys_dim=int(meta.sys_dim), kgrid=tuple(int(n) for n in meta.kgrid),
                bvec=geometry.bvec, cell_volume=float(meta.cell_volume))), dtype=np.float64)
        n_g = int(g_all.shape[-1])
        self.live = np.arange(n_g)[None] < ngk[:, None]
        self.v = np.where(self.live, v, 0.0)
        self.g = np.where(self.live[:, None, :], g_all, 0)
        self.plan = SphereBoxPlan.from_gvecs(self.g[:, 0], self.g[:, 1], self.g[:, 2],
                                             crystal.grid, mask=self.live)
        self._position = (None if crystal.atoms is None
                          else np.asarray(crystal.atoms.position.addressable_data(0)))
        # One tile holds the transforms of ``block`` complex fields (15 + 5 weighted fields,
        # 12 products per orbital set), another the ``rows`` right factors of one product.  Every
        # block reads the tables and the atoms' bases once, more than a GiB in large cells.
        n_sets, ranks_y = len(crystal.sets), int(mesh_xy.shape["y"])
        cap = static_cap_bytes(0.06)
        self.block = tile_units(16.0 * (20 + 24 * n_sets) * int(np.prod(crystal.grid)), 16,
                                cap_bytes=cap)
        self.rows = tile_units(16.0 * 4 * n_sets * (ranks_y + 1) * n_g, 256)

    def fixed(self, iq: int) -> bool:
        """Whether ``q = -q`` up to a reciprocal lattice vector."""
        return bool(np.abs(2.0 * self.q[iq] - np.rint(2.0 * self.q[iq])).max() < 1.0e-9)

    def _everywhere(self, tree):
        put = partial(collectives.device_put_process_local,
                      sharding=NamedSharding(self.mesh, P()))
        return jax.tree.map(put, tree)

    def waves(self, iq: int) -> tuple:
        """``(Waves, whether two fields may share a transform)``."""
        waves, paired = btf.make_waves(self.q[iq], self.g[iq].T, self.live[iq], cart=self._cart,
                                       plan=self.plan, position=self._position)
        return self._everywhere(waves), paired

    def make(self, iq: int, h_inv):
        """``(F, waves, paired)`` of one q; ``h_inv`` ``(1, nu, mu)``."""
        waves, paired = self.waves(iq)
        zeta = self._read(iq)
        f = btf.field_program(self.mesh)(zeta, h_inv, self._everywhere(self.v[iq]))
        zeta.delete()
        if paired:
            paired = float(btf.oddness_program(self.mesh)(f, waves.partner)) < _REAL_TOL
        return f, waves, paired

    def closure(self, f, waves, paired: bool):
        """Closure moments of every orbital set, ``(set kappa, nu, mu)``, real where paired."""
        c, many = self.crystal, 2 if paired else 1
        per = max(1, self.rows // (many * self.block))
        return btf.moment_program(
            self.mesh, self.plan, self.block, per, paired, len(c.sets), c.atoms is not None)(
                f, waves, tuple(c.sets), c.atoms)

    def empty_pull(self):
        atoms = self.crystal.atoms
        shape = None if atoms is None else (atoms.basis.shape[0], atoms.basis.shape[2])
        return btf.empty_pull_program(self.mesh, int(np.prod(self.crystal.grid)), shape)()

    def pull(self, acc, iq: int, f, s, paired: bool):
        """Add ``sum_kappa Tr[S_kappa M_kappa]`` of one q; ``s`` ``(4, nu, mu)``."""
        return btf.pull_program(self.mesh, self.plan, self.block, paired,
                                self.crystal.atoms is not None)(
            acc, f, s, self.waves(iq)[0], self.crystal.atoms)


# ---------------------------------------------------------------------------
# The two stages around the W model
# ---------------------------------------------------------------------------

def _project_symmetry(x, op, span, meta, sym):
    """Real (time-reversal even) matrices at q = -q, as V itself is stored."""
    from .v_q_g_flat import q_wedge
    if op.is_whole_zone():
        return x
    _, policy = q_wedge(sym=sym, centroid_indices=meta.mu_basis.canonical_indices, meta=meta,
                        context="band_tail")
    out, _ = policy.project_fixed_q(x, np.asarray(op.full_rows)[slice(*span)], measure=False)
    return out


def _stored_moments(wfns, meta, config, levels, qids, mesh_xy) -> list:
    """Host stores of ``stored_band_moments``: kappa = 0..3 of every orbital set in turn."""
    from common.q_store import wrap_q_store
    from ._bank_moments import stored_band_moments
    from .response_bank import _bank_execution
    receipt = dict(seconds={}, memory=[], compiled=[])
    sets = [{}] + ([] if levels.window is None
                   else [dict(left=levels.window, n_final=levels.n_internal)])
    out = []
    for kw in sets:
        moments = stored_band_moments(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(int(q) for q in qids),
            execute=_bank_execution(meta, mesh_xy, receipt, config), **kw)
        out += [wrap_q_store(collectives.spill_to_q_host(x)) for x in moments]
    return out


def _check_trial(resolvent, zeroth, lowest: float, mesh_xy) -> tuple:
    """Refuse trial functions that no positive measure could give.

    For a positive measure on ``x >= x_0`` every diagonal element of its resolvent sum
    ``A = M_0 T_0 + M_1 T_1`` at shift ``w`` lies between 0 and ``M_0 / (x_0 + w)``;
    ``lowest = x_0 + w``.  Returns the extreme ratios to that bound.
    """
    a, m0 = algebra.diagonal(resolvent, mesh_xy), algebra.diagonal(zeroth, mesh_xy)
    ratio = np.where(m0 > 1.0e-8 * m0.max(), a * lowest / np.where(m0 > 0, m0, 1.0), 0.5)
    lo, hi = float(ratio.min()), float(ratio.max())
    if not (lo >= -0.05 and hi <= 1.05):
        raise ValueError(
            f"GATE sigma_band_tail_trial: got: averaged moments whose resolvent is {lo:.2f} to "
            f"{hi:.2f} of its bound; want: 0 to 1; why: the omitted bands of the external window "
            "are a small difference that is lost in the error of the subtraction, and Sigma_c of "
            "single states would be arbitrary; fix: raise number_bands or the centroid count, or "
            "set sigma_band_tail = false.")
    return round(lo, 4), round(hi, 4)


def _refuse_unsound(mesh_xy, *trees) -> None:
    """``GATE w_band_tail_moments``: every matrix the algebra returned must be finite."""
    if not algebra.all_finite(jax.tree.leaves(trees), mesh_xy):
        raise ValueError(
            "GATE w_band_tail_moments: got: moments of the omitted bands that no positive measure "
            "has; want: positive ones; why: closure minus stored bands is lost in the error of the "
            "subtraction; fix: raise number_bands or the centroid count, or set w_band_tail = "
            "false.")


def _first_stage(rows, tail: BandTail, fields: Potentials, coulomb, stored, levels, meta, sym, lap,
                 *, whole: bool) -> _Group:
    """Frame, closure moments and static response of one group; ``V~`` goes to the store."""
    from common.q_store import slice_q_span
    mesh, line = fields.mesh, tail.n_external > 0
    group, parts = _Group(rows), []
    fit = partial(algebra.in_field, mesh=mesh)
    v = coulomb.get_device(*group.span, mesh_xy=mesh)
    real = all(fields.fixed(iq) for iq in rows) and algebra.is_real(v, mesh, _REAL_TOL)
    out = algebra.run_stage(algebra.frame_stage, mesh, [fit(v, real=real)], whole=whole)
    h, h_inv = out["h"], out["h_inv"]
    lap("Coulomb frame", h, h_inv)
    for i, iq in enumerate(rows):
        f, waves, paired = fields.make(iq, slice_q_span(h_inv, i, 1, mesh))
        lap("fields", f)
        parts.append(fields.closure(f, waves, paired))
        lap("closure moments", parts[-1])
        real = real and paired
        if line:
            group.fields.append((collectives.spill_to_host(f), paired))
        else:
            f.delete()
    group.real = real
    h, h_inv = fit(h, real=real), fit(h_inv, real=real)
    operands = [*algebra.by_moment(parts, mesh, real=real),
                *(fit(x.get_device(*group.span), real=real) for x in stored), h]
    del parts, v
    first = levels.first_ry / tail.edge_ry
    out = algebra.run_stage(
        algebra.static_stage, mesh, operands, whole=whole, n_sets=len(levels.sets),
        g_s=2.0 / max(1, int(meta.nspinor_wfnfile)), edge=tail.edge_ry, first=first)
    del operands
    _refuse_unsound(mesh, out["weak"], out["change"])
    receipt = tail.receipt
    receipt["weakest"] = min(receipt.get("weakest", np.inf),
                             float(algebra.diagonal(out["weak"], mesh).min()))
    if line:
        lo, hi = _check_trial(*out["check"], first + COMMON_POLES[0], mesh)
        old = receipt.get("trial_range", (lo, hi))
        receipt["trial_range"] = (min(lo, old[0]), max(hi, old[1]))
    v = fit(out["v_screen"], real=False)
    if not real:
        v = _project_symmetry(v, tail.wedge, group.span, meta, sym)
    lap("static response", v, out)
    tail.v_screen.put_device(rows.start, v)
    group.held = _to_host(dict(h=h, h_inv=h_inv, weak=out["weak"], change=out["change"],
                               trials=out["trials"]))
    lap("to the host")
    return group


def build_band_tail(wfns, wfn, meta, config, *, sym, V_q, zeta_source, mesh_xy) -> BandTail:
    """Stage 1, before the W model: moments, static response, ``V~``."""
    from symmetry_maps import QirrOperator
    from .v_source import VSource

    if zeta_source is None:
        raise ValueError(
            "GATE w_band_tail_zeta: got: no interpolation vectors in G space; want: the live zeta "
            "or zeta_q.h5; why: the moments are integrals over their potentials; fix: do not "
            "restart without the zeta file, or set write_zeta_file = true.")
    started = time.monotonic()
    op, qids = QirrOperator.of(V_q), np.asarray(sym.q_irr_full_idx, np.int64)
    n_q, n = int(op.values.shape[0]), int(meta.mu_basis.n_packed)
    if n_q != qids.size:
        raise ValueError(
            f"GATE w_band_tail_wedge: got: V on {n_q} q rows, screening on {qids.size}; "
            "want: the same irreducible rows; why: the tail is built once per row of V; fix: use "
            "an orbit-closed centroid set.")
    line = internal_electrons_enabled(config)
    levels = read_levels(wfns, meta, n_external=int(wfns.slices.nb_sigma) if line else 0)
    tail = BandTail(edge_ry=levels.edge_ry, wedge=op,
                    v_screen=matrix_store(n_q, n, mesh_xy, waits=False),
                    n_external=int(wfns.slices.nb_sigma) if line else 0)
    receipt = tail.receipt
    lap = Laps(receipt["seconds"])
    with timing.section("band_tail.orbitals", announce=True, label="band tail: orbital tables"):
        crystal = build_crystal(wfn, meta, config, levels, mesh_xy=mesh_xy, receipt=receipt)
        lap("orbital tables")
    meta.tangential_capacity.live_stages = ()
    with timing.section("band_tail.stored", announce=True, label="band tail: stored bands"):
        stored = _stored_moments(wfns, meta, config, levels, qids, mesh_xy)
        lap("stored bands")
    with timing.section("band_tail.closure", announce=True, label="band tail: static response"):
        fields = Potentials(crystal, op, wfn, meta, config, zeta_source=zeta_source,
                            mesh_xy=mesh_xy)
        coulomb = VSource.of(V_q, mesh_xy=mesh_xy).store
        width = algebra.group_width(n_q, n, mesh_xy)
        tail.groups = [_first_stage(
            range(q0, min(q0 + width, n_q)), tail, fields, coulomb, stored, levels, meta, sym, lap,
            whole=width > 1) for q0 in range(0, n_q, width)]
        fields.close()
        for x in stored:
            x.release()
        store, tail.v_screen = tail.v_screen, op.with_values(
            tail.v_screen.materialize_device(consume=True))
        store.release()
        parked = crystal.to_host() + sum(
            buffer.nbytes for g in tail.groups for spill in jax.tree.leaves(
                (g.held, [f for f, _ in g.fields]), is_leaf=_is_spill)
            for _, buffer in spill.shards)
        record_host_hold("band tail", parked)
        lap("to the host", tail.v_screen.values)
    if line:
        tail.crystal, tail.potentials = crystal, fields
    receipt.update(edge_ev=tail.edge_ry * RYD_TO_EV, n_stored=levels.n_stored, n_mu=n, n_q=n_q,
                   q_per_group=width, real_groups=sum(g.real for g in tail.groups))
    receipt["seconds"]["total before W"] = time.monotonic() - started
    log.info(
        f"  W above band {levels.n_stored}: edge {receipt['edge_ev']:.1f} eV; Coulomb matrix "
        f"weakened to >= {receipt['weakest']:.3f}; (H - e) psi beyond the cutoff "
        f"{receipt['orbital_remainder_ry']:.2f} Ry; {receipt['seconds']['total before W']:.1f} s")
    return tail


def finish_band_tail(tail: BandTail, handle, wfns, meta, config, *, sym, mesh_xy) -> None:
    """Stage 2, after the W model: two Dyson inverses fix the residues of the common poles.

    With internal electrons the same data give ``Sigma_c`` from the bands above
    ``number_bands`` in the sum over G (:mod:`gw.band_tail_electrons`).
    """
    from file_io.tangential_store import (
        open_tangential_model, read_tangential_matrix, validate_tangential_model)
    del config
    lap = Laps(tail.receipt["seconds"])
    n_q, n = int(tail.wedge.values.shape[0]), int(meta.mu_basis.n_packed)
    n_poles, line = len(COMMON_POLES), tail.crystal is not None
    residues = matrix_store(n_poles * n_q, n, mesh_xy, waits=True)
    low = matrix_store(4 * n_q, n, mesh_xy, waits=False) if line else None
    acc, weights = None, tail.wedge.star_sizes()
    if line:
        tail.crystal.to_device(mesh_xy)
        acc = tail.potentials.empty_pull()
    header = validate_tangential_model(
        handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
        capacity=meta.tangential_capacity)
    with timing.section("band_tail.common_poles", announce=True, label="band tail: common poles"):
        while tail.groups:
            group = tail.groups.pop(0)
            q0 = group.rows.start
            held = _to_device(group.held)
            with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
                b, poles2, _ = read_tangential_matrix(io, group.span, meta=meta, header=header)
                jax.block_until_ready((b, poles2))
            if group.real:
                b, poles2 = algebra.real_columns(b, poles2, mesh_xy)
            lap("read the W model", held, b)
            operands = [held["h"], held["h_inv"], held["weak"], *held["change"], b,
                        *(t for pair in held["trials"] for t in pair)]
            out = algebra.run_stage(algebra.pole_stage, mesh_xy, operands, poles2,
                                    whole=tail.receipt["q_per_group"] > 1, edge=tail.edge_ry)
            del operands, held, b
            _refuse_unsound(mesh_xy, out)
            lap("common poles", out)
            for store, stack in ((residues, out["residues"]), (low, out["low"])):
                for k, x in enumerate(stack):
                    x = algebra.in_field(x, mesh_xy, real=False)
                    if not group.real:
                        x = _project_symmetry(x, tail.wedge, group.span, meta, sym)
                    store.put_device(k * n_q + q0, x)
            lap("to the host")
            for i, (iq, (f, paired)) in enumerate(zip(group.rows, group.fields)):
                s = _weighted_program(mesh_xy, paired)(
                    out["pull"], np.int32(i), np.float64(weights[iq]))
                acc = tail.potentials.pull(
                    acc, iq, collectives.restore_from_host(f, consume=True), s, paired)
            lap("electron closure", acc)
            del out
    tail.residues = residues
    if line:
        from .band_tail_electrons import internal_electron_sigma
        tail.electrons = internal_electron_sigma(tail, acc, low, wfns, meta, mesh_xy, sym=sym,
                                                 lap=lap)
        low.release()
    tail.release_work()


@lru_cache(maxsize=4)
def _weighted_program(mesh_xy, real: bool):
    """One q of the four pull matrices, times the size of its star: ``(4, nu, mu)``."""
    def pick(parts, i, w):
        x = w * jnp.stack([jax.lax.dynamic_index_in_dim(p, i, keepdims=False) for p in parts])
        return jnp.real(x) if real else x + 0j
    return jax.jit(pick, out_shardings=NamedSharding(mesh_xy, _FACE))


@lru_cache(maxsize=4)
def _by_pole_program(mesh_xy, n_poles: int):
    return jax.jit(lambda a: a.reshape(n_poles, -1, *a.shape[1:]), donate_argnums=0,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def add_band_tail_sigma(body, tail: BandTail, wfns, meta, mesh_xy, *, config, options: dict,
                        efermi_ry: float):
    """``Sigma_c`` of the common poles, evaluated and laid out exactly like ``body``.

    With internal electrons their band-diagonal term is added too.
    """
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .mpa.sigma_pole_source import SharedPoleSource
    if tail.residues is None:
        raise ValueError("band tail: finish_band_tail was not run before Sigma_c")
    lap = Laps(tail.receipt["seconds"])
    diagrams = config.screening.diagrams
    basis = meta.mu_basis
    stacked = tail.residues.materialize_device(consume=True)
    tail.residues.release()
    source = SharedPoleSource(
        tail.poles_ry, _by_pole_program(mesh_xy, len(COMMON_POLES))(stacked),
        n_mu_logical=int(meta.n_rmu), mesh_xy=mesh_xy, consume=True,
        provenance=dict(pole_model="band_tail_common_poles",
                        screening_diagrams=str(getattr(diagrams, "value", diagrams))),
        q_wedge=None if tail.wedge.is_whole_zone() else tail.wedge,
        already_packed=True, active_mask=basis.active_mask)
    with timing.section("band_tail.sigma", announce=True, label="band tail: Sigma_c"):
        extra = compute_sigma_c_mpa_omega_grid(
            wfns, source, meta, mesh_xy, sigma_w_model="mpa", odd_reference=False,
            **dict(options, fixed_quadrature_session=None))
        total = body.sigma_c_kij + extra.sigma_c_kij
        if tail.electrons is not None:
            total = total.with_head(tail.electrons.relative_to(efermi_ry))
        lap("Sigma_c", jax.tree.leaves(
            getattr(total, "matrices", None) or getattr(total, "pair", total)))
    r = tail.receipt
    log.info("  band tail: " + ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                                         for k, v in r.items() if k != "seconds"))
    log.info("  band tail seconds: " + ", ".join(
        f"{k.strip()} {v:.1f}" for k, v in r["seconds"].items()))
    return dataclasses.replace(body, sigma_c_kij=total)
