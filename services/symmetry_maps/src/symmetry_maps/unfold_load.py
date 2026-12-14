"""The typed spin-centroid unfold as load tables, for a consumer that fuses it into its own load.

:func:`maps.unfold_spin_centroid_operator` (axis-local, pair-transpose arm)
transports a raw-parent operator ``G`` (and, on antiunitary rows, its
transposed partner ``Gt``) to the full zone and then rotates the spin.  On
rank (x, y), with merged local endpoints ``i = mu*ns + s`` (X shard) and
``j = nu*ns + s'`` (Y shard), that transport is exactly::

    V_k[i, j] = (mph[k, i] * S_k[row[k], lsrc[k, i], rsrc[k, j]]) * nph[k, j]
                S_k = Gt if trs[k] else G;  a source of -1 is an exact zero
    O_k[mu, a, nu, b] = sum_d (sum_c U_k[a, c] V_k[mu c, nu d]) conj(U_k[b, d])

:func:`unfold_load_tables` returns those tables, so a kernel that reads the
parents can do the unfold on its load (the nvidia-mathdx k-leading
convolution, ``ffi.fft.make_kconv_klead_unfold``) instead of a gather pass, a
spin pass and a transpose.

An interaction (W, V, a pole field) on the q wedge uses the same tables
(``trs_rule="conj"``, :func:`maps.unfold_isdf_operator`'s Hermitian arm):
``V_k = conj(mph * S[...] * nph)`` on an antiunitary row, with no partner
tile, and the endpoint actions are 1 (scalar) or the Lorentz rotation of a
current block, left and right widths apart (``right_spin_action_full``).
``ffi.fft.make_kfft_klead_unfold`` (mathdx mode 9) reads them.  The phases come out of the same expressions as the
unfold's own (constants folded the same way) and
``tests/test_kconv_klead_unfold.py`` holds the two equal bit for bit, so there
is still one definition of the typed action: ``maps.py``.
"""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from symmetry_maps.maps import certify_endpoint_locality

__all__ = ["QirrOperator", "DeviceLoadTables", "DEVICE_LOAD_SPECS", "device_load_tables",
           "clear_device_load_cache",
           "UnfoldLoadTables", "unfold_load_tables", "local_unfold_load_tables", "umklapp_phase",
           "apply_unfold_load_tables_local"]


class UnfoldLoadTables(NamedTuple):
    """Host tables of the typed unfold (module docstring), global over both endpoints.

    Host arrays on purpose: a jitted consumer bakes them as constants and
    slices this rank's part inside its ``shard_map``
    (:func:`local_unfold_load_tables`), the way the unfold kernel itself
    carries its tables; a closed-over multi-process device array is refused
    by JAX.
    """
    row: np.ndarray     # (nk,) int32: the parent row of each full k
    trs: np.ndarray     # (nk,) int32: 1 on an antiunitary row (read Gt)
    lsrc: np.ndarray    # (nk, n_left*ns) int32: X-shard-local merged source, -1 = zero
    rsrc: np.ndarray    # (nk, n_right*ns) int32: Y-shard-local merged source
    mph: np.ndarray     # (nk, n_left*ns) c128: left umklapp phase, TRS rule applied
    nph: np.ndarray     # (nk, n_right*ns) c128: right umklapp phase, TRS rule applied
    spin: np.ndarray    # (nk, ns, ns) c128: U_k
    n_parent: int       # parent rows the G tiles must carry (row < n_parent)
    mesh_shape: tuple   # (Px, Py) the local sources were cut for
    conj_trs: int = 0   # 1: an antiunitary row conjugates the product (no partner tile)
    spin_r: np.ndarray | None = None   # (nk, nr, nr) c128 right action; None = spin


def _merged(perm, wraps, ns):
    """(mu) source maps and wraps to the merged (mu*ns + s) endpoint, as the unfold merges them."""
    slot = np.arange(ns, dtype=np.int32)
    perm_ms = (perm[:, :, None] * ns + slot[None, None, :]).reshape(perm.shape[0], -1)
    perm_ms[np.all(perm == -1, axis=1)] = -1
    return perm_ms, np.repeat(wraps, ns, axis=1)


def unfold_load_tables(*, irr_idx, sym_idx, sym_perm, L_table, k_irr_frac, spin_action_full,
                       n_sym_spatial, mesh_xy, logical_centroid_extent=None,
                       right_sym_perm=None, right_L_table=None, trs_rule="pair_transpose",
                       right_spin_action_full=None,
                       right_logical_centroid_extent=None) -> UnfoldLoadTables:
    """The load tables of :func:`maps.unfold_spin_centroid_operator` with ``axis_local=True``.

    Same arguments as that function, minus the operators.  Refuses a source
    map that crosses an X (left) or Y (right) shard: the fused load reads
    only this rank's parent tile, as the axis-local unfold does.
    ``trs_rule="conj"`` gives :func:`maps.unfold_isdf_operator`'s Hermitian
    arm (an interaction on the q wedge; ``k_irr_frac`` is then the wedge's
    q), and ``right_spin_action_full`` a right endpoint action of its own
    width (a Lorentz block's).
    """
    if trs_rule not in ("pair_transpose", "conj"):
        raise ValueError(f"unfold_load_tables: trs_rule must be pair_transpose|conj, got {trs_rule!r}")
    spin = np.asarray(spin_action_full, dtype=np.complex128)
    spin_r = (None if right_spin_action_full is None
              else np.asarray(right_spin_action_full, dtype=np.complex128))
    nk, ns = int(spin.shape[0]), int(spin.shape[-1])
    ns_r = ns if spin_r is None else int(spin_r.shape[-1])
    if spin_r is not None and spin_r.shape != (nk, ns_r, ns_r):
        raise ValueError(f"unfold_load_tables: right_spin_action_full must be ({nk}, n, n); "
                         f"got {spin_r.shape}")
    irr = np.asarray(irr_idx, dtype=np.int32)
    sym = np.asarray(sym_idx, dtype=np.int32)
    n_parent = int(np.asarray(k_irr_frac).shape[0])
    if irr.shape != (nk,) or sym.shape != (nk,) or np.any(irr < 0) or np.any(irr >= n_parent):
        raise ValueError(
            f"unfold_load_tables: irr_idx/sym_idx must be ({nk},) with parent rows in "
            f"[0, {n_parent}); got {irr.shape}/{sym.shape}, rows {irr.min(initial=0)}.."
            f"{irr.max(initial=0)}")
    trs = sym >= int(n_sym_spatial)
    perm_l, wraps_l = _merged(np.asarray(sym_perm, np.int32), np.asarray(L_table), ns)
    if right_sym_perm is None:
        perm_r, wraps_r = ((perm_l, wraps_l) if ns_r == ns else
                           _merged(np.asarray(sym_perm, np.int32), np.asarray(L_table), ns_r))
    else:
        perm_r, wraps_r = _merged(np.asarray(right_sym_perm, np.int32), np.asarray(right_L_table), ns_r)
    n_left, n_right = int(perm_l.shape[1]), int(perm_r.shape[1])
    logical_l = n_left if logical_centroid_extent is None else int(logical_centroid_extent) * ns
    if right_logical_centroid_extent is not None:
        logical_r = int(right_logical_centroid_extent) * ns_r
    elif right_sym_perm is None and logical_centroid_extent is not None:
        logical_r = int(logical_centroid_extent) * ns_r
    else:
        logical_r = n_right

    def local(perm, axis, logical):
        used = perm[sym]
        if np.any(used[:, :logical] >= logical) or np.any(used[:, logical:] < logical):
            raise ValueError(
                f"unfold_load_tables: the {'left' if axis == 'x' else 'right'} source maps do "
                f"not preserve the logical/padded split at {logical}/{perm.shape[1]} "
                "(unfold_isdf_operator refuses the same tables)")
        cert = certify_endpoint_locality(used, mesh=mesh_xy, mesh_axis=axis)
        if not cert["is_local"]:
            raise ValueError(
                f"unfold_load_tables: the {'left' if axis == 'x' else 'right'} source map "
                f"crosses a {axis} shard ({cert['crossing_count']} rows); the fused load "
                "reads only this rank's parent tile, like the axis-local unfold")
        src = cert["local_perm"].astype(np.int32)
        valid = np.arange(perm.shape[1]) < logical
        return np.where(valid[None, :], src, -1).astype(np.int32)

    lsrc = local(perm_l, "x", logical_l)
    rsrc = local(perm_r, "y", logical_r)

    # The umklapp phases, spelled as the unfold kernel spells them
    # (maps._get_unfold_isdf_operator_jit._kernel and
    # _apply_unfold_phase_and_trs_local), from the same host constants.
    q_per = np.asarray(k_irr_frac, dtype=np.float64)[irr]
    L_l = np.asarray(wraps_l, dtype=np.float64)[sym]
    L_r = np.asarray(wraps_r, dtype=np.float64)[sym]

    conj_arm = trs_rule == "conj"
    pl, pr = umklapp_phase(q_per, L_l), umklapp_phase(q_per, L_r)
    if conj_arm:   # the whole product is conjugated on an antiunitary row
        mph, nph = pl, np.conj(pr)
    else:
        mph = np.where(trs[:, None], np.conj(pl), pl)
        nph = np.where(trs[:, None], pr, np.conj(pr))
    return UnfoldLoadTables(row=irr, trs=trs.astype(np.int32), lsrc=lsrc, rsrc=rsrc,
                            mph=mph, nph=nph, spin=spin, n_parent=n_parent,
                            mesh_shape=(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])),
                            conj_trs=int(conj_arm), spin_r=spin_r)


def umklapp_phase(q_per, L):
    """``exp(2 pi i q . L)`` per ``(q, endpoint)`` on the host, bit for bit the value the
    unfold kernel's constant-folded ``jnp.exp(2j*pi*einsum('qi,qmi->qm', q, L))`` gets.

    Built on the host because XLA folds that no-argument program on the CPU at
    compile time (~0.3 s per table on a GPU node, seconds on a login node).
    The three-term dot is summed in XLA's order (``tests/test_kfft_klead_unfold``
    pins the equality)."""
    q = np.asarray(q_per, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    s = q[:, None, 0] * L[..., 0]
    s = s + q[:, None, 1] * L[..., 1]
    s = s + q[:, None, 2] * L[..., 2]
    return np.exp(2j * np.pi * s.astype(np.complex128))


def local_unfold_load_tables(t: UnfoldLoadTables) -> UnfoldLoadTables:
    """This rank's slice of the host tables, inside a ``shard_map`` over ('x', 'y').

    Left tables are cut at this rank's X shard, right tables at its Y shard;
    the per-k tables stay whole.
    """
    ml = int(t.lsrc.shape[1]) // jax.lax.axis_size("x")
    nl = int(t.rsrc.shape[1]) // jax.lax.axis_size("y")
    x0, y0 = jax.lax.axis_index("x") * ml, jax.lax.axis_index("y") * nl
    cut = lambda a, start, width: jax.lax.dynamic_slice_in_dim(jnp.asarray(a), start, width, axis=1)
    return t._replace(
        row=jnp.asarray(t.row), trs=jnp.asarray(t.trs),
        lsrc=cut(t.lsrc, x0, ml), rsrc=cut(t.rsrc, y0, nl),
        mph=cut(t.mph, x0, ml), nph=cut(t.nph, y0, nl), spin=jnp.asarray(t.spin),
        spin_r=jnp.asarray(t.spin if t.spin_r is None else t.spin_r))


class DeviceLoadTables(NamedTuple):
    """The load tables on the devices, each already cut to the shards that read it.

    A consumer passes them to its jit as ARGUMENTS (a ``QirrOperator`` carries
    them as pytree leaves), so its program holds no table constants: baked
    host tables are megabytes of HLO literal per kconv call and cost compile time."""
    row: object
    trs: object
    lsrc: object
    rsrc: object
    mph: object
    nph: object
    spin: object
    spin_r: object


#: The ``shard_map`` in-specs of :class:`DeviceLoadTables`, in field order.
from jax.sharding import NamedSharding as _NS, PartitionSpec as _P  # noqa: E402
DEVICE_LOAD_SPECS = (_P(), _P(), _P(None, "x"), _P(None, "y"), _P(None, "x"), _P(None, "y"),
                     _P(), _P())


def device_load_tables(t: UnfoldLoadTables, mesh_xy) -> DeviceLoadTables:
    """``t`` placed once: per-k tables replicated, left tables on X, right tables on Y."""
    from lxkit import device_put_process_local
    spin_r = t.spin if t.spin_r is None else t.spin_r
    host = (t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin, spin_r)
    return DeviceLoadTables(*(device_put_process_local(np.asarray(a), _NS(mesh_xy, spec))
                              for a, spec in zip(host, DEVICE_LOAD_SPECS)))


def apply_unfold_load_tables_local(G, Gt, t: UnfoldLoadTables, spin_host, spin_r_host=None):
    """The tables applied in XLA on one rank's tiles: ``O`` ``(nk, mx, ns, my, nr)`` centroid-major.

    ``G``/``Gt`` ``(n_parent, mx*ns, my*nr)`` are this rank's parent tiles
    (``Gt`` unread on the conj arm) and ``t`` holds this rank's slices
    (inside a ``shard_map``), the spin actions ``t.spin`` / ``t.spin_r``
    included; ``spin_host`` / ``spin_r_host`` give only the left / right
    widths and structural zeros, which the rotation skips (``None`` right =
    the left).  Values come from ``t``, so placed tables leave no constants
    in the program.  The reference composition of the fused kernels, and
    their cpu leg.
    """
    n_par, ml, nl = (int(v) for v in G.shape)
    spin_l = np.asarray(spin_host)
    spin_r = spin_l if spin_r_host is None else np.asarray(spin_r_host)
    ns, nr = int(spin_l.shape[-1]), int(spin_r.shape[-1])
    if t.conj_trs:
        src = G[t.row]
    else:
        src = jnp.concatenate((G, Gt), axis=0)[t.row + n_par * t.trs]
    flat = jnp.take_along_axis(
        src.reshape(src.shape[0], -1),
        (jnp.maximum(t.lsrc, 0).astype(jnp.int64)[:, :, None] * nl
         + jnp.maximum(t.rsrc, 0).astype(jnp.int64)[:, None, :]).reshape(
            src.shape[0], -1), axis=1).reshape(src.shape)
    V = t.mph[:, :, None] * flat * t.nph[:, None, :]
    if t.conj_trs:   # maps._apply_unfold_phase_and_trs_local's conj arm
        V = jnp.where((t.trs != 0)[:, None, None], jnp.conj(V), V)
    V = jnp.where((t.lsrc >= 0)[:, :, None] & (t.rsrc >= 0)[:, None, :], V, 0)
    spatial = V.reshape(V.shape[0], ml // ns, ns, nl // nr, nr)
    return _rotate_endpoints(spatial, t.spin, t.spin if spin_r_host is None else t.spin_r,
                             spin_l, spin_r)


def _rotate_endpoints(spatial, L, R, spin_l, spin_r):
    """``L O R^dagger`` on centroid-major ``(k, mu, a, nu, b)``, skipping the entries that are
    zero in the host ``spin_l`` / ``spin_r``; the one spelling of the typed spin action
    (:func:`maps._rotate_open_spin_centroid_operator` is its one-width call)."""
    L, R = jnp.asarray(L), jnp.asarray(R)
    nl_s, nr_s = int(spatial.shape[2]), int(spatial.shape[4])
    left = jnp.stack([sum(L[:, a, c, None, None, None] * spatial[:, :, c]
                         for c in range(nl_s) if np.any(spin_l[:, a, c] != 0))
                      for a in range(nl_s)], axis=2)
    return jnp.stack([sum(left[..., d] * jnp.conj(R[:, b, d])[:, None, None, None]
                         for d in range(nr_s) if np.any(spin_r[:, b, d] != 0))
                      for b in range(nr_s)], axis=4)


@dataclasses.dataclass(frozen=True)
class QirrOperator:
    """An interaction held on its irreducible q wedge, with the unfold that defines the full zone.

    ``values`` ``(n_wedge, n_left, n_right)`` at ``P(None,'x','y')``; the
    tables are exactly the arguments :func:`maps.unfold_isdf_operator` takes
    for it, and ``full_rows[i]`` is the full-zone row of wedge row ``i``,
    where the unfold is the identity.  A consumer that reads the interaction
    through a k-convolution takes :meth:`load_tables` (the unfold on the
    transform's load, ``ffi.fft.make_kfft_klead_unfold``); :meth:`unfold`
    materializes the full zone for a consumer that needs it whole.
    Kept 2026-09-25 (FP): it saves memory, not time (time-neutral); the W side's
    per-rank residency falls 4-5x, e.g. CrI3 16x16 P64 12.5 -> 2.4 GB (derived).
    """
    values: object
    irr_idx: np.ndarray
    sym_idx: np.ndarray
    sym_perm: np.ndarray
    L_table: np.ndarray
    q_irr_frac: np.ndarray
    n_sym_spatial: int
    full_rows: np.ndarray
    trs_rule: str = "conj"
    #: The load tables on the devices (:meth:`with_load`), or ``None``.
    load: object = None

    @classmethod
    def whole_zone(cls, values, *, trs_rule="conj") -> "QirrOperator":
        """The trivial wedge: every q its own row (a deck without a reducing q group)."""
        nq, n_l = int(values.shape[0]), int(values.shape[1])
        if int(values.shape[2]) != n_l:
            raise ValueError("QirrOperator.whole_zone: a square operator is required")
        return cls(values=values, irr_idx=np.arange(nq, dtype=np.int32),
                   sym_idx=np.zeros(nq, np.int32),
                   sym_perm=np.arange(n_l, dtype=np.int32)[None, :],
                   L_table=np.zeros((1, n_l, 3)), q_irr_frac=np.zeros((nq, 3)),
                   n_sym_spatial=1, full_rows=np.arange(nq, dtype=np.int32), trs_rule=trs_rule)

    @classmethod
    def of(cls, interaction) -> "QirrOperator":
        """``interaction`` as an operator: a full-zone array is its own trivial wedge."""
        return interaction if isinstance(interaction, cls) else cls.whole_zone(interaction)

    @classmethod
    def from_tables(cls, values, tables) -> "QirrOperator":
        """An authenticated canonical wedge and the stored tables describing it."""
        from symmetry_maps.qirr_store import validate_qirr_tables
        if values.ndim != 3 or values.shape[-2] != values.shape[-1]:
            raise ValueError("QirrOperator.from_tables: a square rank-three operator is required")
        validate_qirr_tables(tables, int(values.shape[0]), int(values.shape[-1]))
        if (not np.array_equal(np.asarray(tables.sym_perm)[0], np.arange(values.shape[-1]))
                or np.any(np.asarray(tables.L_table)[0])):
            raise ValueError("QirrOperator.from_tables: action zero must be the identity")
        irr, sym = np.asarray(tables.irr_idx_q), np.asarray(tables.sym_idx_q)
        rows = [np.flatnonzero((irr == parent) & (sym == 0))
                for parent in range(int(values.shape[0]))]
        if any(len(hit) != 1 for hit in rows):
            raise ValueError("QirrOperator.from_tables: every parent needs one identity representative")
        return cls(values=values, irr_idx=irr, sym_idx=sym,
                   sym_perm=tables.sym_perm, L_table=tables.L_table,
                   q_irr_frac=tables.q_irr_frac, n_sym_spatial=tables.n_sym_spatial,
                   full_rows=np.asarray([hit[0] for hit in rows], np.int32))

    def is_whole_zone(self) -> bool:
        """Whether every q is its own wedge row (the unfold is the identity)."""
        return (self.n_wedge == self.n_full
                and np.array_equal(np.asarray(self.irr_idx), np.arange(self.n_full))
                and not np.any(np.asarray(self.sym_idx)))

    def restrict(self, wedge: "QirrOperator") -> "QirrOperator":
        """This interaction on ``wedge``'s rows and tables.  Exact: a full-zone row
        that is a wedge representative is the identity unfold of that wedge row."""
        if self.same_wedge(wedge):
            return self
        if not self.is_whole_zone():
            raise ValueError("QirrOperator.restrict: only a whole-zone operator restricts "
                             "onto another wedge")
        return dataclasses.replace(wedge, values=_rows_of(self.values, wedge.full_rows))

    def at_rows(self, q_full_rows):
        """The values at full-zone rows ``q_full_rows`` (the wedge's representatives, in
        order, or any rows of a whole-zone operator): no unfold involved."""
        rows = np.asarray(q_full_rows).reshape(-1)
        if np.array_equal(rows, np.asarray(self.full_rows)):
            return self.values
        if not self.is_whole_zone():
            raise ValueError("QirrOperator.at_rows: rows other than the wedge's "
                             "representatives need the unfold")
        return _rows_of(self.values, rows)

    def star_sizes(self) -> np.ndarray:
        """``(n_wedge,)`` int64: how many full-zone q each wedge row unfolds to."""
        stars = np.bincount(np.asarray(self.irr_idx), minlength=self.n_wedge).astype(np.int64)
        if stars.shape != (self.n_wedge,) or int(stars.sum()) != self.n_full:
            raise ValueError("QirrOperator.star_sizes: irr_idx does not cover the wedge")
        return stars

    def minus_q_partner(self, kgrid, mesh_xy):
        """``partner(mask) -> mask``: a real lane field at -q of every wedge row, read
        from the wedge (the wedge row of -q and its centroid permutation, no phase).

        For a real field this is the unfold of the field restricted to the -q
        rows; on a whole-zone operator it is the row gather by
        ``q_negation_index``.  Operates directly on ``bool`` (1 B/elem, no
        complex128 upcast) and uses a collective-free shard-local gather when
        the centroid permutations stay within each X/Y shard."""
        from symmetry_maps.maps import q_negation_index
        key = (
            self.wedge_key(),
            tuple(int(v) for v in kgrid),
            tuple(d.id for d in np.asarray(mesh_xy.devices).flat),
            tuple(int(s) for s in mesh_xy.devices.shape),
        )
        cached = _partner_cache.get(key)
        if cached is not None:
            return cached
        q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), np.int64)
        qn = q_neg[np.asarray(self.full_rows, np.int64)]
        rows = np.asarray(self.irr_idx)[qn].astype(np.int32)
        syms = np.asarray(self.sym_idx)[qn].astype(np.int32)
        # This cache and the fitted-pole program outlive the input operator.
        # Keep only the key's metadata; each lane field is the mask operand.
        template = key[0].rebuild(None)
        sym_perm = np.asarray(template.sym_perm, dtype=np.int32)
        n_mu = int(sym_perm.shape[1])
        used_perm = np.ascontiguousarray(sym_perm[syms], dtype=np.int32)
        same_rows = bool(np.array_equal(rows, np.arange(len(rows), dtype=np.int32)))
        identity_perm = bool(
            template.is_whole_zone()
            or np.all(used_perm == np.arange(n_mu, dtype=np.int32)[None, :])
        )

        mapped = None
        if not identity_perm:
            Px = int(mesh_xy.shape["x"])
            Py = int(mesh_xy.shape["y"])
            cert_x = certify_endpoint_locality(used_perm, mesh=mesh_xy, mesh_axis="x")
            cert_y = certify_endpoint_locality(used_perm, mesh=mesh_xy, mesh_axis="y")
            local_x = cert_x["local_perm"] if cert_x["is_local"] else None
            local_y = cert_y["local_perm"] if cert_y["is_local"] else None

            def _pack(arr):
                if arr is None:
                    return None
                a = np.ascontiguousarray(arr, dtype=np.int32)
                if a.size and int(np.min(a)) >= 0 and int(np.max(a)) <= 32767:
                    return np.ascontiguousarray(a, dtype=np.int16)
                return a

            perm_x_host = _pack(local_x)
            perm_y_host = _pack(local_y)
            global_perm_host = (
                None if (perm_x_host is not None and perm_y_host is not None)
                else _pack(used_perm)
            )
            same_local_xy = (
                perm_x_host is not None
                and perm_y_host is not None
                and np.array_equal(perm_x_host, perm_y_host)
            )

            def _partner_local(mask_local):
                at_rows = (mask_local if same_rows
                           else jnp.take(mask_local, jnp.asarray(rows), axis=0))
                ml = int(at_rows.shape[1])
                nl = int(at_rows.shape[2])
                if perm_x_host is not None:
                    px_tbl = jnp.asarray(perm_x_host)
                    x0 = jax.lax.axis_index("x") * ml
                    lx = jax.lax.dynamic_slice_in_dim(px_tbl, x0, ml, axis=1).astype(jnp.int32)
                    # Separable 1D bool gathers avoid materializing a 3D int32 index tensor.
                    permuted_x = jnp.take_along_axis(
                        at_rows, lx[:, :, None], axis=1, mode="promise_in_bounds")
                else:
                    gp = jnp.asarray(global_perm_host).astype(jnp.int32)
                    if Px > 1 and nl % Px == 0:
                        full_x = jax.lax.all_to_all(
                            at_rows, "x", split_axis=2, concat_axis=1, tiled=True)
                        gathered_x = jnp.take_along_axis(
                            full_x, gp[:, :, None], axis=1, mode="promise_in_bounds")
                        permuted_x = jax.lax.all_to_all(
                            gathered_x, "x", split_axis=1, concat_axis=2, tiled=True)
                    elif Px > 1:
                        full_x = jax.lax.all_gather(at_rows, "x", axis=1, tiled=True)
                        x0 = jax.lax.axis_index("x") * ml
                        gx = jax.lax.dynamic_slice_in_dim(gp, x0, ml, axis=1)
                        permuted_x = jnp.take_along_axis(
                            full_x, gx[:, :, None], axis=1, mode="promise_in_bounds")
                    else:
                        permuted_x = jnp.take_along_axis(
                            at_rows, gp[:, :, None], axis=1, mode="promise_in_bounds")

                if perm_y_host is not None:
                    py_tbl = px_tbl if same_local_xy else jnp.asarray(perm_y_host)
                    y0 = jax.lax.axis_index("y") * nl
                    ly = jax.lax.dynamic_slice_in_dim(py_tbl, y0, nl, axis=1).astype(jnp.int32)
                    return jnp.take_along_axis(
                        permuted_x, ly[:, None, :], axis=2, mode="promise_in_bounds")
                gp_y = jnp.asarray(global_perm_host).astype(jnp.int32)
                if Py > 1 and ml % Py == 0:
                    full_y = jax.lax.all_to_all(
                        permuted_x, "y", split_axis=1, concat_axis=2, tiled=True)
                    gathered_y = jnp.take_along_axis(
                        full_y, gp_y[:, None, :], axis=2, mode="promise_in_bounds")
                    return jax.lax.all_to_all(
                        gathered_y, "y", split_axis=2, concat_axis=1, tiled=True)
                if Py > 1:
                    full_y = jax.lax.all_gather(permuted_x, "y", axis=2, tiled=True)
                    y0 = jax.lax.axis_index("y") * nl
                    gy = jax.lax.dynamic_slice_in_dim(gp_y, y0, nl, axis=1)
                    return jnp.take_along_axis(
                        full_y, gy[:, None, :], axis=2, mode="promise_in_bounds")
                return jnp.take_along_axis(
                    permuted_x, gp_y[:, None, :], axis=2, mode="promise_in_bounds")

            mapped = jax.jit(jax.shard_map(
                _partner_local, mesh=mesh_xy,
                in_specs=_P(None, "x", "y"),
                out_specs=_P(None, "x", "y"),
                check_vma=False,
            ))

        def partner(mask):
            mask_b = jnp.asarray(mask, dtype=jnp.bool_)
            if (mask_b.ndim != 3
                    or int(mask_b.shape[0]) != int(template.n_wedge)
                    or int(mask_b.shape[-2]) != n_mu
                    or int(mask_b.shape[-1]) != n_mu):
                raise ValueError(
                    f"QirrOperator.minus_q_partner: expected "
                    f"({template.n_wedge}, {n_mu}, {n_mu}) mask, got {mask_b.shape}"
                )
            if template.is_whole_zone() or mapped is None:
                return mask_b if same_rows else jnp.take(mask_b, jnp.asarray(rows), axis=0)
            return mapped(mask_b)
        _partner_cache[key] = partner
        return partner

    def at_minus_q(self, kgrid, mesh_xy):
        """``(n_wedge, n_left, n_right)``: the interaction at -q of every wedge row.

        Row ``i`` is :meth:`unfold`'s row ``q_negation_index[full_rows[i]]``,
        built from the wedge by the same tables and antiunitary rule, so the
        full zone is never materialized.  A whole-zone operator gathers the
        rows."""
        from symmetry_maps.maps import q_negation_index, unfold_isdf_operator
        q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), np.int64)
        qn = q_neg[np.asarray(self.full_rows, np.int64)]
        if self.is_whole_zone():
            return _rows_of(self.values, qn)
        return unfold_isdf_operator(
            self.values, irr_idx=np.asarray(self.irr_idx)[qn].astype(np.int32),
            sym_idx=np.asarray(self.sym_idx)[qn].astype(np.int32), sym_perm=self.sym_perm,
            L_table=self.L_table, q_irr_frac=self.q_irr_frac, mesh_xy=mesh_xy,
            n_sym_spatial=self.n_sym_spatial, trs_rule=self.trs_rule)

    def q_conjugate_pair_stats(self, kgrid, mesh_xy) -> tuple[float, float]:
        """``(max|W_q - conj(W_{-q})|, max|W_q|)`` streamed 1 ``q`` row at a time.

        Computes the exact same pair reciprocity residual as materializing
        :meth:`at_minus_q` and reducing against ``self.values``, without ever
        allocating a full ``(n_wedge, mu, nu)`` mirror buffer.  General across
        whole-zone and reduced wedges, local and cross-rank crystal symmetry
        permutations, TRS ``conj`` and non-TRS ``pair_transpose`` rules, and
        square or rectangular meshes.
        """
        from symmetry_maps.maps import (
            _compact_perm_array,
            _compact_wrap_array,
            _place_unfold_table,
            q_negation_index,
        )

        V = self.values
        if V.ndim != 3:
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: expected rank-3 tensor, got {V.shape}"
            )
        nq, n_left, n_right = (int(s) for s in V.shape)
        if nq == 0 or n_left == 0 or n_right == 0:
            return 0.0, 0.0

        q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), np.int64)
        qn = q_neg[np.asarray(self.full_rows, np.int64)].astype(np.int32)
        if qn.shape != (nq,):
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: qn shape {qn.shape} != ({nq},)"
            )

        whole = self.is_whole_zone()
        if whole:
            if mesh_xy is None and isinstance(V, jax.Array):
                _sh = getattr(V, "sharding", None)
                if isinstance(_sh, _NS):
                    mesh_xy = _sh.mesh
            if not isinstance(V, jax.Array) or mesh_xy is None:
                arr = np.asarray(V)
                dev = 0.0
                scale = 0.0
                tile_elems = max(1, (16 << 20) // max(1, int(arr.dtype.itemsize)))
                chunked = int(arr.nbytes) > (64 << 20)
                for i in range(nq):
                    w_i = arr[i]
                    m_i = arr[int(qn[i])]
                    if chunked:
                        wf = w_i.reshape(-1)
                        mf = m_i.reshape(-1)
                        for off in range(0, int(wf.size), tile_elems):
                            sub_w = wf[off:off + tile_elems]
                            sub_m = mf[off:off + tile_elems]
                            d_c = float(np.max(np.abs(sub_w - np.conj(sub_m))))
                            s_c = float(np.max(np.abs(sub_w)))
                            if d_c > dev:
                                dev = d_c
                            if s_c > scale:
                                scale = s_c
                    else:
                        dev = float(np.maximum(dev, float(np.max(np.abs(w_i - np.conj(m_i))))))
                        scale = float(np.maximum(scale, float(np.max(np.abs(w_i)))))
                return dev, scale
            fn = _get_q_conjugate_pair_stats_jit(
                V_shape=(nq, n_left, n_right),
                V_dtype_str=str(V.dtype),
                whole_zone=True,
                identity_perm=True,
                use_local_x=True,
                use_local_y=True,
                same_perm_xy=True,
                perm_x_meta=None,
                perm_y_meta=None,
                L_meta=None,
                pair_transpose=False,
                trs_used=False,
                mesh_xy=mesh_xy,
            )
            rep_sh = _NS(mesh_xy, _P())
            with jax.ensure_compile_time_eval():
                qn_dev = _place_unfold_table(np.ascontiguousarray(qn, dtype=np.int32), rep_sh)
            stats = np.asarray(jax.device_get(fn(V, qn_dev)))
            return float(stats[0]), float(stats[1])

        if self.trs_rule not in ("conj", "pair_transpose"):
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: invalid trs_rule={self.trs_rule!r}"
            )
        pair_transpose = (self.trs_rule == "pair_transpose")
        sym_perm = np.asarray(self.sym_perm, dtype=np.int32)
        L_table = np.asarray(self.L_table)
        q_irr = np.asarray(self.q_irr_frac, dtype=np.float64)
        rows = np.asarray(self.irr_idx, dtype=np.int32)[qn]
        syms = np.asarray(self.sym_idx, dtype=np.int32)[qn]
        if n_left != n_right or sym_perm.ndim != 2 or int(sym_perm.shape[1]) != n_left:
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: square operator ({n_left}, {n_right}) "
                f"must match sym_perm shape {sym_perm.shape}"
            )
        if L_table.shape != (sym_perm.shape[0], n_left, 3):
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: L_table shape {L_table.shape} "
                f"does not match sym_perm shape {sym_perm.shape}"
            )
        if np.any(rows < 0) or np.any(rows >= nq):
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: irr_idx out of bounds [0, {nq})"
            )
        if np.any(syms < 0) or np.any(syms >= sym_perm.shape[0]):
            raise ValueError(
                f"QirrOperator.q_conjugate_pair_stats: sym_idx out of bounds "
                f"[0, {sym_perm.shape[0]})"
            )
        used_perm = np.ascontiguousarray(sym_perm[syms], dtype=np.int32)
        if np.any(np.sort(used_perm, axis=1) != np.arange(n_left, dtype=np.int32)):
            raise ValueError(
                "QirrOperator.q_conjugate_pair_stats: selected centroid action is "
                "unavailable or not bijective"
            )
        used_L = np.ascontiguousarray(L_table[syms])
        q_per = np.ascontiguousarray(q_irr[rows], dtype=np.float64)
        trs_mask = np.ascontiguousarray(syms >= int(self.n_sym_spatial), dtype=np.bool_)
        trs_used = bool(np.any(trs_mask))

        if not isinstance(V, jax.Array) or mesh_xy is None:
            arr = np.asarray(V)
            dev = 0.0
            scale = 0.0
            for i in range(nq):
                w_i = arr[i]
                src_i = arr[int(rows[i])]
                if pair_transpose and bool(trs_mask[i]):
                    src_i = src_i.T
                p = used_perm[i]
                m_i = src_i[np.ix_(p, p)]
                qL = np.einsum("i,mi->m", q_per[i], used_L[i].astype(np.float64))
                ph = np.exp(2j * np.pi * qL.astype(np.complex128))
                if pair_transpose:
                    ph_m = np.conj(ph) if bool(trs_mask[i]) else ph
                    ph_n = ph if bool(trs_mask[i]) else np.conj(ph)
                    m_i = ph_m[:, None] * m_i * ph_n[None, :]
                else:
                    m_i = ph[:, None] * m_i * np.conj(ph)[None, :]
                    if bool(trs_mask[i]):
                        m_i = np.conj(m_i)
                dev = float(np.maximum(dev, float(np.max(np.abs(w_i - np.conj(m_i))))))
                scale = float(np.maximum(scale, float(np.max(np.abs(w_i)))))
            return dev, scale

        identity_perm = bool(
            np.all(used_perm == np.arange(n_left, dtype=np.int32)[None, :])
        )
        if identity_perm:
            use_local_x = True
            use_local_y = True
            same_perm_xy = True
            perm_x_host = None
            perm_y_host = None
        else:
            cert_x = certify_endpoint_locality(used_perm, mesh=mesh_xy, mesh_axis="x")
            cert_y = certify_endpoint_locality(used_perm, mesh=mesh_xy, mesh_axis="y")
            use_local_x = bool(cert_x["is_local"])
            use_local_y = bool(cert_y["is_local"])
            perm_x_host = _compact_perm_array(
                cert_x["local_perm"] if use_local_x else used_perm
            )
            perm_y_host = _compact_perm_array(
                cert_y["local_perm"] if use_local_y else used_perm
            )
            same_perm_xy = bool(
                perm_x_host.shape == perm_y_host.shape
                and perm_x_host.dtype == perm_y_host.dtype
                and np.array_equal(perm_x_host, perm_y_host)
            )
            if same_perm_xy:
                perm_y_host = None

        L_host = _compact_wrap_array(used_L)
        fn = _get_q_conjugate_pair_stats_jit(
            V_shape=(nq, n_left, n_right),
            V_dtype_str=str(V.dtype),
            whole_zone=False,
            identity_perm=identity_perm,
            use_local_x=use_local_x,
            use_local_y=use_local_y,
            same_perm_xy=same_perm_xy,
            perm_x_meta=(None if perm_x_host is None
                         else (perm_x_host.shape, perm_x_host.dtype.str)),
            perm_y_meta=(None if perm_y_host is None
                         else (perm_y_host.shape, perm_y_host.dtype.str)),
            L_meta=(L_host.shape, L_host.dtype.str),
            pair_transpose=pair_transpose,
            trs_used=trs_used,
            mesh_xy=mesh_xy,
        )
        rep_sh = _NS(mesh_xy, _P())
        host_tables = [rows, q_per, trs_mask, L_host]
        if perm_x_host is not None:
            host_tables.append(perm_x_host)
        if perm_y_host is not None:
            host_tables.append(perm_y_host)
        with jax.ensure_compile_time_eval():
            dev_tables = tuple(_place_unfold_table(a, rep_sh) for a in host_tables)
        stats = np.asarray(jax.device_get(fn(V, dev_tables)))
        return float(stats[0]), float(stats[1])

    @property
    def n_full(self) -> int:
        return int(np.asarray(self.irr_idx).shape[0])

    @property
    def n_wedge(self) -> int:
        return int(np.asarray(self.full_rows).shape[0])

    def with_values(self, values) -> "QirrOperator":
        """The same wedge and tables around other values (an elementwise function of these)."""
        if self.values is not None and tuple(values.shape) != tuple(self.values.shape):
            raise ValueError(f"QirrOperator.with_values: shape {values.shape} != {self.values.shape}")
        return dataclasses.replace(self, values=values)

    def same_wedge(self, other: "QirrOperator", *, any_rule: bool = False) -> bool:
        """Whether ``other`` unfolds by the same tables (so the two combine on the wedge);
        ``any_rule`` ignores the antiunitary rule (same rows, different operator kind)."""
        pairs = ((self.irr_idx, other.irr_idx), (self.sym_idx, other.sym_idx),
                 (self.sym_perm, other.sym_perm), (self.L_table, other.L_table),
                 (self.q_irr_frac, other.q_irr_frac), (self.full_rows, other.full_rows))
        return ((any_rule or self.trs_rule == other.trs_rule)
                and self.n_sym_spatial == other.n_sym_spatial
                and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in pairs))

    def representative_row(self, q_full: int):
        """The full-zone row ``q_full`` of a wedge representative (q = 0 always is one)."""
        hit = np.flatnonzero(np.asarray(self.full_rows) == int(q_full))
        if hit.size != 1:
            raise ValueError(f"QirrOperator: q row {q_full} is not a wedge representative")
        return self.values[int(hit[0])]

    def unfold(self, mesh_xy, *, rows=None, prepare=False):
        """The interaction at all full-zone rows, or replicated integer ``rows``.

        A bounded query uses the full operator's authenticated tables, with
        the query vector an operand of the same transport program. No full
        zone is formed before selecting those rows.
        ``prepare=True`` returns the existing ``(program, operands)`` for a
        caller to compile/admit that exact program before executing it.
        """
        from symmetry_maps.maps import unfold_isdf_operator
        if self.is_whole_zone() and rows is None and not prepare:
            return self.values
        if rows is not None and not isinstance(rows, (jax.Array, jax.core.Tracer)):
            rows = np.asarray(rows)
        return unfold_isdf_operator(
            self.values, irr_idx=self.irr_idx, sym_idx=self.sym_idx, sym_perm=self.sym_perm,
            L_table=self.L_table, q_irr_frac=self.q_irr_frac, mesh_xy=mesh_xy,
            n_sym_spatial=self.n_sym_spatial, trs_rule=self.trs_rule, q_rows=rows,
            prepare=prepare)

    def load_tables(self, mesh_xy) -> UnfoldLoadTables:
        """:meth:`unfold` as load tables (scalar endpoints), for ``make_kfft_klead_unfold``.

        Host tables (numpy, no program), built once per mesh and wedge: the
        kconv call and the device copy (:meth:`with_load`) share them."""
        key = (tuple(d.id for d in np.asarray(mesh_xy.devices).flat), self.wedge_key())
        tables = _host_load_cache.get(key)
        if tables is None:
            tables = _host_load_cache[key] = unfold_load_tables(
                irr_idx=self.irr_idx, sym_idx=self.sym_idx, sym_perm=self.sym_perm,
                L_table=self.L_table, k_irr_frac=self.q_irr_frac,
                spin_action_full=np.ones((self.n_full, 1, 1), np.complex128),
                n_sym_spatial=self.n_sym_spatial, mesh_xy=mesh_xy, trs_rule=self.trs_rule)
        return tables

    def wedge_key(self) -> "_WedgeKey":
        """A hashable key of the tables (not the values): equal keys unfold alike."""
        return _WedgeKey(self)

    def with_load(self, mesh_xy) -> "QirrOperator":
        """This operator carrying its load tables on the devices of ``mesh_xy``
        (built once per mesh and tables, outside any jit)."""
        if self.load is not None:
            return self
        key = (tuple(d.id for d in np.asarray(mesh_xy.devices).flat), self.wedge_key())
        dev = _device_load_cache.get(key)
        if dev is None:
            dev = _device_load_cache[key] = device_load_tables(self.load_tables(mesh_xy), mesh_xy)
        return dataclasses.replace(self, load=dev)


def _rows_of(values, rows):
    """Rows of a ``P(None,'x','y')`` q stack, kept on that sharding (the service's slice);
    inside a trace the consumer's program owns the placement."""
    from symmetry_maps.maps import slice_q_full_to_ibz
    mesh = getattr(getattr(values, "sharding", None), "mesh", None)
    if isinstance(values, jax.core.Tracer) or mesh is None:
        return jnp.take(values, jnp.asarray(np.asarray(rows)), axis=0)
    return slice_q_full_to_ibz(
        values, np.asarray(rows), out_sharding=_NS(mesh, _P(None, "x", "y")))


def _get_q_conjugate_pair_stats_jit(
    *,
    V_shape: tuple[int, int, int],
    V_dtype_str: str,
    whole_zone: bool,
    identity_perm: bool,
    use_local_x: bool,
    use_local_y: bool,
    same_perm_xy: bool,
    perm_x_meta,
    perm_y_meta,
    L_meta,
    pair_transpose: bool,
    trs_used: bool,
    mesh_xy,
):
    """Cached 1-``q`` streaming reducer for :meth:`QirrOperator.q_conjugate_pair_stats`.

    Scans ``i = 0..Q-1`` one ``q`` row at a time so peak transient memory is
    O(1 ``q`` tile) instead of a full ``(Q, mu, nu)`` mirror allocation.
    """
    from functools import partial
    from symmetry_maps.maps import _apply_unfold_phase_and_trs_local

    mesh_key = (
        tuple(mesh_xy.axis_names),
        tuple(int(d.id) for d in np.asarray(mesh_xy.devices).flat),
        tuple(int(s) for s in mesh_xy.devices.shape),
    )
    key = (
        V_shape,
        V_dtype_str,
        bool(whole_zone),
        bool(identity_perm),
        bool(use_local_x),
        bool(use_local_y),
        bool(same_perm_xy),
        perm_x_meta,
        perm_y_meta,
        L_meta,
        bool(pair_transpose),
        bool(trs_used),
        mesh_key,
    )
    hit = _q_conjugate_stats_cache.get(key)
    if hit is not None:
        return hit

    nq, n_left, n_right = V_shape
    Px = int(mesh_xy.shape["x"])
    Py = int(mesh_xy.shape["y"])
    if n_left % Px != 0 or n_right % Py != 0:
        raise ValueError(
            f"QirrOperator.q_conjugate_pair_stats: extents ({n_left}, {n_right}) "
            f"must divide mesh ({Px}, {Py})"
        )
    ml = n_left // Px
    nl = n_right // Py
    V_sh = _NS(mesh_xy, _P(None, "x", "y"))
    rep_sh = _NS(mesh_xy, _P())

    def _pmax_nan_safe(local_vals, local_nans):
        has_nan = jax.lax.psum(local_nans.astype(jnp.int32), ("x", "y")) > 0  # exact-reduce: int32 NaN count
        max_vals = jax.lax.pmax(
            jnp.where(local_nans, jnp.float64(-jnp.inf), local_vals), ("x", "y")
        )
        return jnp.where(has_nan, jnp.float64(jnp.nan), max_vals)

    def _tile_max_and_nan(w_q, mirror_q):
        diff = jnp.abs(w_q - jnp.conj(mirror_q))
        mag = jnp.abs(w_q)
        nan_d = jnp.any(jnp.isnan(diff))
        nan_s = jnp.any(jnp.isnan(mag))
        d_q = jnp.max(jnp.where(jnp.isnan(diff), jnp.float64(0.0), diff)).astype(jnp.float64)
        s_q = jnp.max(jnp.where(jnp.isnan(mag), jnp.float64(0.0), mag)).astype(jnp.float64)
        return d_q, s_q, nan_d, nan_s

    if whole_zone:
        @partial(jax.shard_map, mesh=mesh_xy,
                 in_specs=(_P(None, "x", "y"), _P()),
                 out_specs=_P(), check_vma=False)
        def _whole_kernel(V_local, qn_j):
            def step(carry, i):
                max_d, max_s, nan_d_acc, nan_s_acc = carry
                w_q = jax.lax.dynamic_slice_in_dim(V_local, i, 1, axis=0)
                m_q = jax.lax.dynamic_slice_in_dim(V_local, qn_j[i], 1, axis=0)
                d_q, s_q, nan_d, nan_s = _tile_max_and_nan(w_q, m_q)
                return (
                    jnp.maximum(max_d, d_q),
                    jnp.maximum(max_s, s_q),
                    nan_d_acc | nan_d,
                    nan_s_acc | nan_s,
                ), None

            zero = jnp.float64(0.0)
            false = jnp.bool_(False)
            (max_d, max_s, nan_d, nan_s), _ = jax.lax.scan(
                step, (zero, zero, false, false),
                jnp.arange(nq, dtype=jnp.int32), unroll=1,
            )
            return _pmax_nan_safe(jnp.stack([max_d, max_s]), jnp.stack([nan_d, nan_s]))

        @partial(jax.jit, in_shardings=(V_sh, rep_sh), out_shardings=rep_sh)
        def _run_whole(V, qn_j):
            return _whole_kernel(V, qn_j)

        _q_conjugate_stats_cache[key] = _run_whole
        return _run_whole

    n_tables = 4 + (0 if identity_perm else (1 if same_perm_xy else 2))
    table_specs = (_P(),) * n_tables
    table_sh = (rep_sh,) * n_tables

    def _one_q_local(w_q, src_q, i, q_tables):
        _, q_per_j, trs_j, L_tbl = q_tables[:4]
        x0 = jax.lax.axis_index("x") * ml
        y0 = jax.lax.axis_index("y") * nl

        if identity_perm:
            mirror_q = src_q
        else:
            perm_x_tbl = q_tables[4]
            perm_y_tbl = perm_x_tbl if same_perm_xy else q_tables[5]
            if use_local_x and use_local_y:
                lx = jax.lax.dynamic_slice(perm_x_tbl, (i, x0), (1, ml)).astype(jnp.int32)
                ly = jax.lax.dynamic_slice(perm_y_tbl, (i, y0), (1, nl)).astype(jnp.int32)
                src_flat = lx[:, :, None] * nl + ly[:, None, :]
                mirror_q = jnp.take_along_axis(
                    src_q.reshape(1, -1), src_flat.reshape(1, -1),
                    axis=1, mode="promise_in_bounds",
                ).reshape(1, ml, nl)
            else:
                if use_local_x:
                    lx = jax.lax.dynamic_slice(perm_x_tbl, (i, x0), (1, ml)).astype(jnp.int32)
                    perm_left = jnp.take_along_axis(
                        src_q, lx[:, :, None], axis=1, mode="promise_in_bounds"
                    )
                else:
                    gp_x = jax.lax.dynamic_slice_in_dim(
                        perm_x_tbl, i, 1, axis=0
                    ).astype(jnp.int32)
                    if Px > 1 and nl % Px == 0:
                        full_x = jax.lax.all_to_all(
                            src_q, "x", split_axis=2, concat_axis=1, tiled=True
                        )
                        gath_x = jnp.take_along_axis(
                            full_x, gp_x[:, :, None], axis=1, mode="promise_in_bounds"
                        )
                        perm_left = jax.lax.all_to_all(
                            gath_x, "x", split_axis=1, concat_axis=2, tiled=True
                        )
                    elif Px > 1:
                        full_x = jax.lax.all_gather(src_q, "x", axis=1, tiled=True)
                        gx = jax.lax.dynamic_slice_in_dim(gp_x, x0, ml, axis=1)
                        perm_left = jnp.take_along_axis(
                            full_x, gx[:, :, None], axis=1, mode="promise_in_bounds"
                        )
                    else:
                        perm_left = jnp.take_along_axis(
                            src_q, gp_x[:, :, None], axis=1, mode="promise_in_bounds"
                        )

                if use_local_y:
                    ly = jax.lax.dynamic_slice(perm_y_tbl, (i, y0), (1, nl)).astype(jnp.int32)
                    mirror_q = jnp.take_along_axis(
                        perm_left, ly[:, None, :], axis=2, mode="promise_in_bounds"
                    )
                else:
                    gp_y = jax.lax.dynamic_slice_in_dim(
                        perm_y_tbl, i, 1, axis=0
                    ).astype(jnp.int32)
                    if Py > 1 and ml % Py == 0:
                        full_y = jax.lax.all_to_all(
                            perm_left, "y", split_axis=1, concat_axis=2, tiled=True
                        )
                        gath_y = jnp.take_along_axis(
                            full_y, gp_y[:, None, :], axis=2, mode="promise_in_bounds"
                        )
                        mirror_q = jax.lax.all_to_all(
                            gath_y, "y", split_axis=2, concat_axis=1, tiled=True
                        )
                    elif Py > 1:
                        full_y = jax.lax.all_gather(perm_left, "y", axis=2, tiled=True)
                        gy = jax.lax.dynamic_slice_in_dim(gp_y, y0, nl, axis=1)
                        mirror_q = jnp.take_along_axis(
                            full_y, gy[:, None, :], axis=2, mode="promise_in_bounds"
                        )
                    else:
                        mirror_q = jnp.take_along_axis(
                            perm_left, gp_y[:, None, :], axis=2, mode="promise_in_bounds"
                        )

        q_row = jax.lax.dynamic_slice_in_dim(q_per_j, i, 1, axis=0)
        L_mu = jax.lax.dynamic_slice(L_tbl, (i, x0, jnp.int32(0)), (1, ml, 3)).astype(jnp.float64)
        L_nu = jax.lax.dynamic_slice(L_tbl, (i, y0, jnp.int32(0)), (1, nl, 3)).astype(jnp.float64)
        phase_mu = jnp.exp(
            2j * jnp.pi * jnp.einsum("qi,qmi->qm", q_row, L_mu).astype(jnp.complex128)
        )
        phase_nu = jnp.exp(
            2j * jnp.pi * jnp.einsum("qi,qmi->qm", q_row, L_nu).astype(jnp.complex128)
        )
        trs_row = jax.lax.dynamic_slice_in_dim(trs_j, i, 1, axis=0)
        mirror_q = _apply_unfold_phase_and_trs_local(
            mirror_q, phase_mu, phase_nu, trs_row, pair_transpose=pair_transpose
        )
        return _tile_max_and_nan(w_q, mirror_q)

    if (not (pair_transpose and trs_used)) or (Px == Py):
        trans_perm = (
            [(a * Py + b, b * Py + a) for a in range(Px) for b in range(Py)]
            if (pair_transpose and trs_used)
            else None
        )

        @partial(jax.shard_map, mesh=mesh_xy,
                 in_specs=(_P(None, "x", "y"), table_specs),
                 out_specs=_P(), check_vma=False)
        def _wedge_kernel(V_local, q_tables):
            idx_j = q_tables[0]
            trs_j = q_tables[2]

            def step(carry, i):
                max_d, max_s, nan_d_acc, nan_s_acc = carry
                w_q = jax.lax.dynamic_slice_in_dim(V_local, i, 1, axis=0)
                src_q = jax.lax.dynamic_slice_in_dim(V_local, idx_j[i], 1, axis=0)
                if trans_perm is not None:
                    src_t = jnp.swapaxes(
                        jax.lax.ppermute(src_q, ("x", "y"), trans_perm), -2, -1
                    )
                    src_q = jnp.where(trs_j[i], src_t, src_q)
                d_q, s_q, nan_d, nan_s = _one_q_local(w_q, src_q, i, q_tables)
                return (
                    jnp.maximum(max_d, d_q),
                    jnp.maximum(max_s, s_q),
                    nan_d_acc | nan_d,
                    nan_s_acc | nan_s,
                ), None

            zero = jnp.float64(0.0)
            false = jnp.bool_(False)
            (max_d, max_s, nan_d, nan_s), _ = jax.lax.scan(
                step, (zero, zero, false, false),
                jnp.arange(nq, dtype=jnp.int32), unroll=1,
            )
            return _pmax_nan_safe(jnp.stack([max_d, max_s]), jnp.stack([nan_d, nan_s]))

        @partial(jax.jit, in_shardings=(V_sh, table_sh), out_shardings=rep_sh)
        def _run_wedge(V, q_tables):
            return _wedge_kernel(V, q_tables)

        _q_conjugate_stats_cache[key] = _run_wedge
        return _run_wedge

    # Rectangular mesh (Px != Py) with pair_transpose and active antiunitary rows:
    # transpose only the single 1-q row outside shard_map so peak memory stays O(1 q).
    @partial(jax.shard_map, mesh=mesh_xy,
             in_specs=(_P(None, "x", "y"), _P(None, "x", "y"), _P(), table_specs),
             out_specs=_P(), check_vma=False)
    def _rect_one_q(w_q, src_q, i, q_tables):
        d_q, s_q, nan_d, nan_s = _one_q_local(w_q, src_q, i, q_tables)
        return _pmax_nan_safe(jnp.stack([d_q, s_q]), jnp.stack([nan_d, nan_s]))

    @partial(jax.jit, in_shardings=(V_sh, table_sh), out_shardings=rep_sh)
    def _run_rect(V, q_tables):
        idx_j = q_tables[0]
        trs_j = q_tables[2]

        def step(carry, i):
            max_vals, nan_acc = carry
            w_q = jax.lax.dynamic_slice_in_dim(V, i, 1, axis=0)
            src_q = jax.lax.dynamic_slice_in_dim(V, idx_j[i], 1, axis=0)
            src_t = jax.lax.with_sharding_constraint(jnp.swapaxes(src_q, -2, -1), V_sh)
            src_sel = jnp.where(trs_j[i], src_t, src_q)
            pair = _rect_one_q(w_q, src_sel, i, q_tables)
            is_nan = jnp.isnan(pair)
            safe_pair = jnp.where(is_nan, jnp.float64(0.0), pair)
            return (jnp.maximum(max_vals, safe_pair), nan_acc | is_nan), None

        (out, nan_any), _ = jax.lax.scan(
            step,
            (jnp.zeros((2,), dtype=jnp.float64), jnp.zeros((2,), dtype=jnp.bool_)),
            jnp.arange(nq, dtype=jnp.int32),
            unroll=1,
        )
        return jnp.where(nan_any, jnp.float64(jnp.nan), out)

    _q_conjugate_stats_cache[key] = _run_rect
    return _run_rect


_device_load_cache: dict = {}
_host_load_cache: dict = {}
_partner_cache: dict = {}
_q_conjugate_stats_cache: dict = {}


def clear_device_load_cache() -> int:
    """Release cached device-resident ``DeviceLoadTables`` entries to free GPU HBM."""
    n = len(_device_load_cache)
    if n:
        import jax
        seen: set[int] = set()
        for entry in list(_device_load_cache.values()):
            for leaf in jax.tree.leaves(entry):
                if isinstance(leaf, jax.Array) and id(leaf) not in seen:
                    seen.add(id(leaf))
                    if not leaf.is_deleted():
                        leaf.delete()
    _device_load_cache.clear()
    return n


class _WedgeKey:
    """The tables of a :class:`QirrOperator`, hashable: the pytree aux data and a cache key."""
    __slots__ = ("fields", "_hash")
    _NAMES = ("irr_idx", "sym_idx", "sym_perm", "L_table", "q_irr_frac", "full_rows")

    def __init__(self, op):
        arrays = tuple(np.ascontiguousarray(getattr(op, n)) for n in self._NAMES)
        self.fields = arrays + (int(op.n_sym_spatial), str(op.trs_rule))
        self._hash = hash(tuple(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()
                                for a in arrays) + self.fields[len(arrays):])

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, _WedgeKey) or self._hash != other._hash:
            return False
        n = len(self._NAMES)
        return (self.fields[n:] == other.fields[n:]
                and all(a.dtype == b.dtype and np.array_equal(a, b)
                        for a, b in zip(self.fields[:n], other.fields[:n])))

    def rebuild(self, values, load=None):
        n = len(self._NAMES)
        kw = dict(zip(self._NAMES, self.fields[:n]))
        return QirrOperator(values=values, n_sym_spatial=self.fields[n],
                            trs_rule=self.fields[n + 1], load=load, **kw)


# A pytree whose leaves are the values (and the device load tables, when
# attached): a jitted consumer takes the operator as an argument, its host
# tables as static structure and its device tables as arguments.
def _flatten(op):
    if op.load is None:
        return (op.values,), (_WedgeKey(op), False)
    return (op.values, *op.load), (_WedgeKey(op), True)


def _unflatten(aux, leaves):
    key, has_load = aux
    return key.rebuild(leaves[0], DeviceLoadTables(*leaves[1:]) if has_load else None)


jax.tree_util.register_pytree_node(QirrOperator, _flatten, _unflatten)

