"""Directed k-edge tables and the canonical band-matrix symmetry action.

The table builder is pure NumPy metadata.  It maps compact directed edges
onto a full, possibly shifted and anisotropic, uniform k-grid; the matrix
action applies the one unitary/antiunitary band-basis algebra.  No
wavefunction or object-specific policy lives here.

Expected table cost is ``O(n_k*n_sym + n_k*n_target*n_source_step)`` host
integer work.  The action never gathers a band matrix: JAX operands retain
the caller's sharding and endpoint sewing products lower on that layout.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


_EDGE_DOC = "docs/services/symmetry_maps.md#directed-band-matrix-edges"
_Q_STENCIL_DOC = "docs/services/symmetry_maps.md#q-stencil-orbits"


def _refuse(rule, got, want, fix):
    raise ValueError(
        f"directed_edge_orbit_table [{rule}]: got {got}; want {want}; "
        f"fix: {fix}; see {_EDGE_DOC}.")


def _action_refuse(rule, got, want, fix):
    raise ValueError(
        f"apply_band_matrix_symmetry [{rule}]: got {got}; want {want}; "
        f"fix: {fix}; see {_EDGE_DOC}.")


def _q_refuse(rule, got, want, fix):
    raise ValueError(
        f"q_stencil_orbit_table [{rule}]: got {got}; want {want}; "
        f"fix: {fix}; see {_Q_STENCIL_DOC}."
    )


def _integer_array(name, value, shape_tail=None):
    raw = np.asarray(value)
    if shape_tail and (raw.ndim < len(shape_tail)
                       or tuple(raw.shape[-len(shape_tail):]) != shape_tail):
        _refuse(
            "PT-EDGE-SHAPE", f"{name}.shape={raw.shape}",
            f"{name}.shape ending in {shape_tail}",
            "pass the documented pure-array table operands",
        )
    rounded = np.rint(raw)
    if not np.allclose(raw, rounded, rtol=0.0, atol=1.0e-12):
        _refuse(
            "PT-EDGE-INTEGER", f"noninteger {name}",
            f"integer-valued {name}",
            "express reciprocal operations and mesh steps in integer coordinates",
        )
    return rounded.astype(np.int64)


def _validate_steps(name, steps):
    out = _integer_array(name, steps, (3,))
    if out.ndim != 2 or out.shape[0] == 0:
        _refuse(
            "PT-EDGE-SHAPE", f"{name}.shape={out.shape}",
            f"{name}.shape=(n_{name}, 3) with n_{name}>0",
            "pass one row per directed mesh step",
        )
    if np.any(np.all(out == 0, axis=1)):
        bad = int(np.where(np.all(out == 0, axis=1))[0][0])
        _refuse(
            "PT-EDGE-NONPERMUTATION",
            f"{name}[{bad}]={out[bad].tolist()}",
            "nonzero integer mesh steps whose signed stencil is closed under the reciprocal point group",
            "remove the zero displacement from the step stencil",
        )
    keys = [tuple(int(x) for x in row) for row in out]
    if len(set(keys)) != len(keys):
        _refuse(
            "PT-EDGE-CONFLICT", f"duplicate rows in {name}: {keys}",
            "one stored value per directed source step",
            "remove the duplicate direction so an image has one source",
        )
    return out


def _signed_closure(steps):
    rows = []
    seen = set()
    for row in np.concatenate([steps, -steps], axis=0):
        key = tuple(int(x) for x in row)
        if key not in seen:
            rows.append(row)
            seen.add(key)
    return np.asarray(rows, dtype=np.int64)


def _grid_rows(kgrid):
    axes = [np.arange(int(n), dtype=np.int64) for n in kgrid]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _flat_ids(rows, kgrid):
    rows = np.asarray(rows, dtype=np.int64) % kgrid[None, :]
    return ((rows[:, 0] * kgrid[1] + rows[:, 1]) * kgrid[2]
            + rows[:, 2]).astype(np.int64)


def _shifted_grid_permutations(kgrid, kgrid_shift, sym_mats_k, *, active_rows=None):
    """Return ``perm[s, k]`` after exact shifted-grid validation."""
    full = _grid_rows(kgrid)
    coords = (full + kgrid_shift[None, :]) / kgrid[None, :]
    perms = np.full((sym_mats_k.shape[0], full.shape[0]), -1, dtype=np.int32)
    row_ids = (range(sym_mats_k.shape[0]) if active_rows is None
               else [int(r) for r in active_rows])
    for isym in row_ids:
        sym = sym_mats_k[isym]
        raw = (coords @ sym.T) * kgrid[None, :] - kgrid_shift[None, :]
        rounded = np.rint(raw)
        residual = float(np.max(np.abs(raw - rounded)))
        if residual > 1.0e-10:
            _refuse(
                "PT-EDGE-NONPERMUTATION",
                f"sym_mats_k[{isym}] misses shifted grid by {residual:.3e}",
                "every symmetry row to permute the shifted full k-grid exactly",
                "use a symmetry-compatible kgrid/kgrid_shift or disable this reduction",
            )
        ids = _flat_ids(rounded.astype(np.int64), kgrid)
        if np.unique(ids).size != full.shape[0]:
            _refuse(
                "PT-EDGE-NONPERMUTATION",
                f"sym_mats_k[{isym}] has {np.unique(ids).size} images for "
                f"{full.shape[0]} grid points",
                "a bijective full-grid permutation",
                "remove the singular/incommensurate symmetry row",
            )
        perms[isym] = ids.astype(np.int32)
    return perms


def _mapped_step(step, sym, kgrid, *, isym):
    fractional = np.asarray(step, dtype=np.float64) / kgrid
    raw = (sym @ fractional) * kgrid
    rounded = np.rint(raw)
    residual = float(np.max(np.abs(raw - rounded)))
    if residual > 1.0e-10:
        _refuse(
            "PT-EDGE-NONPERMUTATION",
            f"sym_mats_k[{isym}] maps step {np.asarray(step).tolist()} to "
            f"noninteger mesh displacement {raw.tolist()}",
            "a signed elementary mesh-step permutation",
            "store the full commensurate step orbit or disable this symmetry reduction",
        )
    return rounded.astype(np.int64)


def q_stencil_orbit_table(
    *,
    kgrid,
    sym_mats_k,
    irr_idx_q,
    sym_idx_q,
    seed_steps,
    n_sym_spatial,
    active_symmetry_rows,
):
    """Close and symmetry-reduce a compact finite-q stencil.

    This is q-only metadata. It deliberately does not act on a transition
    matrix at fixed k: a finite-q polarizability is first summed over the full
    k grid at each returned ``source_step``. The resulting scalar, vector or
    tensor response may then be unfolded to ``target_steps`` with
    :func:`apply_band_matrix_symmetry`; Cartesian wings obtain
    ``component_mix`` from ``SymMaps.cartesian_action``.

    ``seed_steps`` need not already be closed under the crystal point group.
    The service adds their exact integer images and records which seeds
    generated each target. Points that alias modulo the mesh are refused:
    first/second-neighbour data cannot be distinguished on such a grid.
    """
    kg = _integer_array("kgrid", kgrid, (3,)).reshape(-1)
    if kg.shape != (3,) or np.any(kg <= 0):
        _q_refuse("WAV-Q-SHAPE", f"kgrid={kg.tolist()}",
                  "three positive grid extents", "pass the WFN kgrid")
    syms = _integer_array("sym_mats_k", sym_mats_k, (3, 3))
    nss = int(n_sym_spatial)
    if syms.ndim != 3 or nss <= 0 or syms.shape[0] not in (nss, 2 * nss):
        _q_refuse(
            "WAV-Q-SYM",
            f"sym_mats_k.shape={syms.shape}, n_sym_spatial={nss}",
            "the SymMaps spatial table, optionally followed by its TRS half",
            "pass SymMaps.sym_mats_k and wfn.ntran")
    if syms.shape[0] == 2 * nss and not np.array_equal(
            syms[nss:], -syms[:nss]):
        _q_refuse("WAV-Q-TRS", "antiunitary rows are not -spatial rows",
                  "the SymMaps [S, -S] layout",
                  "do not reorder SymMaps.sym_mats_k")
    search_ids = _integer_array(
        "active_symmetry_rows", active_symmetry_rows).reshape(-1)
    if (search_ids.size == 0
            or np.unique(search_ids).size != search_ids.size
            or np.any(search_ids < 0)
            or np.any(search_ids >= syms.shape[0])):
        _q_refuse(
            "WAV-Q-ACTIVE-SYM", search_ids.tolist(),
            f"a nonempty unique subset of [0,{syms.shape[0]})",
            "pass SymMaps.active_symmetry_rows")
    search = syms[search_ids]
    seeds = _integer_array("seed_steps", seed_steps, (3,))
    if seeds.ndim != 2 or seeds.shape[0] == 0:
        _q_refuse("WAV-Q-SHAPE", f"seed_steps.shape={seeds.shape}",
                  "seed_steps.shape=(n_seed,3), n_seed>0",
                  "pass the enabled first/second-neighbour directions")
    if np.any(np.all(seeds == 0, axis=1)):
        _q_refuse("WAV-Q-ZERO", "seed_steps contains q=0",
                  "nonzero neighbours only",
                  "handle Gamma through the analytic head")
    seed_keys = [tuple(int(x) for x in row) for row in seeds]
    if len(set(seed_keys)) != len(seed_keys):
        _q_refuse("WAV-Q-DUPLICATE", f"duplicate seed_steps={seed_keys}",
                  "one row per seed direction",
                  "deduplicate the caller's stencil")

    target_for_key = {}
    seed_membership = {}
    for iseed, seed in enumerate(seeds):
        for local_sym, sym in enumerate(search):
            isym = int(search_ids[local_sym])
            mapped = _mapped_step(seed, sym, kg, isym=isym)
            key = tuple(int(x) for x in mapped)
            target_for_key.setdefault(key, mapped)
            seed_membership.setdefault(key, set()).add(int(iseed))
    target_keys = sorted(target_for_key)
    targets = np.asarray(
        [target_for_key[key] for key in target_keys], dtype=np.int64)
    target_ids = _flat_ids(targets, kg)
    if np.unique(target_ids).size != target_ids.size:
        collisions = {}
        for row, iq in zip(targets, target_ids):
            collisions.setdefault(int(iq), []).append(row.tolist())
        collisions = {
            key: rows for key, rows in collisions.items() if len(rows) > 1}
        _q_refuse(
            "WAV-Q-ALIAS", collisions,
            "distinct stencil points modulo the k mesh",
            "use a denser kgrid (second neighbours require at least five "
            "points per active axis)")

    nk = int(np.prod(kg))
    irr = _integer_array("irr_idx_q", irr_idx_q).reshape(-1)
    sidx = _integer_array("sym_idx_q", sym_idx_q).reshape(-1)
    if irr.shape != (nk,) or sidx.shape != (nk,):
        _q_refuse("WAV-Q-TABLE",
                  f"irr_idx_q={irr.shape}, sym_idx_q={sidx.shape}",
                  f"both q tables to have shape ({nk},)",
                  "pass the q tables from the same SymMaps instance")
    allowed_sidx = np.isin(sidx, search_ids)
    if not np.all(allowed_sidx):
        bad = int(np.where(~allowed_sidx)[0][0])
        _q_refuse("WAV-Q-TRS", f"sym_idx_q[{bad}]={int(sidx[bad])}",
                  f"an allowed symmetry row in {search_ids.tolist()}",
                  "pass active rows from the same SymMaps instance")

    groups = irr[target_ids]
    unique_groups = []
    for group in groups:
        if int(group) not in unique_groups:
            unique_groups.append(int(group))

    # Use the exact global q-IBZ representatives already chosen by SymMaps.
    # Because target_steps is a complete orbit closure, every canonical row
    # must be in this stencil; a missing one means the tables disagree.
    source_ids = np.asarray(
        [int(np.where(irr == group)[0][0]) for group in unique_groups],
        dtype=np.int32)
    target_row_for_id = {
        int(full_id): row for row, full_id in enumerate(target_ids)}
    missing = [int(full_id) for full_id in source_ids
               if int(full_id) not in target_row_for_id]
    if missing:
        _q_refuse(
            "WAV-Q-INCOMPLETE", f"canonical q ids {missing} are outside closure",
            "every selected SymMaps q-IBZ representative in target_steps",
            "pass the full symmetry closure generated from this SymMaps table")
    source_target_row = np.asarray(
        [target_row_for_id[int(full_id)] for full_id in source_ids],
        dtype=np.int32)
    source_steps = targets[source_target_row]
    group_to_source = {group: row for row, group in enumerate(unique_groups)}
    target_source_row = np.asarray(
        [group_to_source[int(group)] for group in groups], dtype=np.int32)
    target_sym = sidx[target_ids].astype(np.int32)

    for itarget, target in enumerate(targets):
        source = source_steps[target_source_row[itarget]]
        isym = int(target_sym[itarget])
        mapped = _mapped_step(source, syms[isym], kg, isym=isym)
        if not np.array_equal(np.mod(mapped, kg), np.mod(target, kg)):
            _q_refuse(
                "WAV-Q-INCOMPLETE",
                f"source={source.tolist()}, target={target.tolist()}, "
                f"sym_idx_q={isym}",
                "the canonical SymMaps q action to map source onto target",
                "rebuild the q tables and stencil from the same WFN symmetry")

    membership = np.zeros((targets.shape[0], seeds.shape[0]), dtype=np.bool_)
    for itarget, key in enumerate(target_keys):
        membership[itarget, list(seed_membership[key])] = True
    return {
        "source_steps": source_steps.astype(np.int32),
        "source_full_ids": source_ids.astype(np.int32),
        "source_target_row": source_target_row,
        "target_steps": targets.astype(np.int32),
        "target_full_ids": target_ids.astype(np.int32),
        "source_irr_idx": np.asarray(unique_groups, dtype=np.int32),
        "target_source_row": target_source_row,
        "target_sym_idx": target_sym,
        "target_antiunitary": (target_sym >= nss),
        "target_seed_mask": membership,
        "kgrid": kg.astype(np.int32),
    }


def _build_minimal_edge_orbits(
    *,
    kg,
    shift,
    syms,
    nss,
    active_rows,
    perms,
    mapped_steps,
    source_steps_i,
    target_steps_i,
    target_start,
    target_end,
    preferred_starts=None,
):
    """Partition all full-grid target edges into minimal orbits under G x {fwd, rev}."""
    nk = int(np.prod(kg))
    n_target = int(target_steps_i.shape[0])
    shape = (nk, n_target)

    source_step_to_dir = {
        tuple(int(x) for x in row): j for j, row in enumerate(source_steps_i)
    }
    target_step_to_dir = {
        tuple(int(x) for x in row): d for d, row in enumerate(target_steps_i)
    }
    eye3 = np.eye(3, dtype=np.int64)
    # Order operations: identity first, then spatial (< nss), then antiunitary (>= nss),
    # so exact self-reversals prefer identity + reverse=True over antiunitary sewing.
    id_ops = [int(g) for g in active_rows if int(g) < nss and np.array_equal(syms[int(g)], eye3)]
    sp_ops = [int(g) for g in active_rows if int(g) < nss and int(g) not in id_ops]
    tr_ops = [int(g) for g in active_rows if int(g) >= nss]
    search_ops = id_ops + sorted(sp_ops) + sorted(tr_ops)

    # Pre-index mapped step -> target direction for fast O(1) orbit flooding.
    fwd_td_of = np.full((syms.shape[0], source_steps_i.shape[0]), -1, dtype=np.int32)
    rev_td_of = np.full((syms.shape[0], source_steps_i.shape[0]), -1, dtype=np.int32)
    for g in search_ops:
        for j in range(source_steps_i.shape[0]):
            m = mapped_steps[g, j]
            td_f = target_step_to_dir.get(tuple(int(x) for x in m))
            if td_f is not None:
                fwd_td_of[g, j] = td_f
            td_r = target_step_to_dir.get(tuple(int(-x) for x in m))
            if td_r is not None:
                rev_td_of[g, j] = td_r

    if preferred_starts is not None:
        pref_list = [int(k) for k in preferred_starts]
        pref_set = set(pref_list)
        k_visit = pref_list + [k for k in range(nk) if k not in pref_set]
    else:
        k_visit = list(range(nk))
    d_in_src = [d for d in range(n_target)
                if tuple(int(x) for x in target_steps_i[d]) in source_step_to_dir]
    d_other = [d for d in range(n_target) if d not in d_in_src]
    d_visit = d_in_src + d_other

    covered = np.zeros(shape, dtype=np.bool_)
    orbit_idx = np.full(shape, -1, dtype=np.int32)
    source_direction = np.full(shape, -1, dtype=np.int32)
    sym_idx = np.full(shape, -1, dtype=np.int32)
    reverse = np.zeros(shape, dtype=np.bool_)
    stored_start = np.full(shape, -1, dtype=np.int32)
    stored_end = np.full(shape, -1, dtype=np.int32)

    rep_starts: list[int] = []
    rep_ends: list[int] = []
    rep_dirs: list[int] = []
    rep_steps: list[np.ndarray] = []

    for k0 in k_visit:
        for d in d_visit:
            if covered[k0, d]:
                continue
            tkey = tuple(int(x) for x in target_steps_i[d])
            if tkey in source_step_to_dir:
                rep_k = k0
                rep_dir = source_step_to_dir[tkey]
                rep_end = int(target_end[k0, d])
            else:
                neg_key = tuple(-x for x in tkey)
                if neg_key not in source_step_to_dir:
                    _refuse(
                        "PT-EDGE-INCOMPLETE",
                        f"target_steps[{d}]={target_steps_i[d].tolist()} not in +/-source_steps",
                        "every target step to lie in the signed closure of source_steps",
                        "include the missing direction in source_steps",
                    )
                rep_k = int(target_end[k0, d])
                rep_dir = source_step_to_dir[neg_key]
                rep_end = k0

            orb = len(rep_starts)
            rep_starts.append(rep_k)
            rep_ends.append(rep_end)
            rep_dirs.append(rep_dir)
            rep_steps.append(source_steps_i[rep_dir].copy())

            for g in search_ops:
                td_f = int(fwd_td_of[g, rep_dir])
                if td_f >= 0:
                    img_k0 = int(perms[g, rep_k])
                    if not covered[img_k0, td_f]:
                        if int(perms[g, rep_end]) == int(target_end[img_k0, td_f]):
                            covered[img_k0, td_f] = True
                            orbit_idx[img_k0, td_f] = orb
                            source_direction[img_k0, td_f] = rep_dir
                            sym_idx[img_k0, td_f] = g
                            reverse[img_k0, td_f] = False
                            stored_start[img_k0, td_f] = rep_k
                            stored_end[img_k0, td_f] = rep_end
                td_r = int(rev_td_of[g, rep_dir])
                if td_r >= 0:
                    img_k0 = int(perms[g, rep_end])
                    if not covered[img_k0, td_r]:
                        if int(perms[g, rep_k]) == int(target_end[img_k0, td_r]):
                            covered[img_k0, td_r] = True
                            orbit_idx[img_k0, td_r] = orb
                            source_direction[img_k0, td_r] = rep_dir
                            sym_idx[img_k0, td_r] = g
                            reverse[img_k0, td_r] = True
                            stored_start[img_k0, td_r] = rep_k
                            stored_end[img_k0, td_r] = rep_end

    if not np.all(covered):
        flat_bad = int(np.argmax((~covered).ravel()))
        k_bad, d_bad = divmod(flat_bad, n_target)
        _refuse(
            "PT-EDGE-INCOMPLETE",
            f"minimal orbit cover missed target edge ({k_bad}->{int(target_end[k_bad, d_bad])}, "
            f"step={target_steps_i[d_bad].tolist()})",
            "complete directed-edge orbit coverage under active_symmetry_rows",
            "ensure active_symmetry_rows contains the identity operation and closes the stencil",
        )

    n_orbits = len(rep_starts)
    chosen_steps = source_steps_i[source_direction]
    source_step = np.where(reverse[:, :, None], -chosen_steps, chosen_steps).astype(np.int32)
    source_start = np.where(reverse, stored_end, stored_start).astype(np.int32)
    source_end = np.where(reverse, stored_start, stored_end).astype(np.int32)
    orb_weights = np.bincount(orbit_idx.ravel(), minlength=n_orbits).astype(np.int32)
    return {
        "source_row": orbit_idx,
        "source_direction": source_direction,
        "sym_idx": sym_idx,
        "reverse": reverse,
        "antiunitary": (sym_idx >= nss),
        "stored_start_full": stored_start,
        "stored_end_full": stored_end,
        "source_start_full": source_start,
        "source_end_full": source_end,
        "source_step": source_step,
        "target_start_full": target_start,
        "target_end_full": target_end,
        "source_steps": source_steps_i.astype(np.int32),
        "target_steps": target_steps_i.astype(np.int32),
        "kgrid": kg.astype(np.int32),
        "kgrid_shift": shift.copy(),
        "n_orbits": int(n_orbits),
        "orbit_idx": orbit_idx,
        "orbit_rep_start_full": np.asarray(rep_starts, dtype=np.int32),
        "orbit_rep_end_full": np.asarray(rep_ends, dtype=np.int32),
        "orbit_rep_direction": np.asarray(rep_dirs, dtype=np.int32),
        "orbit_rep_step": np.asarray(rep_steps, dtype=np.int32).reshape(n_orbits, 3),
        "orbit_weights": orb_weights,
    }


def directed_edge_orbit_table(
    *,
    kgrid,
    kgrid_shift,
    sym_mats_k,
    irr_idx_k=None,
    sym_idx_k=None,
    source_full_ids=None,
    source_steps,
    n_sym_spatial,
    target_steps=None,
    active_symmetry_rows=None,
    minimal_orbits=False,
):
    """Build the full-grid lookup for compact directed band-matrix links.

    Supports arbitrary nonzero integer stencils whose normalized displacements
    ``{+/- step / kgrid}`` are closed under the reciprocal point group,
    including Marzari-Vanderbilt shells on bcc, fcc, and hexagonal cells
    (e.g. ``(1,1,0)``, ``(1,0,-1)``, ``(1,1,1)``, ``(1,-1,0)``).

    Two modes:

    * **Canonical-endpoint mode** (default when ``source_full_ids`` is given
      and ``minimal_orbits=False``): a stored ``L[kbar, j]`` belongs to the
      edge ``source_full_ids[kbar] -> source_full_ids[kbar] + source_steps[j]``.
      For every requested full-grid edge this uses the frozen point-map row
      ``(irr_idx_k[start], sym_idx_k[start])``, or if reversed, the endpoint's
      frozen point-map row and the adjoint of that stored forward link.
    * **Minimal-orbit mode** (``minimal_orbits=True`` or ``source_full_ids is
      None``): partitions all requested directed edges ``(k_full, target_step)``
      into disjoint minimal orbits under ``active_symmetry_rows`` composed with
      edge reversal ``(k0, k1) <-> (k1, k0)``. Handles Marzari-Vanderbilt shells
      and TRS-reversed edges cleanly without ``PT-EDGE-INCOMPLETE``, returning
      the minimal orbit representatives ``orbit_rep_start_full``,
      ``orbit_rep_end_full``, ``orbit_rep_direction``, ``orbit_rep_step``,
      ``orbit_idx``, ``orbit_weights``, and ``n_orbits`` in addition to all
      standard lookup fields.

    Parameters
    ----------
    kgrid : array-like, shape (3,)
        Uniform k-grid extents along reduced reciprocal axes.
    kgrid_shift : array-like, shape (3,)
        Shift in mesh-index units: point ``n`` is
        ``(n + kgrid_shift) / kgrid``.
    sym_mats_k : array-like, shape (n_sym, 3, 3)
        Reciprocal-coordinate operations.  TRS rows use ``[S, -S]``.
    irr_idx_k, sym_idx_k : array-like, shape (n_k_full,), optional
        Canonical full-grid point tables from :class:`SymMaps`. Required in
        canonical-endpoint mode; optional in minimal-orbit mode.
    source_full_ids : array-like, shape (n_source,), optional
        Exact full-grid row of each stored source k. When ``None`` (or when
        ``minimal_orbits=True``), minimal directed-edge orbits are emitted.
    source_steps : array-like, shape (n_source_step, 3)
        Stored nonzero integer mesh directions closed under ``+/- S``.
    n_sym_spatial : int
        Number of unitary rows at the front of ``sym_mats_k``.
    target_steps : array-like, shape (n_target_step, 3), optional
        Requested directions.  Default: signed closure of ``source_steps``.
    active_symmetry_rows : array-like, shape (n_active,), optional
        Authorized canonical symmetry rows (e.g. ``SymMaps.active_symmetry_rows``).
        Defaults to all rows of ``sym_mats_k``.
    minimal_orbits : bool, default=False
        If True, partition target edges into minimal symmetry + reversal orbits.

    Returns
    -------
    table : dict[str, numpy.ndarray]
        Dense fields ``source_row``, ``source_direction``, ``sym_idx``,
        ``reverse``, ``antiunitary``, ``stored_start_full``,
        ``stored_end_full``, ``source_start_full``, ``source_end_full``,
        ``source_step``, ``target_start_full`` and ``target_end_full`` are
        indexed by ``(k_full, target_direction)``.  ``source_steps`` and
        ``target_steps`` record the constant direction vocabulary.

        ``source_start/end`` are oriented after ``reverse``;
        ``stored_start/end`` name the endpoints whose sewing matrices go to
        :func:`apply_band_matrix_symmetry`.

    Notes
    -----
    The table is exact integer metadata.  Endpoint sewing has value-level,
    not bit-exact, parity because distributed GEMMs may differ at roundoff.
    The identity-sewing action has exact parity with :func:`star_broadcast`.
    """
    kg = _integer_array("kgrid", kgrid, (3,)).reshape(-1)
    if kg.shape != (3,) or np.any(kg <= 0):
        _refuse(
            "PT-EDGE-SHAPE", f"kgrid={kg.tolist()}",
            "three positive grid extents",
            "pass the WFN kgrid without folding or sorting axes",
        )
    shift = np.asarray(kgrid_shift, dtype=np.float64)
    if shift.shape != (3,) or not np.all(np.isfinite(shift)):
        _refuse(
            "PT-EDGE-SHAPE", f"kgrid_shift.shape={shift.shape}",
            "three finite mesh-index shifts",
            "pass the WFN shift in mesh-index units",
        )
    syms = _integer_array("sym_mats_k", sym_mats_k, (3, 3))
    if syms.ndim != 3 or syms.shape[0] == 0:
        _refuse(
            "PT-EDGE-SHAPE", f"sym_mats_k.shape={syms.shape}",
            "sym_mats_k.shape=(n_sym, 3, 3)",
            "pass the canonical reciprocal-operation table",
        )
    nss = int(n_sym_spatial)
    if nss <= 0 or syms.shape[0] not in (nss, 2 * nss):
        _refuse(
            "PT-EDGE-TRS-LAYOUT",
            f"n_sym={syms.shape[0]}, n_sym_spatial={nss}",
            "n_sym == n_sym_spatial or 2*n_sym_spatial",
            "use SymMaps.sym_mats_k and its spatial operation count",
        )
    if syms.shape[0] == 2 * nss and not np.array_equal(
            syms[nss:], -syms[:nss]):
        _refuse(
            "PT-EDGE-TRS-LAYOUT", "antiunitary rows are not -spatial rows",
            "the service [S, -S] TRS augmentation convention",
            "build sym_mats_k through SymMaps rather than reordering it",
        )

    if active_symmetry_rows is None:
        active_rows = np.arange(syms.shape[0], dtype=np.int64)
    else:
        active_rows = _integer_array(
            "active_symmetry_rows", active_symmetry_rows).reshape(-1)
        if (active_rows.size == 0
                or np.unique(active_rows).size != active_rows.size
                or np.any(active_rows < 0)
                or np.any(active_rows >= syms.shape[0])):
            _refuse(
                "PT-EDGE-SOURCE",
                f"active_symmetry_rows={active_rows.tolist()}",
                f"a nonempty unique subset of [0, {syms.shape[0]})",
                "pass SymMaps.active_symmetry_rows",
            )

    source_steps_i = _validate_steps("source_steps", source_steps)
    target_steps_i = (_signed_closure(source_steps_i) if target_steps is None
                      else _validate_steps("target_steps", target_steps))
    signed_source = {tuple(int(x) for x in row)
                     for row in _signed_closure(source_steps_i)}
    mapped_steps = np.zeros(
        (syms.shape[0], source_steps_i.shape[0], 3), dtype=np.int64)
    for isym in active_rows:
        sym = syms[int(isym)]
        for idir, step in enumerate(source_steps_i):
            mapped = _mapped_step(step, sym, kg, isym=int(isym))
            mapped_steps[int(isym), idir] = mapped
            if tuple(int(x) for x in mapped) not in signed_source:
                _refuse(
                    "PT-EDGE-NONPERMUTATION",
                    f"sym_mats_k[{int(isym)}] maps {step.tolist()} to "
                    f"{mapped.tolist()}",
                    f"a signed permutation of source_steps={source_steps_i.tolist()}",
                    "use a step stencil closed under +/-S for this point group "
                    "or disable link symmetry reduction",
                )

    perms = _shifted_grid_permutations(
        kg, shift, syms,
        active_rows=(None if active_symmetry_rows is None else active_rows),
    )
    nk = int(np.prod(kg))
    n_target = target_steps_i.shape[0]
    shape = (nk, n_target)
    target_start = np.broadcast_to(
        np.arange(nk, dtype=np.int32)[:, None], shape).copy()
    grid_rows = _grid_rows(kg)
    shifted_by_target = np.asarray([
        _flat_ids(grid_rows + step[None, :], kg).astype(np.int32)
        for step in target_steps_i
    ])
    target_end = shifted_by_target.T.astype(np.int32)

    use_minimal = bool(minimal_orbits) or (source_full_ids is None)
    if use_minimal:
        preferred = None
        if source_full_ids is not None:
            src_ids = _integer_array("source_full_ids", source_full_ids).reshape(-1)
            if src_ids.size == 0 or np.any(src_ids < 0) or np.any(src_ids >= nk):
                _refuse(
                    "PT-EDGE-SOURCE",
                    f"source_full_ids={src_ids.tolist()} for nk={nk}",
                    "one in-range exact full-grid id per compact source row",
                    "pass SymMaps.kirr_fullids from the same WFN grid",
                )
            preferred = src_ids
        return _build_minimal_edge_orbits(
            kg=kg, shift=shift, syms=syms, nss=nss,
            active_rows=active_rows, perms=perms, mapped_steps=mapped_steps,
            source_steps_i=source_steps_i, target_steps_i=target_steps_i,
            target_start=target_start, target_end=target_end,
            preferred_starts=preferred,
        )

    if irr_idx_k is None or sym_idx_k is None:
        _refuse(
            "PT-EDGE-SHAPE",
            f"irr_idx_k={irr_idx_k is not None}, sym_idx_k={sym_idx_k is not None}",
            "both irr_idx_k and sym_idx_k in canonical-endpoint mode",
            "pass SymMaps.irr_idx_k and sym_idx_k, or set minimal_orbits=True",
        )
    irr = _integer_array("irr_idx_k", irr_idx_k).reshape(-1)
    sidx = _integer_array("sym_idx_k", sym_idx_k).reshape(-1)
    src_ids = _integer_array("source_full_ids", source_full_ids).reshape(-1)
    if irr.shape != (nk,) or sidx.shape != (nk,):
        _refuse(
            "PT-EDGE-SHAPE",
            f"irr_idx_k.shape={irr.shape}, sym_idx_k.shape={sidx.shape}, nk={nk}",
            "both point-map arrays to have shape (prod(kgrid),)",
            "pass the canonical full-grid SymMaps arrays",
        )
    if src_ids.size == 0 or np.any(src_ids < 0) or np.any(src_ids >= nk):
        _refuse(
            "PT-EDGE-SOURCE",
            f"source_full_ids={src_ids.tolist()} for nk={nk}",
            "one in-range exact full-grid id per compact source row",
            "pass SymMaps.kirr_fullids from the same WFN grid",
        )
    if np.unique(src_ids).size != src_ids.size:
        _refuse(
            "PT-EDGE-CONFLICT", f"source_full_ids={src_ids.tolist()}",
            "distinct exact source representatives",
            "remove duplicate compact source rows",
        )
    if np.any(irr < 0) or np.any(irr >= src_ids.size):
        bad = int(np.where((irr < 0) | (irr >= src_ids.size))[0][0])
        _refuse(
            "PT-EDGE-SOURCE", f"irr_idx_k[{bad}]={int(irr[bad])}",
            f"source row in [0, {src_ids.size})",
            "pair irr_idx_k with source_full_ids from the same SymMaps/WFN",
        )
    if np.any(sidx < 0) or np.any(sidx >= syms.shape[0]):
        bad = int(np.where((sidx < 0) | (sidx >= syms.shape[0]))[0][0])
        _refuse(
            "PT-EDGE-SOURCE", f"sym_idx_k[{bad}]={int(sidx[bad])}",
            f"symmetry row in [0, {syms.shape[0]})",
            "pair sym_idx_k with the same SymMaps.sym_mats_k",
        )
    canonical_images = perms[sidx, src_ids[irr]]
    if not np.array_equal(canonical_images, np.arange(nk)):
        bad = int(np.where(canonical_images != np.arange(nk))[0][0])
        _refuse(
            "PT-EDGE-SOURCE",
            f"source_full_ids[irr_idx_k[{bad}]] maps to "
            f"{int(canonical_images[bad])}, not {bad}",
            "each frozen (source row, symmetry row) to map onto its full-grid point",
            "use kirr_fullids, not the first full-BZ star occurrences",
        )

    shifted_by_source = np.asarray([
        _flat_ids(grid_rows + step[None, :], kg).astype(np.int32)
        for step in source_steps_i
    ])

    # Vectorized forward & adjoint matching over (nk, n_target, n_source).
    fwd_src_row = irr                                                # (nk,)
    fwd_isym = sidx                                                  # (nk,)
    fwd_src_start = src_ids[fwd_src_row]                             # (nk,)
    fwd_mapped = mapped_steps[fwd_isym]                              # (nk, n_src, 3)
    fwd_src_end = shifted_by_source[:, fwd_src_start].T              # (nk, n_src)
    fwd_perm_end = perms[fwd_isym[:, None], fwd_src_end]             # (nk, n_src)
    fwd_match = (
        np.all(fwd_mapped[:, None, :, :] == target_steps_i[None, :, None, :], axis=-1)
        & (fwd_perm_end[:, None, :] == target_end[:, :, None])
    )                                                                # (nk, n_tgt, n_src)
    fwd_count = fwd_match.sum(axis=-1)                               # (nk, n_tgt)

    bwd_src_row = irr[target_end]                                    # (nk, n_tgt)
    bwd_isym = sidx[target_end]                                      # (nk, n_tgt)
    bwd_src_start = src_ids[bwd_src_row]                             # (nk, n_tgt)
    bwd_mapped = mapped_steps[bwd_isym]                              # (nk, n_tgt, n_src, 3)
    bwd_src_end = shifted_by_source.T[bwd_src_start]                 # (nk, n_tgt, n_src)
    bwd_perm_end = perms[bwd_isym[:, :, None], bwd_src_end]          # (nk, n_tgt, n_src)
    bwd_match = (
        np.all(bwd_mapped == (-target_steps_i)[None, :, None, :], axis=-1)
        & (bwd_perm_end == target_start[:, :, None])
    )                                                                # (nk, n_tgt, n_src)
    bwd_count = bwd_match.sum(axis=-1)                               # (nk, n_tgt)

    bad = (fwd_count > 1) | ((fwd_count == 0) & (bwd_count != 1))
    if np.any(bad):
        flat_bad = int(np.argmax(bad.ravel()))
        target, idir = divmod(flat_bad, n_target)
        end = int(target_end[target, idir])
        tstep = target_steps_i[idir]
        fc = int(fwd_count[target, idir])
        if fc > 1:
            _refuse(
                "PT-EDGE-CONFLICT",
                f"{fc} start-canonical images for target edge "
                f"({target}->{end}, step={tstep.tolist()})",
                "exactly one source direction per target image",
                "remove duplicate/conflicting source directions",
            )
        bc = int(bwd_count[target, idir])
        if bc > 1:
            _refuse(
                "PT-EDGE-CONFLICT",
                f"{bc} endpoint-canonical images for target edge "
                f"({target}->{end}, step={tstep.tolist()})",
                "exactly one adjoint source direction per target image",
                "remove duplicate/conflicting source directions",
            )
        _refuse(
            "PT-EDGE-INCOMPLETE",
            f"no image for target edge ({target}->{end}, "
            f"step={tstep.tolist()})",
            "a start-canonical forward image or endpoint-canonical adjoint image",
            "include the missing compact source step/representative",
        )

    use_reverse = (fwd_count == 0)
    fwd_jdir = np.argmax(fwd_match, axis=-1).astype(np.int32)
    bwd_jdir = np.argmax(bwd_match, axis=-1).astype(np.int32)
    source_direction = np.where(use_reverse, bwd_jdir, fwd_jdir).astype(np.int32)
    source_row = np.where(use_reverse, bwd_src_row, fwd_src_row[:, None]).astype(np.int32)
    sym_idx = np.where(use_reverse, bwd_isym, fwd_isym[:, None]).astype(np.int32)
    reverse = use_reverse.astype(np.bool_)
    stored_start = np.where(use_reverse, bwd_src_start, fwd_src_start[:, None]).astype(np.int32)
    fwd_chosen_end = fwd_src_end[np.arange(nk)[:, None], fwd_jdir]
    bwd_chosen_end = np.take_along_axis(bwd_src_end, bwd_jdir[:, :, None], axis=-1)[..., 0]
    stored_end = np.where(use_reverse, bwd_chosen_end, fwd_chosen_end).astype(np.int32)
    chosen_steps = source_steps_i[source_direction]
    source_step = np.where(use_reverse[:, :, None], -chosen_steps, chosen_steps).astype(np.int32)

    source_start = np.where(reverse, stored_end, stored_start).astype(np.int32)
    source_end = np.where(reverse, stored_start, stored_end).astype(np.int32)
    return {
        "source_row": source_row,
        "source_direction": source_direction,
        "sym_idx": sym_idx,
        "reverse": reverse,
        "antiunitary": (sym_idx >= nss),
        "stored_start_full": stored_start,
        "stored_end_full": stored_end,
        "source_start_full": source_start,
        "source_end_full": source_end,
        "source_step": source_step,
        "target_start_full": target_start,
        "target_end_full": target_end,
        "source_steps": source_steps_i.astype(np.int32),
        "target_steps": target_steps_i.astype(np.int32),
        "kgrid": kg.astype(np.int32),
        "kgrid_shift": shift.copy(),
    }


def _is_jax_value(value):
    return isinstance(value, (jax.Array, jax.core.Tracer))


def _where_flag(flag, if_true, if_false, xp):
    cond = xp.asarray(flag, dtype=bool)
    while cond.ndim < if_true.ndim:
        cond = xp.expand_dims(cond, axis=-1)
    return xp.where(cond, if_true, if_false)


def _adjoint(matrix, xp):
    return xp.swapaxes(xp.conj(matrix), -1, -2)


def apply_band_matrix_symmetry(
    matrix,
    *,
    antiunitary=False,
    reverse=False,
    sewing_start=None,
    sewing_end=None,
    component_mix=None,
    component_axis=-3,
):
    """Apply the generic endpoint-sewn symmetry action to band matrices.

    For a directed edge matrix ``M(k0, k1)``, the unitary action is
    ``M(gk0, gk1) = B_g(k0) M(k0, k1) B_g(k1)^dagger``.
    ``antiunitary`` conjugates ``M`` (never transposes a non-Hermitian link).
    ``reverse`` takes its adjoint and swaps endpoint sewings, so
    ``sewing_start/end`` always refer to the STORED link endpoints.

    Flags may be scalars or arrays broadcast over leading batch axes.  If
    supplied, ``component_mix[..., out, in]`` mixes one explicit non-band
    component axis after the band-space action.

    Parameters
    ----------
    matrix : numpy.ndarray or jax.Array
        Shape ``(..., n_band, n_band)`` when sewing, reversal, or component
        mixing is used.  With only ``antiunitary`` it may have arbitrary
        trailing shape; that identity-sewing path is shared by
        :func:`star_broadcast`.
    antiunitary, reverse : bool or array-like
        Flags broadcast over leading batch axes.
    sewing_start, sewing_end : array-like, optional
        Endpoint matrices broadcastable to ``(..., n_band, n_band)``.
    component_mix : array-like, optional
        Shape ``(n_out, n_in)`` or ``(..., n_out, n_in)``.
    component_axis : int, default=-3
        Component axis; the final two axes are band axes.

    Returns
    -------
    numpy.ndarray or jax.Array
        Transformed matrix, without a host/device conversion.
    """
    jax_operands = (matrix, antiunitary, reverse, sewing_start, sewing_end,
                    component_mix)
    xp = jnp if any(_is_jax_value(value) for value in jax_operands) else np
    out = xp.asarray(matrix)
    reverse_is_array = _is_jax_value(reverse) or np.ndim(reverse) > 0
    reverse_any = (True if _is_jax_value(reverse)
                   else bool(np.any(np.asarray(reverse))))
    if reverse_is_array and reverse_any:
        if out.ndim < 2:
            _action_refuse(
                "PT-ACTION-SHAPE", f"matrix.ndim={out.ndim}",
                "two trailing band axes for batched reverse",
                "pass (..., n_band, n_band) matrices or disable reverse",
            )
        reversed_out = _adjoint(out, xp)
        if reversed_out.shape != out.shape:
            _action_refuse(
                "PT-ACTION-SHAPE", f"band axes={out.shape[-2:]}",
                "equal global band extents for mixed reverse flags",
                "use one square manifold or split forward/reverse batches",
            )
        out = _where_flag(reverse, reversed_out, out, xp)
    elif reverse_any:
        if out.ndim < 2:
            _action_refuse(
                "PT-ACTION-SHAPE", f"matrix.ndim={out.ndim}",
                "two trailing band axes for reverse",
                "pass (..., n_left, n_right) matrices or disable reverse",
            )
        out = _adjoint(out, xp)

    anti_is_array = _is_jax_value(antiunitary) or np.ndim(antiunitary) > 0
    anti_any = (True if _is_jax_value(antiunitary)
                else bool(np.any(np.asarray(antiunitary))))
    if anti_is_array and anti_any:
        out = _where_flag(antiunitary, xp.conj(out), out, xp)
    elif anti_any:
        out = xp.conj(out)

    if (sewing_start is None) != (sewing_end is None):
        _action_refuse(
            "PT-ACTION-SEWING", "only one endpoint sewing",
            "both sewing_start and sewing_end, or neither",
            "supply the sewing at each stored-link endpoint",
        )
    if sewing_start is not None:
        if out.ndim < 2:
            _action_refuse(
                "PT-ACTION-SHAPE", f"matrix.ndim={out.ndim}",
                "two trailing band axes for endpoint sewing",
                "pass (..., n_band, n_band) matrices",
            )
        start = xp.asarray(sewing_start)
        end = xp.asarray(sewing_end)
        if reverse_is_array and reverse_any:
            if start.shape != end.shape:
                _action_refuse(
                    "PT-ACTION-SEWING",
                    f"sewing shapes {start.shape} and {end.shape}",
                    "equal endpoint-sewing shapes for mixed reverse flags",
                    "pad/distribute both endpoint sewings identically",
                )
            old_start, old_end = start, end
            start = _where_flag(reverse, old_end, old_start, xp)
            end = _where_flag(reverse, old_start, old_end, xp)
        elif reverse_any:
            start, end = end, start
        out = start @ out @ _adjoint(end, xp)

    if component_mix is not None:
        if out.ndim < 3:
            _action_refuse(
                "PT-ACTION-COMPONENT", f"matrix.ndim={out.ndim}",
                "a non-band component axis before two band axes",
                "add the explicit vector/covector component axis",
            )
        axis = int(component_axis)
        if axis < 0:
            axis += out.ndim
        if axis < 0 or axis >= out.ndim - 2:
            _action_refuse(
                "PT-ACTION-COMPONENT", f"component_axis={component_axis}",
                "an axis before the two trailing band axes",
                "pass the explicit component axis",
            )
        moved = xp.moveaxis(out, axis, -3)
        mix = xp.asarray(component_mix)
        if mix.ndim < 2 or mix.shape[-1] != moved.shape[-3]:
            _action_refuse(
                "PT-ACTION-COMPONENT",
                f"component_mix.shape={mix.shape}, component extent={moved.shape[-3]}",
                "component_mix[..., out, in] with matching input extent",
                "supply the chosen vector/covector representation matrix",
            )
        if mix.ndim == 2:
            moved = xp.einsum("oi,...iab->...oab", mix, moved)
        else:
            moved = xp.einsum("...oi,...iab->...oab", mix, moved)
        out = xp.moveaxis(moved, -3, axis)
    return out
