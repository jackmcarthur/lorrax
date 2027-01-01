"""From the slope of an energy to forces: response of the DFT ground state and the ionic potential.

Every energy here changes with the geometry by a :class:`Slope`,

    dE = sum_n 2 Re <n|dH|chi_n> + sum_i 2 Re <di|rhs_i> + sum_r [ local dV_KS + xc dV_xc + core drho_core ]
         + projector . dR ,

``dH`` and ``dV_KS`` the change of the whole Kohn-Sham Hamiltonian and of its local potential.  They hold the
Hartree and xc feedback of the occupied orbitals ``di``.  One linear problem replaces the ``di`` of all
displacements by one set of orbitals ``z_i`` in the empty space,

    (H - e_i) z_i + P_e K[n_z] psi_i = -P_e (rhs_i + K[n] psi_i) ,

``K`` the Hartree and xc kernel, ``n_z = 2 Re sum psi_i^* z_i``, ``n`` the density that ``chi`` and ``local`` form.
Then the ionic potential is differentiated once, for all atoms.  The operator is symmetric, and positive if
the DFT ground state is stable, so conjugate gradients serve.

The physics is LorraX's: ``H`` is :func:`psp.dft_operators.apply_H_k_streamed`, ``K`` the directional derivative of
:func:`psp.dft_operators.compute_V_H_and_V_xc`, the local ionic force the gradient of the ionic potential
(:func:`psp.ionic_gspace.ionic_gradient`), the nonlocal one that of its streamed projector pack.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from common.fft_helpers import SphereBoxPlan

from ..band_tail_crystal import _compute_density_via_qsgw, everywhere, here
from ..wave_rows import pack_real_pairs, pair_real_rows, real_rows_sharded_program, unpack_real_pairs, unpair_rows
from .planewaves import (
    REP, ROWS, Orbitals, _compiled, _slice_rows_local_program, complex_rows, project_out_rows)

#: Maximum share of the per-device budget that resident grid-space occupied ``MeanField.psi`` may occupy.
_OCC_PSI_GRID_SHARE = 0.12
#: Share of Dyson target allowed for ``MeanField.psi`` during CG once bands/fields/atoms/Stacks are parked.
_OCC_PSI_CG_SHARE = 0.35


def _temp_rows_ctx(orbitals):
    return orbitals.temp_rows() if hasattr(orbitals, "temp_rows") else nullcontext(orbitals.rows)


def _temp_split_ctx(orbitals):
    return orbitals.temp_split() if hasattr(orbitals, "temp_split") else nullcontext(getattr(orbitals, "split", None))


def _orb_rows_shape(orbitals) -> tuple[int, int, int]:
    if hasattr(orbitals, "rows_shape"):
        return tuple(int(d) for d in orbitals.rows_shape)
    return tuple(int(d) for d in orbitals.rows.shape)


def _eff_budget(prep) -> float | None:
    """Effective per-device HBM ceiling ``min(device_budget, dyson_target_bytes)`` (or ``None`` if unset)."""
    dev = getattr(prep, "device_budget", None)
    dyson = getattr(prep, "dyson_target_bytes", None)
    vals = [float(v) for v in (dev, dyson) if v is not None and float(v) > 0.0]
    if vals:
        return min(vals)
    return float(dev) if dev is not None else None


def head_wanted(config) -> bool:
    """Whether the deck counts the cell around Gamma (``head_correction = full``), see :mod:`gw.forces.head`."""
    from ..gw_config import HeadCorrection
    return config.head.correction is HeadCorrection.FULL


@dataclass
class Slope:
    """How an energy changes, see above.  Functions of the grid are weights of a plain sum over points."""

    pairs: list = field(default_factory=list)       # (Orbitals, chi rows)
    rhs: jax.Array | None = None                    # rows of the occupied orbitals
    local: np.ndarray | float = 0.0                 # (n_r,)
    xc: np.ndarray | float = 0.0
    core: np.ndarray | float = 0.0
    projector: np.ndarray | float = 0.0             # (atoms with projectors, 3)
    start: np.ndarray | float = 0.0                 # weight of V_loc[energy] - V_loc[start], see MeanField.other


# ---------------------------------------------------------------------------
# Programs on rows
# ---------------------------------------------------------------------------

def _rows_in_parts(mesh, *arrays):
    """The same rows of all ``arrays``, a part at a time for programs that work on ten arrays of their size."""
    from runtime.tiles import static_cap_bytes, tile_units
    n = int(arrays[0].shape[1]) // int(mesh.size)
    few = tile_units(160.0 * arrays[0].shape[0] * arrays[0].shape[2], n, balanced=True, cap_bytes=static_cap_bytes(0.1))
    for first in range(0, n, few):
        some = min(few, n - first)
        yield arrays if some == n else tuple(
            _slice_rows_local_program(mesh, some)(x, everywhere(np.int32(first), mesh)) for x in arrays)


@lru_cache(maxsize=4)
def _hamiltonian_program(mesh, plan, cap_bytes: int = 128 << 20):
    from psp.dft_operators import apply_H_k_streamed

    def _mf_hamiltonian_streamed(rows, kinetic, v, g, k_crys, live, pack):
        psi = rows.reshape(rows.shape[0], rows.shape[1], -1, g.shape[1])
        return apply_H_k_streamed(
            psi, g, k_crys, live, v, pack, plan, T_diag=kinetic, cap_bytes=cap_bytes,
        ).reshape(rows.shape)
    return _compiled(mesh, _mf_hamiltonian_streamed, (ROWS, *([REP] * 6)), ROWS)


@lru_cache(maxsize=2)
def _hamiltonian_dense_program(mesh, plan):
    """Dense-``Z`` Hamiltonian hoisting ``V_NL`` ONCE outside the ``vector_batch=32`` FFT loop."""
    from psp.dft_operators import _apply_H_k_dense_body

    def _mf_hamiltonian_dense(rows, kinetic, v, g, live, z_dense, pack):
        psi = rows.reshape(rows.shape[0], rows.shape[1], -1, g.shape[1])
        return _apply_H_k_dense_body(
            psi, g, live, v, z_dense, pack, kinetic, sphere_tx=plan,
        ).reshape(rows.shape)
    return _compiled(mesh, _mf_hamiltonian_dense, (ROWS, *([REP] * 6)), ROWS)


@lru_cache(maxsize=2)
def _real_projectors_program(mesh):
    from psp.vnl_ops import assemble_real_z_from_pack
    return _compiled(mesh, lambda g, live, pack: assemble_real_z_from_pack(g[0], live[0], pack), (REP, REP, REP), REP)


def _real_pair_cutter(n: int, n_r: int):
    from runtime.tiles import static_cap_bytes, tile_units
    pairs = tile_units(16.0 * 6 * n_r, -(-n // 2), balanced=True, cap_bytes=static_cap_bytes(0.05))
    steps = -(-n // (2 * pairs))

    def cut(a):
        return jnp.pad(a, ((0, 2 * pairs * steps - n), (0, 0))).reshape(steps, 2 * pairs, a.shape[1])
    return cut


@lru_cache(maxsize=2)
def _real_programs(mesh, plan):
    """The programs of real functions at Gamma, given by real rows ``(1, n, n_G)`` (:func:`gw.wave_rows.real_rows`).

    ``hamiltonian(rows, kinetic, v, index, partner, projectors, pack)``, ``times(psi, v, index, partner)`` = ``v psi`` as
    rows and ``density(psi, rows, index, partner)`` = ``2 sum_n psi_n row_n``; ``psi`` ``(1, n, n_r)`` on the grid.  Two
    functions share a transform.
    """
    from lxkit import ordered_psum
    from psp.vnl_ops import _apply_pack_coupling_rns
    n_r = int(np.prod(plan.fft_grid))

    def on_grid(x, index, partner):
        return plan.to_rbox(pair_real_rows(x, partner), index, norm="ortho", compact_index=True)

    def as_rows(z, index, partner):
        return unpair_rows(plan.from_rbox(z, index, norm="ortho", compact_index=True), partner)

    def _mf_real_hamiltonian(rows, kinetic, v, index, partner, projectors, pack):
        x, ix, back = rows[0], index[0], partner[0]
        local_part = lax.map(lambda a: as_rows(on_grid(a, ix, back) * v, ix, back), _real_pair_cutter(len(x), n_r)(x))
        on = _apply_pack_coupling_rns((projectors @ x.T)[..., None], pack)[..., 0].real
        return (x * kinetic[0] + local_part.reshape(-1, x.shape[1])[:len(x)] + on.T @ projectors)[None]

    def _mf_real_times(psi, v, index, partner):
        from runtime.tiles import static_cap_bytes, tile_units
        x, n = psi[0], int(psi.shape[1])
        v_box = v.reshape(plan.fft_grid)
        few = max(2, 2 * tile_units(16.0 * 6 * n_r, max(1, -(-n // 2)), balanced=True, cap_bytes=static_cap_bytes(0.05)))

        def one(a):
            z = lax.complex(a[0::2], a[1::2]).reshape(-1, *plan.fft_grid)
            return as_rows(z * v_box, index[0], partner[0])

        if n <= few:
            pad = n % 2
            x_in = jnp.pad(x, ((0, pad), (0, 0))) if pad else x
            return one(x_in)[:n][None]

        starts = lax.optimization_barrier(jnp.arange(0, n, few, dtype=jnp.int32))
        sample = jax.eval_shape(one, lax.dynamic_slice_in_dim(x, 0, few, axis=0))
        init = jnp.zeros((n, sample.shape[1]), sample.dtype)

        def step(out, start):
            begin = jnp.minimum(start, n - few)
            a = lax.dynamic_slice_in_dim(x, begin, few, axis=0)
            return lax.dynamic_update_slice_in_dim(out, one(a), begin, axis=0), None

        return lax.scan(step, init, starts, unroll=1)[0][None]

    def _mf_real_density(psi, rows, index, partner):
        from runtime.tiles import static_cap_bytes, tile_units
        p0, r0 = psi[0], rows[0]
        n = int(r0.shape[0])
        few = max(2, 2 * tile_units(16.0 * 6 * n_r, max(1, -(-n // 2)), balanced=True, cap_bytes=static_cap_bytes(0.05)))
        if n <= few:
            pad = n % 2
            p_in = jnp.pad(p0, ((0, pad), (0, 0))) if pad else p0
            r_in = jnp.pad(r0, ((0, pad), (0, 0))) if pad else r0
            z = on_grid(r_in, index[0], partner[0]).reshape(-1, n_r)
            total = jnp.sum(p_in[0::2] * z.real + p_in[1::2] * z.imag, axis=0)
            return 2.0 * ordered_psum(total, ("x", "y"))

        starts = lax.optimization_barrier(jnp.arange(0, n, few, dtype=jnp.int32))
        row_off = jnp.arange(few, dtype=jnp.int32)

        def add(total, start):
            begin = jnp.minimum(start, n - few)
            a = lax.dynamic_slice_in_dim(p0, begin, few, axis=0)
            x = lax.dynamic_slice_in_dim(r0, begin, few, axis=0)
            z = on_grid(x, index[0], partner[0]).reshape(-1, n_r)
            keep = (begin + row_off) >= start
            part = (
                jnp.where(keep[0::2, None], a[0::2] * z.real, 0.0)
                + jnp.where(keep[1::2, None], a[1::2] * z.imag, 0.0)
            )
            return total + jnp.sum(part, axis=0), None

        return 2.0 * ordered_psum(lax.scan(add, jnp.zeros(n_r), starts, unroll=1)[0], ("x", "y"))

    return (
        _compiled(mesh, _mf_real_hamiltonian, (ROWS, *([REP] * 6)), ROWS),
        _compiled(mesh, _mf_real_times, (ROWS, *([REP] * 3)), ROWS),
        _compiled(mesh, _mf_real_density, (ROWS, ROWS, REP, REP), REP),
    )


@lru_cache(maxsize=2)
def _real_times_rows_chunked_program(mesh, plan):
    """Chunked ``v * psi_n`` directly between real Gamma rows ``(1, n, n_G)`` (0 B persistent ``psi``)."""
    n_r = int(np.prod(plan.fft_grid))

    def _mf_real_times_rows_chunked(rows, v, index, partner):
        x, ix, back = rows[0], index[0], partner[0]
        v_box = v.reshape(plan.fft_grid)

        def one(a):
            z = plan.to_rbox(pair_real_rows(a, back), ix, norm="ortho", compact_index=True)
            return unpair_rows(plan.from_rbox(z * v_box, ix, norm="ortho", compact_index=True), back)
        return lax.map(one, _real_pair_cutter(len(x), n_r)(x)).reshape(-1, x.shape[1])[None, :len(x)]

    return _compiled(mesh, _mf_real_times_rows_chunked, (ROWS, REP, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _real_density_rows_program(mesh, plan):
    """Chunked ``2 sum_n left_n right_n`` directly from real Gamma rows ``(1, n, n_G)`` (0 B persistent ``psi``)."""
    from lxkit import ordered_psum
    n_r = int(np.prod(plan.fft_grid))

    def _mf_real_density_rows(left, right, index, partner):
        ix, back = index[0], partner[0]
        cut = _real_pair_cutter(int(right.shape[1]), n_r)

        def add(total, args):
            a, b = args
            za = plan.to_rbox(pair_real_rows(a, back), ix, norm="ortho", compact_index=True).reshape(-1, n_r)
            zb = plan.to_rbox(pair_real_rows(b, back), ix, norm="ortho", compact_index=True).reshape(-1, n_r)
            return total + jnp.sum(za.real * zb.real + za.imag * zb.imag, axis=0), None
        return 2.0 * ordered_psum(lax.scan(add, jnp.zeros(n_r), (cut(left[0]), cut(right[0])))[0], ("x", "y"))

    return _compiled(mesh, _mf_real_density_rows, (ROWS, ROWS, REP, REP), REP)


def _merge_ket_pairs(pairs, occupied=None) -> list[tuple]:
    """Group ``(orbitals, chi)`` pairs sharing the exact same ``orbitals.rows`` by summing ``chi``.

    Returns ``[(rep_orbitals, chi_or_sum, owned), ...]`` in first-seen order without mutating
    caller arrays.  ``owned=True`` flags newly created sums for deterministic cleanup.
    """
    from common.host_spill import safe_delete
    order: list[tuple[int, tuple]] = []
    groups: dict[tuple[int, tuple], list] = {}
    for orb, chi in pairs:
        backing = orb.raw_rows if hasattr(orb, "raw_rows") else getattr(orb, "rows", None)
        if backing is None:
            backing = orb.raw_split if hasattr(orb, "raw_split") else getattr(orb, "split", None)
        orb_key = id(backing) if backing is not None else id(orb)
        key = (orb_key, tuple(int(s) for s in np.shape(chi)))
        if key not in groups:
            order.append(key)
            groups[key] = [orb, chi, False]
        else:
            entry = groups[key]
            if orb is occupied:
                entry[0] = orb
            prev, prev_owned = entry[1], entry[2]
            entry[1] = prev + chi
            entry[2] = True
            if prev_owned:
                safe_delete(prev)
    return [tuple(groups[k]) for k in order]


@lru_cache(maxsize=2)
def _grid_programs(mesh, plan):
    """``to_grid(rows)``, ``times(psi, v)`` = ``v psi`` as rows and ``density(psi, rows)`` ``(n_r,)``.

    On the grid, too, the components of an orbital stand one after the other.
    """
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(plan.fft_grid))

    def grid_of(c, index):
        return plan.to_rbox(c.reshape(-1, len(index)), index, norm="ortho", compact_index=True).reshape(len(c), -1)

    def to_grid(rows, index):
        return lax.map(lambda x: grid_of(*x), (rows, index))

    def times(psi, v, index):
        def _one(x):
            vp = (v * x[0].reshape(-1, n_r)).reshape(-1, *plan.fft_grid)
            if not jnp.iscomplexobj(vp):
                vp = vp.astype(jnp.complex128)
            return plan.from_rbox(vp, x[1], norm="ortho", compact_index=True).reshape(len(x[0]), -1)
        return lax.map(_one, (psi, index))

    def density(left, right, index):
        """``w`` with ``sum_n 2 Re <left_n|V|right_n> = sum_r w V``; rows, or values on the grid."""
        n, spins = int(right.shape[1]), int(right.shape[2]) // int(index.shape[1])
        few = tile_units(16.0 * 4 * spins * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))

        def add_k(total_k, args_k):
            lk, rk, ix = args_k
            if n <= few:
                a = lk if lk.shape[1] == spins * n_r else grid_of(lk, ix)
                b = rk if rk.shape[1] == spins * n_r else grid_of(rk, ix)
                prod = (a * b.real) if (not jnp.iscomplexobj(a)) else (a.real * b.real + a.imag * b.imag)
                return total_k + jnp.sum(prod.reshape(-1, n_r), axis=0), None

            starts = lax.optimization_barrier(jnp.arange(0, n, few, dtype=jnp.int32))
            row_off = jnp.arange(few, dtype=jnp.int32)

            def add_chunk(total, start):
                begin = jnp.minimum(start, n - few)
                a = lax.dynamic_slice_in_dim(lk, begin, few, axis=0)
                b = lax.dynamic_slice_in_dim(rk, begin, few, axis=0)
                a = a if a.shape[1] == spins * n_r else grid_of(a, ix)
                b = b if b.shape[1] == spins * n_r else grid_of(b, ix)
                prod = (a * b.real) if (not jnp.iscomplexobj(a)) else (a.real * b.real + a.imag * b.imag)
                keep = ((begin + row_off) >= start)[:, None, None]
                return total + jnp.sum(jnp.where(keep, prod.reshape(few, spins, n_r), 0.0), axis=(0, 1)), None

            return lax.scan(add_chunk, total_k, starts, unroll=1)[0], None

        total, _ = lax.scan(add_k, jnp.zeros(n_r), (left, right, index), unroll=1)
        return 2.0 * ordered_psum(total, ("x", "y"))
    return (_compiled(mesh, to_grid, (ROWS, REP), ROWS), _compiled(mesh, times, (ROWS, REP, REP), ROWS),
            _compiled(mesh, density, (ROWS, ROWS, REP), REP))


@lru_cache(maxsize=2)
def _to_grid_real_gamma_program(mesh, plan):
    """Transform real-gauge Gamma scalar rows to real ``float64`` grid values (2-for-1 IFFTs)."""
    n_r = int(np.prod(plan.fft_grid))

    def _mf_to_grid_real_gamma(rows, index):
        c, ix = rows[0], index[0]
        pairs, _ = pack_real_pairs(c)
        r = plan.to_rbox(pairs, ix, norm="ortho", compact_index=True).reshape(len(pairs), n_r)
        return unpack_real_pairs(r, int(c.shape[0]))[None]

    return _compiled(mesh, _mf_to_grid_real_gamma, (ROWS, REP), ROWS)


@lru_cache(maxsize=2)
def _to_grid_real_gamma_split_program(mesh, plan):
    """Transform real-gauge Gamma ``split`` rows directly to real ``float64`` grid values (2-for-1 IFFTs)."""
    n_r = int(np.prod(plan.fft_grid))

    def _mf_to_grid_real_gamma_split(split_rows, index, partner):
        s, ix, part = split_rows[0], index[0], partner[0]
        n = int(s.shape[0])
        pad = n % 2
        s_in = jnp.pad(s, ((0, pad), (0, 0))) if pad else s
        z = plan.to_rbox(pair_real_rows(s_in, part), ix, norm="ortho", compact_index=True).reshape(-1, n_r)
        return unpack_real_pairs(z, n)[None]

    return _compiled(mesh, _mf_to_grid_real_gamma_split, (ROWS, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _times_real_gamma_program(mesh, plan):
    """``v * psi_n`` back to complex G-sphere rows for real ``float64`` ``psi`` and real ``v`` (2-for-1 FFTs)."""
    def _mf_times_real_gamma(psi, v, index, partner):
        p, ix, part = psi[0], index[0], partner[0]
        n = int(p.shape[0])
        pairs, n_even = pack_real_pairs(p * v[None, :])
        z_g = plan.from_rbox(pairs.reshape(n_even // 2, *plan.fft_grid), ix, norm="ortho", compact_index=True)
        z_neg = jnp.conj(jnp.take(z_g, part, axis=-1))
        even = 0.5 * (z_g + z_neg)
        odd = -0.5j * (z_g - z_neg)
        return jnp.stack([even, odd], axis=1).reshape(n_even, -1)[:n][None]

    return _compiled(mesh, _mf_times_real_gamma, (ROWS, REP, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _times_rows_chunked_program(mesh, plan):
    """Chunked ``v * psi_n`` directly from G-sphere ``rows`` (0 B persistent grid ``psi``)."""
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(plan.fft_grid))

    def _mf_times_rows_chunked(rows, v, index):
        n_k, n = int(rows.shape[0]), int(rows.shape[1])
        n_g = int(index.shape[1])
        spins = int(rows.shape[2]) // n_g
        few = tile_units(16.0 * 4 * spins * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))
        pad = (-n) % few
        n_pad = n + pad
        n_chunks = n_pad // few
        r_pad = jnp.pad(rows, ((0, 0), (0, pad), (0, 0))) if pad else rows
        r_seq = r_pad.reshape(n_k * n_chunks, few, spins * n_g)
        ix_seq = jnp.repeat(index, n_chunks, axis=0)

        def _chunk_times(_, args):
            blk, ix = args
            psi_r = plan.to_rbox(blk.reshape(-1, n_g), ix, norm="ortho", compact_index=True)
            vp = (v * psi_r.reshape(-1, n_r)).reshape(-1, *plan.fft_grid)
            if not jnp.iscomplexobj(vp):
                vp = vp.astype(jnp.complex128)
            out_blk = plan.from_rbox(vp, ix, norm="ortho", compact_index=True).reshape(few, -1)
            return None, out_blk

        _, out_seq = lax.scan(_chunk_times, None, (r_seq, ix_seq), unroll=1)
        return out_seq.reshape(n_k, n_pad, spins * n_g)[:, :n, :]

    return _compiled(mesh, _mf_times_rows_chunked, (ROWS, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _times_rows_real_gamma_chunked_program(mesh, plan):
    """Chunked 2-for-1 real-Gamma ``v * psi_n`` directly from G-sphere ``rows`` (0 B persistent ``psi``)."""
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(plan.fft_grid))

    def _mf_times_rows_real_gamma_chunked(rows, v, index, partner):
        c, ix, part = rows[0], index[0], partner[0]
        n = int(c.shape[0])
        raw_few = tile_units(16.0 * 4 * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))
        few = max(2, (raw_few // 2) * 2) if n >= 2 else 1
        pad = (-n) % few
        n_pad = n + pad
        c_pad = jnp.pad(c, ((0, pad), (0, 0))) if pad else c
        c_seq = c_pad.reshape(n_pad // few, few, -1)

        def _chunk_times_rg(_, c_blk):
            pairs, n_even = pack_real_pairs(c_blk)
            r = plan.to_rbox(pairs, ix, norm="ortho", compact_index=True).reshape(n_even // 2, n_r)
            p = unpack_real_pairs(r, few)
            pairs_vp, _ = pack_real_pairs(p * v[None, :])
            z_g = plan.from_rbox(
                pairs_vp.reshape(n_even // 2, *plan.fft_grid), ix, norm="ortho", compact_index=True,
            )
            z_neg = jnp.conj(jnp.take(z_g, part, axis=-1))
            even = 0.5 * (z_g + z_neg)
            odd = -0.5j * (z_g - z_neg)
            return None, jnp.stack([even, odd], axis=1).reshape(n_even, -1)[:few]

        _, out_seq = lax.scan(_chunk_times_rg, None, c_seq, unroll=1)
        return out_seq.reshape(n_pad, -1)[:n][None]

    return _compiled(mesh, _mf_times_rows_real_gamma_chunked, (ROWS, REP, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _density_rows_program(mesh, plan):
    """Chunked ``2 Re sum_n left_n^* right_n`` directly from G-sphere rows for both operands."""
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units
    n_r = int(np.prod(plan.fft_grid))

    def _mf_density_rows(left, right, index):
        n, spins = int(right.shape[1]), int(right.shape[2]) // int(index.shape[1])
        few = tile_units(16.0 * 4 * spins * n_r, n, balanced=True, cap_bytes=static_cap_bytes(0.1))

        def _cut(a):
            pad = (-n) % few
            a_p = jnp.pad(a, ((0, 0), (0, pad), (0, 0))) if pad else a
            return a_p.reshape(-1, few, a.shape[2])

        def _add_rows(total, args):
            a, b, ix = args
            a_r = plan.to_rbox(a.reshape(-1, len(ix)), ix, norm="ortho", compact_index=True)
            b_r = plan.to_rbox(b.reshape(-1, len(ix)), ix, norm="ortho", compact_index=True)
            prod = a_r.real * b_r.real + a_r.imag * b_r.imag
            return total + jnp.sum(prod.reshape(-1, n_r), axis=0), None

        total, _ = lax.scan(
            _add_rows, jnp.zeros(n_r),
            (_cut(left), _cut(right), jnp.repeat(index, -(-n // few), axis=0)), unroll=1,
        )
        return 2.0 * ordered_psum(total, ("x", "y"))

    return _compiled(mesh, _mf_density_rows, (ROWS, ROWS, REP), REP)


@lru_cache(maxsize=4)
def _kernel_rep_program(mesh, grid, slab: bool):
    """First-order ``(dV_H, dV_xc)`` JVP on ``REP`` sharding (0 D2H, 0 H2D)."""
    from psp.dft_operators import _compute_V_H_and_V_xc_core

    def _mf_kernel_rep(weight, rho_val, rho_core, rhog_core, g_cart, bdot, bvec, blat):
        return jax.jvp(
            lambda n: _compute_V_H_and_V_xc_core(
                n, rho_core, rhog_core, g_cart, bdot, bvec, blat, truncation_2d=slab,
            ),
            (rho_val,),
            (weight.reshape(grid),),
        )[1]

    return _compiled(mesh, _mf_kernel_rep, (REP, *([REP] * 7)), (REP, REP))


@lru_cache(maxsize=2)
def _inverse_program(mesh):
    """LorraX's preconditioner of every orbital as rows, from its own kinetic energy."""
    from solvers.sternheimer_precond import compute_per_band_kinetic, tpa_preconditioner_diag

    def _mf_precond_inverse(rows, kinetic, live):
        def one(args):
            c, t, live = args
            c = c.reshape(len(c), -1, len(t))
            inverse = tpa_preconditioner_diag(t, compute_per_band_kinetic(c, t)) * live
            return jnp.broadcast_to(inverse, c.shape).reshape(len(c), -1)
        return lax.map(one, (rows, kinetic, live))
    return _compiled(mesh, _mf_precond_inverse, (ROWS, REP, REP), ROWS)


@lru_cache(maxsize=2)
def _dots_program(mesh):
    """``Re <a|b>`` of several pairs of rows with one collective and one transfer."""
    from lxkit import ordered_psum

    def _mf_dots(left, right):
        return ordered_psum(jnp.stack([jnp.sum(a.real * b.real + a.imag * b.imag)
                                       for a, b in zip(left, right)]), ("x", "y"))
    return _compiled(mesh, _mf_dots, (ROWS, ROWS), REP)


@lru_cache(maxsize=2)
def _cg_init_xr_program(mesh):
    """Allocate owned ``(zeros_like(rhs), copy(rhs))`` on ``ROWS`` so CG donation never mutates caller ``rhs``."""
    def _mf_cg_init_xr(rhs):
        return jnp.zeros_like(rhs), jnp.copy(rhs)
    return _compiled(mesh, _mf_cg_init_xr, (ROWS,), (ROWS, ROWS))


@lru_cache(maxsize=2)
def _cg_copy_rows_program(mesh):
    """Owned copy on ``ROWS`` (used only when an identity preconditioner aliases ``p is r``)."""
    def _mf_cg_copy_rows(rows):
        return jnp.copy(rows)
    return _compiled(mesh, _mf_cg_copy_rows, (ROWS,), ROWS)


@lru_cache(maxsize=8)
def _cg_step_xr_program(mesh):
    """Fused donated ``(x, r)`` update with ``curvature = Re <p|q>`` (0 host sync)."""
    from lxkit import ordered_psum

    def _mf_cg_step_xr(x, r, p, q, old):
        curvature = ordered_psum(jnp.sum(p.real * q.real + p.imag * q.imag), ("x", "y"))
        valid = jnp.isfinite(curvature) & (curvature > 0.0)
        safe_curv = jnp.where(valid, curvature, 1.0)
        alpha = jnp.where(valid, old / safe_curv, 0.0)
        return x + alpha * p, r - alpha * q, curvature

    return _compiled(
        mesh, _mf_cg_step_xr, (ROWS, ROWS, ROWS, ROWS, REP), (ROWS, ROWS, REP), donate_argnums=(0, 1),
    )


@lru_cache(maxsize=8)
def _cg_scalars_program(mesh):
    """Reduce ``(Re <r|y>, Re <r|r>)`` and pack ``[curvature, new, size]`` for one host sync."""
    from lxkit import ordered_psum

    def _mf_cg_scalars(r, y, curvature):
        dots_ry = ordered_psum(
            jnp.stack([
                jnp.sum(r.real * y.real + r.imag * y.imag),
                jnp.sum(r.real * r.real + r.imag * r.imag),
            ]),
            ("x", "y"),
        )
        return jnp.stack([curvature, dots_ry[0], dots_ry[1]]), dots_ry[0]

    return _compiled(mesh, _mf_cg_scalars, (ROWS, ROWS, REP), (REP, REP))


@lru_cache(maxsize=8)
def _cg_update_p_program(mesh):
    """Fused donated ``p = y + (new / old) * p`` on ``ROWS`` (0 host transfer)."""
    def _mf_cg_update_p(y, p, new, old):
        beta = new / old
        return y + beta * p

    return _compiled(mesh, _mf_cg_update_p, (ROWS, ROWS, REP, REP), ROWS, donate_argnums=(1,))


def dots(mesh, *pairs) -> np.ndarray:
    return np.asarray(here(_dots_program(mesh)(*map(tuple, zip(*pairs)))))


def conjugate_gradients(apply, rhs, precondition, mesh, *, what: str, tol: float = 1.0e-6,
                        max_steps: int = 200, stats: dict | None = None) -> tuple:
    """``x`` with ``apply(x) = rhs`` for a symmetric positive operator, and the number of steps."""
    x, r = _cg_init_xr_program(mesh)(rhs)
    y = p = precondition(r)
    if p is r:
        p = _cg_copy_rows_program(mesh)(p)
    init_dev = _dots_program(mesh)((r, r), (y, r))
    old, first = (float(v) for v in np.asarray(here(init_dev)))
    if not (np.isfinite(first) and np.isfinite(old)):
        raise ValueError(
            f"GATE forces_response: got: a non-finite initial residual ({first:.1e}) in the {what}; want: a "
            "finite right-hand side; why: every force component uses it; fix: check the DFT ground state "
            "and input weights.")
    old_dev = init_dev[0]
    step_xr = _cg_step_xr_program(mesh)
    cg_scalars = _cg_scalars_program(mesh)
    update_p = _cg_update_p_program(mesh)
    size, steps = first, 0
    while np.isfinite(size) and np.isfinite(old) and old > 0.0 and size > tol**2 * first and steps < max_steps:
        q = apply(p)
        x, r, curvature_dev = step_xr(x, r, p, q, old_dev)
        y = precondition(r)
        scalars_dev, new_dev = cg_scalars(r, y, curvature_dev)
        curvature, new, size = (float(v) for v in np.asarray(here(scalars_dev)))
        if not (np.isfinite(curvature) and curvature > 0.0):
            raise ValueError(
                f"GATE forces_response: got: a direction of curvature {curvature:.1e} in the {what}; want: a "
                "positive operator; why: the DFT ground state must be a minimum; fix: converge the SCF run "
                "on the k grid of the WFN, or raise number_bands.")
        if not (np.isfinite(new) and np.isfinite(size)):
            raise ValueError(
                f"GATE forces_response: got: a non-finite residual ({size:.1e}) after {steps + 1} steps in the "
                f"{what}; want: {tol:.0e}; why: every force component uses it; fix: check the gap of the DFT run.")
        steps += 1
        if new > 0.0 and size > tol**2 * first and steps < max_steps:
            p = update_p(y, p, new_dev, old_dev)
        old, old_dev = new, new_dev
    if not (np.isfinite(size) and size <= tol**2 * first):
        rel = np.sqrt(size / first) if (np.isfinite(size) and first > 0.0) else np.nan
        raise ValueError(
            f"GATE forces_response: got: a residual of {rel:.1e} after {steps} steps in the "
            f"{what}; want: {tol:.0e}; why: every force component uses it; fix: check the gap of the DFT run.")
    if stats is not None:
        stats["steps"] = int(steps)
        stats["final_rel_residual"] = float(np.sqrt(max(size, 0.0) / first)) if first > 0.0 else 0.0
        stats["initial_norm"] = float(np.sqrt(max(first, 0.0)))
        stats["final_norm"] = float(np.sqrt(max(size, 0.0)))
    return x, steps


# ---------------------------------------------------------------------------
# The ground state
# ---------------------------------------------------------------------------

class MeanField:
    """The Kohn-Sham Hamiltonian of the ground state, its response and its derivatives."""

    #: A DFT start whose local potentials are not those of the energy: the species of the energy, and
    #: V_loc[energy] - V_loc[start].  The orbitals follow the start; the energy has its own potential.
    other, missing = None, 0.0

    #: The xc of the core charge stays in the energy (deck key ``nlcc``): Sigma replaces that of the valence
    #: electrons, at ``replaced_density``.
    nlcc = False

    def __init__(self, prep, stored):
        from file_io.qe_save_reader import dft_sys_dim
        from psp.dft_operators import build_G_cart
        from psp.dft_scalars import kinetic_diagonal, spin_degeneracy_factor
        from psp.ionic_gspace import build_ionic_and_core
        from psp.pseudos import load_pseudopotentials_agreed
        from psp.species import extract_species
        from psp.vnl_ops import build_vnl_setup, build_vnl_streaming_pack
        self.prep, self.mesh, self.stored = prep, prep.mesh, stored
        wfn, config, crystal, spheres = prep.wfn, prep.config, prep.crystal, stored.spheres
        self.occupied, self.grid = stored.occupied, crystal.grid
        put = self.put = partial(everywhere, mesh=prep.mesh)
        head_cfg = getattr(config, "head", None)
        need_derivs = bool(head_wanted(config)) if getattr(head_cfg, "correction", None) is not None else False
        base = getattr(config, "input_dir", None) or "."
        pseudos, _ = load_pseudopotentials_agreed(
            getattr(config, "_pseudo_dir", None) or base, base, mesh=prep.mesh)
        self.species = extract_species(pseudos)
        self.slab = int(dft_sys_dim(wfn, fallback=int(prep.meta.sys_dim))) == 2
        # Up to the density cutoff: the closure needs the projectors there.
        self.setup = build_vnl_setup(wfn, pseudos=pseudos, nspinor=spheres.spins, derivatives=need_derivs,
                                     species_list=self.species, q_max=1.02 * np.sqrt(4.0 * float(wfn.ecutwfc)))
        if int(self.setup.total_R) == 0:
            raise ValueError(
                "GATE forces_projectors: got: no nonlocal projectors; want: pseudopotentials that have them; "
                "why: nothing was tested without; fix: use norm-conserving pseudopotentials with projectors.")
        # H on the spheres of the WFN, in its order of plane waves.
        g, k = spheres.g, spheres.k_crys
        kinetic = [kinetic_diagonal(g_k, k_c, wfn.bdot, live)
                   for g_k, k_c, live in zip(g, k, spheres.live)]
        grid_max = tuple(int(m) for m in np.max(np.abs(g), axis=(0, 1))) if g.size else (0, 0, 0)
        self.vnl_pack = build_vnl_streaming_pack(self.setup, mesh=self.prep.mesh, grid_max=grid_max, g_int=g)
        self._z_dense_cache = None
        self._dense_z_cap_bytes: int | None = None
        self.kinetic, self.live = put(jnp.stack(kinetic)), put(spheres.live)
        #: Close to ``(H - e)^-1`` for short waves, and never large; for rows of any orbitals.
        self.short_waves = put(np.tile(np.where(spheres.live, 1.0 / (np.stack(kinetic) + 1.0), 0.0),
                                       (1, spheres.spins))[:, None])
        self.g = put(g.astype(np.int32))
        self.k_crys = put(np.asarray(k, np.float64))
        self.plan, index = SphereBoxPlan.from_gvecs_with_index(g, self.grid, spheres.live)
        self.index = put(index)
        self.to_grid, self.times, self._density = _grid_programs(prep.mesh, self.plan)
        # Its density and potential, all local quantities on the FFT grid.
        rho = here(_compute_density_via_qsgw(
            crystal.blocks, prep.levels.scf_occupation, np.full(len(k), 1.0 / len(k)), wfn=wfn, mesh_xy=prep.mesh,
            grid=self.grid, spin_deg=spin_degeneracy_factor(wfn), k_star=None, k_chunk=crystal.blocks.k_chunk_size()))
        crystal.blocks.release_device_cache()
        v_loc, core, core_g = build_ionic_and_core(wfn, pseudos, self.grid, truncation_2d=self.slab,
                                                   species_list=self.species)
        energy_pseudos = str(getattr(getattr(config, "forces", None), "energy_pseudos", "") or "").strip()
        if energy_pseudos:
            ep_dir = str(Path(base) / energy_pseudos)
            found, _ = load_pseudopotentials_agreed(
                ep_dir, base, mesh=prep.mesh, allow_fallback=False)
            from psp.pseudos import symbol_to_Z
            present_z = {int(z) for z in np.asarray(wfn.atom_types).ravel()}
            found_z = {symbol_to_Z(sym_name) for sym_name in (found or {})}
            missing_z = sorted(present_z - found_z)
            if not found or missing_z:
                raise ValueError(
                    f"GATE forces_energy_pseudos: got: energy_pseudo_dir = {energy_pseudos!r} "
                    f"(resolved {ep_dir!r}) loaded elements {sorted(found or {})} "
                    f"(missing atomic numbers {missing_z}); "
                    f"want: UPF files directly in {ep_dir!r} covering all WFN elements {sorted(present_z)}; "
                    "why: falling back to the DFT pseudopotential directory would silently cancel the "
                    "energy_pseudo_dir difference; "
                    "fix: point energy_pseudo_dir to a directory containing UPF files for every WFN element."
                )
            self.other = extract_species(found)
            v_energy = build_ionic_and_core(wfn, found, self.grid, truncation_2d=self.slab, need_core=False,
                                            species_list=self.other)[0]
            self.missing = np.asarray(v_energy - v_loc).reshape(-1)
        n_k, n_r = len(k), int(np.prod(self.grid))
        ham = getattr(crystal, "hamiltonian", None)
        ham_g_cart = getattr(ham, "g_cart", None)
        if ham_g_cart is not None and tuple(int(d) for d in ham_g_cart.shape) == (3, n_r):
            g_cart = jnp.moveaxis(here(ham_g_cart).reshape(3, *self.grid), 0, -1)
        else:
            b_cart = float(wfn.blat) * np.asarray(wfn.bvec, float)
            g_cart = build_G_cart(*self.grid, b_cart)
        self.ground = (rho, core, core_g, g_cart,
                       jnp.asarray(np.asarray(wfn.bdot, float)), jnp.asarray(np.asarray(wfn.bvec, float)),
                       jnp.asarray(float(wfn.blat)))
        self._ground_rep = tuple(None if g_leaf is None else put(g_leaf) for g_leaf in self.ground)
        self.nlcc = bool(getattr(config, "nlcc", False))
        self.replaced_density = (rho, None, None, *self.ground[3:]) if self.nlcc else self.ground
        self._replaced_ground_rep = (
            (self._ground_rep[0], None, None, *self._ground_rep[3:]) if self.nlcc else self._ground_rep
        )
        self.v_ks = put(np.asarray(here(crystal.hamiltonian.v_scf)))
        #: A weight ``w`` of a plain sum over points as a density: ``dn = scale w`` for one orbital per k.
        self.scale = prep.g_s * n_r / (n_k * float(wfn.cell_volume))
        self.volume_element = float(wfn.cell_volume) / n_r
        self.stored = stored
        self._real_gamma = bool(getattr(self.occupied, "real_gamma", False) and spheres.partner is not None)
        self._partner = put(spheres.partner) if self._real_gamma else None
        # Guardrail #3: keep grid-space occupied psi resident during CG once bands/fields/atoms/Stacks are parked.
        n_occ_pad = int(_orb_rows_shape(self.occupied)[1])
        occ_psi_grid_bytes = (
            float(8 if self._real_gamma else 16) * float(n_k) * float(n_occ_pad)
            * float(spheres.spins) * float(n_r) / max(1, int(prep.mesh.size))
        )
        eff_target = _eff_budget(prep)
        if eff_target is None or eff_target <= 0.0:
            keep_psi = True
        else:
            psi_cap = _OCC_PSI_CG_SHARE * eff_target
            keep_psi = occ_psi_grid_bytes <= psi_cap
        self._psi_resident = keep_psi
        self._psi = None
        with _temp_rows_ctx(self.occupied) as occ_rows:
            self.inverse = _inverse_program(prep.mesh)(occ_rows, self.kinetic, self.live)
        self._projectors = None
        self._real_proj_checked = False

    @property
    def psi(self):
        """The occupied orbitals on the grid, until :meth:`rest` (``None`` when above the resident cap)."""
        if not getattr(self, "_psi_resident", True):
            return None
        cached = getattr(self, "_psi", None)
        if cached is None or (isinstance(cached, jax.Array) and cached.is_deleted()):
            if self._real_gamma and self._partner is not None:
                with _temp_split_ctx(self.occupied) as occ_sp:
                    if occ_sp is not None:
                        self._psi = _to_grid_real_gamma_split_program(self.mesh, self.plan)(
                            occ_sp, self.index, self._partner,
                        )
                    else:
                        with _temp_rows_ctx(self.occupied) as occ_r:
                            self._psi = _to_grid_real_gamma_program(self.mesh, self.plan)(occ_r, self.index)
            else:
                with _temp_rows_ctx(self.occupied) as occ_r:
                    self._psi = self.to_grid(occ_r, self.index)
        return self._psi

    @psi.setter
    def psi(self, value) -> None:
        self._psi = value
        self._psi_resident = value is not None

    # -- Rows of real functions ------------------------------------------------

    def real(self, rows):
        """Rows as real ones, half the memory and a quarter of the work in a product, if they are real functions of r."""
        return real_rows_sharded_program(self.mesh, ROWS)(rows) if getattr(self, "_real_gamma", False) else rows

    def as_complex(self, rows):
        return rows if jnp.iscomplexobj(rows) else complex_rows(rows, self._partner, self.mesh)

    def real_projectors(self):
        """All projectors as real rows on every device, or None where they would take more than a quarter of the room."""
        from lxkit import memory
        cached = getattr(self, "_projectors", None)
        if cached is not None and not cached.is_deleted():
            return cached
        if getattr(self, "_real_proj_checked", False):
            return None
        size = 8.0 * int(self.vnl_pack.total_R) * int(self.g.shape[1])
        eff = _eff_budget(self.prep)
        room = memory.room_or_none(bucketed=True)
        if room is None:
            avail = eff
        elif eff is not None and eff > 0.0:
            avail = min(float(room), eff)
        else:
            avail = room
        if avail is not None and size > 0.25 * float(avail):
            self._real_proj_checked = True
            return None
        self._projectors = _real_projectors_program(self.mesh)(self.g, self.live, self.vnl_pack)
        self._real_proj_checked = True
        return self._projectors

    def _resolve_vnl_stage_plan(self) -> tuple[bool, int]:
        """Latch dense-Z eligibility and streaming cap once per stage burst (cleared by ``rest()``).

        Avoids calling ``memory.room_or_none(bucketed=True)`` (BFC stats + cross-rank collective)
        on every CG iteration when dense ``Z`` does not fit, and prevents mid-CG cap flips.
        """
        from lxkit import memory
        from psp.vnl_ops import VNLStreamingPack, _quantize_vnl_stream_cap_bytes

        override = getattr(self, "_dense_z_cap_bytes", None)
        latched = getattr(self, "_vnl_stage_plan", None)
        if latched is not None and latched[0] == override:
            return latched[1], latched[2]

        pack = getattr(self, "vnl_pack", None)
        g_arr = getattr(self, "g", None)
        has_pack = (
            self.mesh is not None
            and isinstance(pack, VNLStreamingPack)
            and int(pack.total_R) > 0
            and g_arr is not None
            and getattr(g_arr, "ndim", 0) >= 2
        )
        eff = _eff_budget(self.prep)
        room = memory.room_or_none(bucketed=True)
        if room is None:
            avail = eff
        elif eff is not None and eff > 0.0:
            avail = min(float(room), eff)
        else:
            avail = room
        if not has_pack:
            can_dense = False
        else:
            z_bytes = int(g_arr.shape[0]) * int(pack.total_R) * int(g_arr.shape[1]) * 16
            if override is not None:
                can_dense = z_bytes <= int(override)
            elif avail is None:
                can_dense = z_bytes <= (256 << 20)
            elif float(avail) <= 0.0:
                can_dense = False
            else:
                can_dense = z_bytes <= min(int(0.08 * float(avail)), 4 << 30)
        cap = _quantize_vnl_stream_cap_bytes(
            room_bytes=avail,
            budget_bytes=eff,
        )
        self._vnl_stage_plan = (override, can_dense, cap)
        return can_dense, cap

    def _can_cache_dense_z(self) -> bool:
        """True when all-k device-only dense ``Z`` fits comfortably within budget (0 B host RAM)."""
        can_dense, _ = self._resolve_vnl_stage_plan()
        return can_dense

    def _get_dense_z(self):
        """Lazily build device-only dense ``Z`` on GPU when within budget (0 B host RAM), else ``None``."""
        cached = getattr(self, "_z_dense_cache", None)
        if cached is not None and not cached.is_deleted():
            return cached
        if not self._can_cache_dense_z():
            return None
        from psp.vnl_ops import build_vnl_dense_z_from_pack
        z_dev = build_vnl_dense_z_from_pack(
            self.g, self.k_crys, self.live, self.vnl_pack, mesh=self.mesh)
        self._z_dense_cache = z_dev
        return z_dev

    def rest(self) -> None:
        """Delete transient device-only dense ``Z``, real projectors, and grid ``psi`` caches while keeping ``vnl_pack``."""
        from common.host_spill import safe_delete
        z_dev, self._z_dense_cache = getattr(self, "_z_dense_cache", None), None
        z_real, self._projectors = getattr(self, "_projectors", None), None
        psi, self._psi = getattr(self, "_psi", None), None
        self._real_proj_checked = False
        self._vnl_stage_plan = None
        safe_delete(z_dev, z_real, psi)

    def release(self) -> None:
        """Release transient dense ``Z`` and ``vnl_pack`` device leaves cleanly."""
        from common.host_spill import safe_delete
        self.rest()
        pack, self.vnl_pack = self.vnl_pack, None
        if pack is None:
            return
        # G_table / Gp_table may share PJRT buffers with self.setup via zero-copy placement;
        # eagerly free only pack-owned leaves and let GC drop references to shared tables.
        safe_delete(pack.B, pack.dq, pack.prefactor_sq, *jax.tree_util.tree_leaves(pack.species))

    # -- LorraX's operators ---------------------------------------------------

    def hamiltonian(self, rows):
        """``H`` on rows, energies as in the WFN."""
        if not jnp.iscomplexobj(rows):
            projectors = self.real_projectors()
            if projectors is None:
                return self.real(self.hamiltonian(self.as_complex(rows)))
            return _real_programs(self.mesh, self.plan)[0](
                rows, self.kinetic, self.v_ks, self.index, self._partner, projectors, self.vnl_pack)
        z_dense = self._get_dense_z()
        if z_dense is not None:
            return _hamiltonian_dense_program(self.mesh, self.plan)(
                rows, self.kinetic, self.v_ks, self.g, self.live, z_dense, self.vnl_pack)
        _, cap = self._resolve_vnl_stage_plan()
        return _hamiltonian_program(self.mesh, self.plan, cap)(
            rows, self.kinetic, self.v_ks, self.g, self.k_crys, self.live, self.vnl_pack)

    def shifted(self, rows, orbitals: Orbitals, *, energy_dev=None):
        """``(H - e_n)`` on row ``n``."""
        if energy_dev is None:
            from jax.sharding import NamedSharding
            from common.collectives import device_put_process_local_cached
            energy = np.asarray(orbitals.energy, float) + self.prep.levels.top_ry
            energy_dev = device_put_process_local_cached(energy[..., None], NamedSharding(self.mesh, REP))
        return self.hamiltonian(rows) - rows * energy_dev

    def _density_dev(self, orbitals: Orbitals, chi, *, occ_real=None) -> jax.Array:
        if orbitals is self.occupied:
            psi = self.psi
            if not jnp.iscomplexobj(chi):
                if psi is not None:
                    return _real_programs(self.mesh, self.plan)[2](psi, chi, self.index, self._partner)
                if occ_real is not None:
                    return _real_density_rows_program(self.mesh, self.plan)(occ_real, chi, self.index, self._partner)
                with _temp_split_ctx(self.occupied) as occ_sp:
                    if occ_sp is not None:
                        return _real_density_rows_program(self.mesh, self.plan)(occ_sp, chi, self.index, self._partner)
                with _temp_rows_ctx(self.occupied) as occ_r:
                    return _real_density_rows_program(self.mesh, self.plan)(self.real(occ_r), chi, self.index, self._partner)
            if psi is not None:
                return self._density(psi, chi, self.index)
        with _temp_rows_ctx(orbitals) as orb_rows:
            return _density_rows_program(self.mesh, self.plan)(orb_rows, chi, self.index)

    def density(self, orbitals: Orbitals, chi) -> np.ndarray:
        return np.asarray(here(self._density_dev(orbitals, chi)))

    def kernel(self, weight, ground=None) -> tuple:
        """First-order Hartree and xc potential (Ry) of ``weight`` taken as a density: ``(hartree, xc)``.

        Symmetric: ``sum_r a K[b] = sum_r b K[a]``.  ``ground``: at another density than that of the start.
        """
        if (
            isinstance(weight, jax.Array)
            and self.mesh is not None
            and getattr(self, "_ground_rep", None) is not None
            and getattr(getattr(weight, "sharding", None), "spec", None) == REP
            and getattr(getattr(weight, "sharding", None), "mesh", None) == self.mesh
        ):
            if ground is None or ground is self.ground:
                return _kernel_rep_program(self.mesh, self.grid, self.slab)(weight, *self._ground_rep)
            if (ground is getattr(self, "replaced_density", None)
                    and getattr(self, "_replaced_ground_rep", None) is not None):
                return _kernel_rep_program(self.mesh, self.grid, self.slab)(weight, *self._replaced_ground_rep)
            ground_rep = tuple(None if g_leaf is None else self.put(g_leaf) for g_leaf in ground)
            return _kernel_rep_program(self.mesh, self.grid, self.slab)(weight, *ground_rep)
        from psp.dft_operators import compute_V_H_and_V_xc_jvp
        return compute_V_H_and_V_xc_jvp(jnp.asarray(weight).reshape(self.grid), *(ground or self.ground),
                                        truncation_2d=self.slab)

    def replaced(self) -> np.ndarray:
        """The part of the potential of the start that is not in the energy: xc, and what its ions have too much."""
        return self.v_xc() - self.missing

    def v_xc(self) -> np.ndarray:
        """The xc potential that Sigma replaces."""
        from psp.dft_operators import compute_V_H_and_V_xc
        dens = getattr(self, "replaced_density", None) or self.ground
        return np.asarray(compute_V_H_and_V_xc(*dens, truncation_2d=self.slab)[1]).reshape(-1)

    def _v_to_rep(self, v, *, cast_real: bool = False) -> jax.Array:
        """Place 1D grid potential ``v`` on ``REP`` sharding (0-copy when already ``REP``)."""
        if isinstance(v, jax.Array):
            v_flat = v.reshape(-1)
            is_rep = (
                self.mesh is not None
                and getattr(getattr(v_flat, "sharding", None), "spec", None) == REP
                and getattr(getattr(v_flat, "sharding", None), "mesh", None) == self.mesh
            )
            if cast_real:
                v_use = v_flat if v_flat.dtype == jnp.float64 else v_flat.astype(jnp.float64)
                return v_use if is_rep else self.put(v_use)
            return v_flat if is_rep else self.put(v_flat)
        v_arr = np.asarray(v).reshape(-1)
        return self.put(np.asarray(v_arr, dtype=np.float64) if cast_real else v_arr)

    def on(self, v, orbitals: Orbitals):
        """``v psi_n`` as rows for one function ``v`` ``(n_r,)`` of the grid."""
        is_cplx_v = bool(jnp.iscomplexobj(v)) if isinstance(v, jax.Array) else bool(np.iscomplexobj(np.asarray(v)))
        use_rg = bool(
            getattr(self, "_partner", None) is not None
            and getattr(orbitals, "real_gamma", False)
            and not is_cplx_v
        )
        v_dev = self._v_to_rep(v, cast_real=use_rg)
        occ_psi = self.psi if orbitals is self.occupied else None
        if occ_psi is not None:
            if use_rg:
                return _times_real_gamma_program(self.mesh, self.plan)(occ_psi, v_dev, self.index, self._partner)
            return self.times(occ_psi, v_dev, self.index)
        # Lazy/chunked grid path: avoids materializing full (n_k, n_b, spins, n_r) when self.psi is None
        # or when an external orbital block exceeds _OCC_PSI_GRID_SHARE of the effective HBM ceiling.
        eff_budget = _eff_budget(self.prep)
        n_r = int(np.prod(self.grid))
        n_g = int(self.index.shape[1])
        orb_shape = _orb_rows_shape(orbitals)
        spins = max(1, int(orb_shape[2]) // max(1, n_g))
        orb_grid_bytes = (
            float(8 if use_rg else 16) * float(orb_shape[0]) * float(orb_shape[1])
            * float(spins) * float(n_r) / max(1, int(self.mesh.size))
        )
        use_chunked = (
            (orbitals is self.occupied and occ_psi is None)
            or (eff_budget is not None and eff_budget > 0.0
                and orb_grid_bytes > _OCC_PSI_GRID_SHARE * eff_budget)
        )
        with _temp_rows_ctx(orbitals) as orb_rows:
            if use_chunked:
                if use_rg:
                    return _times_rows_real_gamma_chunked_program(self.mesh, self.plan)(
                        orb_rows, v_dev, self.index, self._partner)
                return _times_rows_chunked_program(self.mesh, self.plan)(orb_rows, v_dev, self.index)
            if use_rg:
                psi = _to_grid_real_gamma_program(self.mesh, self.plan)(orb_rows, self.index)
                return _times_real_gamma_program(self.mesh, self.plan)(psi, v_dev, self.index, self._partner)
            psi = self.to_grid(orb_rows, self.index)
            return self.times(psi, v_dev, self.index)

    # -- The response -----------------------------------------------------------

    def empty(self, x, *, mirrored_basis=None):
        """The part of rows outside the occupied states."""
        if mirrored_basis is not None:
            return project_out_rows(x, None, self.mesh, mirrored_basis=mirrored_basis)
        with _temp_rows_ctx(self.occupied) as occ_rows:
            return project_out_rows(x, occ_rows, self.mesh)

    def relax(self, rhs, local, xc, *, stats: dict | None = None) -> jax.Array:
        """The orbitals ``z_i`` that carry the response of the occupied ones."""
        from jax.sharding import NamedSharding
        from common.collectives import device_put_process_local_cached
        from common.host_spill import safe_delete
        from lxkit import memory
        from .bands import _eff_target, _maybe_mirror_rows

        real_gamma = bool(getattr(self, "_real_gamma", False))
        basis_ctx = _temp_split_ctx(self.occupied) if real_gamma else _temp_rows_ctx(self.occupied)
        with basis_ctx as basis_cand:
            own_basis = False
            if real_gamma and basis_cand is None:
                with _temp_rows_ctx(self.occupied) as occ_r:
                    basis = self.real(occ_r)
                    own_basis = basis is not occ_r
            else:
                basis = basis_cand

            def feedback(weight, extra=0.0):
                hartree, exchange = self.kernel(weight)
                has_extra = isinstance(extra, jax.Array) or bool(np.any(extra))
                if has_extra:
                    more = self.kernel(extra, self.replaced_density)[1] if self.nlcc else self.kernel(extra)[1]
                    pot = hartree + exchange + more
                else:
                    pot = hartree + exchange
                v = self.scale * pot
                if not real_gamma:
                    return self.on(v, self.occupied)
                v_dev = self._v_to_rep(v, cast_real=True)
                if self.psi is not None:
                    return _real_programs(self.mesh, self.plan)[1](self.psi, v_dev, self.index, self._partner)
                return _real_times_rows_chunked_program(self.mesh, self.plan)(basis, v_dev, self.index, self._partner)

            occ_energy = np.asarray(self.occupied.energy, float) + self.prep.levels.top_ry
            e_dev = device_put_process_local_cached(occ_energy[..., None], NamedSharding(self.mesh, REP))
            eff = _eff_target(self.prep)
            room = memory.room_or_none(bucketed=True)
            room = eff if room is None else (min(float(room), eff) if eff > 0.0 else float(room))
            mir_occ = _maybe_mirror_rows(basis, self.mesh, room)
            empty = partial(project_out_rows, basis=basis, mesh=self.mesh, mirrored_basis=mir_occ)
            cg_stats = stats if stats is not None else {}
            try:
                def apply(x):
                    return empty(
                        self.shifted(x, self.occupied, energy_dev=e_dev)
                        + feedback(self._density_dev(self.occupied, x, occ_real=basis if real_gamma else None))
                    )
                source = feedback(local, xc)
                z_raw, steps = conjugate_gradients(
                    apply, -1.0 * empty(source if rhs is None else self.real(rhs) + source),
                    lambda r: empty(r * self.inverse), self.mesh,
                    what="response of the occupied orbitals", stats=cg_stats)
                z = self.as_complex(z_raw)
                if z is not z_raw:
                    safe_delete(z_raw)
            finally:
                if mir_occ is not None:
                    safe_delete(mir_occ)
                if own_basis:
                    safe_delete(basis)
        self.prep.receipt.setdefault("response_steps", []).append(steps)
        self.prep.receipt.setdefault("response_residuals", []).append(float(cg_stats.get("final_rel_residual", 0.0)))
        return z

    def force(self, slope: Slope, *, symmetrize: bool = True, return_parts: bool = False,
              stats: dict | None = None):
        """``dE/dR`` ``(n_at, 3)`` in Ry / bohr, atoms as in the WFN.

        When ``return_parts=True``, returns ``(grad, parts)`` where ``parts`` holds
        ``{"local_ionic_nlcc", "nonlocal", "nonlocal_explicit"}`` (linearly symmetrized
        alongside ``grad`` so ``grad == local_ionic_nlcc + nonlocal`` at zero extra GPU work).
        """
        from common.host_spill import safe_delete, safe_delete_owned
        from psp.ionic_gspace import ionic_gradient
        wfn, n_r = self.prep.wfn, int(np.prod(self.grid))
        local = np.zeros(n_r) + slope.local
        merged_slope = _merge_ket_pairs(slope.pairs, occupied=self.occupied)
        owned_temps: list = [chi for _, chi, owned in merged_slope if owned]
        z = None
        try:
            # Run non-occupied densities while self._psi is None, then park bands before
            # materializing self._psi for occupied densities and CG relax, freeing self._psi
            # before restoring bands so bands and self._psi never coexist on GPU.
            for orbitals, chi, _ in merged_slope:
                if orbitals is not self.occupied:
                    local = local + self.density(orbitals, chi)
            # L2: park bands (keeping occupied live) during CG when HBM headroom requires it, freeing
            # self._psi before restoring bands so they never coexist; when headroom is ample, keep
            # self._psi resident across RPA -> E_x-E_xc -> carriers to avoid recomputing occupied IFFTs.
            stored = getattr(self, "stored", None)
            aside_fn = getattr(self.prep, "aside_needed", None)
            drop_psi_after = True if not callable(aside_fn) else bool(aside_fn())
            bands_cm = (
                stored.aside(keep_occupied=True)
                if (stored is not None and hasattr(stored, "aside"))
                else nullcontext()
            )
            with bands_cm:
                try:
                    for orbitals, chi, _ in merged_slope:
                        if orbitals is self.occupied:
                            local = local + self.density(orbitals, chi)
                    z = self.relax(
                        slope.rhs, local, np.zeros(n_r) + slope.xc,
                        **({"stats": stats} if stats is not None else {}),
                    )
                    local = local + self.density(self.occupied, z)
                finally:
                    if drop_psi_after:
                        psi_tmp, self._psi = getattr(self, "_psi", None), None
                        safe_delete(psi_tmp)
            merged_all = _merge_ket_pairs(
                [(orb, chi) for orb, chi, _ in merged_slope] + [(self.occupied, z)],
                occupied=self.occupied,
            )
            for _, chi, owned in merged_all:
                if owned:
                    owned_temps.append(chi)
            # The core charge moves with the atoms too and is seen through the xc potential: that of the
            # start, and that taken out of the energy unless it is the valence electrons' own.
            seen = local if self.nlcc else local + slope.xc
            core = np.asarray(self.kernel(seen)[1]).reshape(-1) + slope.core
            local_grad = np.array(
                ionic_gradient(wfn, self.species, self.grid, local.reshape(self.grid), core.reshape(self.grid),
                               truncation_2d=self.slab),
                dtype=np.float64,
                copy=True,
            )
            if self.other is not None:
                weight = np.zeros(self.grid) + np.reshape(slope.start, self.grid if np.ndim(slope.start) else ())
                for species, sign in ((self.other, 1.0), (self.species, -1.0)):
                    local_grad += sign * ionic_gradient(wfn, species, self.grid, weight, None, truncation_2d=self.slab)
            n_atoms = int(self.setup.atom_tau.shape[0])
            nonlocal_explicit_sp = np.zeros((n_atoms, 3), dtype=np.float64) + slope.projector
            nonlocal_sp = nonlocal_explicit_sp.copy()
            z_dense = self._get_dense_z()
            if z_dense is not None:
                from psp.vnl_ops import vnl_projector_gradient_dense_pack_program
                grad_dense = vnl_projector_gradient_dense_pack_program(self.mesh)
                for orbitals, chi, _ in merged_all:
                    with _temp_rows_ctx(orbitals) as orb_rows:
                        nonlocal_sp = nonlocal_sp + np.asarray(here(grad_dense(
                            orb_rows, chi, z_dense, self.g, self.k_crys, self.vnl_pack)))
            else:
                from psp.vnl_ops import vnl_projector_gradient_streamed_program
                _, cap = self._resolve_vnl_stage_plan()
                grad_vnl = vnl_projector_gradient_streamed_program(self.mesh, mode="vnl", cap_bytes=cap)
                for orbitals, chi, _ in merged_all:
                    with _temp_rows_ctx(orbitals) as orb_rows:
                        for left, right in _rows_in_parts(self.mesh, orb_rows, chi):
                            try:
                                nonlocal_sp = nonlocal_sp + np.asarray(here(grad_vnl(
                                    left, right, self.g, self.k_crys, self.live, self.vnl_pack)))
                            finally:
                                safe_delete_owned(left, orb_rows)
                                safe_delete_owned(right, chi)
            # Projector tables run by species, inside a species as the WFN.
            nonlocal_grad = np.zeros_like(local_grad)
            nonlocal_explicit_grad = np.zeros_like(local_grad)
            kinds, types = np.asarray(self.setup.atom_z), np.asarray(wfn.atom_types, int)
            for kind in np.unique(kinds):
                mask_t = (types == kind)
                mask_k = (kinds == kind)
                nonlocal_grad[mask_t] += nonlocal_sp[mask_k]
                nonlocal_explicit_grad[mask_t] += nonlocal_explicit_sp[mask_k]
            out = local_grad + nonlocal_grad
            if symmetrize and int(wfn.ntran) > 1:
                out = symmetrized(out, wfn, self.prep.sym, self.grid)
                if return_parts:
                    local_grad = symmetrized(local_grad, wfn, self.prep.sym, self.grid)
                    nonlocal_grad = symmetrized(nonlocal_grad, wfn, self.prep.sym, self.grid)
                    nonlocal_explicit_grad = symmetrized(nonlocal_explicit_grad, wfn, self.prep.sym, self.grid)
            if return_parts:
                return out, {
                    "local_ionic_nlcc": local_grad,
                    "nonlocal": nonlocal_grad,
                    "nonlocal_explicit": nonlocal_explicit_grad,
                }
            return out
        finally:
            safe_delete(*owned_temps)
            self.rest()


def symmetrized(vectors, wfn, sym, grid) -> np.ndarray:
    """Mean over the space group of one polar vector per atom, ``(n_at, 3)`` Cartesian."""
    if int(wfn.ntran) == 1:
        return vectors
    if bool(np.any(getattr(sym, "qe_operation_antiunitary", False))):
        raise ValueError(
            "GATE forces_magnetic_soc: got: antiunitary magnetic symmetry operations in "
            "sym.qe_operation_antiunitary; want: unitary space-group operations only; "
            "why: polar-vector force symmetrization assumes unitary spatial symmetries without "
            "magnetic spin-flip cosets; fix: use a non-magnetic WFN or disable force symmetrization.")
    from symmetry_maps import build_wyckoff_atom_orbits
    image = build_wyckoff_atom_orbits(sym, wfn.atom_crys, wfn.atom_types, grid).atom_map
    turn = sym.cartesian_action(np.arange(len(image)), axial=False, time_odd=False)
    out = np.zeros_like(vectors)
    for to, r in zip(image, turn):
        out[to] += vectors @ r.T
    return out / len(image)
