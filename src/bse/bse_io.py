"""Compatibility facade for the BSE restart I/O, split 2026-08-10.

The code lives in four modules, each with one responsibility and one authority
rule stated in its own docstring:

``bse_window``
    Which bands are in the window, and how its axes are padded.  The
    ``PAD_EPS_GUARD_RY`` sentinel, the pad masks and counts, the ``eqp_corrections``
    re-slice, and the eigenvector writer's declared window.
``bse_head``
    The q=0 rank-1 Coulomb head: where its scalars come from, the ``w0_ready``
    gate that keeps a screened head off an unscreened tile, and the separate
    ``defer_whead`` question a pending densification asks.
``bse_densify``
    Coarse k-grid to fine: the exact real-space zero-pad, the one sharded
    densifier, C1's analytic per-fine-q head channel, and the whole-bundle
    interpolation the ``kgrid_fine`` key drives.
``bse_loading``
    Reading a GW restart into a BSE bundle: the readiness and q-wedge gates,
    the SlabIO / serial transports, and the two loaders.

NOTHING MOVED THAT CONSUMERS CAN SEE.  Every name this module exported before
the split is re-exported here and resolves to the same function object, so
every consumer's import is unchanged.  Only two test GUARDS that reach in to
patch or to read the source of moved code had to follow it.

Retiring the facade — repointing the import sites and deleting this file — is a
separate decision that has NOT been taken.  ``bse/vq_interp.py``'s lazy
``from . import bse_io`` is still on it deliberately: the lazy form is what
keeps the two modules out of an import cycle, so repointing it belongs with the
retirement rather than ahead of it.

Write new code against the module that owns the behaviour, not against this
file.
"""
from __future__ import annotations

import os
import numpy as np

from common.band_degeneracy import (DEFAULT_MODE, DEGENERACY_TOL_RY,
                                    check_band_window, resolve_band_window)
from common.collectives import (all_gather_processes, gather_to_host,
                                process_count, process_rank)
from common.log import get_logger

from .bse_deck import find_restart_file
from .bse_densify import (W_HEAD_DENSIFY_MODES, _interpolate_bse_data_to_grid,
                          _parse_grid_spec, _read_lorrax_input_quietly,
                          _resolve_kgrid_fine, build_w_head_channel,
                          decimate_W_q_to_subgrid, make_w_densifier,
                          pad_W_R_to_grid, resolve_w_head_densify,
                          w_pair_embedding)
from .bse_head import (_inject_q0_head, _parse_head_overrides,
                       _resolve_head_params)
from .bse_loading import (_load_ring_subset, _pad_first_two_axes, _pad_last_axis, _pad_last_two_axes, load_bse_data_from_restart_sharded)
from .bse_window import (PAD_EPS_GUARD_RY, _copy_mf_header, _generate_kpts_grid,
                         _log0, _parse_wfn_path, apply_eqp_and_reslice_bands,
                         n_pad_transitions, pad_zone_mask, pad_zone_mask_np,
                         resolve_n_occ)

log = get_logger(__name__)


from distrib_la import mesh_key as _mesh_key

_BSE_IO_KERNELS: dict = {}


def _pad_max_fn(mesh_xy, n_cond: int, n_val: int):
    """Cached sharded max over discarded pad entries on ``(b, nc_pad, nv_pad, nk)``."""
    key = ("pad_max", _mesh_key(mesh_xy), int(n_cond), int(n_val))
    fn = _BSE_IO_KERNELS.get(key)
    if fn is not None:
        return fn
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    nc, nv = int(n_cond), int(n_val)
    rep = NamedSharding(mesh_xy, P())

    def _pad_max(arr):
        ic = jnp.arange(arr.shape[1])[None, :, None, None] >= nc
        iv = jnp.arange(arr.shape[2])[None, None, :, None] >= nv
        mag = jnp.abs(arr)
        return jnp.max(jnp.where(ic | iv, mag, jnp.zeros((), dtype=mag.dtype)))

    fn = _BSE_IO_KERNELS[key] = jax.jit(_pad_max, out_shardings=rep)
    return fn


def _pad_max_pair_fn(mesh_xy, n_cond: int, n_val: int):
    """Fused sharded pad-max check over resonant ``X`` and coupling ``Y`` (1 sync)."""
    key = ("pad_max_pair", _mesh_key(mesh_xy), int(n_cond), int(n_val))
    fn = _BSE_IO_KERNELS.get(key)
    if fn is not None:
        return fn
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    nc, nv = int(n_cond), int(n_val)
    rep = NamedSharding(mesh_xy, P())

    def _pad_max_pair(x_arr, y_arr):
        ic = jnp.arange(x_arr.shape[1])[None, :, None, None] >= nc
        iv = jnp.arange(x_arr.shape[2])[None, None, :, None] >= nv
        mask = ic | iv
        mx = jnp.abs(x_arr)
        my = jnp.abs(y_arr)
        z = jnp.zeros((), dtype=mx.dtype)
        return jnp.stack((
            jnp.max(jnp.where(mask, mx, z)),
            jnp.max(jnp.where(mask, my, z)),
        ))

    fn = _BSE_IO_KERNELS[key] = jax.jit(_pad_max_pair, out_shardings=rep)
    return fn


def _bgw_slab_fn(mesh_xy, n_val: int, nv_pad: int, negate: bool = False):
    """Convert sharded ``(b, nc_pad, nv_pad, nk)`` to BGW ``(1, b, nk, nc_pad, nv_pad, 1, 2)``.

    Flips the logical valence slice ``0..n_val-1`` into BerkeleyGW VBM-down
    order while keeping the trailing pad ``n_val..nv_pad-1`` at the end so
    ``SlabIO.write_slab`` trims it cleanly to ``(1, b, nk, n_cond, n_val, 1, 2)``.
    """
    key = ("bgw_slab", _mesh_key(mesh_xy), int(n_val), int(nv_pad), bool(negate))
    fn = _BSE_IO_KERNELS.get(key)
    if fn is not None:
        return fn
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    perm = np.array(
        [int(n_val) - 1 - i if i < int(n_val) else i for i in range(int(nv_pad))],
        dtype=np.int32,
    )
    out_sh = NamedSharding(mesh_xy, P(None, None, None, "x", "y", None, None))
    sign = -1.0 if negate else 1.0

    def _convert(arr):
        # (b, nc_pad, nv_pad, nk) -> (b, nk, nc_pad, nv_pad)
        t = jnp.transpose(arr, (0, 3, 1, 2))
        t = jnp.take(t, jnp.asarray(perm), axis=3)
        if sign < 0.0:
            t = -t
        re_im = jnp.stack([jnp.real(t), jnp.imag(t)], axis=-1).astype(jnp.float64)
        return re_im[None, :, :, :, :, None, :]

    fn = _BSE_IO_KERNELS[key] = jax.jit(_convert, out_shardings=out_sh)
    return fn


def _bgw_slab_pair_fn(mesh_xy, n_val: int, nv_pad: int):
    """Fused ``(+Y, -Y)`` BGW slab conversion in ONE transpose+gather pass."""
    key = ("bgw_slab_pair", _mesh_key(mesh_xy), int(n_val), int(nv_pad))
    fn = _BSE_IO_KERNELS.get(key)
    if fn is not None:
        return fn
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    perm = np.array(
        [int(n_val) - 1 - i if i < int(n_val) else i for i in range(int(nv_pad))],
        dtype=np.int32,
    )
    out_sh = NamedSharding(mesh_xy, P(None, None, None, "x", "y", None, None))

    def _convert_pair(arr):
        t = jnp.transpose(arr, (0, 3, 1, 2))
        t = jnp.take(t, jnp.asarray(perm), axis=3)
        pos = jnp.stack([jnp.real(t), jnp.imag(t)], axis=-1).astype(jnp.float64)
        pos = pos[None, :, :, :, :, None, :]
        return pos, -pos

    fn = _BSE_IO_KERNELS[key] = jax.jit(_convert_pair, out_shardings=(out_sh, out_sh))
    return fn


def _write_eigenvectors_skeleton(
    output_file,
    eigenvalues_ev,
    *,
    n_val: int,
    n_cond: int,
    nkx: int,
    nky: int,
    nkz: int,
    n_write: int,
    use_tda: bool,
    dipoles,
    qp_rotations_file,
    dipole_attrs,
    k_shift,
    spin_kernel: int,
    wfn_path,
    wfn_grid: bool,
    write_body=None,
    atomic: bool = False,
):
    """Create the BGW ``eigenvectors.h5`` header + zero-initialized datasets on rank 0."""
    import h5py
    from common.collectives import _reserve_staging_path, _unlink_if_present
    from file_io.commit_state import prestripe_new_file

    nk = int(nkx) * int(nky) * int(nkz)
    ns = 1
    nQ = 1
    bse_hamiltonian_size = nk * int(n_cond) * int(n_val) * ns
    evec_sz = bse_hamiltonian_size if use_tda else 2 * bse_hamiltonian_size
    shape = (nQ, int(n_write), nk, int(n_cond), int(n_val), ns, 2)
    expected_bytes = (1 if use_tda else 4) * int(np.prod(shape)) * 8
    destination = os.fspath(output_file)
    staging = _reserve_staging_path(destination) if atomic else destination
    try:
        prestripe_new_file(staging, expected_bytes=expected_bytes)

        kpts = _generate_kpts_grid(nkx, nky, nkz, k_shift)
        exciton_Q_shifts = np.zeros((1, 3), dtype=np.float64)

        def _int(grp, name, val):
            grp.create_dataset(name, data=np.int32(val))

        with h5py.File(staging, "w") as f:
            exciton_header = f.create_group("exciton_header")
            _int(exciton_header, "versionnumber", 1)
            _int(exciton_header, "flavor", 2)
            if qp_rotations_file is not None:
                exciton_header.attrs["transition_basis"] = "qp_rotations"
                exciton_header.attrs["qp_rotations_file"] = os.path.abspath(qp_rotations_file)

            params = exciton_header.create_group("params")
            _int(params, "bse_hamiltonian_size", bse_hamiltonian_size)
            _int(params, "evec_sz", evec_sz)
            _int(params, "nevecs", n_write)
            _int(params, "ns", ns)
            _int(params, "nc", n_cond)
            _int(params, "nv", n_val)
            _int(params, "spin_kernel", spin_kernel)
            _int(params, "use_tda", 1 if use_tda else 0)

            kpoints = exciton_header.create_group("kpoints")
            _int(kpoints, "nk", nk)
            _int(kpoints, "nQ", nQ)
            kpoints.create_dataset("kpts", data=kpts)
            kpoints.create_dataset("exciton_Q_shifts", data=exciton_Q_shifts)

            exciton_data = f.create_group("exciton_data")
            exciton_data.create_dataset("eigenvalues", data=np.asarray(eigenvalues_ev, np.float64))
            dsets = tuple(
                exciton_data.create_dataset(name, shape=shape, dtype=np.float64)
                for name in ("eigenvectors", "eigenvectors_left",
                             "eigenvectors_deexcitation", "eigenvectors_deexcitation_left")
            )

            if wfn_path is not None:
                _copy_mf_header(f, wfn_path, None if wfn_grid else (kpts, (nkx, nky, nkz), k_shift))

            if write_body is not None:
                write_body(*dsets)

            if dipoles is not None:
                dset = exciton_data.create_dataset(
                    "dipoles",
                    data=np.stack([dipoles.real, dipoles.imag], axis=-1)[None])
                for key, value in (dipole_attrs or {}).items():
                    dset.attrs[key] = value
        if atomic:
            os.replace(staging, destination)
            staging = None
    finally:
        if atomic and staging is not None:
            _unlink_if_present(staging)


def _write_eigenvectors_serial(
    output_file,
    eigenvalues,
    eigenvectors,
    n_val: int,
    n_cond: int,
    nkx: int,
    nky: int,
    nkz: int,
    n_write: int,
    *,
    use_tda: bool = True,
    dipoles=None,
    qp_rotations_file=None,
    dipole_attrs=None,
    k_shift=(0.0, 0.0, 0.0),
    spin_kernel: int = 1,
    wfn_path=None,
    wfn_grid: bool = True,
) -> None:
    """Rank-0 serial BGW ``eigenvectors.h5`` writer sharing ``_write_eigenvectors_skeleton``."""
    ryd2ev = 13.6056980659
    if dipoles is not None:
        dipoles = np.asarray(dipoles)
        if dipoles.shape != (int(n_write), 3):
            raise ValueError(
                f"write_eigenvectors_stream: dipoles must be the per-state "
                f"(n_write, 3) = ({int(n_write)}, 3) array; got shape "
                f"{dipoles.shape} with use_tda={use_tda}")
    evals_ev = gather_to_host(eigenvalues[:n_write]) * ryd2ev
    n_cond, n_val = int(n_cond), int(n_val)
    _nc_arr, _nv_arr = (int(s) for s in eigenvectors.shape[-3:-1])
    if _nc_arr < n_cond or _nv_arr < n_val:
        raise ValueError(
            f"write_eigenvectors_stream: declared window n_cond={n_cond} "
            f"n_val={n_val} does not fit the eigenvectors' (nc, nv) = "
            f"({_nc_arr}, {_nv_arr}).  Pass the LOADER's resolved counts "
            f"(data['n_cond'] / data['n_val']) — under band_degeneracy = snap "
            f"the resolved window is the wider one.")

    def _to_bgw(comp, which):
        comp = np.asarray(comp)
        kept = comp[:n_cond, :n_val, :]
        if comp.shape[0] > n_cond or comp.shape[1] > n_val:
            w_kept = float(np.max(np.abs(kept))) if kept.size else 0.0
            w_drop = max(
                float(np.max(np.abs(comp[n_cond:, :, :]))) if comp.shape[0] > n_cond else 0.0,
                float(np.max(np.abs(comp[:, n_val:, :]))) if comp.shape[1] > n_val else 0.0,
            )
            if w_drop > 1.0e-10 * max(w_kept, 1.0e-300):
                raise ValueError(
                    f"write_eigenvectors_stream: trimming eigenvector {which} "
                    f"from (nc, nv) = ({comp.shape[0]}, {comp.shape[1]}) down "
                    f"to the declared window ({n_cond}, {n_val}) would DISCARD "
                    f"amplitude {w_drop:.3e} against a kept scale of {w_kept:.3e}.")
        c = np.ascontiguousarray(
            np.transpose(kept, (2, 0, 1))[:, :, ::-1][..., None], dtype=np.complex128)
        return c.view(np.float64).reshape(*c.shape, 2)

    from common.collectives import (
        _reserve_staging_path, _unlink_if_present, agree_io_error, rank0_transaction,
    )

    v0_x = v0_y = None
    if n_write > 0:
        v0 = gather_to_host(eigenvectors[0])
        if use_tda:
            v0_x = _to_bgw(v0[0] if np.ndim(v0) == 4 else v0, "0 (resonant X)")
        else:
            v0_x = _to_bgw(v0[0], "0 (resonant X)")
            v0_y = _to_bgw(v0[1], "0 (coupling Y)")

    destination = os.fspath(output_file)
    staging_box: dict[str, object] = {"path": None}

    def _create_skeleton_and_state0():
        staging = _reserve_staging_path(destination)
        staging_box["path"] = staging

        def _write0(evec_dset, left_dset, deex_dset, deex_left_dset):
            if n_write > 0:
                evec_dset[0, 0] = v0_x
                if v0_y is not None:
                    left_dset[0, 0] = v0_x
                    deex_dset[0, 0] = v0_y
                    deex_left_dset[0, 0] = -v0_y

        try:
            _write_eigenvectors_skeleton(
                staging, evals_ev,
                n_val=n_val, n_cond=n_cond, nkx=nkx, nky=nky, nkz=nkz, n_write=n_write,
                use_tda=use_tda, dipoles=dipoles, qp_rotations_file=qp_rotations_file,
                dipole_attrs=dipole_attrs, k_shift=k_shift, spin_kernel=spin_kernel,
                wfn_path=wfn_path, wfn_grid=wfn_grid, write_body=_write0,
                atomic=False,
            )
        except BaseException:
            _unlink_if_present(staging)
            staging_box["path"] = None
            raise

    # Create skeleton + state 0 inside rank0_transaction BEFORE entering the
    # collective gather loop for states 1..n_write-1 so peers never hang on
    # rank-0 I/O or header errors.
    rank0_transaction(
        destination,
        stage="bse.eigenvectors.skeleton",
        write=_create_skeleton_and_state0,
    )

    write_err: BaseException | None = None
    if process_rank() != 0:
        for i in range(1, n_write):
            gather_to_host(eigenvectors[i])
    else:
        staging = str(staging_box["path"])
        try:
            if n_write > 1:
                import contextlib
                from common.progress import LoopProgress
                from file_io.commit_state import open_h5_settled
                evec_dset = left_dset = deex_dset = deex_left_dset = None
                with contextlib.ExitStack() as h5_stack:
                    try:
                        f = h5_stack.enter_context(open_h5_settled(staging, "r+"))
                        grp = f["exciton_data"]
                        evec_dset = grp["eigenvectors"]
                        left_dset = grp["eigenvectors_left"]
                        deex_dset = grp["eigenvectors_deexcitation"]
                        deex_left_dset = grp["eigenvectors_deexcitation_left"]
                    except BaseException as exc:  # noqa: BLE001
                        write_err = exc
                    with LoopProgress(n_write, title=f"writing {os.path.basename(destination)}",
                                      item_name="state", quiet_single=True) as prog:
                        prog.step()
                        for i in range(1, n_write):
                            vec = gather_to_host(eigenvectors[i])
                            if write_err is None:
                                try:
                                    if use_tda:
                                        packed_x = _to_bgw(
                                            vec[0] if vec.ndim == 4 else vec,
                                            f"{i} (resonant X)",
                                        )
                                        packed_y = None
                                    else:
                                        packed_x = _to_bgw(vec[0], f"{i} (resonant X)")
                                        packed_y = _to_bgw(vec[1], f"{i} (coupling Y)")
                                    evec_dset[0, i] = packed_x
                                    if packed_y is not None:
                                        left_dset[0, i] = packed_x
                                        deex_dset[0, i] = packed_y
                                        deex_left_dset[0, i] = -packed_y
                                except BaseException as exc:  # noqa: BLE001
                                    write_err = exc
                            prog.step()
            if write_err is None:
                os.replace(staging, destination)
                staging_box["path"] = None
        except BaseException as exc:  # noqa: BLE001
            if write_err is None:
                write_err = exc
        finally:
            if staging_box["path"] is not None:
                _unlink_if_present(str(staging_box["path"]))

    agree_io_error(write_err, path=destination, stage="bse.eigenvectors.commit")
    if process_rank() == 0:
        log.debug(f"Wrote {n_write} eigenvectors to {output_file}"
                  + ("" if use_tda else " (+ coupling Y)")
                  + ("" if dipoles is None else " (+ per-state dipoles)"))


def _can_use_slab_io(eigenvectors, mesh_xy) -> tuple[bool, object]:
    """Return ``(use_parallel, resolved_mesh)`` when ``eigenvectors`` can stream via ``SlabIO``."""
    import jax
    from jax.sharding import NamedSharding

    if not isinstance(eigenvectors, jax.Array):
        return False, None
    sh = getattr(eigenvectors, "sharding", None)
    if not isinstance(sh, NamedSharding):
        return False, None
    mesh = sh.mesh if mesh_xy is None else mesh_xy
    if mesh is None or tuple(mesh.axis_names) != ("x", "y"):
        return False, None
    spec = tuple(sh.spec)
    # TDA: (n_states, nc_pad, nv_pad, nk) -> (None, 'x', 'y', None)
    # Full: (n_states, 2, nc_pad, nv_pad, nk) -> (None, None, 'x', 'y', None)
    if eigenvectors.ndim == 4:
        ok_spec = len(spec) >= 3 and spec[0] is None and spec[1] == "x" and spec[2] == "y"
    elif eigenvectors.ndim == 5:
        ok_spec = (len(spec) >= 4 and spec[0] is None and spec[1] is None
                   and spec[2] == "x" and spec[3] == "y")
    else:
        ok_spec = False
    if not ok_spec:
        return False, None
    from common.collectives import mesh_is_emulated
    from file_io.slab_io import probe_availability
    if mesh_is_emulated(mesh) or probe_availability()[0]:
        return True, mesh
    return False, None


def write_eigenvectors_stream(
    output_file,
    eigenvalues,
    eigenvectors,
    n_val,
    n_cond,
    nkx,
    nky,
    nkz,
    n_write,
    use_tda=True,
    dipoles=None,
    qp_rotations_file=None,
    dipole_attrs=None,
    k_shift=(0.0, 0.0, 0.0),
    spin_kernel=1,
    wfn_path=None,
    wfn_grid=True,
    *,
    mesh_xy=None,
):
    """Write ``eigenvectors.h5`` in BerkeleyGW format via parallel PHDF5 (``SlabIO``)
    with ``prestripe_new_file`` and automatic serial fallback.

    When ``eigenvectors`` is a sharded ``jax.Array`` on an ``('x', 'y')`` mesh
    and ``SlabIO`` is available (parallel MPI PHDF5 on ``P > 1``, per-shard
    serial backend on emulated single-process meshes), rank 0 prestripes the
    file and writes the BGW header skeleton, and every rank then writes ONLY
    its own ``(nc_loc, nv_loc)`` hyperslab collectively without ever gathering
    full eigenvectors to rank 0.  Otherwise falls back cleanly to the serial
    rank-0 writer (still calling ``prestripe_new_file`` on rank 0).
    """
    n_write = int(n_write)
    n_val = int(n_val)
    n_cond = int(n_cond)
    nk = int(nkx) * int(nky) * int(nkz)
    use_parallel, mesh = _can_use_slab_io(eigenvectors, mesh_xy)

    if not use_parallel:
        if process_count() > 1:
            per_state_bytes = 16 * nk * n_cond * n_val * (1 if use_tda else 2)
            if per_state_bytes > (256 << 20):
                raise RuntimeError(
                    "GATE bse_eigenvectors_serial_fallback_oom: serial fallback "
                    f"on process_count()={process_count()} would gather "
                    f"{per_state_bytes / (1 << 20):.1f} MiB per state (> 256 MiB) "
                    f"for (nk={nk}, n_cond={n_cond}, n_val={n_val}, use_tda={bool(use_tda)}); "
                    "use parallel PHDF5 SlabIO or reduce the BSE window."
                )
            log.warning(
                "write_eigenvectors_stream: SlabIO unavailable on process_count()=%d; "
                "falling back to serial rank-0 gather (%.1f MiB/state).",
                process_count(), per_state_bytes / (1 << 20),
            )
        return _write_eigenvectors_serial(
            output_file, eigenvalues, eigenvectors, n_val, n_cond, nkx, nky, nkz, n_write,
            use_tda=use_tda, dipoles=dipoles, qp_rotations_file=qp_rotations_file,
            dipole_attrs=dipole_attrs, k_shift=k_shift, spin_kernel=spin_kernel,
            wfn_path=wfn_path, wfn_grid=wfn_grid,
        )

    ryd2ev = 13.6056980659
    if use_tda:
        X_all = eigenvectors[:n_write, 0] if eigenvectors.ndim == 5 else eigenvectors[:n_write]
        Y_all = None
    else:
        if eigenvectors.ndim != 5 or int(eigenvectors.shape[1]) != 2:
            raise ValueError(
                f"write_eigenvectors_stream(use_tda=False) expects (n_states, 2, nc, nv, nk), "
                f"got {tuple(eigenvectors.shape)}")
        X_all = eigenvectors[:n_write, 0]
        Y_all = eigenvectors[:n_write, 1]

    nc_pad, nv_pad = int(X_all.shape[1]), int(X_all.shape[2])
    if nc_pad < n_cond or nv_pad < n_val:
        raise ValueError(
            f"write_eigenvectors_stream: eigenvector shape {tuple(X_all.shape)} smaller than "
            f"declared window (n_cond={n_cond}, n_val={n_val})")

    # Distributed pad-zero preflight (no host gather of eigenvectors).
    if nc_pad > n_cond or nv_pad > n_val:
        if Y_all is not None:
            bad_x, bad_y = [
                float(v) for v in np.asarray(
                    gather_to_host(_pad_max_pair_fn(mesh, n_cond, n_val)(X_all, Y_all)))
            ]
            if bad_x > 1e-12:
                raise ValueError(
                    f"write_eigenvectors_stream: non-zero amplitude in discarded pad of "
                    f"resonant X (max |pad| = {bad_x:.3e} > 1e-12); refusing silent truncation.")
            if bad_y > 1e-12:
                raise ValueError(
                    f"write_eigenvectors_stream: non-zero amplitude in discarded pad of "
                    f"coupling Y (max |pad| = {bad_y:.3e} > 1e-12); refusing silent truncation.")
        else:
            pad_max = _pad_max_fn(mesh, n_cond, n_val)
            bad_x = float(gather_to_host(pad_max(X_all)))
            if bad_x > 1e-12:
                raise ValueError(
                    f"write_eigenvectors_stream: non-zero amplitude in discarded pad of "
                    f"resonant X (max |pad| = {bad_x:.3e} > 1e-12); refusing silent truncation.")

    evals_ev = np.asarray(gather_to_host(eigenvalues), dtype=np.float64).real[:n_write] * ryd2ev
    dip_host = None
    if dipoles is not None:
        dip_host = np.asarray(gather_to_host(dipoles), dtype=np.complex128)[:n_write]
        if dip_host.shape != (n_write, 3):
            raise ValueError(f"dipoles must have shape ({n_write}, 3), got {dip_host.shape}")

    from common.collectives import collective_atomic_file_transaction, rank0_transaction
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.slab_io import SlabIO
    from runtime import tiles

    shape = (1, n_write, nk, n_cond, n_val, 1, 2)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    bytes_per_state = 16 * nk * (nc_pad // px) * (nv_pad // py)
    state_chunk = int(tiles.tile_units(max(bytes_per_state, 1), n_write, floor=1))

    to_bgw_pos = _bgw_slab_fn(mesh, n_val, nv_pad, negate=False)
    to_bgw_pair = _bgw_slab_pair_fn(mesh, n_val, nv_pad) if Y_all is not None else None

    from common.progress import LoopProgress

    def _write_staged(staging_path):
        rank0_transaction(
            staging_path,
            stage="bse.eigenvectors_stream.skeleton",
            write=lambda: _write_eigenvectors_skeleton(
                staging_path, evals_ev,
                n_val=n_val, n_cond=n_cond, nkx=nkx, nky=nky, nkz=nkz, n_write=n_write,
                use_tda=use_tda, dipoles=dip_host, qp_rotations_file=qp_rotations_file,
                dipole_attrs=dipole_attrs, k_shift=k_shift, spin_kernel=spin_kernel,
                wfn_path=wfn_path, wfn_grid=wfn_grid, atomic=False,
            ),
        )
        with SlabIO(staging_path, mode="a", mesh=mesh) as io:
            io.create_dataset("exciton_data/eigenvectors", shape=shape, dtype=np.float64)
            if Y_all is not None:
                for dname in ("exciton_data/eigenvectors_left",
                              "exciton_data/eigenvectors_deexcitation",
                              "exciton_data/eigenvectors_deexcitation_left"):
                    io.create_dataset(dname, shape=shape, dtype=np.float64)

            with LoopProgress(n_write, title=f"writing {os.path.basename(str(output_file))}",
                              item_name="state", quiet_single=True) as prog:
                for s0 in range(0, n_write, state_chunk):
                    s1 = min(s0 + state_chunk, n_write)
                    x_slab = to_bgw_pos(X_all[s0:s1])
                    off = (0, s0, 0, 0, 0, 0, 0)
                    io.write_slab("exciton_data/eigenvectors", x_slab, offset=off)
                    if Y_all is not None:
                        io.write_slab("exciton_data/eigenvectors_left", x_slab, offset=off)
                        y_pos, y_neg = to_bgw_pair(Y_all[s0:s1])
                        io.write_slab("exciton_data/eigenvectors_deexcitation", y_pos, offset=off)
                        io.write_slab("exciton_data/eigenvectors_deexcitation_left", y_neg, offset=off)
                    prog.step(count=s1 - s0)
            io.sync_writes()

    def _validate_staged(staging_path):
        with open_h5_settled(staging_path, "r") as h5:
            assert_committed(h5, path=staging_path)
            if "exciton_data/eigenvectors" not in h5:
                raise ValueError(f"{staging_path}: missing exciton_data/eigenvectors")

    collective_atomic_file_transaction(
        output_file, stage="bse.write_eigenvectors",
        write=_write_staged, validate_file=_validate_staged,
    )

    if process_rank() == 0:
        log.debug(f"Wrote {n_write} eigenvectors to {output_file} (SlabIO/PHDF5)"
                  + ("" if use_tda else " (+ coupling Y)")
                  + ("" if dipoles is None else " (+ per-state dipoles)"))


def estimate_restart_n_mu(
    params: dict,
    args,
    *,
    restart_file: str | None = None,
    mesh=None,
) -> int:
    """Rank-0-read, broadcast centroid count ``n_mu`` for BSE / exciton-bands MEMORY PLAN.

    Reads ``n_rmu_logical`` (or ``downfold_provenance.attrs["mu_small"]``) from
    the resolved restart HDF5 header on rank 0 once via ``rank0_read_payload``
    so downfolded bundles report their true ``mu_S`` without ``P``-rank Lustre
    MDS open storms.  Falls back to ``centroids_file`` and then the window heuristic.
    """
    from file_io.commit_state import open_h5_settled, rank0_read_payload

    input_path = str(getattr(args, "input", "") or "")
    probe_target = str(restart_file or input_path or ".")

    def _probe() -> int:
        rst = restart_file
        if rst is None and input_path:
            try:
                from .bse_deck import find_restart_file as _find_rst
                rst = _find_rst(input_path)
            except (OSError, ValueError, KeyError, RuntimeError):
                rst = None
        if rst and os.path.isfile(str(rst)):
            try:
                with open_h5_settled(str(rst), "r") as fh:
                    if "n_rmu_logical" in fh:
                        n_log = int(np.asarray(fh["n_rmu_logical"])[()])
                        if n_log > 0:
                            return n_log
                    if "n_rmu_logical" in fh.attrs:
                        n_log = int(fh.attrs["n_rmu_logical"])
                        if n_log > 0:
                            return n_log
                    if "downfold_provenance" in fh and "mu_small" in fh["downfold_provenance"].attrs:
                        n_log = int(fh["downfold_provenance"].attrs["mu_small"])
                        if n_log > 0:
                            return n_log
            except (OSError, KeyError, ValueError, TypeError) as exc:
                log.debug("restart n_mu probe skipped: %s", exc)
        cf = params.get("centroids_file")
        if cf:
            path = (str(cf) if os.path.isabs(str(cf))
                    else os.path.join(os.path.dirname(os.path.abspath(input_path)), str(cf)))
            if os.path.exists(path):
                try:
                    if path.endswith((".h5", ".hdf5")):
                        with open_h5_settled(path, "r") as fh:
                            for key in ("centroids_frac", "centroids", "r_mu"):
                                if key in fh:
                                    return max(1, int(fh[key].shape[0]))
                    else:
                        with open(path, encoding="utf-8", errors="replace") as fh:
                            count = sum(1 for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
                        if count > 0:
                            return count
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    log.debug("centroids_file line-count probe skipped: %s", exc)
        return max(64, (int(args.n_val) + int(args.n_cond)) * 16)

    return int(rank0_read_payload(
        probe_target, stage="bse.estimate_restart_n_mu", read=_probe, mesh=mesh,
    ))


__all__ = [
    "DEFAULT_MODE",
    "DEGENERACY_TOL_RY",
    "PAD_EPS_GUARD_RY",
    "W_HEAD_DENSIFY_MODES",
    "apply_eqp_and_reslice_bands",
    "build_w_head_channel",
    "check_band_window",
    "decimate_W_q_to_subgrid",
    "estimate_restart_n_mu",
    "find_restart_file",
    "load_bse_data_from_restart_sharded",
    "make_w_densifier",
    "n_pad_transitions",
    "pad_W_R_to_grid",
    "pad_zone_mask",
    "pad_zone_mask_np",
    "resolve_band_window",
    "resolve_n_occ",
    "resolve_w_head_densify",
    "w_pair_embedding",
    "write_eigenvectors_stream",
]
