"""Band operators of htransform: spin, atomic character, orbital moment.

Three steps, one owner each:

    band_operators             <psi_kn|O|psi_km> on the parents, unfolded
    interpolate_band_operator  the operator on htransform path states
    grid_moments               sum_n f(e_qn) <qn|O|qn> on a uniform q grid

Each operator is projected on the fitted band space at every coarse k and
carried into htransform's Galerkin basis as ``C^T O C^*``; that matrix is
Fourier-interpolated exactly as fH is.  A QP rotation ``U`` is unitary on
the fitted window, so ``C_QP^T O_QP C_QP^* = C^T O C^*``: the operators come
from the WFN states, the QP enters only through the fH eigenvectors.

The orbital moment is the modern-theory one (``psp.orbital_response``): a
stored velocity of the WFN's own states (:func:`stored_velocity`) is
interpolated like any band operator and contracted on the path, and its
coarse-grid parent rows give the per-cell total (:func:`orbital_totals`).
"""
import hashlib
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import (
    device_put_process_local,
    is_host_spill,
    release_host_spill,
)
from gw.qsgw_head import rotate_velocity_to_qp
from runtime.padding import pad_axis, padded_axis
from distrib_la import eigh_local, mesh_key as _mesh_key
from .fh_interp import (
    _cached as _cached_kernel,
    _herm_q_local,
    _make_flat_k_ifftn_fast,
    _newton_inv_masked,
    ibz_unfold_cache_key,
    should_force_face_route,
)

PAULI = np.array([[[0, 1], [1, 0]],
                  [[0, -1j], [1j, 0]],
                  [[1, 0], [0, -1]]], dtype=np.complex128)
_AXES = ("x", "y", "z")
_L_OF = {"s": 0, "p": 1, "d": 2, "f": 3}


def magnetization_axis(wfn):
    """``(n, source)``: the unit magnetization direction of the WFN's QE run.

    The schema that authenticates the WFN (``wfn.qe_symmetry_binding``) is
    read: ``output/magnetization/total_vec`` when nonzero (an SCF schema);
    otherwise, as in an NSCF schema, the input moment direction of the
    magnetic species (``spin_teta``/``spin_phi``, QE's angle1/angle2 in
    radians; absent means along z).  Without a schema or a magnetic
    species the axis is z, and the source says so.
    """
    import xml.etree.ElementTree as ET
    z = np.array([0.0, 0.0, 1.0])
    binding = getattr(wfn, "qe_symmetry_binding", None)
    if binding is None:
        return z, "default z (no QE schema authenticates this WFN)"
    path = binding.schema_path
    root = ET.parse(path).getroot()
    total = root.find("output/magnetization/total_vec")
    if total is not None:
        v = np.asarray(total.text.split(), dtype=np.float64)
        if np.linalg.norm(v) > 1e-6:
            return v / np.linalg.norm(v), f"{path} output total_vec"
    axes = set()
    species = root.find("input/atomic_species")
    for sp in (list(species) if species is not None else []):
        m = sp.findtext("starting_magnetization")
        if m is None or abs(float(m)) < 1e-12:
            continue
        th = float(sp.findtext("spin_teta") or 0.0)
        ph = float(sp.findtext("spin_phi") or 0.0)
        v = np.sign(float(m)) * np.array(
            [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        axes.add(tuple(np.round(v, 12)))
    if len(axes) == 1:
        return (np.asarray(axes.pop()),
                f"{path} input starting magnetization direction")
    return z, (f"default z ({path}: {len(axes)} distinct species "
               "directions, no output total)")


def _character_table(row_labels, channels):
    """(n_op, R) real 0/1 diagonal masks on the atomic rows of each ``[element:]l``."""
    ops = []
    for spec in channels:
        element, _, letter = spec.rpartition(":")
        if letter.lower() not in _L_OF:
            raise ValueError(f"orbital channel {spec!r}: want [element:]s|p|d|f")
        mask = np.array([int(lab[3]) == _L_OF[letter.lower()]
                         and (not element or lab[1] == element)
                         for lab in row_labels], dtype=np.float64)
        if not mask.any():
            raise ValueError(f"orbital channel {spec!r}: no PP_PSWFC row "
                             f"(have {sorted({(l[1], l[2]) for l in row_labels})})")
        ops.append(mask)
    return np.stack(ops)


def _apply_spin(psi, gvec, gmask, kvec):
    """Elementwise Pauli action ``sigma_a psi`` (avoids 2x2 GEMM + zeros)."""
    p0, p1 = psi[:, 0, :], psi[:, 1, :]
    sx = jnp.stack((p1, p0), axis=1)
    sy = jnp.stack((-1j * p1, 1j * p0), axis=1)
    sz = jnp.stack((p0, -p1), axis=1)
    return jnp.stack((sx, sy, sz), axis=-1)


def _spin_operator(geom):
    """``sigma_a psi``: spinor mixing, diagonal in G (a sweep ``apply_g``)."""
    from common.mtxel_sweep import Operator
    return Operator(apply_g=_apply_spin, ncomp=3, consts=(),
                    key=("spin", geom.ngkmax))


def _setup_cache_key(setup) -> str:
    """Content-addressed cache key for an atomic-orbital ``VNLSetup`` (never ``id()``)."""
    h = hashlib.blake2b(digest_size=16)
    for attr in ("dq", "n_q", "q_max", "prefactor", "cell_volume", "total_R", "nspinor", "l_max"):
        h.update(f"{attr}={getattr(setup, attr, None)!r};".encode("utf-8"))
    B = getattr(setup, "B", None)
    if B is not None:
        arr = np.ascontiguousarray(np.asarray(B, dtype=np.float64))
        h.update(arr.tobytes())
    for ch in getattr(setup, "channels", ()) or ():
        h.update(
            f"ch:{getattr(ch, 'l', None)},{getattr(ch, 'nbeta', None)},"
            f"{getattr(ch, 'msize', None)},{getattr(ch, 'R', None)};".encode("ascii")
        )
        tau = getattr(ch, "tau", None)
        if tau is not None:
            h.update(np.ascontiguousarray(np.asarray(tau, dtype=np.float64)).tobytes())
    g_tab = getattr(setup, "G_table", None)
    if g_tab is not None:
        arr = np.ascontiguousarray(np.asarray(g_tab))
        h.update(f"G:{arr.dtype.str}:{arr.shape}:".encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _character_operator(geom, setup, mask):
    """``sum_r |Zt_r> M_o,r <Zt_r| psi`` on the Loewdin rows ``Zt``.

    Band layout (a sweep ``apply``): the Loewdin overlap needs all of G.
    """
    from common.mtxel_sweep import Operator
    from psp import vnl_ops

    def apply(psi_n, gvec, gmask, bidx, kvec, m):
        Z = vnl_ops.build_vnl_kdata_traced(kvec, gvec, setup).Z * gmask[None, :]
        O = jnp.conj(Z) @ Z.T
        O = 0.5 * (O + jnp.conj(O.T))
        lam, U = eigh_local(O)
        lam_floor = 1e-12 * jnp.maximum(jnp.max(lam), 1.0)
        inv_sqrt = jnp.where(lam > lam_floor, lax.rsqrt(jnp.maximum(lam, lam_floor)), 0.0)
        Zt = ((U * inv_sqrt[None, :]) @ jnp.conj(U.T)).T @ Z
        proj = jnp.einsum("rG,nsG->rsn", jnp.conj(Zt), psi_n[0])
        # Diagonal real mask on r: elementwise scale instead of (n_op, R, R) matmul.
        masked = m[:, :, None, None] * proj[None]
        return jnp.einsum("rG,orsn->nsGo", Zt, masked, optimize=True)[None]

    return Operator(apply=apply, ncomp=int(mask.shape[0]), consts=(mask,),
                    key=("atomic_character", geom.ngkmax, _setup_cache_key(setup)))


def band_operators(wfn, band_range, mesh, sym, *, pseudos, channels=()):
    """``<psi_kn|O|psi_km>`` on the full BZ, ``(n_op, nk, nb_pad, nb_pad)``.

    Operators, in order: sigma_x, sigma_y, sigma_z; one projector per orbital
    ``channels`` entry, on the Loewdin-orthogonalized PP_PSWFC rows (QE
    projwfc's projector; radial functions j-averaged as in
    ``psp.hubbard_ops``).  The dipole driver's route: the WFN's own
    (file-wedge) psi at ``band_sphere_spec``, one ``common.mtxel_sweep``
    pass, then ``symmetry_maps``' file-wedge unfold, sigma as an axial
    time-odd vector and a projector as an invariant scalar.  The full BZ is
    then in the loader's unfold gauge, the Galerkin fit's (ctilde's).  Per
    rank: nk_irr nb ns ngkmax 16 / P bytes of psi.
    """
    from common.mtxel_sweep import SweepGeometry, sweep_matrix_elements
    from common.wfn_layout import band_sphere_spec
    from psp.dft_operators import padded_gvectors
    from psp.hubbard_ops import build_atwfc_setup
    from symmetry_maps import (apply_band_matrix_symmetry,
                               unfold_file_wedge_to_full_bz)

    if int(wfn.nspinor) != 2:
        raise ValueError("band_operators: spin needs a spinor WFN")
    names = [f"sigma_{a}" for a in _AXES] + [f"char_{c}" for c in channels]
    lo, hi = (int(b) for b in band_range)
    psi = wfn.load(bands=(lo, hi), k="ibz", sharding=band_sphere_spec())
    geom = SweepGeometry(mesh=mesh, fft_grid=wfn.fft_grid,
                         ngkmax=int(psi.shape[3]), nb=hi - lo, ns=2,
                         nk=int(psi.shape[0]),
                         cell_volume=float(wfn.cell_volume))
    ops = [_spin_operator(geom)]
    if channels:
        upf = {el: getattr(p, "_source_path") for el, p in pseudos.items()}
        setup, row_labels = build_atwfc_setup(wfn, upf, nspinor=2)
        ops.append(_character_operator(
            geom, setup, _character_table(row_labels, channels)))
    gtab = padded_gvectors(wfn, k="ibz")
    blocks = sweep_matrix_elements(
        psi, geom=geom, operator=tuple(ops), gvecs=gtab.gvecs,
        gmask=gtab.mask, box_index=wfn.box_index(k="ibz"),
        kvecs=np.asarray(gtab.kvecs))
    del psi
    full = [unfold_file_wedge_to_full_bz(sym, b) for b in blocks]
    full[0] = apply_band_matrix_symmetry(full[0], component_mix=(
        sym.cartesian_action(np.asarray(sym.sym_idx_k), axial=True,
                             time_odd=True)))
    return jnp.moveaxis(jnp.concatenate(full, axis=1), 1, 0), names


def stored_velocity(path, *, wfn, wfn_path, sym, mesh, band_range=None):
    """``(parents, energies, label)`` of the WFN's stored velocity at ``path``.

    ``dipole.h5`` on a DFT WFN or an SC run's ``dipole_qsgw.h5`` on its
    ``WFN_qp.h5``, authenticated by ``file_io.dipole.velocity_stamp``.
    ``parents`` is ``(n_parent, 3, nb, nb)`` Ry Bohr (bra n, ket m, file band
    order, the selected ``band_range`` or every stored band) at the
    file-wedge rows ``sym.kirr_fullids``. ``energies`` keeps the complete
    two-dimensional file table there: interpolation also needs the first
    unfitted band's energy. A QP velocity with no
    Sigma term refuses.  COLLECTIVE over ``mesh``.
    """
    from file_io.dipole import velocity_stamp
    from file_io.restart_bundle import read_dipole_parent_window
    label, basis, energies = velocity_stamp(path, wfn=wfn, wfn_path=wfn_path, mesh=mesh)
    if basis == "qp" and not label.startswith("v_DFT +"):
        raise ValueError(
            f"GATE qp_velocity_sigma_term: {path} is a QP-basis velocity "
            f"labelled {label!r}; want v_DFT + a Sigma term "
            "(sc_head_update = parallel_transport); why: the DFT velocity "
            "with QP energies is not d(H_QP)/dk (claim 3218)")
    rows = np.asarray(sym.kirr_fullids, dtype=np.int64)
    bands = (0, int(energies.shape[1])) if band_range is None else band_range
    parents = read_dipole_parent_window(
        path, rows, *bands, nk_full=int(sym.nk_tot),
        mesh=mesh)
    return parents, energies[rows], label


@partial(jax.jit, static_argnames=("width_ry",))
def _orbital_totals_jit(parents, energies, mu_ry, deps_tol_ry, *,
                        width_ry: float):
    """Per-parent modern-theory orbital magnetization (one cached compile)."""
    from psp.orbital_response import orbital_magnetization

    def _one(x):
        return orbital_magnetization(
            x[0], x[1], mu_ry=mu_ry, width_ry=width_ry,
            deps_tol_ry=deps_tol_ry)

    return lax.map(_one, (parents, energies))


def operator_diagonals(ops, nb_fit: int, mesh):
    """Real band diagonals ``(n_op, nk, nb_fit)`` without gathering ``(nb, nb)``."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    sh = getattr(ops, "sharding", None)
    spec = (tuple(sh.spec) + (None,) * (ops.ndim - len(tuple(sh.spec)))
            if isinstance(sh, NamedSharding) else (None,) * ops.ndim)
    sharded_xy = (px == py and int(mesh.size) > 1 and spec[-2:] == ("x", "y")
                  and ops.shape[-2] % px == 0 and ops.shape[-1] % py == 0)

    def _build():
        rep = NamedSharding(mesh, P())
        if not sharded_xy:
            @partial(jax.jit, out_shardings=rep)
            def _diag(x):
                return jnp.diagonal(x, axis1=2, axis2=3)[:, :, :nb_fit].real
            return _diag

        def _local_diag(tile):
            d = jnp.diagonal(tile, axis1=2, axis2=3).real
            owned = jnp.where(lax.axis_index("x") == lax.axis_index("y"), d, 0.0)
            return lax.psum(owned, "y")  # exact-reduce: one diagonal owner rx==ry per block

        sm = shard_map(_local_diag, mesh=mesh, in_specs=P(None, None, "x", "y"),
                       out_specs=P(None, None, "x"), check_vma=False)

        @partial(jax.jit, out_shardings=rep)
        def _diag(x):
            return sm(x)[:, :, :nb_fit]
        return _diag

    return _cached_kernel(("op_diag", _mesh_key(mesh), int(nb_fit), sharded_xy),
                          _build)(ops)


def orbital_totals(parents, energies, sym, *, nelec, width_ry, deps_tol_ry):
    """Per-cell modern-theory orbital moment from parent rows, in mu_B.

    ``psp.orbital_response.orbital_magnetization`` over every stored band,
    one mapped call over the parent k, with the star weights of
    ``sym.irr_idx_k`` and averaged over the group's axial time-odd action:
    the full-BZ sum without the unfold.  ``width_ry = None``: T = 0 at
    midgap of the ``nelec`` lowest bands; else the fixed-N Fermi-Dirac mu.
    Returns ``(mu_ry, E_top_ry, m (3,))``; ``E_top`` is the star-weighted
    mean energy of the highest stored band.
    """
    from gw.efermi import solve_smearing_occupations
    weights = np.bincount(np.asarray(sym.irr_idx_k),
                          minlength=len(energies)) / float(sym.nk_tot)
    E = np.sort(energies, axis=1)
    nb = E.shape[1]
    if width_ry is None:            # QE's count is a float: 129.99999 is 130
        n = int(round(float(nelec)))
        if (abs(float(nelec) - n) > 1e-3 or not 0 < n < nb
                or E[:, n - 1].max() >= E[:, n].min()):
            raise ValueError(
                "GATE orbital_totals_t0_gap: T = 0 needs an integer count "
                f"below a gap; got N = {float(nelec):.6f} of {nb} bands"
                + (f", top occupied {E[:, n - 1].max():.6f} Ry >= lowest "
                   f"empty {E[:, n].min():.6f} Ry" if 0 < n < nb else "")
                + "; fix: set occ_smearing_width_ry (fixed-N Fermi-Dirac)")
        mu = 0.5 * (E[:, n - 1].max() + E[:, n].min())
    else:
        mu = float(solve_smearing_occupations(
            E, weights, float(nelec), float(width_ry), state_capacity=1.0,
            family="fd")[0])
    if E[:, -1].min() <= mu + 10.0 * (width_ry or 0.0):
        raise ValueError(
            f"GATE orbital_totals_empty_band: no band of the {nb} lies wholly "
            f"above mu = {mu:.6f} Ry + 10 kT; fix: raise ncond")
    m_k = _orbital_totals_jit(
        parents, energies, jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(deps_tol_ry, dtype=jnp.float64),
        width_ry=float(width_ry or 0.0))
    rows = np.asarray(sym.active_symmetry_rows, dtype=np.int32)
    projector = np.asarray(sym.cartesian_action(
        rows, axial=True, time_odd=True), dtype=np.float64).mean(axis=0)
    return float(mu), weights @ E[:, -1], weights @ np.asarray(m_k) @ projector.T


def _unfold_polar_component_2d_kernel(mesh):
    """On-device 2D-sharded polar time-odd unfold for ONE Cartesian component.

    Consumes IBZ parents ``(n_parent, 3, nb_pad, nb_pad)`` at
    ``P(None, None, 'x', 'y')`` and emits ONE component
    ``(1, nk_full, nb_pad, nb_pad)`` at ``P(None, None, 'x', 'y')`` with zero
    host or GPU ``(3, nk_full, nb, nb)`` replication.
    """
    def _build():
        sh_2d = NamedSharding(mesh, P(None, None, "x", "y"))

        def _local_unfold(p_loc, irr_l, trs_l, rot_a):
            out_k = (rot_a[:, 0, None, None] * p_loc[irr_l, 0]
                     + rot_a[:, 1, None, None] * p_loc[irr_l, 1]
                     + rot_a[:, 2, None, None] * p_loc[irr_l, 2])
            out_k = jnp.where(trs_l[:, None, None], jnp.conj(out_k), out_k)
            return out_k[None, ...]

        sm = shard_map(
            _local_unfold, mesh=mesh,
            in_specs=(P(None, None, "x", "y"), P(), P(), P()),
            out_specs=P(None, None, "x", "y"), check_vma=False)

        @partial(jax.jit, out_shardings=sh_2d)
        def _run(p_2d, irr_d, trs_d, rot_a):
            return sm(p_2d, irr_d, trs_d, rot_a)
        return _run

    return _cached_kernel(("unfold_polar_comp_2d", _mesh_key(mesh)), _build)


def _pad_parents_2d_kernel(mesh, nb_pad: int):
    """Pad trailing band axes of device ``parents`` to ``nb_pad`` on ``P(None,None,'x','y')``."""
    def _build():
        sh_2d = NamedSharding(mesh, P(None, None, "x", "y"))

        @partial(jax.jit, out_shardings=sh_2d)
        def _pad(p_win):
            pad_n = nb_pad - int(p_win.shape[-1])
            if pad_n > 0:
                p_win = jnp.pad(p_win, ((0, 0), (0, 0), (0, pad_n), (0, pad_n)))
            return p_win
        return _pad

    return _cached_kernel(("pad_parents_2d", _mesh_key(mesh), int(nb_pad)), _build)


def path_orbital_moments(parents, sym, window, source_coefficients,
                         path_coefficients, kpath, kgrid, mesh, energies,
                         deps_tol_ry, *, B_at_mu):
    """Wavepacket moments ``(q, 3, band)`` mu_B of the path states.

    Streams one Cartesian velocity component at a time 2D-sharded on
    ``P(None, None, 'x', 'y')`` from the IBZ parent window directly into
    :func:`interpolate_band_operator`, never materializing a replicated
    ``(3, nk_full, nb, nb)`` tensor on host or device.
    """
    from common.collectives import gather_to_host
    from psp.orbital_response import orbital_moments
    from symmetry_maps import star_tables_of

    p_win = parents[:, :, window, window]
    n_rows = int(p_win.shape[0])
    if n_rows != int(sym.nk_red):
        raise ValueError(
            f"path_orbital_moments: parents has {n_rows} rows but "
            f"sym.nk_red = {int(sym.nk_red)}.")
    irr, sym_rows, n_sym_spatial = star_tables_of(sym)
    nk_tot = int(sym.nk_tot)
    if sym_rows.shape != (nk_tot,):
        raise ValueError(
            f"path_orbital_moments: sym.sym_idx_k has shape {sym_rows.shape}, "
            f"expected ({nk_tot},).")
    rotations = np.asarray(sym.cartesian_action(
        sym_rows, axial=False, time_odd=True), dtype=np.float64)
    if rotations.shape != (nk_tot, 3, 3):
        raise ValueError(
            f"path_orbital_moments: invalid Cartesian actions shape {rotations.shape}.")
    trs = (sym_rows >= int(n_sym_spatial))

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    p_lcm = math.lcm(px, py)
    nb_win = int(p_win.shape[-1])
    nb_pad = -(-nb_win // p_lcm) * p_lcm
    sh_2d = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())
    if isinstance(p_win, jax.Array):
        p_win_2d = _pad_parents_2d_kernel(mesh, nb_pad)(p_win)
    else:
        p_np = np.asarray(p_win, dtype=np.complex128)
        if nb_pad > nb_win:
            p_np = np.pad(p_np, ((0, 0), (0, 0), (0, nb_pad - nb_win),
                                 (0, nb_pad - nb_win)))
        p_win_2d = device_put_process_local(p_np, sh_2d)
        del p_np

    irr_dev = device_put_process_local(irr, rep)
    trs_dev = device_put_process_local(trs, rep)
    unfold_fn = _unfold_polar_component_2d_kernel(mesh)
    kpath_np = np.asarray(kpath)
    n_q_ret = len(energies)
    v_parts = []
    for a in range(3):
        rot_a = device_put_process_local(rotations[:, a, :], rep)
        v_a = unfold_fn(p_win_2d, irr_dev, trs_dev, rot_a)
        vp_a = interpolate_band_operator(
            v_a, source_coefficients, path_coefficients, kpath_np,
            kgrid, mesh, B_at_mu=B_at_mu)
        v_a.delete()
        v_parts.append(np.asarray(gather_to_host(vp_a))[:n_q_ret])
        vp_a.delete()
    p_win_2d.delete()
    v_path = np.concatenate(v_parts, axis=1)
    return np.asarray(orbital_moments(v_path, energies,
                                      deps_tol_ry=deps_tol_ry)[0])


def _operator_R_ifft_kernel(mesh, kgrid):
    kgrid_t = tuple(int(v) for v in kgrid)

    def _build():
        inverse = _make_flat_k_ifftn_fast(
            mesh, kgrid_t, P(None, None, None, None, "x", "y"), norm="backward")

        @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, "x", "y")))
        def _ifft_one(value):
            return inverse(jnp.moveaxis(value, 0, 1))[:, 0]
        return _ifft_one

    return _cached_kernel(("operator_R_ifft", _mesh_key(mesh), kgrid_t), _build)


def _operator_R_batch_ifft_kernel(mesh, kgrid):
    kgrid_t = tuple(int(v) for v in kgrid)

    def _build():
        inverse = _make_flat_k_ifftn_fast(
            mesh, kgrid_t, P(None, None, None, None, "x", "y"), norm="backward")

        @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, None, "x", "y")))
        def _ifft_batch(value):
            return inverse(jnp.moveaxis(value, 0, 1))
        return _ifft_batch

    return _cached_kernel(("operator_R_batch_ifft", _mesh_key(mesh), kgrid_t), _build)


def _unfold_source_if_ibz(source_coefficients, kgrid, mesh, ibz_unfold):
    """Expand IBZ ``source_coefficients`` ``(nk_irr, nb, rank)`` to full BZ when needed."""
    nk_full = int(np.prod(kgrid))
    if (ibz_unfold is not None
            and int(source_coefficients.shape[0]) == int(ibz_unfold.nk_irr) < nk_full
            and int(ibz_unfold.nk_tot) == nk_full):
        from isdf.galerkin import unfold_galerkin_array
        return unfold_galerkin_array(
            source_coefficients, ibz_unfold, mesh, is_target=False)
    return source_coefficients


def _operator_R_batch(operator_cart, source_coefficients, kgrid, mesh, *,
                      _conj_padded_coefficients=None, ibz_unfold=None):
    """Component-batched lattice image ``(nk, n_comp, rank, rank)`` on ``P(None, None, 'x', 'y')``."""
    if _conj_padded_coefficients is None:
        src = _unfold_source_if_ibz(source_coefficients, kgrid, mesh, ibz_unfold)
        coefficients = pad_axis(
            src, operator_cart.shape[-1], axis=1).array
        _conj_padded_coefficients = jnp.conj(coefficients)
    operator_basis = rotate_velocity_to_qp(
        operator_cart, _conj_padded_coefficients, mesh=mesh)
    return _operator_R_batch_ifft_kernel(mesh, kgrid)(operator_basis)


def _operator_R(operator_cart, source_coefficients, kgrid, mesh, *,
                _conj_padded_coefficients=None, ibz_unfold=None):
    """Lattice image ``(nk, rank, rank)`` of ONE band operator ``(1,k,n,n)``.

    The shared two-sided contraction is ``U^H O U``; here ``U = conj(C)``,
    giving ``C^T O C^*`` since ``C[k,n,a] = <B_a|psi_kn>``.  Sharded
    ``P(None,'x','y')`` like ``fH_R``.
    """
    return _operator_R_batch(
        operator_cart, source_coefficients, kgrid, mesh,
        _conj_padded_coefficients=_conj_padded_coefficients,
        ibz_unfold=ibz_unfold)[:, 0]


def _component_batch_size(n_op: int, nk: int, rank: int, mesh,
                          stage: str, *, extra_factor: int = 4,
                          room_bytes: int | None = None) -> int:
    """Byte-driven component batch size in ``[1, n_op]`` (zero hardcoded caps)."""
    if n_op <= 1:
        return max(1, int(n_op))
    from common.gpu_utils import shared_device_room
    from runtime.tiles import tile_units
    per_comp_dev = max(
        1, (extra_factor * int(nk) * int(rank) * int(rank) * 16
            + max(int(mesh.size), 1) - 1) // max(int(mesh.size), 1))
    if room_bytes is not None:
        room = int(room_bytes)
        if room <= 0:
            return 1
    else:
        room = shared_device_room(stage)
    if isinstance(room, (int, np.integer)) and int(room) > 0:
        from lxkit import memory
        cap = memory.room_cap_bytes(0.25, floor=1, ceil=1 << 60, room_bytes=int(room))
        return max(1, min(int(n_op), cap // per_comp_dev))
    return max(1, min(int(n_op), int(tile_units(per_comp_dev, int(n_op)))))


def _check_shapes(operator_cart, source_coefficients, kgrid):
    nk, nb, _rank = source_coefficients.shape
    if (operator_cart.ndim != 4 or operator_cart.shape[1] != nk
            or operator_cart.shape[-1] != operator_cart.shape[-2]
            or operator_cart.shape[-1] < nb
            or int(np.prod(kgrid)) != nk):
        raise ValueError('Band operator, source basis and k grid disagree')


def interpolate_band_operator(operator_cart, source_coefficients,
                              path_coefficients, kpath, kgrid, mesh, *,
                              B_at_mu, image_record_fn=None):
    """Return (q_carrier,component,band,band) matrices in the path basis.

    ``operator_cart`` is (component,k,n,n), ``source_coefficients`` is
    (k,n,rank), and ``path_coefficients`` is (q_carrier,rank,band), exactly
    as returned by htransform.  Matrix elements use bra n, ket m.  The q
    carrier is cut into passes of one q per device; one ``lax.scan`` runs
    every pass of a component (the per-node-pair Wigner–Seitz sum over the
    geometry of ``B_at_mu`` is local on the matrix face, one face->q
    exchange per pass, then the local band rotation).
    ``image_record_fn(component, operator_R)``, when given, sees each
    component's lattice image (``_operator_R``) before it is consumed, so a
    caller can take a receipt of it (``fh_interp.image_locality``) without a
    second image ever being resident.
    """
    from bandstructure.fh_interp import (NODE_ROUTES, admit_node_route,
                                         node_fourier, node_fourier_1r_stream,
                                         node_pair_table, node_route_map)
    ibz_unfold = getattr(B_at_mu, "ibz_unfold", None)
    source_coefficients = _unfold_source_if_ibz(
        source_coefficients, kgrid, mesh, ibz_unfold)
    _check_shapes(operator_cart, source_coefficients, kgrid)
    rank = int(source_coefficients.shape[2])
    nq_carrier = int(path_coefficients.shape[0])
    step = int(mesh.size)
    if (path_coefficients.shape[1] != rank or nq_carrier % step
            or len(kpath) > nq_carrier):
        raise ValueError('Path coefficients do not cover the requested k path')
    n_pass = nq_carrier // step
    q_tab_np = np.zeros((nq_carrier, 3))
    q_tab_np[:len(kpath)] = np.asarray(kpath)
    # Device d holds carrier rows [d*n_pass, (d+1)*n_pass); pass p takes
    # row d*n_pass + p on every device, so no coefficient moves.
    q_tab_np = np.swapaxes(q_tab_np.reshape(step, n_pass, 3), 0, 1)
    table = node_pair_table(B_at_mu, kgrid, mesh)
    code_is_host = is_host_spill(table["code"])
    batch = NamedSharding(mesh, P(('x', 'y'), None, None))
    face_comp_sh = NamedSharding(mesh, P(None, None, "x", "y"))

    def _program_batch(route):
        @partial(jax.jit, out_shardings=NamedSharding(
            mesh, P(('x', 'y'), None, None, None)))
        def _scan(q_tab, coefficients, operator_R, code):
            c_tab = jnp.swapaxes(coefficients.reshape(
                (step, n_pass) + coefficients.shape[1:]), 0, 1)

            def one(q, c):
                value = node_fourier(q, operator_R, code, table, mesh,
                                     route=route)
                if route == "q-batched":
                    c = jax.lax.with_sharding_constraint(c, batch)
                return jnp.einsum('qmi,qamn,qnj->qaij', jnp.conj(c), value, c,
                                  optimize=True)

            def one_pass(_, xs):
                return None, node_route_map(route, one, *xs)

            _, out = jax.lax.scan(one_pass, None, (q_tab, c_tab), unroll=1)
            return jnp.swapaxes(out, 0, 1).reshape(
                (nq_carrier,) + out.shape[2:])
        return _scan

    def _program_stream_pass(route):
        @partial(jax.jit, out_shardings=NamedSharding(
            mesh, P(('x', 'y'), None, None, None)))
        def _rot_pass(value, c):
            if route == "q-batched":
                c = jax.lax.with_sharding_constraint(c, batch)
                return jnp.einsum('qmi,qamn,qnj->qaij', jnp.conj(c), value, c,
                                  optimize=True)
            v_f = jax.lax.with_sharding_constraint(value, face_comp_sh)
            return node_route_map(
                "face",
                lambda v_one, c_one: jnp.einsum(
                    'qmi,qamn,qnj->qaij', jnp.conj(c_one), v_one, c_one,
                    optimize=True),
                v_f, c)
        return _rot_pass

    q_tab = device_put_process_local(q_tab_np, NamedSharding(mesh, P()))
    conj_padded = jnp.conj(pad_axis(
        source_coefficients, operator_cart.shape[-1], axis=1).array)
    n_op = int(operator_cart.shape[0])
    nk = int(source_coefficients.shape[0])
    b_comp = _component_batch_size(
        n_op, nk, rank, mesh, "orbital path band operator batch")
    parts = []
    scans: dict[int, object] = {}
    stream_routes: dict[int, tuple[str, object]] = {}
    c_tab_host_sh = (
        jnp.swapaxes(
            path_coefficients.reshape((step, n_pass) + path_coefficients.shape[1:]),
            0, 1)
        if code_is_host else None)
    from common.gpu_utils import shared_device_room as _orb_shared_room
    _orb_op_room_raw = _orb_shared_room("orbital_path_op")
    _orb_op_room = int(_orb_op_room_raw) if isinstance(_orb_op_room_raw, (int, np.integer)) else 0
    for a0 in range(0, n_op, b_comp):
        a1 = min(a0 + b_comp, n_op)
        width = a1 - a0
        operator_R = _operator_R_batch(
            operator_cart[a0:a1], source_coefficients, kgrid, mesh,
            _conj_padded_coefficients=conj_padded)
        if image_record_fn is not None:
            for j in range(width):
                image_record_fn(a0 + j, operator_R[:, j])
        if code_is_host:
            if width not in stream_routes:
                from lxkit import memory as _lx_memory
                _force_face = _lx_memory.force_distributed_la() and int(mesh.size) > 1
                _pr_sh = (face_comp_sh if _force_face
                          else NamedSharding(mesh, P(("x", "y"), None, None, None)))
                _pr_val = jax.ShapeDtypeStruct(
                    (step, width, rank, rank), operator_R.dtype, sharding=_pr_sh)
                stream_routes[width] = admit_node_route(
                    f"band operator on the path 1-R streamed ({width} x {rank}^2)",
                    _program_stream_pass,
                    (_pr_val, c_tab_host_sh[0]),
                    rank=rank, mesh_xy=mesh,
                    routes=("face",) if _force_face else NODE_ROUTES,
                    cache_key=("orbital_path_op_stream", _mesh_key(mesh),
                               int(rank), int(step), int(width)),
                    room_bytes=_orb_op_room)
            rt_s, rot_fn = stream_routes[width]
            pass_outs = []
            for p_i in range(n_pass):
                val_p = node_fourier_1r_stream(
                    q_tab_np[p_i], operator_R, table["code"], table, mesh,
                    route=rt_s, hermitian=True)
                res_p = jax.block_until_ready(rot_fn(val_p, c_tab_host_sh[p_i]))
                if isinstance(val_p, jax.Array) and not val_p.is_deleted():
                    val_p.delete()
                pass_outs.append(res_p)
            stacked = jnp.swapaxes(jnp.stack(pass_outs, axis=0), 0, 1)
            parts.append(stacked.reshape((nq_carrier,) + stacked.shape[2:]))
        else:
            if width not in scans:
                scan_cache_key = (
                    "orbital_path_op_batch", _mesh_key(mesh), int(rank),
                    int(nq_carrier), int(n_pass), int(width), table["_cache_key"])
                _, scans[width] = admit_node_route(
                    f"band operator on the path ({width} x {rank}^2)",
                    _program_batch,
                    (q_tab, path_coefficients, operator_R, table["code"]),
                    rank=rank, mesh_xy=mesh,
                    routes=NODE_ROUTES,
                    cache_key=scan_cache_key,
                    room_bytes=_orb_op_room)
            parts.append(jax.block_until_ready(
                scans[width](q_tab, path_coefficients, operator_R, table["code"])))
        operator_R.delete()
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def _grid_moments_expect_kernel(mesh, route: str, table: dict):
    def _build():
        @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, ("x", "y"), None)))
        def _expect(O_R, V, code, Qz):
            from bandstructure.fh_interp import node_fourier, node_route_map

            def one(qz, v):
                return jnp.einsum("qan,qab,qbn->qn", jnp.conj(v),
                                  node_fourier(qz, O_R, code, table, mesh, route=route),
                                  v, optimize=True).real

            _, D = jax.lax.scan(
                lambda _, xs: (None, node_route_map(route, one, *xs)),
                None, (Qz, V), unroll=1)
            return D
        return _expect

    return _cached_kernel(("grid_moments_expect", _mesh_key(mesh), route,
                           table["_cache_key"]), _build)


def _grid_moments_expect_grid_kernel(mesh, route: str, table: dict,
                                     grid_plan: dict, n_plane: int,
                                     carrier: int, n_comp: int):
    def _build():
        from bandstructure.fh_interp import node_fourier_grid, node_route_map
        Nz = int(grid_plan["fine_grid"][2])
        p_idx = jnp.arange(carrier, dtype=jnp.int32) % n_plane

        @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, None, ("x", "y"), None)))
        def _expect_batch(box_O, V, iz_arr):
            def one_plane(_, xs):
                iz, v = xs
                if route == "q-batched":
                    O_q = node_fourier_grid(
                        box_O, grid_plan, table, mesh, route="q-batched",
                        iz_slice=iz, iz_pad_to=carrier)
                    out = jnp.einsum(
                        "qan,qcab,qbn->cqn", jnp.conj(v), O_q, v,
                        optimize=True).real
                    return None, out

                def one_q(q_idx, v_one):
                    O_q = node_fourier_grid(
                        box_O, grid_plan, table, mesh, route="face",
                        q_start=q_idx[0], q_count=1)
                    return jnp.einsum(
                        "qan,qcab,qbn->qcn", jnp.conj(v_one), O_q, v_one,
                        optimize=True).real

                q_indices = p_idx * Nz + iz
                d_q = node_route_map(route, one_q, q_indices, v)
                return None, jnp.swapaxes(d_q, 0, 1)

            _, D = jax.lax.scan(one_plane, None, (iz_arr, V), unroll=1)
            # D has shape (Nz, n_comp, carrier, n_states) -> (n_comp, Nz, carrier, n_states)
            return jnp.swapaxes(D, 0, 1)
        return _expect_batch

    return _cached_kernel(
        ("grid_moments_expect_grid", _mesh_key(mesh), route,
         grid_plan["cache_key"], int(n_plane), int(carrier), int(n_comp)),
        _build)


def _grid_moments_expect_compact_kernel(mesh, route: str, table: dict,
                                        n_comp: int):
    """Component-batched compact ``node_fourier`` expectation kernel (no WS-box)."""
    def _build():
        from bandstructure.fh_interp import node_fourier, node_route_map

        @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, None, ("x", "y"), None)))
        def _expect_batch(O_R, code, V, Qz):
            def one_plane(_, xs):
                qz, v = xs
                if route == "q-batched":
                    O_q = node_fourier(
                        qz, O_R, code, table, mesh, route="q-batched")
                    out = jnp.einsum(
                        "qan,qcab,qbn->cqn", jnp.conj(v), O_q, v,
                        optimize=True).real
                    return None, out

                def one_q(q_one, v_one):
                    O_q = node_fourier(
                        q_one, O_R, code, table, mesh, route="face")
                    return jnp.einsum(
                        "qan,qcab,qbn->qcn", jnp.conj(v_one), O_q, v_one,
                        optimize=True).real

                d_q = node_route_map(route, one_q, qz, v)
                return None, jnp.swapaxes(d_q, 0, 1)

            _, D = jax.lax.scan(one_plane, None, (Qz, V), unroll=1)
            return jnp.swapaxes(D, 0, 1)
        return _expect_batch

    return _cached_kernel(
        ("grid_moments_expect_compact", _mesh_key(mesh), route,
         table["_cache_key"], int(n_comp)),
        _build)


def _grid_moments_plane_diag_kernel(mesh, route: str):
    """Module-cached 1-plane diagonal expectation kernel for streamed :func:`grid_moments`."""
    def _build():
        from bandstructure.fh_interp import node_route_map
        out_sh = NamedSharding(mesh, P(None, ("x", "y"), None))

        @partial(jax.jit, out_shardings=out_sh)
        def _plane_diag(O_q, v_p):
            if route == "q-batched":
                return jnp.einsum("qan,qcab,qbn->cqn", jnp.conj(v_p), O_q, v_p, optimize=True).real
            d_q = node_route_map(
                "face",
                lambda o_one, v_one: jnp.einsum(
                    "qan,qcab,qbn->qcn", jnp.conj(v_one), o_one, v_one, optimize=True).real,
                O_q, v_p)
            return jnp.swapaxes(d_q, 0, 1)

        return _plane_diag

    return _cached_kernel(("grid_moments_plane_diag", _mesh_key(mesh), str(route)), _build)


def _local_shard_nbytes(arr, p_dev: int = 1) -> int:
    """Return the per-device byte footprint of ``arr`` without assuming full sharding.

    Inspects ``arr.addressable_shards`` or ``arr.sharding.shard_shape(arr.shape)``
    so replicated or partially-sharded arrays are never undercounted.
    """
    if arr is None:
        return 0
    if isinstance(arr, jax.Array):
        if arr.is_deleted():
            return 0
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            return max(int(s.data.nbytes) for s in shards)
    sh = getattr(arr, "sharding", None)
    if sh is not None and hasattr(sh, "shard_shape") and hasattr(arr, "shape") and hasattr(arr, "dtype"):
        try:
            shard_sh = sh.shard_shape(arr.shape)
            return int(math.prod(int(d) for d in shard_sh)) * int(np.dtype(arr.dtype).itemsize)
        except Exception:
            pass
    if hasattr(arr, "nbytes"):
        return int(arr.nbytes)
    return 0


def grid_moments(fH_R, f_params, operator_R_builders, kgrid, grid,
                 n_states, mesh, *, B_at_mu, ctilde, log_fn=None,
                 consume: bool = False):
    """Energies and band diagonals of the fitted states on a uniform q grid.

    Returns ``(E (Nq, n_states) Ry, D (n_op, Nq, n_states), newton
    residual)`` with q in C order over ``grid``.  Each ``q_z`` plane uses
    a WS-box-pruned 2D FFT on the compact folded WS box when the grid plan
    uses an FFT regime and fits within the 45% room guard, or compact
    ``node_fourier`` summation otherwise.
    """
    from bandstructure.fh_interp import (
        NODE_ROUTES, admit_node_route, coarse_start_block, log_top_block,
        newton_inv, node_fold_box, node_fourier, node_fourier_1r_stream,
        node_fourier_grid, node_pair_table, node_route_map,
        pair_ws_grid_plan, pair_ws_grid_plan_uses_fft, start_columns,
        top_block_eigh)
    from common.gpu_utils import shared_device_room
    a_f, n_f, shift = f_params
    Nx, Ny, Nz = (int(v) for v in grid)
    n_plane = Nx * Ny
    carrier = padded_axis(n_plane, mesh, name="moment grid plane",
                          spec=P(('x', 'y'), None, None), axis=0).carrier
    plane_q = NamedSharding(mesh, P(None, ('x', 'y'), None))
    plane_v = NamedSharding(mesh, P(None, ('x', 'y'), None, None))
    rep = NamedSharding(mesh, P())
    table = node_pair_table(B_at_mu, kgrid, mesh)
    code = table["code"]
    stream_eval = bool(is_host_spill(fH_R) or is_host_spill(code))
    grid_plan = pair_ws_grid_plan(table, (Nx, Ny, Nz), (0.0, 0.0, 0.0))
    # q of every plane in C order (row i*Ny + j), periodically wrapped on tail.
    ij = np.stack(np.meshgrid(np.arange(Nx) / Nx, np.arange(Ny) / Ny,
                              indexing='ij'), -1).reshape(-1, 2)
    ij_pad = ij[np.arange(carrier) % n_plane]
    Qz_np = np.zeros((Nz, carrier, 3))
    Qz_np[:, :, :2] = ij_pad[None]
    Qz_np[:, :, 2] = (np.arange(Nz) / Nz)[:, None]
    Qz = device_put_process_local(Qz_np, rep)
    iz_arr = device_put_process_local(np.arange(Nz, dtype=np.int32), rep)
    f_params_dev = device_put_process_local(
        np.array([a_f, n_f, shift], dtype=np.float64), rep)
    rank = int(fH_R.shape[-1])
    nk = int(fH_R.shape[0])
    ibz_unfold = getattr(B_at_mu, "ibz_unfold", None)
    ibz_for_start = (
        ibz_unfold
        if (ibz_unfold is not None
            and int(ctilde.shape[0]) == int(ibz_unfold.nk_irr) < nk)
        else None)
    _p_dev = max(1, int(mesh.size))
    _q_loc = max(1, carrier // _p_dev)
    analytic_plane_bytes = (
        16.0 * (float(_q_loc + 1) * float(rank) * float(rank)
                + float(_q_loc) * 5.0 * float(rank) * float(int(ctilde.shape[1]) + 32)))
    _gm_room = shared_device_room("grid_moments.room")
    _gm_room_f = (float(_gm_room)
                  if isinstance(_gm_room, (int, float, np.integer, np.floating))
                  else 0.0)
    _gm_room_i = int(_gm_room_f) if _gm_room_f > 0.0 else None
    _force_face = should_force_face_route(analytic_plane_bytes, _gm_room_f)
    _n_box = int(grid_plan["n_box"])
    _box_fH_b = 16.0 * float(_n_box) * float(rank) * float(rank) / float(_p_dev)
    _fold_peak_need = 2.0 * _box_fH_b
    _fft_q_count = 1 if _force_face else carrier
    use_grid_fft = (
        (not stream_eval)
        and pair_ws_grid_plan_uses_fft(grid_plan, _fft_q_count, aligned_start=True)
        and not (_gm_room_f > 0.0 and _fold_peak_need > 0.45 * _gm_room_f)
    )
    if use_grid_fft:
        box_fH = node_fold_box(fH_R, code, grid_plan, mesh)
        if consume and isinstance(fH_R, jax.Array) and not fH_R.is_deleted():
            jax.block_until_ready(box_fH)
            fH_R.delete()
    else:
        box_fH = None

    def _solve_program(route):
        p_idx = jnp.arange(carrier, dtype=jnp.int32) % n_plane
        axes = tuple(mesh.axis_names)
        q_mat_sh = NamedSharding(mesh, P(("x", "y"), None, None))
        q_eig_sh = NamedSharding(mesh, P(("x", "y"), None))
        face_sh = NamedSharding(mesh, P(None, "x", "y"))

        if route == "q-batched":
            def _local_plane_solve(fH_q_l, x0_l, fp_l):
                fH_q_h = _herm_q_local(fH_q_l)
                values, vectors, steps_l, block_res_l = top_block_eigh(
                    fH_q_h, x0_l, (0, n_states))
                energies, res_l = _newton_inv_masked(
                    fp_l[0], fp_l[1], fp_l[2], values[:, :n_states].real)
                steps_g = lax.pmax(steps_l, axis_name=axes)
                res_pair = lax.pmax(jnp.stack((res_l, block_res_l)), axis_name=axes)
                return (energies, vectors[:, :, :n_states],
                        res_pair[0], steps_g, res_pair[1])

            _sharded_plane = shard_map(
                _local_plane_solve, mesh=mesh,
                in_specs=(P(("x", "y"), None, None), P(("x", "y"), None, None), P()),
                out_specs=(P(("x", "y"), None), P(("x", "y"), None, None),
                           P(), P(), P()),
                check_vma=False)

            if stream_eval:
                @partial(jax.jit,
                         out_shardings=(q_eig_sh, q_mat_sh, rep, rep, rep))
                def _solve_q_stream(fH_q_raw, ctilde_in, columns_in, qz_in, fp):
                    x0 = jax.lax.with_sharding_constraint(
                        coarse_start_block(ctilde_in, kgrid, qz_in, columns_in,
                                           ibz_unfold=ibz_for_start),
                        q_mat_sh)
                    return _sharded_plane(
                        jax.lax.with_sharding_constraint(fH_q_raw, q_mat_sh),
                        x0, fp)
                return _solve_q_stream

            if use_grid_fft:
                @partial(jax.jit, out_shardings=(plane_q, plane_v, rep, rep, rep))
                def _solve_q(box_in, ctilde_in, columns_in, Qz_in, iz_in, fp):
                    def one_plane(_, xs):
                        qz, iz = xs
                        x0 = jax.lax.with_sharding_constraint(
                            coarse_start_block(ctilde_in, kgrid, qz, columns_in,
                                               ibz_unfold=ibz_for_start),
                            q_mat_sh)
                        fH_q_raw = node_fourier_grid(
                            box_in, grid_plan, table, mesh, route="q-batched",
                            hermitian=False, iz_slice=iz, iz_pad_to=carrier)
                        return None, _sharded_plane(fH_q_raw, x0, fp)

                    _, (E, V, res, steps, block_res) = jax.lax.scan(
                        one_plane, None, (Qz_in, iz_in), unroll=1)
                    return E, V, jnp.max(res), jnp.max(steps), jnp.max(block_res)
                return _solve_q

            @partial(jax.jit, out_shardings=(plane_q, plane_v, rep, rep, rep))
            def _solve_q_compact(fH_in, code_in, ctilde_in, columns_in, Qz_in, fp):
                def one_plane(_, qz):
                    x0 = jax.lax.with_sharding_constraint(
                        coarse_start_block(ctilde_in, kgrid, qz, columns_in,
                                           ibz_unfold=ibz_for_start),
                        q_mat_sh)
                    fH_q_raw = node_fourier(
                        qz, fH_in, code_in, table, mesh, route="q-batched",
                        hermitian=False)
                    return None, _sharded_plane(fH_q_raw, x0, fp)

                _, (E, V, res, steps, block_res) = jax.lax.scan(
                    one_plane, None, Qz_in, unroll=1)
                return E, V, jnp.max(res), jnp.max(steps), jnp.max(block_res)
            return _solve_q_compact

        if stream_eval:
            @partial(jax.jit, out_shardings=(q_eig_sh, q_mat_sh, rep, rep, rep))
            def _solve_face_stream(fH_q_face, ctilde_in, columns_in, qz_in, fp):
                def one_q(fH_one, q_one):
                    x0 = coarse_start_block(ctilde_in, kgrid, q_one, columns_in,
                                            ibz_unfold=ibz_for_start)
                    values, vectors, steps, block_res = top_block_eigh(
                        fH_one, x0, (0, n_states), mesh_xy=mesh)
                    energies, residual = newton_inv(
                        fp[0], fp[1], fp[2], values[:, :n_states].real)
                    return (energies, vectors[:, :, :n_states], residual,
                            steps, block_res)

                e_p, v_p, res_p, st_p, br_p = node_route_map(
                    "face", one_q,
                    jax.lax.with_sharding_constraint(fH_q_face, face_sh), qz_in)
                return e_p, v_p, jnp.max(res_p), jnp.max(st_p), jnp.max(br_p)
            return _solve_face_stream

        if use_grid_fft:
            @partial(jax.jit, out_shardings=(plane_q, plane_v, rep, rep, rep))
            def _solve_wsfft(box_in, ctilde_in, columns_in, Qz_in, iz_in, fp):
                def one_plane(_, xs):
                    qz, iz = xs

                    def one_q(q_one, q_idx):
                        x0 = coarse_start_block(ctilde_in, kgrid, q_one, columns_in,
                                                ibz_unfold=ibz_for_start)
                        fH_q = node_fourier_grid(
                            box_in, grid_plan, table, mesh, route="face",
                            q_start=q_idx[0], q_count=1)
                        values, vectors, steps, block_res = top_block_eigh(
                            fH_q, x0, (0, n_states), mesh_xy=mesh)
                        energies, residual = newton_inv(
                            fp[0], fp[1], fp[2], values[:, :n_states].real)
                        return (energies, vectors[:, :, :n_states], residual,
                                steps, block_res)

                    q_indices = p_idx * Nz + iz
                    return None, node_route_map(route, one_q, qz, q_indices)

                _, (E, V, res, steps, block_res) = jax.lax.scan(
                    one_plane, None, (Qz_in, iz_in), unroll=1)
                return E, V, jnp.max(res), jnp.max(steps), jnp.max(block_res)
            return _solve_wsfft

        @partial(jax.jit, out_shardings=(plane_q, plane_v, rep, rep, rep))
        def _solve_compact(fH_in, code_in, ctilde_in, columns_in, Qz_in, fp):
            def one_plane(_, qz):
                def one_q(q_one):
                    x0 = coarse_start_block(ctilde_in, kgrid, q_one, columns_in,
                                            ibz_unfold=ibz_for_start)
                    fH_q = node_fourier(
                        q_one, fH_in, code_in, table, mesh, route="face")
                    values, vectors, steps, block_res = top_block_eigh(
                        fH_q, x0, (0, n_states), mesh_xy=mesh)
                    energies, residual = newton_inv(
                        fp[0], fp[1], fp[2], values[:, :n_states].real)
                    return (energies, vectors[:, :, :n_states], residual,
                            steps, block_res)

                return None, node_route_map(route, one_q, qz)

            _, (E, V, res, steps, block_res) = jax.lax.scan(
                one_plane, None, Qz_in, unroll=1)
            return E, V, jnp.max(res), jnp.max(steps), jnp.max(block_res)
        return _solve_compact

    columns = device_put_process_local(start_columns(
        rank, int(ctilde.shape[1])), rep)
    _ibz_key = ibz_unfold_cache_key(ibz_for_start)
    if stream_eval:
        _pr_sh = (NamedSharding(mesh, P(None, "x", "y")) if _force_face
                  else NamedSharding(mesh, P(("x", "y"), None, None)))
        _pr_fh = jax.ShapeDtypeStruct((carrier, rank, rank), ctilde.dtype, sharding=_pr_sh)
        solve_args = (_pr_fh, ctilde, columns, Qz[0], f_params_dev)
        solve_tag = f"moment grid fH(q) 1-R streamed top block ({rank}^2)"
        solve_key = ("grid_moments_solve_stream", _mesh_key(mesh),
                     tuple(int(v) for v in kgrid), int(carrier), int(rank),
                     int(n_states), _ibz_key)
    elif use_grid_fft:
        solve_args = (box_fH, ctilde, columns, Qz, iz_arr, f_params_dev)
        solve_tag = f"moment grid fH(q) WS-FFT top block ({rank}^2)"
        solve_key = ("grid_moments_solve_wsfft", _mesh_key(mesh),
                     tuple(int(v) for v in kgrid), grid_plan["cache_key"],
                     int(n_states), _ibz_key)
    else:
        solve_args = (fH_R, code, ctilde, columns, Qz, f_params_dev)
        solve_tag = f"moment grid fH(q) compact top block ({rank}^2)"
        solve_key = ("grid_moments_solve_compact", _mesh_key(mesh),
                     tuple(int(v) for v in kgrid), table["_cache_key"],
                     int(n_states), _ibz_key)
    route, _solve = admit_node_route(
        solve_tag, _solve_program, solve_args, rank=rank, mesh_xy=mesh,
        routes=("face",) if _force_face else NODE_ROUTES,
        cache_key=solve_key,
        analytic_bytes=None if _force_face else analytic_plane_bytes)

    if stream_eval:
        e_planes, v_planes = [], []
        res_list, st_list, br_list = [], [], []
        for iz in range(Nz):
            fH_q_p = node_fourier_1r_stream(
                Qz_np[iz], fH_R, code, table, mesh,
                route=route, hermitian=(route == "face"))
            ep, vp, rp, sp, brp = _solve(
                fH_q_p, ctilde, columns, Qz[iz], f_params_dev)
            jax.block_until_ready(vp)
            if isinstance(fH_q_p, jax.Array) and not fH_q_p.is_deleted():
                fH_q_p.delete()
            e_planes.append(ep)
            v_planes.append(vp)
            res_list.append(rp)
            st_list.append(sp)
            br_list.append(brp)
        E = jnp.stack(e_planes, axis=0)
        V = jnp.stack(v_planes, axis=0)
        residual = jnp.max(jnp.stack(res_list))
        steps = jnp.max(jnp.stack(st_list))
        block_res = jnp.max(jnp.stack(br_list))
    else:
        E, V, residual, steps, block_res = _solve(*solve_args)
    if log_fn is not None:
        steps_h, block_res_h = jax.device_get((steps, block_res))
        log_top_block(log_fn, "moments grid", int(ctilde.shape[1]),
                      steps_h, block_res_h)
    jax.block_until_ready(E)
    if box_fH is not None:
        box_fH.delete()
    elif consume:
        if is_host_spill(fH_R):
            release_host_spill(fH_R)
        elif isinstance(fH_R, jax.Array) and not fH_R.is_deleted():
            fH_R.delete()

    # Component-batched operator evaluation: accept either a single callable
    # returning (nk, n_op, rank, rank) or a sequence of per-component builders.
    from lxkit import memory as _orb_mem

    def _post_solve_room(*extra_resident) -> int | None:
        """Refresh agreed post-solve room (accounting for live ``V`` / ``O`` buffers)."""
        live = (
            _orb_mem.room_or_none(bucketed=True)
            if (hasattr(_orb_mem, "room_or_none") and "budget" in _orb_mem.run())
            else None
        )
        used_per_dev = 0
        for arr in extra_resident:
            if isinstance(arr, jax.Array) and not arr.is_deleted():
                used_per_dev += _local_shard_nbytes(arr, _p_dev)
        sub_room = (
            max(0, int(_gm_room_i) - used_per_dev)
            if _gm_room_i is not None else None
        )
        if isinstance(live, (int, float, np.integer, np.floating)):
            live_i = max(0, int(live))
            return min(live_i, sub_room) if (sub_room is not None and not consume) else live_i
        return sub_room

    def _can_fold_o(width: int, *, room_bytes: int | None = None) -> bool:
        if not (use_grid_fft and route == "q-batched"):
            return False
        if not pair_ws_grid_plan_uses_fft(grid_plan, carrier, aligned_start=True):
            return False
        box_o_b = 16.0 * float(_n_box) * float(width) * float(rank) * float(rank) / float(_p_dev)
        if room_bytes is not None:
            o_room_f = float(max(0, int(room_bytes)))
            return o_room_f > 0.0 and 2.0 * box_o_b <= 0.45 * o_room_f
        return not (_gm_room_f > 0.0 and 2.0 * box_o_b > 0.45 * _gm_room_f)

    def _expect_stream_batch(O_sub, v_all):
        _plane_diag = _grid_moments_plane_diag_kernel(mesh, route)
        d_planes = []
        for iz in range(Nz):
            O_q = node_fourier_1r_stream(
                Qz_np[iz], O_sub, code, table, mesh, route=route, hermitian=True)
            dp = jax.block_until_ready(_plane_diag(O_q, v_all[iz]))
            if isinstance(O_q, jax.Array) and not O_q.is_deleted():
                O_q.delete()
            d_planes.append(dp)
        return jnp.swapaxes(jnp.stack(d_planes, axis=0), 0, 1)

    code_is_host = is_host_spill(code)
    D_parts = []
    if callable(operator_R_builders):
        O_all = operator_R_builders()
        n_op = int(O_all.shape[1])
        _op_room = _post_solve_room(V, O_all)
        b_comp = _component_batch_size(
            n_op, int(grid_plan["n_box"]) if use_grid_fft else nk, rank, mesh,
            "orbital grid moments operator batch", room_bytes=_op_room)
        for c0 in range(0, n_op, b_comp):
            c1 = min(c0 + b_comp, n_op)
            width = c1 - c0
            if code_is_host:
                D_parts.append(_expect_stream_batch(O_all[:, c0:c1], V))
            elif _can_fold_o(width, room_bytes=_op_room):
                box_O = node_fold_box(O_all[:, c0:c1], code, grid_plan, mesh)
                expect_fn = _grid_moments_expect_grid_kernel(
                    mesh, route, table, grid_plan, n_plane, carrier, width)
                D_parts.append(jax.block_until_ready(expect_fn(box_O, V, iz_arr)))
                box_O.delete()
            else:
                expect_fn = _grid_moments_expect_compact_kernel(
                    mesh, route, table, width)
                D_parts.append(jax.block_until_ready(
                    expect_fn(O_all[:, c0:c1], code, V, Qz)))
        O_all.delete()
    else:
        builders = list(operator_R_builders)
        n_op = len(builders)
        _op_room = _post_solve_room(V)
        b_comp = _component_batch_size(
            n_op, max(nk, int(grid_plan["n_box"])) if use_grid_fft else nk,
            rank, mesh, "orbital grid moments operator batch", room_bytes=_op_room)
        for c0 in range(0, n_op, b_comp):
            c1 = min(c0 + b_comp, n_op)
            width = c1 - c0
            O_list = [b() for b in builders[c0:c1]]
            O_batch = jnp.stack(O_list, axis=1)
            for arr in O_list:
                arr.delete()
            _fold_room = (
                None if _op_room is None
                else max(0, int(_op_room) - _local_shard_nbytes(O_batch, _p_dev))
            )
            if code_is_host:
                D_parts.append(_expect_stream_batch(O_batch, V))
                O_batch.delete()
            elif _can_fold_o(width, room_bytes=_fold_room):
                box_O = node_fold_box(O_batch, code, grid_plan, mesh)
                O_batch.delete()
                expect_fn = _grid_moments_expect_grid_kernel(
                    mesh, route, table, grid_plan, n_plane, carrier, width)
                D_parts.append(jax.block_until_ready(expect_fn(box_O, V, iz_arr)))
                box_O.delete()
            else:
                expect_fn = _grid_moments_expect_compact_kernel(
                    mesh, route, table, width)
                D_parts.append(jax.block_until_ready(
                    expect_fn(O_batch, code, V, Qz)))
                O_batch.delete()
    del V
    D = D_parts[0] if len(D_parts) == 1 else jnp.concatenate(D_parts, axis=0)
    # C order over (x, y, z): pass index is z, plane row i*Ny + j.
    E = jnp.transpose(E[:, :n_plane].reshape(Nz, Nx, Ny, n_states),
                      (1, 2, 0, 3))
    D = jnp.transpose(D[:, :, :n_plane].reshape(-1, Nz, Nx, Ny, n_states),
                      (0, 2, 3, 1, 4))
    return (E.reshape(-1, n_states), D.reshape(D.shape[0], -1, n_states),
            residual)


def occupied_sums(energies, diagonals, n_electrons, kT):
    """FD ``(mu, sum_q w sum_n f <n|O|n>)`` with E_F fixed by the count.

    ``energies`` (nq, nb) Ry and ``diagonals`` (n_op, nq, nb) on a uniform
    grid (equal weights), host arrays.  ``gw.efermi`` owns the root.
    """
    from gw.efermi import solve_smearing_occupations
    nq = int(energies.shape[0])
    mu, f = solve_smearing_occupations(
        energies, np.full(nq, 1.0 / nq), float(n_electrons), float(kT),
        state_capacity=1.0, family="fd")
    f = np.asarray(f)
    return (float(mu), np.einsum('qn,oqn->o', f, diagonals) / nq,
            float(np.max(f[:, -1])))

