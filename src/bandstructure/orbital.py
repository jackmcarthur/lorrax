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
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local
from common.fft_helpers import make_flat_k_ifftn
from gw.qsgw_head import rotate_velocity_to_qp
from runtime.padding import pad_axis, padded_axis
from distrib_la import eigh_local, mesh_key as _mesh_key
from .fh_interp import _cached as _cached_kernel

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


def _character_operator(geom, setup, mask):
    """``sum_r |Zt_r> M_o,r <Zt_r| psi`` on the Loewdin rows ``Zt``.

    Band layout (a sweep ``apply``): the Loewdin overlap needs all of G.
    """
    from common.mtxel_sweep import Operator
    from psp import vnl_ops

    def apply(psi_n, gvec, gmask, bidx, kvec, m):
        Z = vnl_ops.build_vnl_kdata_traced(kvec, gvec, setup).Z * gmask[None, :]
        lam, U = eigh_local(jnp.conj(Z) @ Z.T)
        Zt = ((U / jnp.sqrt(lam)[None, :]) @ jnp.conj(U.T)).T @ Z
        proj = jnp.einsum("rG,nsG->rsn", jnp.conj(Zt), psi_n[0])
        # Diagonal real mask on r: elementwise scale instead of (n_op, R, R) matmul.
        masked = m[:, :, None, None] * proj[None]
        return jnp.einsum("rG,orsn->nsGo", Zt, masked, optimize=True)[None]

    return Operator(apply=apply, ncomp=int(mask.shape[0]), consts=(mask,),
                    key=("atomic_character", geom.ngkmax, id(setup)))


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
    label, basis, energies = velocity_stamp(path, wfn=wfn, wfn_path=wfn_path)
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


def path_orbital_moments(parents, sym, window, source_coefficients,
                         path_coefficients, kpath, kgrid, mesh, energies,
                         deps_tol_ry, *, B_at_mu):
    """Wavepacket moments ``(q, 3, band)`` mu_B of the path states.

    The ``window`` of the parent velocity, unfolded by the polar time-odd
    action (replicated, 48 nk nb^2 B), is interpolated like every band
    operator and contracted with the path ``energies`` (Ry).
    """
    from common.collectives import device_put_process_local, gather_to_host
    from psp.orbital_response import orbital_moments
    from symmetry_maps import unfold_file_wedge_polar_matrix
    velocity = device_put_process_local(np.moveaxis(
        unfold_file_wedge_polar_matrix(sym, parents[:, :, window, window]),
        1, 0), NamedSharding(mesh, P()))
    v_path = gather_to_host(interpolate_band_operator(
        velocity, source_coefficients, path_coefficients, np.asarray(kpath),
        kgrid, mesh, B_at_mu=B_at_mu))[:len(energies)]
    return np.asarray(orbital_moments(v_path, energies,
                                      deps_tol_ry=deps_tol_ry)[0])


def _operator_R_ifft_kernel(mesh, kgrid):
    kgrid_t = tuple(int(v) for v in kgrid)

    def _build():
        inverse = make_flat_k_ifftn(
            mesh, kgrid_t, P(None, None, None, None, "x", "y"), norm="backward")

        @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, "x", "y")))
        def _ifft_one(value):
            return inverse(jnp.moveaxis(value, 0, 1))[:, 0]
        return _ifft_one

    return _cached_kernel(("operator_R_ifft", _mesh_key(mesh), kgrid_t), _build)


def _operator_R(operator_cart, source_coefficients, kgrid, mesh, *,
                _conj_padded_coefficients=None):
    """Lattice image ``(nk, rank, rank)`` of ONE band operator ``(1,k,n,n)``.

    The shared two-sided contraction is ``U^H O U``; here ``U = conj(C)``,
    giving ``C^T O C^*`` since ``C[k,n,a] = <B_a|psi_kn>``.  Sharded
    ``P(None,'x','y')`` like ``fH_R``.
    """
    if _conj_padded_coefficients is None:
        coefficients = pad_axis(
            source_coefficients, operator_cart.shape[-1], axis=1).array
        _conj_padded_coefficients = jnp.conj(coefficients)
    operator_basis = rotate_velocity_to_qp(
        operator_cart, _conj_padded_coefficients, mesh=mesh)
    return _operator_R_ifft_kernel(mesh, kgrid)(operator_basis)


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
    from bandstructure.fh_interp import (admit_node_route, node_fourier,
                                         node_pair_table, node_route_map)
    _check_shapes(operator_cart, source_coefficients, kgrid)
    rank = int(source_coefficients.shape[2])
    nq_carrier = int(path_coefficients.shape[0])
    step = int(mesh.size)
    if (path_coefficients.shape[1] != rank or nq_carrier % step
            or len(kpath) > nq_carrier):
        raise ValueError('Path coefficients do not cover the requested k path')
    n_pass = nq_carrier // step
    q_tab = np.zeros((nq_carrier, 3))
    q_tab[:len(kpath)] = np.asarray(kpath)
    # Device d holds carrier rows [d*n_pass, (d+1)*n_pass); pass p takes
    # row d*n_pass + p on every device, so no coefficient moves.
    q_tab = np.swapaxes(q_tab.reshape(step, n_pass, 3), 0, 1)
    table = node_pair_table(B_at_mu, kgrid, mesh)
    batch = NamedSharding(mesh, P(('x', 'y'), None, None))

    def _program(route):
        @partial(jax.jit, out_shardings=NamedSharding(
            mesh, P(('x', 'y'), None, None)))
        def _scan(q_tab, coefficients, operator_R, code):
            c_tab = jnp.swapaxes(coefficients.reshape(
                (step, n_pass) + coefficients.shape[1:]), 0, 1)

            def one(q, c):
                value = node_fourier(q, operator_R, code, table, mesh,
                                     route=route)
                if route == "q-batched":
                    c = jax.lax.with_sharding_constraint(c, batch)
                return jnp.einsum('qmi,qmn,qnj->qij', jnp.conj(c), value, c,
                                  optimize=True)

            def one_pass(_, xs):
                return None, node_route_map(route, one, *xs)

            _, out = jax.lax.scan(one_pass, None, (q_tab, c_tab), unroll=1)
            return jnp.swapaxes(out, 0, 1).reshape(
                (nq_carrier,) + out.shape[2:])
        return _scan

    q_tab = device_put_process_local(q_tab, NamedSharding(mesh, P()))
    conj_padded = jnp.conj(pad_axis(
        source_coefficients, operator_cart.shape[-1], axis=1).array)
    scan_cache_key = (
        "orbital_path_op", _mesh_key(mesh), int(rank), int(nq_carrier),
        int(n_pass), table["_cache_key"])
    parts, scan = [], None
    for a in range(operator_cart.shape[0]):
        operator_R = _operator_R(
            operator_cart[a:a + 1], source_coefficients, kgrid, mesh,
            _conj_padded_coefficients=conj_padded)
        if image_record_fn is not None:
            image_record_fn(a, operator_R)
        if scan is None:
            _, scan = admit_node_route(
                f"band operator on the path ({rank}^2)", _program,
                (q_tab, path_coefficients, operator_R, table["code"]),
                rank=rank, mesh_xy=mesh, cache_key=scan_cache_key)
        parts.append(jax.block_until_ready(
            scan(q_tab, path_coefficients, operator_R, table["code"])))
        operator_R.delete()
    return jnp.stack(parts, axis=1)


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


def grid_moments(fH_R, f_params, operator_R_builders, kgrid, grid,
                 n_states, mesh, *, B_at_mu, ctilde, log_fn=None):
    """Energies and band diagonals of the fitted states on a uniform q grid.

    Returns ``(E (Nq, n_states) Ry, D (n_op, Nq, n_states), newton
    residual)`` with q in C order over ``grid``.  One pass is one q_z plane:
    the per-node-pair Wigner–Seitz sum over the geometry of ``B_at_mu``
    (local on the ``(rank, rank)`` face; no dense-grid FFT carrier) and one
    face->q exchange.  The first ``lax.scan`` solves fH on every plane (top
    block, started from ``ctilde`` of the nearest coarse k) and keeps the
    fitted-state eigenvectors; ``fH_R`` is then deleted (consumed) and each
    operator's lattice image, built by its ``operator_R_builders`` entry
    only when needed, is read by a second scan.  At most one dense
    ``(nk, rank, rank)`` image is resident.
    """
    from bandstructure.fh_interp import (
        admit_node_route, coarse_start_block, log_top_block, newton_inv,
        node_fourier, node_pair_table, node_route_map, start_columns,
        top_block_eigh)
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
    # q of every plane in C order (row i*Ny + j), zero-padded to the carrier.
    ij = np.stack(np.meshgrid(np.arange(Nx) / Nx, np.arange(Ny) / Ny,
                              indexing='ij'), -1).reshape(-1, 2)
    Qz = np.zeros((Nz, carrier, 3))
    Qz[:, :n_plane, :2] = ij[None]
    Qz[:, :n_plane, 2] = (np.arange(Nz) / Nz)[:, None]
    Qz = device_put_process_local(Qz, rep)
    f_params_dev = device_put_process_local(
        np.array([a_f, n_f, shift], dtype=np.float64), rep)
    rank = int(fH_R.shape[-1])

    def _solve_program(route):
        @partial(jax.jit, out_shardings=(plane_q, plane_v, rep, rep, rep))
        def _solve(fH_R, code, ctilde, columns, Qz, fp):
            def one(qz):
                x0 = coarse_start_block(ctilde, kgrid, qz, columns)
                values, vectors, steps, block_res = top_block_eigh(
                    node_fourier(qz, fH_R, code, table, mesh, route=route),
                    x0, (0, n_states))
                energies, residual = newton_inv(
                    fp[0], fp[1], fp[2], values[:, :n_states].real)
                return (energies, vectors[:, :, :n_states], residual, steps,
                        block_res)

            def one_pass(_, qz):
                return None, node_route_map(route, one, qz)

            _, (E, V, res, steps, block_res) = jax.lax.scan(
                one_pass, None, Qz, unroll=1)
            return E, V, jnp.max(res), jnp.max(steps), jnp.max(block_res)
        return _solve

    columns = device_put_process_local(start_columns(
        rank, int(ctilde.shape[1])), rep)
    route, _solve = admit_node_route(
        f"moment grid fH(q) top block ({rank}^2)", _solve_program,
        (fH_R, code, ctilde, columns, Qz, f_params_dev), rank=rank,
        mesh_xy=mesh,
        cache_key=("grid_moments_solve", _mesh_key(mesh),
                   tuple(int(v) for v in kgrid), int(n_states),
                   table["_cache_key"]))
    _expect = _grid_moments_expect_kernel(mesh, route, table)

    E, V, residual, steps, block_res = _solve(
        fH_R, code, ctilde, columns, Qz, f_params_dev)
    if log_fn is not None:
        steps_h, block_res_h = jax.device_get((steps, block_res))
        log_top_block(log_fn, "moments grid", int(ctilde.shape[1]),
                      steps_h, block_res_h)
    jax.block_until_ready(E)
    fH_R.delete()
    D = []
    for build in operator_R_builders:
        O_R = build()
        D.append(jax.block_until_ready(_expect(O_R, V, code, Qz)))
        O_R.delete()
    del V
    D = jnp.stack(D)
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

