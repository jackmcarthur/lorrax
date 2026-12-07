#!/usr/bin/env python3
"""Orbital magnetization (modern theory) from a LORRAX spinor WFN.

Computes the per-cell orbital magnetic moment of a spin-orbit-coupled
(2-component spinor) crystal directly from a BerkeleyGW-format ``WFN.h5``,
using the gauge-invariant modern-theory formula evaluated in the
*sum-over-states* (k.p) representation.  The k-space derivative of the
Hamiltonian is taken **analytically** via ``dH/dk = 2(k+G) + dV_NL/dk``
(plus ``i[r, V_U]`` for DFT+U) — no finite differences anywhere in the
velocity operator.

The velocity is the distributed q=0 DFT velocity of the dipole producer:
``velocity_only.h5`` beside ``--wfn`` (``psp.get_dipole_mtxels
--parallel-transport-out velocity_only.h5 --parallel-transport-velocity-only``)
when it exists, otherwise the same band-sharded matrix-element sweep
(``common.mtxel_sweep.dipole_operator``) run here.  Either way it arrives
unfolded to the full BZ by the typed polar symmetry action, so the moment is a
plain full-BZ sum.  The band ceiling is the stored velocity's band count.

Physics (Rydberg atomic units: hbar=1, 2 m_e = 1, energies in Ry, lengths
in Bohr).  Per-cell orbital moment, component gamma, in Bohr magnetons:

    m_gamma / mu_B = (+1/2) * sum_k w_k * Im sum_{n occ} sum_{m != n}
                       eps_{gamma a b} v^a_nm v^b_mn (eps_m + eps_n - 2 mu)
                                                     / (eps_n - eps_m)^2

with v^a_nm = <u_nk| dH_k/dk_a |u_mk> the velocity matrix element (Ry*Bohr),
w_k the full-BZ k-point weights (sum to 1), and the +1/2 master-formula
prefactor yields the electron
orbital moment -mu_B L/hbar (the local term contains H-epsilon).  See ``orbital_magnetization_THEORY.md`` for the full derivation,
sources, and the absolute-sign discussion.

The script also computes the spin moment <sigma_z> from the same WFN as an
internal calibration: it must be ~ +/-6 mu_B for CrI3, which both validates
the wavefunction/occupations and fixes the physical axis so the orbital
moment can be reported *relative to the spin moment* (parallel / antiparallel)
in a convention-robust way.

Orbital magnetization is identically zero without spin-orbit coupling for a
collinear ferromagnet, so the script requires ``nspinor == 2``.
"""

import sys
import argparse
from pathlib import Path

# runtime before numpy: its first statement sets OPENBLAS_THREAD_TIMEOUT, read once when numpy maps OpenBLAS (runtime.blas_env; GATE blas_spin).
import runtime  # noqa: F401
import numpy as np
import jax  # noqa: F401  (devices are queried only after runtime startup)

# Allow `python orbital_magnetization.py` as well as `-m psp.orbital_magnetization`
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                                 # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

from wfn_loader import WfnLoader                                    # noqa: E402
from common import Meta
from psp.orbital_response import orbital_pieces_at_k
from psp.pseudos import load_pseudopotentials
import psp.vnl_ops as vnl_ops
from common.log import get_logger, message

log = get_logger(__name__)


RY2EV = 13.605693122994
MU_B_PREFACTOR = 0.5  # |m_e/hbar^2| in Ry-a0^2 units (magnitude; sign handled below)


# ----------------------------------------------------------------------
#  The distributed q=0 DFT velocity, full BZ
# ----------------------------------------------------------------------
VELOCITY_ARTIFACT = "velocity_only.h5"


def _velocity_wedge_to_star_rows(sym, arr_ibz_star, *, axial: bool, time_odd: bool,
                                 component_axis: int = 1):
    """Map untransformed star-wedge IBZ rows to ``star.rows`` for ``unfold_vector(..., wedge='star')``."""
    from symmetry_maps import KStarMap, apply_band_matrix_symmetry, star_tables_of

    irr, sidx, nss = star_tables_of(sym)
    star = KStarMap(irr, sidx, nss)
    ref_sidx = sidx[star.rows]
    eye3 = np.eye(3, dtype=np.int64)
    mats = np.asarray(sym.sym_mats_k, dtype=np.int64)
    all_id = bool(
        np.all(ref_sidx < nss)
        and np.all(mats[ref_sidx] == eye3[None, :, :])
    )
    if all_id:
        return arr_ibz_star
    rot_ref = np.asarray(
        sym.cartesian_action(ref_sidx, axial=bool(axial), time_odd=bool(time_odd)),
        dtype=np.float64,
    )
    anti_ref = (ref_sidx >= nss)
    if arr_ibz_star.ndim >= 4:
        return apply_band_matrix_symmetry(
            arr_ibz_star,
            antiunitary=anti_ref,
            component_mix=rot_ref,
            component_axis=component_axis,
        )
    out = np.where(
        anti_ref.reshape((-1,) + (1,) * (arr_ibz_star.ndim - 1)),
        np.conj(arr_ibz_star),
        arr_ibz_star,
    )
    ax = component_axis if component_axis >= 0 else arr_ibz_star.ndim + component_axis
    moved = np.moveaxis(out, ax, 1)
    rotated = np.einsum("koi,ki...->ko...", rot_ref, moved)
    return np.moveaxis(rotated, 1, ax)


def dft_velocity_star_wedge(wfn, sym, *, nbnd, mesh, artifact, pseudos):
    """Return ``(v_wedge, wedge_kind, wedge_labels, source)`` on the star wedge.

    Sweeps or gathers only the ``n_orbits`` star-wedge k-points instead of the
    full BZ (``r_k×`` smaller host memory and sweep work). ``wedge_kind`` is
    ``"ibz_star"`` (untransformed WFN IBZ rows ``wedge_labels``), ``"star_rows"``
    (rows at ``KStarMap.rows`` sliced from a full-BZ artifact), or ``"full"``
    (when ``sym.parent_k_domain == "full_bz"``).
    """
    from common.mtxel_sweep import blocks_to_host
    from symmetry_maps import KStarMap, star_tables_of, star_wedge_rows

    is_full = getattr(sym, "parent_k_domain", "ibz") == "full_bz"
    artifact = Path(artifact)
    if artifact.exists():
        from file_io.parallel_transport import HUBBARD_PROVENANCE_ATTR
        from file_io.slab_io import SlabIO
        from gw.qsgw_head import _ascii_stamp, load_dft_velocity_head

        with SlabIO(str(artifact), mode="r", mesh=mesh) as io:
            nb_file = int(io.read_small("band_stop", dtype=np.int64))
            try:
                hubbard = _ascii_stamp(io, str(artifact),
                                       HUBBARD_PROVENANCE_ATTR)
            except Exception:              # written before i[r,V_U] existed
                hubbard = "none"
        if nbnd > nb_file:
            raise ValueError(
                f"{artifact}: stored velocity covers bands [0,{nb_file}); "
                f"--nbnd {nbnd} exceeds it. The band ceiling is the stored "
                "velocity's; regenerate it with more bands or lower --nbnd.")
        meta_file = Meta.from_system(
            wfn, sym, int(wfn.nelec), max(0, nb_file - int(wfn.nelec)),
            nb_file, 0, False)
        head = load_dft_velocity_head(
            str(artifact), mesh=mesh, wfn=wfn, meta=meta_file, config=None)
        source = (f"{artifact} (bands [0,{nb_file}) stored, [0,{nbnd}) used;"
                  f" DFT+U stamp {hubbard})")
        if is_full:
            v = blocks_to_host(head.velocity_dft_cart, nb=nb_file)   # (3,nk,nb,nb)
            v = np.moveaxis(v, 0, 1)[:, :, :nbnd, :nbnd]
            return np.ascontiguousarray(v), "full", None, source
        star = KStarMap(*star_tables_of(sym))
        v_sel = head.velocity_dft_cart[:, star.rows]
        v = blocks_to_host(v_sel, nb=nb_file)                        # (3,n_orb,nb,nb)
        v = np.moveaxis(v, 0, 1)[:, :, :nbnd, :nbnd]
        return np.ascontiguousarray(v), "star_rows", star.labels.astype(np.int32), source

    from common.mtxel_sweep import (SweepGeometry, dipole_operator,
                                    sweep_matrix_elements)
    from common.wfn_layout import band_sphere_spec
    from psp.dft_operators import padded_gvectors
    from psp.hubbard_ops import resolve_hubbard_input
    from wfn_loader import IBZRows

    # This route has no deck, so it has no Hubbard input: a DFT+U mean field
    # refuses through the one resolver.  Produce velocity_only.h5 with the
    # dipole driver and the deck's hubbard keys instead.
    resolve_hubbard_input("", "", wfn=wfn, base_dir=str(artifact.parent),
                          caller="psp.orbital_magnetization (sweep route, "
                                 "no V_U term)")
    if not pseudos:
        raise ValueError(
            f"no {VELOCITY_ARTIFACT} beside the WFN and no *.upf found: the "
            "sweep route needs the pseudopotentials for i[r,V_NL]; pass "
            "--pseudo-dir")
    vnl_setup = vnl_ops.build_vnl_setup(
        wfn, sym, None, pseudos, nspinor=int(wfn.nspinor))
    if is_full:
        k_spec = "full_bz"
        wedge_labels = None
        nk_sweep = int(sym.nk_tot)
        wedge_kind = "full"
    else:
        wedge_labels, _ = star_wedge_rows(sym)
        n_red = int(wfn.nkpts)
        k_spec = ("ibz" if (int(wedge_labels.size) == n_red
                            and np.array_equal(wedge_labels, np.arange(n_red)))
                  else IBZRows(tuple(int(r) for r in wedge_labels)))
        nk_sweep = int(wedge_labels.size)
        wedge_kind = "ibz_star"
    gtab = padded_gvectors(wfn, k=k_spec)
    psi_G = wfn.load(bands=(0, nbnd), k=k_spec, sharding=band_sphere_spec())
    geom = SweepGeometry(
        mesh=mesh, fft_grid=np.asarray(wfn.fft_grid),
        ngkmax=int(psi_G.shape[3]), nb=nbnd, ns=int(psi_G.shape[2]),
        nk=nk_sweep, cell_volume=float(wfn.cell_volume))
    op = dipole_operator(geom, bvec=wfn.bvec, blat=wfn.blat,
                         vnl_setup=vnl_setup)
    H = sweep_matrix_elements(
        psi_G, operator=op, geom=geom, gvecs=gtab.gvecs, gmask=gtab.mask,
        box_index=wfn.box_index(k=k_spec), kvecs=np.asarray(gtab.kvecs))
    del psi_G
    v = np.ascontiguousarray(blocks_to_host(H, nb=nbnd))
    return v, wedge_kind, wedge_labels, (
        f"q=0 dipole sweep over bands [0,{nbnd}) on {nk_sweep} star-wedge k "
        f"(no {VELOCITY_ARTIFACT} beside the WFN)")


def dft_velocity_full_bz(wfn, sym, *, nbnd, mesh, artifact, pseudos):
    """Return ``(v, source)``: host ``(nk_full, 3, nbnd, nbnd)`` velocity.

    ``v[k, a, m, n] = <u_mk| dH_k/dk_a |u_nk>`` (Ry*Bohr) on the full BZ in
    ``sym`` order.  Sweeps on the star wedge and unfolds with ``unfold_vector``
    (polar, time-odd).
    """
    from symmetry_maps import unfold_vector

    v_wedge, wedge_kind, _, source = dft_velocity_star_wedge(
        wfn, sym, nbnd=nbnd, mesh=mesh, artifact=artifact, pseudos=pseudos)
    if wedge_kind == "full":
        return v_wedge, source
    v_star = (
        _velocity_wedge_to_star_rows(sym, v_wedge, axial=False, time_odd=True,
                                     component_axis=1)
        if wedge_kind == "ibz_star" else v_wedge
    )
    v_full = unfold_vector(
        sym, v_star, wedge="star", axial=False, time_odd=True, component_axis=1)
    return np.ascontiguousarray(v_full), source


def orbital_pieces_star_sum(V_wedge, E_wedge, sym, *, nocc, deps_tol,
                            wedge_kind: str = "ibz_star"):
    """Evaluate ``(PA, PB)`` on the star wedge and average over the full BZ.

    Each per-k orbital cross-product pseudovector transforms with the axial
    time-odd action ``(-1)^{theta_s} det(R_cart) R_cart`` on its imaginary part
    (the physical orbital moment) and axial time-even ``det(R_cart) R_cart`` on
    its real part, matching the full-BZ sum to machine precision in ``1/r_k``
    work and memory.
    """
    from symmetry_maps import KStarMap, star_tables_of

    n_wedge, _, nbnd, _ = V_wedge.shape
    nk_tot = int(sym.nk_tot)
    PA = np.zeros((3, nbnd, nbnd), dtype=np.complex128)
    PB = np.zeros((3, nbnd, nbnd), dtype=np.complex128)
    if wedge_kind == "full":
        w_k = 1.0 / nk_tot
        for ik in range(n_wedge):
            pa, pb = orbital_pieces_at_k(V_wedge[ik], E_wedge[ik], nocc, deps_tol)
            PA += w_k * pa
            PB += w_k * pb
        return PA, PB

    irr, sidx, nss = star_tables_of(sym)
    star = KStarMap(irr, sidx, nss)
    R_odd = np.asarray(
        sym.cartesian_action(sidx, axial=True, time_odd=True), dtype=np.float64)
    R_even = np.asarray(
        sym.cartesian_action(sidx, axial=True, time_odd=False), dtype=np.float64)
    if wedge_kind == "star_rows":
        ref = star.rows[star.take]
        R_odd = np.einsum("kij,klj->kil", R_odd, R_odd[ref])
        R_even = np.einsum("kij,klj->kil", R_even, R_even[ref])
    W_odd = np.zeros((n_wedge, 3, 3), dtype=np.float64)
    W_even = np.zeros((n_wedge, 3, 3), dtype=np.float64)
    np.add.at(W_odd, star.take, R_odd)
    np.add.at(W_even, star.take, R_even)
    W_odd /= float(nk_tot)
    W_even /= float(nk_tot)

    for i in range(n_wedge):
        pa, pb = orbital_pieces_at_k(V_wedge[i], E_wedge[i], nocc, deps_tol)
        PA += (np.einsum("gh,hnm->gnm", W_even[i], pa.real)
               + 1j * np.einsum("gh,hnm->gnm", W_odd[i], pa.imag))
        PB += (np.einsum("gh,hnm->gnm", W_even[i], pb.real)
               + 1j * np.einsum("gh,hnm->gnm", W_odd[i], pb.imag))
    return PA, PB


def spin_moment_ibz(wfn, sym, *, nocc):
    """Occupied ``sum_k w_k sum_n <sigma>`` from band-sharded raw IBZ rows.

    The file-weighted IBZ sum is projected with the typed axial, time-odd
    Cartesian action of the active rows, so it is the full-BZ spin moment.
    Pad bands and pad G slots of the loader are exact zeros.
    """
    import jax.numpy as jnp
    from common.collectives import gather_to_host
    from common.wfn_layout import band_sphere_spec

    w_ibz = np.asarray(wfn.kweights, dtype=np.float64)
    w_ibz = w_ibz / w_ibz.sum()
    psi = wfn.load(bands=(0, nocc), k="ibz", sharding=band_sphere_spec())

    @jax.jit
    def _spin(c):
        up, dn = c[:, :, 0], c[:, :, 1]
        overlap = jnp.sum(jnp.conj(up) * dn, axis=(1, 2))
        sz = jnp.sum(jnp.abs(up) ** 2 - jnp.abs(dn) ** 2, axis=(1, 2))
        return jnp.stack((2.0 * overlap.real, 2.0 * overlap.imag, sz), 1)

    per_k = np.asarray(gather_to_host(_spin(psi)), dtype=np.float64)
    del psi
    active_rows = np.asarray(sym.active_symmetry_rows, dtype=np.int32)
    action = sym.cartesian_action(active_rows, axial=True, time_odd=True)
    projector = np.asarray(action, dtype=np.float64).mean(axis=0)
    return projector @ (w_ibz @ per_k)


# ----------------------------------------------------------------------
#  Hellmann-Feynman group-velocity check of the loaded velocity
# ----------------------------------------------------------------------
def hf_group_velocity_check(V, eps_grid, kcrys_grid, B, kgrid):
    """Compare diagonal ``Re<n|dH/dk|n>`` to FD band slopes ``d eps_n / dk``.

    ``V`` is the full-BZ velocity ``(nk, 3, nb, nb)`` actually used below and
    ``eps_grid`` its energies.  Returns the RMS in-plane mismatch (Ry*Bohr)
    over dispersive, non-degenerate bands at k points whose central
    neighbours exist, with the RMS slope for scale and the sample count.  It
    authenticates the kinetic magnitude, units and Cartesian frame of a
    stored velocity against the WFN energies; it cannot see the nonlocal
    sign, whose velocity is almost purely off-diagonal (theory note §7).
    """
    nkx, nky, nkz = (int(x) for x in kgrid)
    Binv = np.linalg.inv(np.asarray(B, dtype=np.float64))
    # map rounded crystal coord -> full-BZ index
    key = lambda kc: (int(round(kc[0] * nkx)) % nkx,
                      int(round(kc[1] * nky)) % nky,
                      int(round(kc[2] * nkz)) % nkz)
    idx_of = {key(kc): i for i, kc in enumerate(kcrys_grid)}

    def grad_cart(ik_full, n):
        kc = kcrys_grid[ik_full]
        g_crys = np.zeros(3)
        steps = [(0, nkx), (1, nky)]                # in-plane only (kz single layer)
        for axis, N in steps:
            if N < 3:
                continue
            kp = kc.copy(); kp[axis] += 1.0 / N
            km = kc.copy(); km[axis] -= 1.0 / N
            ip, im = idx_of.get(key(kp)), idx_of.get(key(km))
            if ip is None or im is None:
                return None
            g_crys[axis] = (eps_grid[ip, n] - eps_grid[im, n]) / (2.0 / N)
        return Binv @ g_crys                         # Cartesian gradient

    mismatch, slopes = [], []
    for ik in range(len(kcrys_grid)):
        eps = eps_grid[ik]
        # pick non-degenerate, dispersive bands (diag velocity = dε/dk needs a
        # non-degenerate band; 2e-3 Ry ≈ 27 meV separation from neighbors)
        for n in range(min(eps.shape[0], 200)):
            if n + 1 < eps.shape[0] and abs(eps[n + 1] - eps[n]) < 2e-3:
                continue
            if n - 1 >= 0 and abs(eps[n] - eps[n - 1]) < 2e-3:
                continue
            gc = grad_cart(ik, n)
            if gc is None or np.linalg.norm(gc[:2]) < 0.02:
                continue
            v_diag = V[ik][:, n, n].real if V.ndim == 4 else V[ik][:, n].real
            mismatch.append(np.abs(v_diag[:2] - gc[:2]))
            slopes.append(np.abs(gc[:2]))
    if not mismatch:
        return {"rms": float("nan"), "slope_rms": float("nan"), "nsamples": 0}
    return {"rms": float(np.sqrt(np.mean(np.square(mismatch)))),
            "slope_rms": float(np.sqrt(np.mean(np.square(slopes)))),
            "nsamples": len(mismatch)}


# ----------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False,
        description="Per-cell orbital magnetic moment (modern theory, dH/dk).")
    p.add_argument("--wfn", required=True,
                   help="WFN.h5 (BGW format, nspinor=2); the SOS route reads "
                        f"{VELOCITY_ARTIFACT} from the same directory when "
                        "present")
    p.add_argument("--nbnd", type=int, default=None,
                   help="Inner-sum band ceiling (default: all bands in file, "
                        "or all stored velocity bands)")
    p.add_argument("--nocc", type=int, default=None,
                   help="Occupied-band count (default: wfn.nelec)")
    p.add_argument("--mu", type=float, default=None,
                   help="Chemical potential in eV (default: midgap)")
    p.add_argument("--mu-scan", action="store_true",
                   help="Also report m_z at mu = VBM, midgap, CBM (Chern/dM/dmu check)")
    p.add_argument("--deps-tol", type=float, default=1.4e-3,
                   help="Degenerate-denominator skip tolerance in eV (default 1.4e-3)")
    p.add_argument("--pseudo-dir", default=None,
                   help="Directory of *.upf (default: auto-discover near WFN)")
    p.add_argument("--convergence", action="store_true",
                   help="Report m_z vs inner-m band ceiling")
    p.add_argument("--per-band", action="store_true",
                   help="Report m_z contribution per occupied band")
    p.add_argument("--out", default=None, help="Optional .npz dump of E and the sums")
    args = p.parse_args(argv)

    from runtime import initialize_communicator_stack
    runtime = initialize_communicator_stack()

    wfn_dir = Path(args.wfn).absolute().parent      # the run directory
    wfn_path = Path(args.wfn).resolve()
    log.info(f"\n[orbmag] WFN: {wfn_path}")
    wfn = WfnLoader(str(wfn_path), mesh=runtime.mesh)
    sym = wfn.symmetry()

    from file_io.dipole import wfn_psi_basis
    if wfn_psi_basis(wfn_path) == "qp":
        sys.exit(f"[orbmag] GATE orbmag_qp_wfn: got the QP WFN {wfn_path}; want "
                 "the DFT WFN of its velocity: this CLI's velocity is the DFT "
                 "p + i[V_NL, r], and with QP energies it is not d(H_QP)/dk "
                 "(claim 3218).  Fix: python -m bandstructure.htransform on the "
                 "WFN_qp.h5 with --velocity dipole_qsgw.h5 (its Sigma velocity).")
    nspinor = int(wfn.nspinor)
    if nspinor != 2:
        sys.exit(f"[orbmag] ERROR: nspinor={nspinor}. Orbital magnetization is "
                 "identically zero without spin-orbit coupling for a collinear "
                 "ferromagnet; this script requires a 2-component spinor WFN.")

    nbnd = int(args.nbnd) if args.nbnd else int(wfn.nbands)
    nbnd = min(nbnd, int(wfn.nbands))
    nocc = int(args.nocc) if args.nocc else int(wfn.nelec)
    deps_tol = args.deps_tol / RY2EV                 # eV -> Ry

    log.info(f"[orbmag] nspinor={nspinor}  nbnd={nbnd}  nocc={nocc}  "
             f"nk_file={int(wfn.nkpts)}  nk_full={int(sym.nk_tot)}")

    # Pseudopotentials for the nonlocal velocity (dV_NL/dk).
    pdirs = [args.pseudo_dir] if args.pseudo_dir else []
    pdirs += [str(wfn_path.parent),
              str(wfn_path.parent / ".." / "qe" / "scf"),
              str(wfn_path.parent / ".." / "qe" / "nscf")]
    pseudos = {}
    for d in pdirs:
        if d and Path(d).exists():
            pseudos = load_pseudopotentials(d)
            if pseudos:
                log.info(f"[orbmag] pseudopotentials from: {d}  -> "
                         f"{list(pseudos)}")
                break

    V_wedge, wedge_kind, wedge_labels, source = dft_velocity_star_wedge(
        wfn, sym, nbnd=nbnd, mesh=runtime.mesh,
        artifact=wfn_dir / VELOCITY_ARTIFACT, pseudos=pseudos)
    log.info(f"[orbmag] velocity: {source}")
    nk = int(sym.nk_tot)
    energies_file = np.asarray(wfn.energies[0], dtype=np.float64)[:, :nbnd]
    E = energies_file[np.asarray(sym.irr_idx_k, dtype=np.int64)]
    E_wedge = E if wedge_kind == "full" else energies_file[wedge_labels]
    # Unfold only the O(nk * nb) diagonal for the Hellmann-Feynman check.
    v_diag_wedge = np.diagonal(V_wedge, axis1=-2, axis2=-1)   # (n_wedge, 3, nb)
    if wedge_kind == "full":
        v_diag_full = v_diag_wedge
    else:
        from symmetry_maps import unfold_vector
        v_diag_star = (
            _velocity_wedge_to_star_rows(
                sym, v_diag_wedge, axial=False, time_odd=True, component_axis=1)
            if wedge_kind == "ibz_star" else v_diag_wedge
        )
        v_diag_full = unfold_vector(
            sym, v_diag_star, wedge="star", axial=False, time_odd=True,
            component_axis=1)
    hf = hf_group_velocity_check(
        v_diag_full, E, np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64),
        np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat),
        wfn.kgrid)
    log.info(
        "[orbmag] Hellmann-Feynman check of the loaded velocity: RMS "
        f"|Re diag(v) - d eps/dk| = {hf['rms']:.4f} Ry*Bohr against RMS "
        f"slope {hf['slope_rms']:.4f} ({hf['nsamples']} band/k samples). "
        "Diagnostic only: the central difference spans two grid steps "
        "and follows band index, so crossings on a coarse or flat-band "
        "grid inflate it, and it is blind to the off-diagonal nonlocal term")
    PA, PB = orbital_pieces_star_sum(
        V_wedge, E_wedge, sym, nocc=nocc, deps_tol=deps_tol,
        wedge_kind=wedge_kind)
    del V_wedge
    cA, cB = PA.sum(axis=(1, 2)), PB.sum(axis=(1, 2))
    # The physical spin moment -mu_B sum_occ <sigma> fixes the reporting axis.
    m_spin = -spin_moment_ibz(wfn, sym, nocc=nocc)
    n_hat = m_spin / max(np.linalg.norm(m_spin), 1e-12)    # 0 when nonmagnetic
    PA_band_n = np.einsum("g,gnm->nm", n_hat, PA)
    PB_band_n = np.einsum("g,gnm->nm", n_hat, PB)

    def C_of_mu(m):
        return cA - 2.0 * m * cB

    # ---- shared: chemical potential + reporting --------------------------
    VBM = float(E[:, nocc - 1].max())
    CBM = float(E[:, nocc].min()) if nocc < nbnd else VBM
    mu = args.mu / RY2EV if args.mu is not None else 0.5 * (VBM + CBM)
    gap_eV = (CBM - VBM) * RY2EV
    log.info(f"\n[orbmag] VBM={VBM*RY2EV:.4f} eV  CBM={CBM*RY2EV:.4f} eV  "
          f"indirect gap={gap_eV:.4f} eV   mu={mu*RY2EV:.4f} eV ({mu:.5f} Ry)")
    if gap_eV < 0:
        log.warning(
            "negative indirect gap at this k-sampling; the moment depends "
            "on mu",
            extra=message(id="orbmag_negative_gap",
                          found=("indirect gap", f"{gap_eV:.4f} eV"),
                          fix="run with --mu-scan"))
    log.info(f"\n[orbmag] spin moment -mu_B sum_occ <sigma> = ({m_spin[0]:+.4f}, "
             f"{m_spin[1]:+.4f}, {m_spin[2]:+.4f}): |m_spin| = "
             f"{np.linalg.norm(m_spin):.3f} mu_B (g = 2)")

    m_orb = MU_B_PREFACTOR * C_of_mu(mu).imag       # (3,) mu_B, file frame
    m_orb_par = float(m_orb @ n_hat)                 # along spin-moment axis

    log.info("\n" + "=" * 64)
    log.info("ORBITAL MAGNETIC MOMENT  (per unit cell, mu_B)")
    log.info("=" * 64)
    log.info(f"  m = ({m_orb[0]:+.5f}, {m_orb[1]:+.5f}, {m_orb[2]:+.5f})  "
             "(Cartesian file frame)")
    log.info(f"  orbital moment along spin axis: {m_orb_par:+.5f} mu_B  "
          f"({'PARALLEL' if m_orb_par>0 else 'ANTIPARALLEL'} to spin)")
    log.info(f"  [full-BZ sum over {nk} k; velocity: {source}]")
    log.info("=" * 64)

    if args.mu_scan and nocc < nbnd:
        log.info("\n[orbmag] mu-scan (m along the spin axis, mu_B):")
        for label, m in [("VBM", VBM), ("midgap", 0.5 * (VBM + CBM)), ("CBM", CBM)]:
            log.info(f"   mu={m*RY2EV:8.4f} eV ({label:6s}):  m = "
                  f"{MU_B_PREFACTOR*float(C_of_mu(m).imag @ n_hat):+.5f}")

    if args.convergence:
        log.info("\n[orbmag] convergence vs inner-m band ceiling (m along the "
                 "spin axis, mu_B):")
        col = (PA_band_n - 2.0 * mu * PB_band_n).sum(axis=0)    # sum over occupied n
        cum = np.cumsum(col)                                    # partial sums over m
        for mc in sorted(set([int(0.5*nbnd), int(0.7*nbnd), int(0.85*nbnd), nbnd])):
            log.info(f"   mceil={mc:4d}:  m = {MU_B_PREFACTOR*float(cum[mc-1].imag):+.5f}")

    if args.per_band:
        band_n = (PA_band_n - 2.0 * mu * PB_band_n).sum(axis=1)  # per outer-n
        m_par_band = MU_B_PREFACTOR * band_n.imag
        log.info("\n[orbmag] per-occupied-band m (along spin axis, mu_B):")
        order = np.argsort(np.abs(m_par_band[:nocc]))[::-1]
        for n in order[:12]:
            log.info(f"   band {n:3d}: {m_par_band[n]:+.5f}")

    if args.out and jax.process_index() == 0:
        # colA_n/colB_n: band-resolved columns along the spin axis (summed over
        # occ n, BZ-weighted); cumsum over the inner-m index gives m vs band
        # ceiling (the band-convergence curve) at any mu.
        np.savez_compressed(args.out, E=E, mu=mu, nocc=nocc, m_orb=m_orb,
                            m_spin=m_spin, spin_axis=n_hat,
                            colA_n=PA_band_n.sum(axis=0),
                            colB_n=PB_band_n.sum(axis=0), cA=cA, cB=cB,
                            velocity_source=source)
        log.info(f"\n[orbmag] wrote {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
