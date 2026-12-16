"""htransform — the fH band-interpolation CLI (``bandstructure.fh_interp``).

    python -m bandstructure.htransform -i deck.in [--eqp-file eqp1.dat |
        --qp-rotations sigma_mnk.h5] [-o bandstructure.dat]

Reads the deck's WFN and interpolation points, fits or reuses the Galerkin
basis (``interp_basis_<N>.h5``), runs ``fh_interp.h_transform`` on the deck's
K_POINTS crystal_b path and writes the interpolated bands; with
``get_centroids_fi`` it also builds the fine-k BSE handoff
(``bse_setup.compute_wfns_fi``).
"""
from __future__ import annotations

import contextlib
import os
import argparse

from runtime import debug_print, initialize_communicator_stack

from common import timing
from common.units import RYD_TO_EV
from common.log import get_logger, message
from runtime.run_session import RunSession

# ``logger``, not ``log``: the functions below name their report sink ``log``.
logger = get_logger(__name__)

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "np", "jax", "gather_to_host", "infer_material_class",
    "read_cohsex_input", "StageSequence", "stage_row", "emit_file_written",
    "emit_milestone", "HTransformProductionReport", "clean_energy_source_text",
    "GALERKIN_BASIS_FILE", "INTERP_BASIS_PREFIX", "_build_mesh_xy", "band_window",
    "clear_node_tables", "compact_galerkin_state", "estimate_htransform_node_count",
    "galerkin_basis_cache_path",
    "h_transform", "initialize_kpath", "initialize_wfns",
    "resolve_qp_hamiltonian_state", "setup_wfn_and_sym",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    np = jax = gather_to_host = infer_material_class = _LAZY
    read_cohsex_input = StageSequence = stage_row = emit_file_written = _LAZY
    emit_milestone = HTransformProductionReport = clean_energy_source_text = _LAZY
    GALERKIN_BASIS_FILE = INTERP_BASIS_PREFIX = _build_mesh_xy = band_window = _LAZY
    clear_node_tables = compact_galerkin_state = estimate_htransform_node_count = _LAZY
    galerkin_basis_cache_path = h_transform = initialize_kpath = initialize_wfns = _LAZY
    resolve_qp_hamiltonian_state = setup_wfn_and_sym = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import numpy as np
    import jax
    from common.collectives import gather_to_host
    from gw.gw_config import (
        infer_material_class,
        read_cohsex_input,
    )
    from common.preprocessing_output import StageSequence, stage_row
    from common.production_report import emit_file_written, emit_milestone
    from .production_report import HTransformProductionReport, clean_energy_source_text
    from .fh_interp import (
        GALERKIN_BASIS_FILE, INTERP_BASIS_PREFIX, _build_mesh_xy, band_window,
        clear_node_tables, compact_galerkin_state, estimate_htransform_node_count,
        galerkin_basis_cache_path, h_transform,
        initialize_kpath, initialize_wfns, resolve_qp_hamiltonian_state,
        setup_wfn_and_sym,
    )

    _ns = locals()
    for _k in _DEFERRED_EXPORTS:
        globals().setdefault(_k, _ns[_k])
    _DEPS_LOADED = True


def _ensure_runtime():
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = initialize_communicator_stack(print_fn=debug_print)
    _load_deps()
    return RUNTIME


def _open_session(report_path):
    _ensure_runtime()
    return RunSession(
        RUNTIME, "htransform", HTransformProductionReport, report_path,
        driver="bands",
    )


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def metal_dft_efermi_ry(wfn):
    """A metal's DFT E_F (Ry), the zero of its path energies; ``None`` for an
    insulator, whose zero stays the VBM.

    A metal is a WFN with fractional occupations (``gw.gw_config.
    infer_material_class``, the GW driver's own test).  Its E_F is QE's
    ``output/band_structure/fermi_energy`` (Ha) in the schema that
    authenticates the WFN.  E_F never moves: nothing is refilled or re-found
    on the path.
    """
    _load_deps()
    import xml.etree.ElementTree as ET
    if infer_material_class(wfn.occs) != "metal":
        return None
    binding = wfn.resolve_qe_symmetry()
    path = None if binding is None else binding.schema_path
    text = None if path is None else ET.parse(path).getroot().findtext(
        "output/band_structure/fermi_energy")
    if text is None:
        raise ValueError(
            "GATE htransform_metal_fermi_level: got a metal WFN (fractional "
            "occupations) with "
            + ("no QE schema that authenticates it" if path is None else
               f"no output/band_structure/fermi_energy in {path}")
            + "; want QE's DFT E_F; why: a metal's bands are written relative "
              "to the DFT E_F, which is never re-derived on the path; fix: put "
              "the QE run's data-file-schema.xml beside the WFN (the SCF or "
              "NSCF .save that pw2bgw read).")
    return 2.0 * float(text)


def plot_bands(result):
    _load_deps()
    kpath_frac, x_path, node_indices, node_labels, gamma_positions = result["kpath_data"]
    energies_sorted = result["energies_sorted"]
    gamma_exact = result["gamma_exact"]
    fermi_energy = result["fermi_energy"]
    nb_keep = result["nb_keep"]

    if kpath_frac is None or energies_sorted is None:
        raise RuntimeError("Plotting requires a K_POINTS {crystal_b} path in the input file")

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    fig, ax = plt.subplots()
    energies_ev = np.asarray(energies_sorted) * RYD_TO_EV
    gamma_exact_ev = (None if gamma_exact is None else
                      np.asarray(gamma_exact) * RYD_TO_EV)
    for band in range(nb_keep):
        ax.plot(x_path, energies_ev[:, band], lw=1.0, color='C0', alpha=0.9)

    x_ticks = x_path[np.asarray(node_indices, dtype=int)]
    labels = [(lbl or "") for lbl in node_labels]
    labelled_gamma = {
        int(idx) for idx, lbl in zip(node_indices, node_labels)
        if (lbl or "").strip() == "Gamma" or (lbl or "").strip() == "Γ"
    }
    for xpos in x_ticks:
        ax.axvline(xpos, color='k', lw=0.6, alpha=0.3)
    ax.set_xticks(x_ticks, labels)

    for pos_idx, idx in enumerate(gamma_positions or [0]):
        xpos = x_path[idx]
        label_exact = 'Exact Γ' if pos_idx == 0 else None
        label_ht = (('HT Γ' if idx in labelled_gamma else 'HT nearest Γ')
                    if pos_idx == 0 else None)
        if gamma_exact_ev is not None:
            ax.scatter(np.full(nb_keep, xpos), gamma_exact_ev, marker='o', facecolors='none', edgecolors='red', label=label_exact)
        ax.scatter(np.full(nb_keep, xpos), energies_ev[idx], marker='x', color='black', label=label_ht)

    ax.axhline(fermi_energy * RYD_TO_EV, color='red', linestyle='--', linewidth=1.0, alpha=0.7,
               label=str(result.get("energy_zero", "VBM")))
    ax.set_xlabel('k-path arc length (2π-scaled)')
    ax.set_ylabel(_energy_axis_label(result))
    ax.set_title('Hamiltonian-transform bands')
    ax.grid(True, which='both', axis='y', linestyle='--', alpha=0.3)
    ax.legend(loc='best', fontsize='small')
    fig.tight_layout()
    plt.show() 


def _energy_axis_label(result):
    """The y label of a path plot: its energies are relative to the VBM (an
    insulator) or to the DFT E_F (a metal), as ``result["energy_zero"]`` says."""
    zero = result.get("energy_zero", "VBM")
    return ("Energy relative to the VBM (eV)" if zero == "VBM"
            else f"Energy relative to {zero} (eV)")


def plot_colored_bands(result, values, *, label, path, signed, clip=1.0):
    """Path bands colored by one band value on a linear scale clipped at ``clip``."""
    _load_deps()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _kf, x_path, node_indices, node_labels, _g = result["kpath_data"]
    energies = np.asarray(result["energies_sorted"]) * RYD_TO_EV
    nq, nb = energies.shape
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(np.repeat(x_path[:nq], nb), energies.ravel(),
                    c=np.asarray(values)[:nq].ravel(), s=3,
                    cmap="coolwarm" if signed else "viridis",
                    vmin=-clip if signed else 0.0, vmax=clip)
    fig.colorbar(sc, ax=ax, label=label)
    ticks = x_path[np.asarray(node_indices, dtype=int)]
    for xpos in ticks:
        ax.axvline(xpos, color='k', lw=0.6, alpha=0.3)
    ax.set_xticks(ticks, [(lbl or "") for lbl in node_labels])
    ax.axhline(0.0, color='k', ls='--', lw=0.8)
    ax.set_xlim(x_path[0], x_path[nq - 1])
    ax.set_ylabel(_energy_axis_label(result))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def add_band_character_arguments(parser):
    """The ``--color`` / ``--velocity`` / ``--moments-grid`` flags."""
    parser.add_argument(
        "--color", action="append", default=[],
        metavar="spin|orbital|orbital:[EL:]l",
        help="Color the path bands by <sigma.n> (n: the coarse-grid spin "
             "moment axis), by the modern-theory orbital moment m_n.n "
             "(orbital; needs --velocity), or by an atomic-orbital character, "
             "e.g. orbital:d or orbital:Fe:d (PP_PSWFC of the *.upf beside "
             "the deck); repeatable.  Writes bands_<color>.png and "
             "band_operators_path.npz beside the deck.")
    parser.add_argument(
        "--velocity", default=None, metavar="onebody.h5|dipole_qsgw.h5|dipole.h5",
        help="The stored velocity of the WFN's own states, for --color "
             "orbital and the per-cell orbital moment: onebody.h5 / dipole.h5 "
             "(psp.get_onebody_mtxels / psp.get_dipole_mtxels) on a DFT WFN, "
             "or an SC run's dipole_qsgw.h5 on its WFN_qp.h5.  Basis and WFN "
             "fingerprint are authenticated.")
    parser.add_argument(
        "--moments-grid", type=int, nargs=3, default=None,
        metavar=("NX", "NY", "NZ"),
        help="Interpolate H and n.sigma to this uniform grid and write "
             "moments.txt: sum_occ <sigma.n>, Fermi-Dirac at "
             "occ_smearing_width_ry with E_F re-found on the grid.")
    return parser


def band_character_and_moments(*, colors, moments_grid, velocity, wfn, sym,
                               wfn_path, params, ctilde, wfn_ctilde,
                               B_at_mu, enk_sigma, meta, result, mesh,
                               input_dir,
                               n_return_bands, a_band, energy_source, report):
    """Spin / orbital path coloring, coarse orbital totals, grid moments.

    ``ctilde`` builds H (QP-rotated under ``--qp-rotations``); the operator
    images take ``wfn_ctilde``, the unrotated rows of the WFN band basis
    the operators are computed in.

    1. ``<psi_kn|O|psi_km>`` on the coarse full BZ: sigma_a, the requested
       orbital-character projectors and, with ``velocity``, the stored
       velocity of the WFN's states (``orbital.stored_velocity``).
    2. Magnetization axis n from the WFN's QE schema
       (``bandstructure.orbital.magnetization_axis``).
    3. Path: the operators in the fH eigenvectors; color by <sigma.n>, the
       channel character, or n.m_n (``psp.orbital_response``; degenerate
       multiplets averaged).
    4. Coarse totals (``orbital.orbital_totals``), physical moments along n:
       orbital over every stored band, spin -(g_e/2) sum_occ <sigma>, and
       their sum.
    5. Grid: H and sigma_a on ``moments_grid``; m = sum_q w sum_n f <sigma>.
    """
    if not colors and not moments_grid and velocity is None:
        return [], []
    _load_deps()
    from functools import partial
    import time as _time
    from gw.degen_average import average_within_degenerate_sets
    from psp.pseudos import load_pseudopotentials
    from .fh_interp import build_fH_R, require_newton_converged
    from .orbital import (band_operators, grid_moments, occupied_sums,
                          interpolate_band_operator, magnetization_axis,
                          operator_diagonals, orbital_totals,
                          path_orbital_moments, stored_velocity, _operator_R_batch)

    from common.preprocessing_output import kv_block_lines

    _t_bc = _time.perf_counter()
    summary_lines: list[str] = []
    emit_rows = lambda rows: summary_lines.extend(kv_block_lines(rows))
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    nk, nb_fit = int(np.prod(kgrid)), int(ctilde.shape[1])
    band_start = int(result["band_start"])
    # Electrons in the window: the count, less (2 / nspinor) per band below.
    nelec = float(wfn.num_electrons) - (2 // int(wfn.nspinor)) * band_start
    width = params.get("occ_smearing_width_ry")
    if width is None:   # QE's float count: 1e-5 noise picks the gap edge E_F sits at
        _occs = getattr(wfn, "occs", None)
        _is_metal = (
            (not getattr(wfn, "occupations_are_exact_integer", True))
            or (_occs is not None and infer_material_class(_occs) == "metal")
        )
        if _is_metal:
            raise ValueError(
                "GATE htransform_metal_smearing: got a metallic WFN without "
                "occ_smearing_width_ry; want an explicit smearing width in Ry; "
                "why: omitting occ_smearing_width_ry would round nelec and use "
                "the 1e-4 Ry insulator step, corrupting metallic E_F and moments; "
                "fix: set occ_smearing_width_ry in the input deck."
            )
        nelec = float(round(nelec))
    kT, kT_note = ((float(width), "occ_smearing_width_ry") if width is not None
                   else (1.0e-4, "no occ_smearing_width_ry: insulator step at"))
    channels = [c.split(":", 1)[1] for c in colors if c.startswith("orbital:")]
    for c in colors:
        if c not in ("spin", "orbital") and not c.startswith("orbital:"):
            raise ValueError(f"--color {c!r}: want spin, orbital or "
                             "orbital:[EL:]l")
    if "orbital" in colors and velocity is None:
        raise ValueError("--color orbital needs --velocity")
    if velocity is not None and energy_source.startswith((
            "full quasiparticle", "diagonal quasiparticle",
            "QP-rotated", "QP energies", "QP band")):
        raise ValueError(
            "--velocity is the WFN's own velocity and pairs with its own "
            "energies; for QSGW run on the SC run's WFN_qp.h5 with its "
            "dipole_qsgw.h5, not --qp-rotations/--eqp-file (claim 3218)")
    pseudos = load_pseudopotentials(input_dir) if channels else {}
    if channels and not pseudos:
        raise FileNotFoundError(
            f"--color orbital:[EL:]l needs the *.upf beside the deck "
            f"({input_dir}) for the PP_PSWFC atomic functions")
    if velocity is not None:          # authenticated before the psi load
        deps_tol = 1.4e-3 / RYD_TO_EV    # psp.orbital_magnetization's default
        parents, E_par, label = stored_velocity(
            velocity, wfn=wfn, wfn_path=wfn_path, sym=sym, mesh=mesh)
    ops, names = band_operators(
        wfn, (band_start, band_start + nb_fit), mesh, sym,
        pseudos=pseudos, channels=channels)
    axis, axis_source = magnetization_axis(wfn)
    emit_rows([
        ("band operators", f"{len(names)} on {nk} coarse k x {nb_fit} bands: {', '.join(names)}"),
        ("axis n", f"({axis[0]:+.5f}, {axis[1]:+.5f}, {axis[2]:+.5f}) from {axis_source}"),
    ])

    def spin_rows(where, mu, m):
        return [
            (f"{where} E_F", f"{mu * RYD_TO_EV:.5f} eV (Fermi-Dirac kT = "
                             f"{kT:.5f} Ry, {kT_note}; N = {nelec:g} electrons)"),
            (f"{where} spin", f"sum_occ <sigma> = ({m[0]:+.5f}, {m[1]:+.5f}, "
                              f"{m[2]:+.5f}); along n: {float(axis @ m):+.5f}"),
        ]

    # Coarse-grid sums: a direct (uninterpolated) check of the grid route.
    diag = np.asarray(gather_to_host(operator_diagonals(ops, nb_fit, mesh)))
    E_k = np.asarray(gather_to_host(enk_sigma), dtype=np.float64).T
    mu_c, sigma_c, _ = occupied_sums(E_k, diag[:3], nelec, kT)
    emit_rows(spin_rows(f"coarse {kgrid[0]}x{kgrid[1]}x{kgrid[2]}", mu_c, sigma_c))

    files = []
    if velocity is not None:
        mu, E_top, m = orbital_totals(
            parents, E_par, sym, nelec=float(wfn.num_electrons),
            width_ry=width, deps_tol_ry=deps_tol)
        top = int(E_par.shape[1])
        spin = -0.5 * 2.00232 * sigma_c          # g_e = 2.00232
        emit_rows([
            ("orbital moment", f"modern theory, coarse {kgrid[0]}x{kgrid[1]}x{kgrid[2]} "
                               f"(energies: {energy_source})"),
            ("velocity", f"{os.path.basename(str(velocity))} ({label})"),
            ("mu", f"{mu * RYD_TO_EV:+.5f} eV ("
                   + ("T = 0, midgap" if width is None else
                      f"fixed-N Fermi-Dirac, k_B T = {float(width)} Ry")
                   + "); moments in mu_B per cell along n"),
            ("orbital (n)", f"{float(axis @ m):+.6f} at band ceiling {top} "
                            f"(E_c - mu = {(E_top - mu) * RYD_TO_EV:.2f} eV)"),
            ("orbital vec", f"({m[0]:+.12f}, {m[1]:+.12f}, {m[2]:+.12f})"),
            ("spin (n)", f"{float(axis @ spin):+.6f} (-(g_e/2) sum_occ <sigma>, g_e = 2.00232)"),
            ("spin + orbital", f"{float(axis @ (spin + m)):+.6f} at ceiling {top}"),
        ])
    if colors:
        kpath_frac = result["kpath_data"][0]
        if kpath_frac is None:
            raise ValueError("--color needs a K_POINTS {crystal_b} path")
        nq = int(kpath_frac.shape[0])
        path_ops = gather_to_host(interpolate_band_operator(
            ops, wfn_ctilde, result["coeffs_on_path"],
            np.asarray(kpath_frac), kgrid, mesh, B_at_mu=B_at_mu))[:nq]
        expect = np.einsum('qaii->qai', path_ops).real
        extra = {}
        if "orbital" in colors:
            E_path = (np.asarray(gather_to_host(result["energies_sorted"]))
                      + result["energy_reference_ry"])[:nq]
            m_path = path_orbital_moments(
                parents, sym, slice(band_start, band_start + nb_fit),
                wfn_ctilde, result["coeffs_on_path"], kpath_frac, kgrid,
                mesh, E_path, deps_tol, B_at_mu=B_at_mu)
            m_n = average_within_degenerate_sets(
                np.einsum('a,qai->qi', axis, m_path), E_path, deps_tol)
            clip = float(np.percentile(np.abs(m_n), 95))
            emit_rows([("orbital color",
                        f"n.m_n clipped at +-{clip:.4f} mu_B (95th percentile; "
                        f"{np.mean(np.abs(m_n) > clip):.1%} of states)")])
            extra = dict(orbital_moment_path=m_path, orbital_color=m_n,
                         deps_tol_ry=deps_tol)
        plot_specs = []
        for c in colors:
            clip_c = 1.0
            if c == "spin":
                values = np.einsum('a,qai->qi', axis, expect[:, :3])
                label, signed = r"$\langle \sigma \cdot n \rangle$", True
            elif c == "orbital":
                values, signed, clip_c = m_n, True, clip
                label = (r"$m_n \cdot n$ ($\mu_B$; modern theory; clipped "
                         rf"at $\pm${clip:.3g})")
            else:
                values = expect[:, names.index(f"char_{c.split(':', 1)[1]}")]
                label, signed = f"{c.split(':', 1)[1]} character", False
            png = os.path.join(input_dir,
                               f"bands_{c.replace(':', '_')}.png")
            plot_specs.append((png, values, label, signed, clip_c))
            files.append((f"bands colored by {c}", "written", png))
        npz = os.path.join(input_dir, "band_operators_path.npz")
        from common.collectives import rank0_transaction

        def _write_path_character():
            for png_p, vals, lbl, sgn, clp in plot_specs:
                plot_colored_bands(result, vals, label=lbl, path=png_p,
                                   signed=sgn, clip=clp)
            np.savez(npz, operator_names=np.asarray(names),
                     kpath_frac=np.asarray(kpath_frac),
                     x_path=result["kpath_data"][1],
                     energies_ev=result["energies_sorted"] * RYD_TO_EV,
                     energy_reference_ev=(result["energy_reference_ry"]
                                          - mu_c) * RYD_TO_EV,
                     spin_axis=axis, path_operators=path_ops, **extra)

        rank0_transaction(
            npz,
            stage="htransform.band_character.path_outputs",
            write=_write_path_character,
        )
        files.append(("path band operators", "written", npz))

    if moments_grid:
        grid = tuple(int(v) for v in moments_grid)
        _ibz_u = getattr(B_at_mu, "ibz_unfold", None)
        fH_R, f_params, _, _ = build_fH_R(
            ctilde, enk_sigma, kgrid, mesh, a_band_index=a_band,
            ibz_unfold=_ibz_u)
        builders = partial(_operator_R_batch, ops[:3], wfn_ctilde, kgrid, mesh,
                           ibz_unfold=_ibz_u)
        E, D, residual = grid_moments(
            fH_R, f_params, builders, kgrid, grid, n_return_bands, mesh,
            B_at_mu=B_at_mu, ctilde=ctilde, log_fn=report.legacy_print,
            consume=True)
        require_newton_converged(float(residual), where="moments grid")
        mu, m, f_top = occupied_sums(
            np.asarray(gather_to_host(E)), np.asarray(gather_to_host(D)),
            nelec, kT)
        if f_top > 1e-6:
            raise ValueError(
                f"GATE htransform_moments_window: the top returned band holds "
                f"occupation {f_top:.2e} > 1e-6, so the fixed-N sums are "
                f"biased; fix: raise ncond")
        lines = kv_block_lines([
            ("moments grid", f"{grid[0]}x{grid[1]}x{grid[2]} (energies: {energy_source})"),
            ("sign", "sum_occ <sigma> = n_up - n_down; physical spin = -(g_e/2) mu_B sum_occ <sigma>"),
            ("axis n", f"({axis[0]:+.5f}, {axis[1]:+.5f}, {axis[2]:+.5f}) from {axis_source}"),
            *spin_rows(f"grid {grid[0]}x{grid[1]}x{grid[2]}", mu, m),
            ("top band occ", f"{f_top:.2e}"),
        ])
        summary_lines.extend(lines)
        txt = os.path.join(input_dir, "moments.txt")
        from common.collectives import rank0_transaction

        def _write_moments_txt():
            with open(txt, "w", encoding="utf8") as fh:
                fh.write("\n".join(lines) + "\n")

        rank0_transaction(
            txt,
            stage="htransform.band_character.moments",
            write=_write_moments_txt,
        )
        emit_file_written(
            os.path.basename(txt),
            os.path.abspath(txt),
            note=f"grid moments ({grid[0]}x{grid[1]}x{grid[2]})",
        )
        files.append(("grid moments", "written", txt))
    emit_milestone(
        "Computed band character and moments",
        elapsed_s=_time.perf_counter() - _t_bc,
        details=(("operators", f"{len(names)} on {nk} coarse k x {nb_fit} bands"),),
    )
    return files, summary_lines


def write_bands_to_file(output_path: str, energies_on_path, kpath_frac, x_path,
                        *, band_start: int = 0, nb_fit: int | None = None,
                        energy_reference_ry: float | None = None,
                        energy_zero: str | None = None,
                        energy_source: str | None = None):
    if energies_on_path is None or kpath_frac is None or x_path is None:
        return
    _load_deps()
    # Accept either host NumPy arrays (already gathered on all ranks before a
    # rank-0-only transaction) or device arrays (for direct single-caller use).
    energies = (
        np.asarray(energies_on_path, dtype=np.float64) * RYD_TO_EV
        if isinstance(energies_on_path, np.ndarray)
        else gather_to_host(energies_on_path) * RYD_TO_EV
    )
    kpoints = (
        np.asarray(kpath_frac, dtype=np.float64)
        if isinstance(kpath_frac, np.ndarray)
        else gather_to_host(kpath_frac)
    )
    nq, nb = int(energies.shape[0]), int(energies.shape[1])
    hdr_parts = ["LORRAX 1.0", "bands"]
    if energy_source:
        hdr_parts.append(str(energy_source).strip())
    hdr_parts.append(f"{nb} bands x {nq} k-points")
    if energy_zero:
        hdr_parts.append(f"rel. {energy_zero}")
    with open(output_path, 'w', encoding='utf8') as fh:
        fh.write('# ' + ' | '.join(hdr_parts) + '\n')
        fh.write('# idx_k idx_b kx ky kz s energy_eV\n')
        if energy_reference_ry is not None:
            fh.write(f'# energy_reference_eV={float(energy_reference_ry) * RYD_TO_EV:.17g}\n')
        if energy_zero is not None:
            fh.write(f'# energy_zero={energy_zero}\n')
        if nb_fit is not None:
            fh.write(
                f"# absolute_band_window=[{int(band_start)},"
                f"{int(band_start) + energies.shape[1]}) "
                f"fit_bands={int(nb_fit)} "
                f"guard_bands={int(nb_fit) - energies.shape[1]}\n")
        for ik in range(energies.shape[0]):
            for ib in range(energies.shape[1]):
                kx, ky, kz = kpoints[ik]
                s_coord = x_path[ik]
                fh.write(f"{ik:4d} {ib:4d} {kx: .8f} {ky: .8f} {kz: .8f} {s_coord: .8f} {energies[ik, ib]: .8f}\n")


class _BasisStateLog:
    """A ``log`` sink that forwards every call and notes what happened to the
    Galerkin basis file, from the one ``[galerkin-basis]`` line
    ``initialize_wfns`` prints per branch, for the OUTPUT FILES row."""

    def __init__(self, log):
        self._log, self.state, self.path = log, "read", None

    def __call__(self, *args, **kwargs):
        text = " ".join(str(x) for x in args)
        if "[galerkin-basis]" in text:
            if "REUSED " in text:
                self.state = "read"
                tail = text.split("REUSED ", 1)[1]
                self.path = tail.split(": physical rank", 1)[0].strip() or self.path
            elif "published" in text:
                self.state = "written"
                if " to " in text:
                    self.path = text.rsplit(" to ", 1)[1].strip() or self.path
            elif "REFIT:" in text:
                self.state = "refit in memory"
                tail = text.split("REFIT:", 1)[1].strip()
                self.path = tail.split(" was fitted", 1)[0].strip() or self.path
        return self._log(*args, **kwargs)


def write_fine_grid_bands(params, *, ctilde, B_at_mu, enk_sigma, meta, wfn, mesh_xy,
                          a_band, output_path, log):
    """The fine-grid bands of ``get_centroids_fi``, written to ``<stem>_fine.h5``.

    The H-transform interpolates onto ``kgrid_fine`` with kgrid.x's offset
    ``kgrid_fine_shift`` (fractions of one fine step; a shift breaks the grid's
    symmetry and samples the zone evenly for a DOS).  Only the window written is
    returned: ``number_val_bands_fine`` valence bands below the occupied boundary
    and ``number_cond_bands_fine`` conduction bands above it (default: the deck's
    nval and ncond).  Datasets: ``kpoints`` (crystal, (nk, 3)), ``energies_ev``
    ((nk, nb)), ``bands`` (1-based); attributes ``kgrid``, ``kgrid_shift``.
    Returns the file's path.
    """
    _load_deps()
    import h5py

    from .bse_setup import compute_wfns_fi, parse_kgrid_shift

    def _count(key, default):
        raw = str(params.get(key, "") or "").strip()
        try:
            return int(raw) if raw else int(default)
        except ValueError:
            raise ValueError(f"deck key `{key}` takes an integer, got {raw!r}") from None

    if not str(params.get("kgrid_fine", "") or "").strip():
        raise ValueError("get_centroids_fi interpolates onto kgrid_fine; set kgrid_fine NX NY NZ")
    nval = int(params["nval"])
    nv_fine = _count("number_val_bands_fine", nval)
    nc_fine = _count("number_cond_bands_fine", params["ncond"])
    nb_fit = int(ctilde.shape[1])
    b_min, b_max = nval - nv_fine, nval + nc_fine
    if nv_fine <= 0 or nc_fine <= 0 or b_min < 0 or b_max > nb_fit:
        raise ValueError(
            f"number_val_bands_fine = {nv_fine}, number_cond_bands_fine = {nc_fine}: "
            f"the window [{b_min}, {b_max}) of the {nb_fit} fitted bands is empty or "
            f"leaves them (nval = {nval}; ncond + --guard-bands sets the fitted "
            f"conduction bands)")
    # The f-shoulder: f(eps) is identically zero at and above max_k eps of the
    # fitted window's top band, so the top of the fine window needs guard bands
    # above it (``compute_wfns_fi``'s f-shoulder gate refuses; this says it first).
    _n_guard = nb_fit - b_max
    if _n_guard < 4:
        logger.warning(
            f"number_cond_bands_fine = {nc_fine} leaves {_n_guard} guard band(s) below "
            f"the top of the {nb_fit}-band H-transform window",
            extra=message(
                id="htransform_guard_bands_few",
                found=("guard bands above the fine window", _n_guard),
                needs="at least 4: the top of the fine window may otherwise be an "
                      "arbitrary direction out of fH's null space",
                fix="raise --guard-bands or ncond (or lower number_cond_bands_fine)"))
    shift = parse_kgrid_shift(params.get("kgrid_fine_shift", ""))
    import time as _time
    _t_fi = _time.perf_counter()
    with timing.section("wfns_fi"):
        fine = compute_wfns_fi(
            ctilde=ctilde, B_at_mu=B_at_mu, enk_sigma=enk_sigma,
            kgrid_co=(int(meta.nkx), int(meta.nky), int(meta.nkz)),
            kgrid_fine=params["kgrid_fine"], kgrid_shift=shift,
            band_window_fi=(b_min, b_max), mesh_xy=mesh_xy, a_band_index=a_band,
            log_fn=log)
    if getattr(fine, "layout", None):
        stage_row("layout", fine.layout)
    energies = np.asarray(gather_to_host(fine.enk_full), dtype=np.float64) * RYD_TO_EV
    stem, _ext = os.path.splitext(output_path)
    path = f"{stem}_fine.h5"
    _t_wr = _time.perf_counter()
    from common.collectives import _reserve_staging_path, _unlink_if_present, rank0_transaction
    k_frac_host = np.asarray(fine.q_frac, dtype=np.float64)
    band_start = int(wfn.nelec) - nval
    kgrid = [int(n) for n in str(params["kgrid_fine"]).replace(",", " ").split()]

    def _write_fine_h5():
        tmp_path = _reserve_staging_path(path)
        try:
            with h5py.File(tmp_path, "w") as f:
                f.create_dataset("kpoints", data=k_frac_host)
                f.create_dataset("energies_ev", data=energies)
                f.create_dataset("bands", data=np.arange(band_start + b_min + 1,
                                                         band_start + b_max + 1))
                f.attrs["kgrid"] = kgrid
                f.attrs["kgrid_shift"] = list(shift)
                f.attrs["units"] = "eV; kpoints in crystal coordinates of the reciprocal lattice"
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                _unlink_if_present(tmp_path)

    rank0_transaction(path, stage="htransform.write_fine_grid_bands", write=_write_fine_h5)
    emit_file_written(
        os.path.basename(path),
        os.path.abspath(path),
        elapsed_s=_time.perf_counter() - _t_wr,
        dims=f"{int(energies.shape[0])} fine k x {int(energies.shape[1])} bands "
             f"(total {_time.perf_counter() - _t_fi:.1f} s)",
    )
    return path


def _latest_timing(*names: str) -> float | None:
    """Sum the most recent recorded durations of ``names`` (or None if unrecorded)."""
    recs = timing.records()
    total, found = 0.0, False
    for name in names:
        hits = [float(r["inclusive"]) for r in recs if r["name"] == name]
        if hits:
            total += hits[-1]
            found = True
    return total if found else None


def _htransform_file_rows(*, args, wfn_path, centroid_path, input_dir,
                          basis_state, basis_path, qp_rotations_path, eqp_path,
                          velocity_path, output_path, wrote_bands, fine_file,
                          moment_files):
    """Build the complete OUTPUT FILES AND INPUTS table for htransform."""
    _load_deps()
    wfn_role = ("QP wavefunctions" if "qp" in os.path.basename(str(wfn_path)).lower()
                else "DFT wavefunctions")
    rows = [
        ("input deck", "read", args.input),
        (wfn_role, "read", wfn_path),
        ("interpolation points", "read", centroid_path),
        ("Galerkin basis", basis_state,
         basis_path or os.path.join(input_dir, f"{INTERP_BASIS_PREFIX}.h5")),
    ]
    if qp_rotations_path:
        rows.append(("QP rotations", "read", qp_rotations_path))
    if eqp_path:
        rows.append(("QP energies", "read", eqp_path))
    if velocity_path:
        rows.append(("velocity operator", "read", velocity_path))
    if wrote_bands:
        rows.append(("interpolated bands", "written", output_path))
    if fine_file:
        rows.append(("fine-grid bands", "written", fine_file))
    return rows + list(moment_files)


def _write_path_bands_card(output_path, result, kpath_data, sanity_mod, log,
                           *, energy_source: str | None = None) -> bool:
    """Validate and write bandstructure.dat on rank 0, emitting a file-write card."""
    if result.get("energies_sorted") is None or kpath_data[0] is None:
        return False
    _load_deps()
    import time as _time
    sanity_mod.check_finite(f"{os.path.basename(output_path)} energies",
                            result["energies_sorted"], print_fn=log)
    _t0 = _time.perf_counter()
    # Gather collectively on ALL ranks BEFORE entering the rank-0 write
    # transaction (calling gather_to_host inside a rank-0-only branch deadlocks
    # on multi-process runs when energies_sorted is q-sharded).
    energies_host = np.asarray(gather_to_host(result["energies_sorted"]))
    kpts_host = np.asarray(gather_to_host(kpath_data[0]))
    x_host = np.asarray(kpath_data[1])
    from common.collectives import rank0_transaction

    def _write_bands():
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        write_bands_to_file(
            output_path,
            energies_host,
            kpts_host,
            x_host,
            band_start=result["band_start"],
            nb_fit=result["nb_fit"],
            energy_reference_ry=result["energy_reference_ry"],
            energy_zero=result.get("energy_zero"),
            energy_source=energy_source,
        )

    with timing.section("ht.write_outputs"):
        rank0_transaction(output_path, stage="htransform.write_bands", write=_write_bands)
    nq = int(kpts_host.shape[0])
    nb_keep = int(result["nb_keep"])
    zero = str(result.get("energy_zero", "VBM"))
    emit_file_written(
        os.path.basename(output_path),
        os.path.abspath(output_path),
        elapsed_s=_time.perf_counter() - _t0,
        dims=f"{nb_keep} bands x {nq} k-points (eV, rel. {zero})",
    )
    return True


def _fetch_host_enk_and_stats(enk_sigma, c_stats_dev):
    """Fetch optional device ``ctilde`` finite-stats and host ``enk_sigma`` in one sync."""
    _load_deps()
    if isinstance(enk_sigma, np.ndarray):
        c_host = (None if c_stats_dev is None
                  else np.asarray(jax.device_get(c_stats_dev), dtype=np.float64))
        return enk_sigma, c_host
    if c_stats_dev is None:
        return np.asarray(jax.device_get(enk_sigma), dtype=np.float64), None
    enk_h, c_h = jax.device_get((enk_sigma, c_stats_dev))
    return (np.asarray(enk_h, dtype=np.float64),
            np.asarray(c_h, dtype=np.float64))


def _report_input_finiteness(ctilde, enk_host: np.ndarray, c_stats_host,
                             sanity_mod, log) -> None:
    """Report ``ctilde`` and ``enk_sigma`` finiteness without redundant device syncs."""
    if not sanity_mod.sanity_enabled():
        return
    if c_stats_host is not None:
        sanity_mod.report_finite_stats(
            "htransform ctilde",
            (int(c_stats_host[0]), int(c_stats_host[1]),
             float(c_stats_host[2]), int(ctilde.size)),
            print_fn=log)
    else:
        sanity_mod.check_finite("htransform ctilde", ctilde, print_fn=log)
    sanity_mod.check_finite("htransform band energies", enk_host, print_fn=log)


def _apply_qp_rotations(qp_rotations_path, *, basis, enk_sigma, sym, meta, wfn,
                        wfn_path, eqp_file, log):
    """Apply full QP rotations under a dedicated timing section."""
    if qp_rotations_path is None:
        return basis.ctilde, enk_sigma, None, None
    _load_deps()
    with timing.section("ht.qp_rotations") as sec:
        ctilde, enk_sigma, qp_range = resolve_qp_hamiltonian_state(
            basis=basis, enk_sigma=enk_sigma, sym=sym, meta=meta,
            wfn=wfn, wfn_path=wfn_path, qp_rotations_file=qp_rotations_path,
            eqp_file=eqp_file, log_fn=log)
        sec.watch(ctilde)
    return ctilde, enk_sigma, qp_range, sec.elapsed


def _run_band_character_stage(*, colors, moments_grid, velocity, wfn, sym,
                              wfn_path, params, ctilde, wfn_ctilde, B_at_mu,
                              enk_sigma, meta, result, mesh, input_dir,
                              n_return_bands, a_band, energy_source, report):
    """Run band_character_and_moments under timing section ht.band_character."""
    if not colors and not moments_grid and velocity is None:
        return [], []
    with timing.section("ht.band_character"):
        return band_character_and_moments(
            colors=colors, moments_grid=moments_grid, velocity=velocity,
            wfn=wfn, sym=sym, wfn_path=wfn_path, params=params,
            ctilde=ctilde, wfn_ctilde=wfn_ctilde, B_at_mu=B_at_mu,
            enk_sigma=enk_sigma, meta=meta, result=result, mesh=mesh,
            input_dir=input_dir, n_return_bands=n_return_bands,
            a_band=a_band, energy_source=energy_source, report=report)


def _emit_transform_stage(report, result, quality_record) -> None:
    """Emit terse layout receipt and transform summary rows."""
    _load_deps()
    if result.get("layout"):
        stage_row("layout", result["layout"])
    report.transform_rows(
        result=result, quality_record=quality_record,
        fH_elapsed_s=_latest_timing("ht.build_fH_R"),
        path_elapsed_s=_latest_timing(
            "ht.ws_code_table", "ht.kpath_prep", "ht.kpath_loop",
            "ht.post_kpath", "ht.kpath_host_tail"),
        fH_already_emitted=True,
        path_progress_emitted=bool(result.get("path_progress_emitted", False)))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (JAX-free, shared with ``refuse_bad_argv``)."""
    parser = add_band_character_arguments(argparse.ArgumentParser(
        allow_abbrev=False, description="Hamiltonian interpolation driver"))
    parser.add_argument("-i", "--input", required=True, help="Input file")
    parser.add_argument("-wfn", "--wfn-file", default=None, help="Override WFN file (e.g. WFN_qp.h5)")
    parser.add_argument("--plot", action="store_true", help="Show interpolated band plot")
    qp_group = parser.add_mutually_exclusive_group()
    qp_group.add_argument(
        "--eqp-file", default=None,
        help="Diagonal QP approximation: replace energies from eqp1.dat in "
             "the current WFN band labels; does not represent off-diagonal "
             "QP mixing. Mutually exclusive with --qp-rotations.")
    qp_group.add_argument(
        "--qp-rotations", default=None,
        help="Full QP Hamiltonian: consume matched U_mnk,E_qp from "
             "sigma_mnk.h5 (/qp_rotations) or legacy qp_wfn_rotations.h5 "
             "so f(H_QP)=U f(E_QP) U^H. The complete QP block must lie "
             "inside the fitted band window.")
    parser.add_argument("-o", "--output-file", default="bandstructure.dat",
                        help="Interpolated band table (relative paths are "
                             "resolved beside the input deck)")
    parser.add_argument("--report-file", default="bands.out",
                        help="Human-readable calculation report (default: bands.out; "
                             "relative paths are resolved beside the input deck)")
    parser.add_argument("--a-band", type=int, default=None,
                        help="Band index (0-based) whose bandwidth sets 'a'. "
                             "E.g. nval+ncond_keep-1. Default: top band.")
    parser.add_argument(
        "--guard-bands", type=int, default=4,
        help="Bands fitted above the requested nval+ncond output window. "
             "The f-transform is identically zero at the top of its own "
             "window, so standalone output requires interior returned bands. "
             "Default: 4 (the measured shoulder depth). Zero is retained only "
             "as a red/reproduction arm and will normally refuse.")
    return parser


def _enter_wfn_and_sym(stack, wfn_path: str, *, mesh_xy):
    """Open ``WfnLoader`` + symmetry context and register collective close on ``stack``."""
    wfn, sym = setup_wfn_and_sym(wfn_path, mesh_xy=mesh_xy)
    stack.enter_context(wfn)
    return wfn, sym


def _load_htransform_deck(args, input_dir: str, log=None) -> dict:
    """Read input deck (INI or ``lorrax.in`` / ``lorrax.toml``) and apply ``[bands]`` defaults."""
    from gw.gw_config import read_cohsex_input
    params = read_cohsex_input(args.input)
    _emit = log if log is not None else logger.info
    tb = params.get("_toml_bands") or {}
    if tb:
        if not args.eqp_file and not args.qp_rotations and "eqp_corrections" in tb:
            raw_eqp = tb["eqp_corrections"]
            eqp_s = ("auto" if raw_eqp is True else "none" if raw_eqp is False else str(raw_eqp).strip())
            eqp_l = eqp_s.lower()
            if eqp_l == "auto":
                from common.deck_toml import discover_auto_eqp
                is_qsgw = str(params.get("qp_solver", "")).lower() == "self_consistent"
                found, kind = discover_auto_eqp(input_dir, is_qsgw=is_qsgw)
                if kind == "rotations" and found:
                    args.qp_rotations = found
                    _emit(f"[bands] eqp_corrections = auto -> using QP rotations from {found}")
                elif kind == "eqp" and found:
                    args.eqp_file = found
                    _emit(f"[bands] eqp_corrections = auto -> using diagonal QP energies from {found}")
                else:
                    _emit("[bands] eqp_corrections = auto -> no QP artifact found; using DFT eigenvalues")
            elif eqp_l in ("none", "off", "dft", "false"):
                _emit(f"[bands] eqp_corrections = {eqp_l} -> using DFT eigenvalues")
            else:
                if eqp_l.endswith(".h5"):
                    args.qp_rotations = eqp_s
                    _emit(f"[bands] eqp_corrections -> using QP rotations from {eqp_s}")
                else:
                    args.eqp_file = eqp_s
                    _emit(f"[bands] eqp_corrections -> using diagonal QP energies from {eqp_s}")
        if not args.color and "color" in tb:
            args.color = [str(c) for c in (tb["color"] if isinstance(tb["color"], list) else [tb["color"]])]
        if "orbital" in (args.color or []) and not args.velocity:
            eff_wfn = getattr(args, "wfn_file", None) or params.get("wfn_file", "")
            use_qsgw_dip = (
                os.path.basename(str(eff_wfn)) == "WFN_qp.h5"
                and not args.qp_rotations
                and not args.eqp_file
            )
            cands = (
                ("dipole_qsgw.h5", "onebody.h5", "dipole.h5")
                if use_qsgw_dip
                else ("onebody.h5", "dipole.h5")
            )
            for cand in cands:
                if os.path.isfile(os.path.join(input_dir, cand)):
                    args.velocity = cand
                    break
        if "number_bands" in tb and tb["number_bands"] is not None:
            from gw.gw_config import _DECK_NAMED_KEYS
            n_bd = int(tb["number_bands"])
            params["number_bands_protected"] = n_bd
            params["nband"] = max(int(params.get("nband") or 0), n_bd)
            params["number_bands"] = max(int(params.get("number_bands") or 0), n_bd)
            params[_DECK_NAMED_KEYS] = frozenset(params.get(_DECK_NAMED_KEYS, ())) | {"number_bands_protected"}
            params["_band_request_resolved"] = False
        if "kgrid_fine" in tb and tb["kgrid_fine"] is not None:
            from common.deck_toml import _format_seq
            params["kgrid_fine"] = _format_seq(tb["kgrid_fine"], "[bands] kgrid_fine", length=3, cast=int)
            params["get_centroids_fi"] = True
        if "kshift_fine" in tb and tb["kshift_fine"] is not None:
            from common.deck_toml import _format_seq
            params["kgrid_fine_shift"] = _format_seq(tb["kshift_fine"], "[bands] kshift_fine", length=3, cast=float)
    return params


def _resolve_centroid_and_basis_paths(
    input_dir: str,
    params: dict,
    wfn,
    n_return_bands: int,
    guard_bands: int,
    *,
    mesh_xy,
    output_path_fn,
) -> tuple[str, str]:
    """Resolve the interpolation-points path and expected ``interp_basis_<N>.h5`` path."""
    from file_io.commit_state import agreed_path_exists

    cent_raw = params.get("centroids_file")
    if not cent_raw:
        cent_raw = (
            "interp_points.dat"
            if agreed_path_exists(os.path.join(input_dir, "interp_points.dat"), is_file=True, mesh=mesh_xy)
            else ("centroids_frac.txt"
                  if agreed_path_exists(os.path.join(input_dir, "centroids_frac.txt"), is_file=True, mesh=mesh_xy)
                  else "interp_points.dat")
        )
    centroid_path = output_path_fn(cent_raw)
    band_start_0 = max(0, int(wfn.nelec) - int(params["nval"]))
    fit_band_range = (band_start_0, band_start_0 + n_return_bands + int(guard_bands))
    basis_cache = galerkin_basis_cache_path(input_dir, fit_band_range)
    if not (basis_cache and agreed_path_exists(basis_cache, is_file=True, mesh=mesh_xy)):
        n_nodes_est, _ = estimate_htransform_node_count(
            wfn,
            n_return_bands + int(guard_bands),
            band_start=band_start_0,
            centroid_path=centroid_path,
            input_dir=input_dir,
            params=params,
            mesh_xy=mesh_xy,
        )
        basis_cache = galerkin_basis_cache_path(input_dir, fit_band_range, n_nodes=n_nodes_est)
    return centroid_path, basis_cache


def main(argv=None):
    args = build_parser().parse_args(argv)
    input_dir = os.path.dirname(os.path.abspath(args.input))

    def _output_path(value: str) -> str:
        return value if os.path.isabs(value) else os.path.join(input_dir, value)

    output_path = _output_path(args.output_file)
    report_path = _output_path(args.report_file)
    with _open_session(report_path) as run, StageSequence(3) as stages, \
            contextlib.ExitStack() as _res_stack:
        report = run.report
        log = report.legacy_print
        params = _load_htransform_deck(args, input_dir, log=log)
        from gw.gw_config import _DECK_NAMED_KEYS, missing_deck_keys
        _missing = missing_deck_keys(params[_DECK_NAMED_KEYS], "centroids_file",
                                     "band_request")
        # The k path, except on the diagnostic routes (fine grid, grid moments).
        if not (params.get("kpoints_crystal_b") or params.get("get_centroids_fi")
                or args.moments_grid):
            _missing.append("K_POINTS crystal_b is required")
        if _missing:
            build_parser().error("\n".join(_missing))

        # Override WFN file if provided via CLI
        if args.wfn_file is not None:
            params["wfn_file"] = args.wfn_file
            log(f"Using WFN file from CLI: {args.wfn_file}")

        _wfn_path = (params["wfn_file"] if os.path.isabs(params["wfn_file"])
                     else os.path.join(input_dir, params["wfn_file"]))
        _qp_rotations_path = (_output_path(args.qp_rotations)
                              if args.qp_rotations else None)
        _eqp_path = _output_path(args.eqp_file) if args.eqp_file else None
        _velocity_path = _output_path(args.velocity) if args.velocity else None
        _energy_source = clean_energy_source_text(
            wfn_path=_wfn_path, qp_rotations=_qp_rotations_path, eqp_file=_eqp_path)
        report.begin(input_file=args.input, output_file=output_path,
                     energy_source=_energy_source)
        report.devices(mesh_role="basis axes X x Y")

        from file_io.qp_wfn import refuse_conflicting_qp_state_sources
        refuse_conflicting_qp_state_sources(
            wfn_path=_wfn_path, eqp_file=_eqp_path,
            qp_rotations_file=_qp_rotations_path)

        # Resolve the concrete fine-k plan before the first setup/progress line.
        mesh_xy = _build_mesh_xy()
        wfn, sym = _enter_wfn_and_sym(_res_stack, _wfn_path, mesh_xy=mesh_xy)
        from gw.gw_config import resolve_band_request
        resolve_band_request(params, wfn, log)
        n_return_bands, _ = band_window(params, args.guard_bands, log)
        from distrib_la import plan as _linalg_plan
        _fine_enabled = bool(params.get("get_centroids_fi", False))
        _fine_plan = (_linalg_plan(
            "eigh", mesh_xy, backend="auto", n=None,
            batched_route="auto")
            if _fine_enabled else None)
        report.environment(
            params=params, wfn=wfn,
            fine_plan=_fine_plan, fine_enabled=_fine_enabled)

        from common import sanity
        kpath_data = initialize_kpath(wfn, params)
        _centroid_path, _basis_cache = _resolve_centroid_and_basis_paths(
            input_dir, params, wfn, n_return_bands, int(args.guard_bands),
            mesh_xy=mesh_xy, output_path_fn=_output_path)
        report.intro(
            input_file=args.input, args=args, params=params, wfn=wfn, sym=sym,
            wfn_path=_wfn_path, energy_source=_energy_source,
            n_return_bands=n_return_bands,
            guard_bands=int(args.guard_bands), kpath_data=kpath_data,
            fine_enabled=_fine_enabled, centroid_path=_centroid_path,
            qp_rotations_path=_qp_rotations_path, eqp_path=_eqp_path,
            velocity_path=_velocity_path, basis_cache_path=_basis_cache,
            material_class=infer_material_class(wfn.occs),
            metal_efermi_ry=(_metal_ef := metal_dft_efermi_ry(wfn)),
            strict_inputs=True)
        stages.begin(1, "Galerkin basis", name="htransform.setup")
        _centroid_records = []
        _rank_records = []
        with timing.section("initialize_wfns") as _sec_init:
            wfn, sym, meta, mesh_xy, basis, enk_sigma = initialize_wfns(
                args.input, params, (_basis_log := _BasisStateLog(log)), args.eqp_file,
                mesh_xy=mesh_xy, wfn_sym=(wfn, sym),
                n_guard_bands=args.guard_bands,
                centroid_record_fn=_centroid_records.append,
                rank_record_fn=_rank_records.append,
                require_all_occupied=True,
                basis_path="auto",
                need_backmap=bool(_fine_enabled or _qp_rotations_path),
                compact_ctilde=(_qp_rotations_path is None),
                decouple_galerkin_nodes="auto",
                k_storage="ibz",
                progress_fn=report.progress)
        B_at_mu = basis.basis_at_nodes
        ctilde, enk_sigma, qp_corrected_band_range, _qp_s = _apply_qp_rotations(
            _qp_rotations_path, basis=basis, enk_sigma=enk_sigma, sym=sym,
            meta=meta, wfn=wfn, wfn_path=_wfn_path, eqp_file=args.eqp_file, log=log)
        _c_dev = (
            sanity.finite_stats_program(
                ctilde.shape, ctilde.dtype, getattr(ctilde, "sharding", None))(ctilde)
            if sanity.sanity_enabled() and isinstance(ctilde, jax.Array) else None)
        _enk, _c_host = _fetch_host_enk_and_stats(enk_sigma, _c_dev)
        _report_input_finiteness(ctilde, _enk, _c_host, sanity, log)
        if _enk.size:
            _spread = float(_enk.max() - _enk.min()) * RYD_TO_EV
            log(f"  E_nk spread: {_spread:.4f} eV over {_enk.size} states")
            sanity.check_in_range(
                "htransform E_nk bandwidth", np.array([_spread]),
                0.0, 20.0 * RYD_TO_EV, unit="eV", print_fn=log)

        ctilde, wfn_ctilde = (
            (compact_galerkin_state(ctilde, mesh_xy, log_fn=log),
             compact_galerkin_state(basis.ctilde, mesh_xy, log_fn=log))
            if _qp_rotations_path is not None
            and (args.color or args.moments_grid) else
            (compact_galerkin_state(ctilde, mesh_xy, log_fn=log),) * 2)
        del basis

        if len(_centroid_records) != 1 or len(_rank_records) != 1:
            raise RuntimeError(
                "htransform initialize_wfns returned unexpected receipt counts "
                f"(centroids={len(_centroid_records)}, rank={len(_rank_records)}).")
        _actual_basis_path = _basis_log.path or _basis_cache
        report.setup_rows(
            centroid_file=_centroid_path, centroids=_centroid_records[0],
            n_rmu=int(meta.n_rmu), rank_record=_rank_records[0],
            basis_state=_basis_log.state,
            basis_path=_actual_basis_path,
            elapsed_s=_sec_init.elapsed,
            qp_rotations_path=_qp_rotations_path,
            qp_band_range=qp_corrected_band_range, qp_elapsed_s=_qp_s)
        stages.result(f"Galerkin basis (rank {int(ctilde.shape[2])}) ready on "
                      f"{int(meta.nkx) * int(meta.nky) * int(meta.nkz)} coarse k")
        stages.begin(2, "Hamiltonian interpolation f(H) along k path",
                     name="htransform.transform")
        _quality_records = []
        with timing.section("h_transform"):
            result = h_transform(meta, ctilde, enk_sigma, wfn, kpath_data, log, mesh_xy,
                                 a_band_index=args.a_band,
                                 band_start=int(wfn.nelec) - int(params["nval"]),
                                 n_return_bands=n_return_bands,
                                 qp_corrected_band_range=qp_corrected_band_range,
                                 progress_fn=report.progress,
                                 quality_record_fn=_quality_records.append,
                                 sym=sym, return_coeffs=bool(args.color),
                                 B_at_mu=B_at_mu,
                                 metal_efermi_ry=_metal_ef,
                                 on_fH_built=report.emit_fH_card)
        if len(_quality_records) != 1:
            raise RuntimeError(
                "htransform returned "
                f"{len(_quality_records)} interpolation-quality receipts; expected one")
        _emit_transform_stage(report, result, _quality_records[0])
        _n_path = len(result["kpath_data"][1]) if result["kpath_data"][1] is not None else 0
        stages.result(f"{int(result['nb_keep'])} bands interpolated along {_n_path} k-path points"
                      if _n_path else "real-space f(H)_R built (no k-path)")
        stages.begin(3, "Outputs and band-structure analysis", name="htransform.outputs")

        fine_file = (
            write_fine_grid_bands(
                params, ctilde=ctilde, B_at_mu=B_at_mu, enk_sigma=enk_sigma,
                meta=meta, wfn=wfn, mesh_xy=mesh_xy, a_band=args.a_band,
                output_path=output_path, log=log)
            if params.get("get_centroids_fi", False) else None)
        _moment_files, _moment_lines = _run_band_character_stage(
            colors=args.color, moments_grid=args.moments_grid,
            velocity=_velocity_path, wfn=wfn, sym=sym, wfn_path=_wfn_path,
            params=params, ctilde=ctilde, wfn_ctilde=wfn_ctilde,
            B_at_mu=B_at_mu, enk_sigma=enk_sigma, meta=meta,
            result=result, mesh=mesh_xy, input_dir=input_dir,
            n_return_bands=n_return_bands, a_band=args.a_band,
            energy_source=_energy_source, report=report)
        clear_node_tables()
        if args.plot:
            plot_bands(result)
        _wrote_bands = _write_path_bands_card(
            output_path, result, kpath_data, sanity, log, energy_source=_energy_source,
        )
        stages.result(
            (f"Wrote {os.path.basename(output_path)}" if _wrote_bands
             else f"Wrote {os.path.basename(fine_file)}" if fine_file
             else "Outputs complete")
            + (f" (+{len(_moment_files)} analysis files)" if _moment_files else ""))
        stages.end()
        if _wrote_bands:
            report.results(
                result=result, enk_sigma_ry=_enk, n_val=int(params["nval"]),
                energy_source=_energy_source,
                written=f"{os.path.basename(output_path)} (band, k, energy in eV on k-path)")
        if _moment_lines:
            report.heading("Band character and moments")
            report.emit_lines(_moment_lines)

        from common.collectives import barrier
        barrier("htransform.outputs_written")
        wfn.close()
        _file_rows = _htransform_file_rows(
            args=args, wfn_path=_wfn_path, centroid_path=_centroid_path,
            input_dir=input_dir, basis_state=_basis_log.state,
            basis_path=_actual_basis_path, qp_rotations_path=_qp_rotations_path,
            eqp_path=_eqp_path, velocity_path=_velocity_path,
            output_path=output_path, wrote_bands=_wrote_bands,
            fine_file=fine_file, moment_files=_moment_files)
        run.complete(files=_file_rows)
    return 0


def cli_main(argv=None) -> int:
    """Console-script and ``__main__`` entrypoint enforcing cli_seam & ordered teardown."""
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser(), argv)
    # ``runtime.finalize_process``, not a bare ``SystemExit``: the explicit
    # ``wfn.close()`` above removes the collective from ``__del__``, and this
    # removes the SECOND unordered collective — ``ffi.io._atexit_close_all``,
    # whose ``H5Fclose`` on the restart/zeta contexts is collective too and
    # otherwise runs at whatever point each rank's interpreter teardown
    # reaches it.  ``finalize_process`` runs the effects barrier, the
    # distributed shutdown and the atexit hooks in ONE stated order on every
    # rank and then ends with ``os._exit``, so GC-driven ``__del__``s at
    # shutdown never run at all.  Same pattern as ``bse.exciton_bands``
    # (``b3813d8f``) and ``gw.gw_jax``, the sibling that has never hung.
    from runtime import run_main_and_finalize
    run_main_and_finalize(main if argv is None else (lambda: main(argv)))
    return 0


if __name__ == "__main__":
    cli_main()
