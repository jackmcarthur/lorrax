"""psp/run_dense_h.py — the complete mean-field basis: dense H_k, full eigh, every band.

For each k of a source ``WFN.h5`` the Kohn–Sham Hamiltonian of the QE run is
built as an explicit matrix on the whole plane-wave sphere,

    H_k(sG, s'G') = |k+G|² δ δ' + V_scf(G−G') δ_ss' + Σ_RR' Z_R(G) D^{ss'}_RR' Z*_R'(G'),

with |k+G|² ≤ ecutwfc, s the spinor index (nspinor = 2 under SOC) and
V_scf = V_loc + V_H[ρ] + V_xc[ρ + ρ_core] from the SCF density.  It is
diagonalized completely,

    H_k c_nk = ε_nk c_nk,   n = 1 … nspinor·ngk(k),

and ``min_k nspinor·ngk(k)`` bands are written on the source's k-set,
symmetry and G-lists (``file_io.qp_wfn.write_complete_wfn_h5``): a drop-in
WFN whose band sum is complete.

Each process takes whole k-points (k ≡ rank mod P) and solves them with a
local eigh; nothing is distributed inside one k.  Peak device bytes per k
are ``psp.operator_checks.dense_h_bytes`` = 5·N²·16 with N = nspinor·ngk,
checked against the device budget before any heavy work (one warning
line when over), so this is a small-cell route.  The operator is ``psp.dft_operators``' (the Davidson
route's), applied to the unit basis; it is not assembled a second time.

Usage (one rank per GPU):
    lx run ... -- python3 -u -m psp.run_dense_h --save QE.save \\
        --wfn WFN.h5 -o WFN_complete.h5 --sys-dim 3
"""
from __future__ import annotations

from runtime import debug_print, initialize_communicator_stack, read_verbose_switches

import argparse
import functools
import math
import os
import time

from common.log import get_logger

log = get_logger(__name__)

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "np", "jax", "jnp", "shard_map", "P", "distrib_la",
    "gather_to_host", "process_count", "process_rank", "psum_replicate",
    "single_device_mesh", "device_budget_bytes", "resolve_device_budget_gb",
    "CrystalData", "write_complete_wfn_h5", "dense_matrix_k",
    "dense_matrix_k_sharded", "setup_H_k_from_kvec", "reorder_to_qe",
    "dense_h_bytes", "validate_dense_h_inputs", "load_pseudopotentials",
    "build_dft_potentials", "WfnLoader",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    np = jax = jnp = shard_map = P = distrib_la = _LAZY
    gather_to_host = process_count = process_rank = psum_replicate = _LAZY
    single_device_mesh = device_budget_bytes = resolve_device_budget_gb = _LAZY
    CrystalData = write_complete_wfn_h5 = dense_matrix_k = _LAZY
    dense_matrix_k_sharded = setup_H_k_from_kvec = reorder_to_qe = _LAZY
    dense_h_bytes = validate_dense_h_inputs = load_pseudopotentials = _LAZY
    build_dft_potentials = WfnLoader = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    import distrib_la
    from common.collectives import (gather_to_host, process_count, process_rank,
                                    psum_replicate, single_device_mesh)
    from common.gpu_utils import device_budget_bytes, resolve_device_budget_gb
    from file_io import CrystalData
    from file_io.qp_wfn import write_complete_wfn_h5
    from psp.dft_operators import (dense_matrix_k, dense_matrix_k_sharded,
                                   setup_H_k_from_kvec)
    from psp.gvec_utils import reorder_to_qe
    from psp.operator_checks import dense_h_bytes, validate_dense_h_inputs
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import build_dft_potentials
    from wfn_loader import WfnLoader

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


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def padded_ngkmax_for_mesh(ngkmax: int, nspinor: int, mesh) -> int:
    """Smallest ``ngk >= ngkmax`` making ``nspinor * ngk`` divisible by ``mesh`` axes."""
    if mesh is None or int(mesh.size) <= 1:
        return int(ngkmax)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    div = math.lcm(px, py)
    step = div // math.gcd(int(nspinor), div)
    return int(((int(ngkmax) + step - 1) // step) * step)


def resolve_dense_h_eigh(
    mesh,
    ngkmax: int,
    nspinor: int,
    *,
    eigh_backend: str = "auto",
    budget_bytes: float | None = None,
    nk: int = 1,
) -> tuple[distrib_la.Plan, bool, int]:
    """Choose between k-parallel local ``eigh`` and whole-mesh distributed ``eigh``.

    Returns ``(eigh_plan, distributed, ngkmax_eff)``.
    - ``eigh_backend='off'`` or ``mesh.size <= 1`` always uses k-parallel local
      ``eigh`` on ``single_device_mesh()``.
    - Explicit non-``auto`` backends (``'distributed'``, ``'cusolvermp'``,
      ``'scalapack'``, ``'elpa'``, ``'native'``) resolve on ``mesh`` with
      ``ngkmax`` padded so ``nspinor * ngkmax_eff`` is divisible by both mesh
      axes and run each k collectively across ``mesh``.
    - ``eigh_backend='auto'`` engages whole-mesh distributed ``eigh`` when a
      single k overflows ``budget_bytes`` or ``nk == 1`` and a distributed FFI
      backend is available on ``mesh``; otherwise it keeps k-parallel local
      ``eigh`` (zero inter-rank overhead when k-points saturate the ranks and
      fit on one device).
    """
    _load_deps()
    choice = str(eigh_backend or "auto").strip().lower()
    if mesh is None or int(mesh.size) <= 1 or choice == "off":
        return (
            distrib_la.plan("eigh", single_device_mesh(), backend="off"),
            False,
            int(ngkmax),
        )

    ngk_pad = padded_ngkmax_for_mesh(ngkmax, nspinor, mesh)
    n_pad = int(nspinor) * ngk_pad

    if choice != "auto":
        plan = distrib_la.plan("eigh", mesh, backend=choice, n=n_pad)
        return plan, True, ngk_pad

    need = dense_h_bytes(int(nspinor) * int(ngkmax))
    over_budget = budget_bytes is not None and need > float(budget_bytes)
    if over_budget or int(nk) <= 1:
        resolved, refusal = distrib_la.resolve_eigh_capacity(mesh, n=n_pad)
        if refusal is None and resolved != distrib_la.NATIVE:
            room = None if budget_bytes is None else max(int(budget_bytes), 0)
            plan = distrib_la.plan(
                "eigh", mesh, backend="auto", n=n_pad, budget_bytes=room,
            )
            return plan, True, ngk_pad
        if over_budget:
            log.warning(
                f"dense H_k (N={int(nspinor) * int(ngkmax)}) exceeds single-device "
                f"budget ({need / 1e9:.2f} GB > {float(budget_bytes) / 1e9:.2f} GB), "
                f"but no distributed eigh backend is available on this mesh "
                f"({refusal or 'native-only'}); falling back to local eigh."
            )

    return (
        distrib_la.plan("eigh", single_device_mesh(), backend="off"),
        False,
        int(ngkmax),
    )


@functools.lru_cache(maxsize=16)
def _sharded_hermitian_skew_kernel(mesh):
    _load_deps()
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    if px != py:
        return None
    perm = [(ix * py + iy, iy * py + ix) for ix in range(px) for iy in range(py)]

    def _skew(H_tile, h_pad):
        H_T = jax.lax.ppermute(H_tile, ("x", "y"), perm).T.conj()
        loc = jnp.max(jnp.abs(H_tile - H_T))
        return jax.lax.pmax(loc, ("x", "y")) / h_pad

    return jax.jit(shard_map(
        _skew,
        mesh=mesh,
        in_specs=(P("x", "y"), P()),
        out_specs=P(),
        check_vma=False,
    ))


def _sharded_hermitian_skew(H_sharded, h_pad, mesh) -> float:
    _load_deps()
    kernel = _sharded_hermitian_skew_kernel(mesh)
    if kernel is not None:
        return float(gather_to_host(kernel(H_sharded, h_pad)))
    return float(gather_to_host(
        jnp.max(jnp.abs(H_sharded - jnp.conj(H_sharded.T))) / h_pad
    ))


@functools.lru_cache(maxsize=16)
def _sharded_pad_leak_kernel(mesh, nG: int, ngkmax: int, nbands: int):
    _load_deps()
    def _leak(V_tile):
        r_len = int(V_tile.shape[0])
        c_len = int(V_tile.shape[1])
        r0 = jax.lax.axis_index("x") * r_len
        c0 = jax.lax.axis_index("y") * c_len
        r_ids = r0 + jnp.arange(r_len, dtype=jnp.int32)
        c_ids = c0 + jnp.arange(c_len, dtype=jnp.int32)
        g_idx = r_ids % int(ngkmax)
        mask = (g_idx >= int(nG))[:, None] & (c_ids < int(nbands))[None, :]
        loc = jnp.max(jnp.where(mask, jnp.abs(V_tile), 0.0))
        return jax.lax.pmax(loc, ("x", "y"))

    return jax.jit(shard_map(
        _leak,
        mesh=mesh,
        in_specs=P("x", "y"),
        out_specs=P(),
        check_vma=False,
    ))


def solve_k(H_k, gvecs_file, nspinor, eigh, nbands, *, mesh=None, distributed: bool = False):
    """ε and c for one k: the dense H on its (padded) sphere, one full eigh, source G order."""
    _load_deps()
    if H_k.nG != gvecs_file.shape[0]:
        raise ValueError(
            f"the ecutwfc sphere holds {H_k.nG} G but the source WFN holds "
            f"{gvecs_file.shape[0]}; the .save and the WFN are not one "
            f"calculation.")
    ngkmax = int(H_k.mask.shape[0])
    if distributed:
        if mesh is None:
            mesh = eigh.mesh
        H, h_pad = dense_matrix_k_sharded(
            H_k.T_diag, H_k.V_scf, H_k.Gx, H_k.Gy, H_k.Gz,
            H_k.vnl_Z, H_k.vnl_E, H_k.mask, nspinor=nspinor, mesh=mesh,
        )
        skew = _sharded_hermitian_skew(H, h_pad, mesh)
        tol = distrib_la.roundoff_tol(H.shape[-1], dtype=H.dtype)
        if not skew <= tol:
            raise RuntimeError(
                f"dense H_k is not Hermitian: max|H - H^H|/||H|| = {skew:.2e} "
                f"> {tol:.1e}.")
        try:
            energies, vectors = eigh(H)            # eigenvectors as columns (sharded)
        except NotImplementedError:
            e_b, v_b = eigh.batched(H[None])
            energies, vectors = e_b[0], v_b[0]
        sh = getattr(vectors, "sharding", None)
        if (isinstance(sh, jax.sharding.NamedSharding)
                and sh.mesh == mesh
                and tuple(sh.spec) == ("x", "y")):
            leak = float(gather_to_host(
                _sharded_pad_leak_kernel(mesh, int(H_k.nG), ngkmax, int(nbands))(vectors)
            ))
        else:
            v_slice = vectors[:, :nbands]
            pad_mask = jnp.tile(jnp.arange(ngkmax) >= int(H_k.nG), int(nspinor))
            leak = float(gather_to_host(
                jnp.max(jnp.where(pad_mask[:, None], jnp.abs(v_slice), 0.0))
            ))
        if not leak <= 1e-10:
            raise RuntimeError(
                f"dense H_k: a physical eigenvector has weight {leak:.1e} on the "
                f"padded G block; the pad did not separate from the spectrum.")
        e_host = np.asarray(gather_to_host(energies[:nbands]), dtype=np.float64)
        v_host = np.asarray(gather_to_host(vectors[:, :nbands]), dtype=np.complex128)
        psi = v_host.T.reshape(nbands, nspinor, ngkmax)
        return (e_host, reorder_to_qe(psi, H_k, gvecs_file),
                nspinor * H_k.nG, skew)

    H, h_pad = dense_matrix_k(H_k.T_diag, H_k.V_scf, H_k.Gx, H_k.Gy, H_k.Gz,
                              H_k.vnl_Z, H_k.vnl_E, H_k.mask, nspinor=nspinor)
    # A Hermitian operator: max|H − H†| relative to max|H| above the
    # round-off bound of its side refuses (distrib_la.roundoff_tol).
    skew = float(jnp.max(jnp.abs(H - jnp.conj(H.T))) / h_pad)
    tol = distrib_la.roundoff_tol(H.shape[-1], dtype=H.dtype)
    if not skew <= tol:
        raise RuntimeError(
            f"dense H_k is not Hermitian: max|H - H^H|/||H|| = {skew:.2e} "
            f"> {tol:.1e}.")
    energies, vectors = eigh(H)                    # eigenvectors as columns
    psi = np.asarray(vectors[:, :nbands].T).reshape(nbands, nspinor, ngkmax)
    leak = float(np.max(np.abs(psi[:, :, H_k.nG:]), initial=0.0))
    if not leak <= 1e-10:
        raise RuntimeError(
            f"dense H_k: a physical eigenvector has weight {leak:.1e} on the "
            f"padded G block; the pad did not separate from the spectrum.")
    return (np.asarray(energies[:nbands]), reorder_to_qe(psi, H_k, gvecs_file),
            nspinor * H_k.nG, skew)


def run_dense_h(save_dir, wfn_path, output_path, *, sys_dim, pseudo_dir=None,
                nbands=None, nc_gga_branch=None, eigh_backend: str = "auto"):
    _ensure_runtime()
    rank, nproc = process_rank(), process_count()
    verbose = rank == 0
    mesh = RUNTIME.mesh
    crystal = CrystalData.from_qe_save(save_dir)
    pseudo_dir = pseudo_dir or save_dir
    pseudos = load_pseudopotentials(pseudo_dir)

    with WfnLoader(wfn_path, mesh=mesh) as wfn:
        crystal.validate_against_wfn(wfn)
        nk = int(wfn.nkpts)
        kpoints = np.asarray(wfn.kpoints, dtype=np.float64)
        ngk = np.asarray(wfn.ngk_valid(k="ibz"), dtype=np.int64)
        gvecs = np.asarray(wfn.gvecs(k="ibz"))
        n_basis = int(crystal.nspinor) * ngk
        nb = int(n_basis.min()) if nbands is None else int(nbands)
        budget_bytes = device_budget_bytes()
        validate_dense_h_inputs(
            crystal, pseudos, sys_dim=sys_dim, pseudo_dir=pseudo_dir,
            charge_density_fields=crystal.charge_density_fields(),
            n_basis_max=int(crystal.nspinor) * int(ngk.max()),
            budget_bytes=budget_bytes, nc_gga_branch=nc_gga_branch)
        if not 0 < nb <= int(n_basis.min()):
            raise ValueError(
                f"nbands={nb}: the complete basis of the smallest sphere is "
                f"{int(n_basis.min())} states (nspinor·min_k ngk).")

        eigh, distributed, ngkmax = resolve_dense_h_eigh(
            mesh, int(ngk.max()), int(crystal.nspinor),
            eigh_backend=eigh_backend, budget_bytes=budget_bytes, nk=nk,
        )
        mode_desc = (f"distributed ({eigh.backend}, N_pad={int(crystal.nspinor) * ngkmax})"
                     if distributed else f"k-parallel local ({eigh.backend})")
        log.info(f"dense H: nk={nk}, nspinor={crystal.nspinor}, N = "
                 f"nspinor·ngk in [{int(n_basis.min())}, {int(n_basis.max())}], "
                 f"writing {nb} bands, {nproc} rank(s), eigh={mode_desc}")

        rho_val = jnp.asarray(crystal.load_charge_density()[0], jnp.float64)
        mag = crystal.load_magnetization() if crystal.domag else None
        V_scf, V_loc, vnl_setup = build_dft_potentials(
            crystal, pseudos, rho_val, magnetization=mag,
            truncation_2d=crystal.assume_isolated == "2D", verbose=verbose)

        energies = np.zeros((nk, nb))
        coefficients = {}
        if distributed:
            # Whole-mesh collective solve per k: all ranks build their P('x','y')
            # tile of H_k and diagonalize via distrib_la; rank 0 retains the
            # compact (nb, nspinor, ngk[ik]) coefficients for write_complete_wfn_h5.
            for ik in range(nk):
                t0 = time.perf_counter()
                H_k = setup_H_k_from_kvec(
                    kpoints[ik], V_scf, vnl_setup, crystal, None,
                    V_loc_r=V_loc, ngkmax=ngkmax)
                e_k, c_k, n, skew = solve_k(
                    H_k, gvecs[ik, :ngk[ik]], int(crystal.nspinor), eigh, nb,
                    mesh=mesh, distributed=True)
                if rank == 0:
                    energies[ik], coefficients[ik] = e_k, c_k
                    stats = jax.local_devices()[0].memory_stats() or {}
                    log.info(f"  [dist] k={ik}: N={n} (padded "
                             f"{int(crystal.nspinor) * ngkmax}), "
                             f"{time.perf_counter() - t0:.2f} s, peak "
                             f"{stats.get('peak_bytes_in_use', 0) / 1e9:.3f} GB, "
                             f"skew {skew:.1e}, e0={energies[ik, 0]:.8f} Ry")
        else:
            # Round r: rank p solves k = r·P + p.  Every rank sets up every k of
            # the round in the same order (the sphere selection has k-dependent
            # shapes before padding: cross-rank compile agreement) and keeps its
            # own; a rank past nk solves the round's last k and discards it.
            for first in range(0, nk, nproc):
                t0 = time.perf_counter()
                ik = first + rank
                for jk in range(first, min(first + nproc, nk)):
                    H_jk = setup_H_k_from_kvec(
                        kpoints[jk], V_scf, vnl_setup, crystal, None,
                        V_loc_r=V_loc, ngkmax=ngkmax)
                    if jk == min(ik, nk - 1):
                        H_k, k_run = H_jk, jk
                e_k, c_k, n, skew = solve_k(
                    H_k, gvecs[k_run, :ngk[k_run]], int(crystal.nspinor), eigh, nb)
                if ik >= nk:
                    continue
                energies[ik], coefficients[ik] = e_k, c_k
                stats = jax.local_devices()[0].memory_stats() or {}
                log.info(f"  [rank {rank}] k={ik}: N={n} (padded "
                         f"{int(crystal.nspinor) * ngkmax}), "
                         f"{time.perf_counter() - t0:.2f} s, peak "
                         f"{stats.get('peak_bytes_in_use', 0) / 1e9:.3f} GB, "
                         f"skew {skew:.1e}, e0={energies[ik, 0]:.8f} Ry")
        energies = psum_replicate(energies, mesh)
        write_complete_wfn_h5(
            output_path, wfn, energies, coefficients, mesh=mesh,
            stamps={"dense_h_source_wfn": os.path.abspath(wfn_path),
                    "dense_h_qe_save": os.path.abspath(save_dir)})
    log.info(f"wrote {output_path}: {nk} k x {nb} bands")
    return energies


def main(argv=None):
    raw_argv = None if argv is None else list(argv)
    read_verbose_switches(raw_argv)
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Dense H_k on the full G-sphere, complete eigh -> WFN.h5")
    parser.add_argument("--save", required=True, help="QE .save directory")
    parser.add_argument("--wfn", required=True,
                        help="source WFN.h5: k-set, symmetry and G-lists")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--sys-dim", type=int, required=True, choices=(0, 2, 3))
    parser.add_argument("--pseudo-dir", default=None)
    parser.add_argument("--nbands", type=int, default=None,
                        help="bands to write (default: the complete basis)")
    parser.add_argument("--memory-per-device-gb", type=float, default=None)
    parser.add_argument("--nc-gga-branch", choices=("general", "fixed_axis"),
                        default=None,
                        help="QE's noncollinear GGA branch (magnetic runs; "
                             "the .save does not record it)")
    parser.add_argument("--eigh-backend",
                        choices=("auto", "off", "distributed", "cusolvermp",
                                 "elpa", "scalapack", "one_device"),
                        default="auto",
                        help="eigh backend policy ('auto' engages distributed "
                             "eigh when over budget or nk=1 and available; "
                             "'off' forces k-parallel local eigh)")
    args = parser.parse_args(raw_argv)
    _ensure_runtime()
    resolve_device_budget_gb(args.memory_per_device_gb or 0.0)
    run_dense_h(args.save, args.wfn, args.output, sys_dim=args.sys_dim,
                pseudo_dir=args.pseudo_dir, nbands=args.nbands,
                nc_gga_branch=args.nc_gga_branch,
                eigh_backend=args.eigh_backend)


if __name__ == "__main__":
    raise SystemExit(main())
