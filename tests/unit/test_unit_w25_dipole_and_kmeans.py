"""Wave 25A unit tests (P=4 CPU):
- Task 1: Bra-fused diagonal-in-G ``2(k+G)`` momentum (``diag_g``) + ``donate_psi``
  in ``common.mtxel_sweep``.
- Task 2: Chunked ``V_NL`` projector assembly & contraction (``R_chunk = 512``)
  in ``psp.vnl_ops`` and ``common.mtxel_sweep``.
- Task 3: Default ``parallel_transport`` band cap on large sum-band decks
  in ``psp.get_dipole_mtxels``.
- Task 4: End-to-end rectangular ``dipole.h5`` (``--dipole-band-rows N``) across
  producer (``mtxel_sweep``, ``file_io.dipole``, ``get_dipole_mtxels``), readers
  (``file_io.restart_bundle``, ``common.chi_from_dipole``), GW head
  (``gw.qsgw_head`` including device-only parent unfold), and BSE
  (``bse.bse_qp_rotation``, ``bse.absorption_common``).
- Task 5: ``_strip_scatter_1q_program`` ``lax.cond`` donation aliasing and
  ``px``-scaled ``strip_bytes`` cap in ``file_io.restart_bundle``.
- Task 6: Auto ``kpp`` centroid cap (``n_c > 8192``) in ``centroid.kmeans_isdf``.
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Shared synthetic fixtures
# ---------------------------------------------------------------------------

def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _make_vnl_setup(*, nspinor: int = 1, soc: bool = False, n_atoms: int = 3, seed: int = 2501):
    """Multi-atom l=0,1,2 VNLSetup (total_R = 18 * n_atoms = 54 for n_atoms=3)."""
    from psp import vnl_ops

    rng = np.random.default_rng(seed)
    q_max, n_q = 12.0, 1201
    dq = q_max / (n_q - 1)
    q = np.linspace(0.0, q_max, n_q)
    B = np.array([[0.95, 0.12, -0.05], [0.08, 1.05, 0.04], [-0.03, 0.06, 0.90]])
    vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(B)))
    taus = rng.uniform(0.05, 0.95, (n_atoms, 3))
    channels, Gr, Gpr, Gppr, rbi, rl, rm, rtau, blocks = [], [], [], [], [], [], [], [], []

    def _add(l_v, alphas, Ef):
        bs = sum(g.shape[0] for g in Gr)
        Gr.append(np.stack([np.exp(-a * q * q) for a in alphas]))
        Gpr.append(np.stack([-2.0 * a * q * np.exp(-a * q * q) for a in alphas]))
        Gppr.append(np.stack([(4.0 * a * a * q * q - 2.0 * a) * np.exp(-a * q * q) for a in alphas]))
        ms = 2 * l_v + 1
        Rch = len(alphas) * ms
        channels.append(vnl_ops.ChannelMeta(
            l=l_v, nbeta=len(alphas), msize=ms, R=Rch, tau=taus.copy(),
            E=np.asarray(Ef, np.complex128), beta_table_start=bs, natoms=n_atoms,
        ))
        for ia in range(n_atoms):
            rs = len(rbi)
            for ib in range(len(alphas)):
                for m in range(ms):
                    rbi.append(bs + ib)
                    rl.append(l_v)
                    rm.append(m)
                    rtau.append(taus[ia])
            blocks.append((rs, rs + Rch, len(channels) - 1))

    # l = 0 (2 betas -> R=2)
    E0 = np.zeros((2, 2, 2, 2), np.complex128)
    if nspinor == 1:
        E0[0, 0] = E0[1, 1] = np.array([[1.3, 0.25], [0.25, -0.8]])
    else:
        M = _cgrand(rng, 4, 4)
        M = 0.5 * (M + M.conj().T)
        for s1 in range(2):
            for s2 in range(2):
                E0[s1, s2] = M[2 * s1:2 * s1 + 2, 2 * s2:2 * s2 + 2]
    _add(0, [0.18, 0.35], E0)

    # l = 1 (2 betas -> R=6)
    E1 = np.zeros((2, 2, 6, 6), np.complex128)
    if nspinor == 1:
        Db = np.array([[0.9, 0.3], [0.3, -0.5]])
        for ib in range(2):
            for jb in range(2):
                for m in range(3):
                    E1[0, 0, ib * 3 + m, jb * 3 + m] = E1[1, 1, ib * 3 + m, jb * 3 + m] = Db[ib, jb]
    else:
        for ib in range(2):
            M = _cgrand(rng, 6, 6)
            M = 0.5 * (M + M.conj().T)
            for s1 in range(2):
                for s2 in range(2):
                    E1[s1, s2, ib * 3:(ib + 1) * 3, ib * 3:(ib + 1) * 3] = M[3 * s1:3 * s1 + 3, 3 * s2:3 * s2 + 3]
    _add(1, [0.22, 0.42], E1)

    # l = 2 (2 betas -> R=10)
    E2 = np.zeros((2, 2, 10, 10), np.complex128)
    if nspinor == 1:
        for ib, d_ in enumerate([0.7, -0.4]):
            for m in range(5):
                E2[0, 0, ib * 5 + m, ib * 5 + m] = E2[1, 1, ib * 5 + m, ib * 5 + m] = d_
    else:
        M = _cgrand(rng, 20, 20)
        M = 0.5 * (M + M.conj().T)
        for s1 in range(2):
            for s2 in range(2):
                E2[s1, s2] = M[10 * s1:10 * (s1 + 1), 10 * s2:10 * (s2 + 1)]
    _add(2, [0.28, 0.50], E2)

    setup = vnl_ops.VNLSetup(
        channels=channels, dq=dq, n_q=n_q, q_max=q_max,
        G_table=jnp.asarray(np.vstack(Gr)), Gp_table=jnp.asarray(np.vstack(Gpr)),
        Gpp_table=jnp.asarray(np.vstack(Gppr)),
        prefactor=float(4.0 * np.pi / np.sqrt(vol)), B=B, cell_volume=vol,
        total_R=sum(c.R * c.natoms for c in channels),
        nspinor=nspinor, soc=soc, E_super=None, E_compact=None, l_max=2,
        row_beta_idx=jnp.asarray(rbi, jnp.int32), row_l=jnp.asarray(rl, jnp.int32),
        row_m=jnp.asarray(rm, jnp.int32), row_tau=jnp.asarray(rtau),
        coupled_row_blocks=tuple(blocks),
    )
    setup.E_compact = vnl_ops.compact_vnl_coupling(setup)
    return setup


def _make_sweep_inputs(mesh, *, nk: int = 2, nb: int = 11, ns: int = 1, ng: int = 29, seed: int = 2502):
    from common.collectives import device_put_process_local
    from common.mtxel_sweep import SweepGeometry

    rng = np.random.default_rng(seed)
    gvecs = rng.integers(-2, 3, size=(nk, ng, 3)).astype(np.int32)
    gmask = np.ones((nk, ng), dtype=np.float64)
    gmask[0, -4:] = 0.0
    gmask[1, -2:] = 0.0
    kvecs = rng.uniform(-0.4, 0.4, size=(nk, 3)).astype(np.float64)
    bvec = np.array([[0.95, 0.12, -0.05], [0.08, 1.05, 0.04], [-0.03, 0.06, 0.90]], dtype=np.float64)
    blat = 1.0
    psi_np = _cgrand(rng, nk, nb, ns, ng) * gmask[:, None, None, :]
    # Band-sharded on ('x','y') matching WfnLoader.load(sharding=band_sphere_spec())
    P_sz = int(mesh.size)
    nb_pad = (-(-nb // P_sz)) * P_sz
    psi_pad = np.pad(psi_np, ((0, 0), (0, nb_pad - nb), (0, 0), (0, 0)))
    psi_sh = device_put_process_local(psi_pad, NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    geom = SweepGeometry(
        mesh=mesh, fft_grid=(8, 8, 8), ngkmax=ng, nb=nb, ns=ns, nk=nk,
        cell_volume=float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec))),
    )
    return psi_sh, psi_np, geom, gvecs, gmask, kvecs, bvec, blat


def _write_dipole_h5(path, v: np.ndarray, energies: np.ndarray, *, nb_rows: int | None = None):
    from file_io.commit_state import set_commit_state
    from file_io.dipole import DIPOLE_BAND_ROWS_ATTR, DIPOLE_FORMAT_ATTR, DIPOLE_FORMAT_VERSION

    _, nk, nb_r_full, nb = v.shape
    nr = nb_r_full if nb_rows is None else int(nb_rows)
    with h5py.File(path, "w") as f:
        f.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        f.attrs["band_min"] = 0
        f.attrs["band_max"] = int(nb)
        f.attrs["nbands"] = int(nb)
        f.attrs["nk"] = int(nk)
        f.attrs["basis"] = "dft"
        f.attrs["prov_wfn_sha256"] = "fixture_w25"
        f.attrs["prov_skip_vnl"] = False
        f.attrs["prov_vnl_mode"] = "analytic"
        f.attrs[DIPOLE_BAND_ROWS_ATTR] = int(nr)
        f["dipole_cart"] = np.ascontiguousarray(v[:, :, :nr, :])
        f["band_energies"] = np.ascontiguousarray(energies)
        set_commit_state(f, True)


def _make_face_wfns(mesh, psi_kn_mu: np.ndarray, e: np.ndarray, f: np.ndarray):
    """Build a minimal ``layout='face'`` bundle from ``psi (nk, ns, mu, nb)``."""
    from common.collectives import device_put_process_local

    nk, ns, mu, nb = psi_kn_mu.shape
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    assert mu % px == 0 and mu % py == 0 and nb % px == 0 and nb % py == 0
    psi_mun = device_put_process_local(
        np.ascontiguousarray(psi_kn_mu),
        NamedSharding(mesh, P(None, None, "x", "y")),
    )
    psi_nmu = device_put_process_local(
        np.ascontiguousarray(np.transpose(psi_kn_mu, (0, 3, 1, 2))),
        NamedSharding(mesh, P(None, "x", None, "y")),
    )
    return SimpleNamespace(
        layout="face",
        psi_mun=psi_mun,
        psi_nmu=psi_nmu,
        enk=e,
        occ=f,
        green_parent=None,
        slices=None,
    )


# ---------------------------------------------------------------------------
# Task 1: Bra-fused diagonal-in-G 2(k+G) momentum + donate_psi
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ns", [1, 2])
def test_task1_diag_g_dipole_matches_apply_g_and_donate_psi(mesh_2x2, ns):
    from common.collectives import gather_to_host
    from common.mtxel_sweep import (
        Operator,
        _step_bytes,
        blocks_to_host,
        dipole_operator,
        kinetic_operator,
        sum_operators,
        sweep_matrix_elements,
    )
    from psp.dft_operators import apply_kinetic_velocity_to_ket

    nb_log = 11
    psi_sh, psi_np, geom, gvecs, gmask, kvecs, bvec, blat = _make_sweep_inputs(
        mesh_2x2, nk=2, nb=nb_log, ns=ns, ng=29, seed=2510 + ns,
    )
    B = bvec * blat

    # 1. Production dipole_operator (uses diag_g) vs reference apply_g path
    op_diag = dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=None)
    assert op_diag.diag_g is not None and op_diag.apply_g is None

    def _apply_vel_ref(psi, gvec, gmask_s, kvec):
        v = apply_kinetic_velocity_to_ket(
            psi, gvec, kvec, jnp.asarray(B, dtype=jnp.float64),
        )
        return jnp.moveaxis(v, 0, -1) * gmask_s[None, None, :, None]

    op_apply_ref = Operator(ncomp=3, apply_g=_apply_vel_ref)

    out_diag = sweep_matrix_elements(
        psi_sh, geom=geom, operator=op_diag,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
    )
    out_ref = sweep_matrix_elements(
        psi_sh, geom=geom, operator=op_apply_ref,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
    )
    H_diag = blocks_to_host(out_diag, nb=nb_log)
    H_ref = blocks_to_host(out_ref, nb=nb_log)
    np.testing.assert_allclose(H_diag, H_ref, rtol=1e-13, atol=1e-13)

    # Also verify against direct NumPy ground truth <m|2(k+G)_a|n>
    for ik in range(geom.nk):
        v_g = 2.0 * ((gvecs[ik].astype(np.float64) + kvecs[ik][None, :]) @ B) * gmask[ik, :, None]
        truth = np.einsum("msg,ga,nsg->amn", psi_np[ik].conj(), v_g, psi_np[ik])
        np.testing.assert_allclose(H_diag[ik], truth, rtol=1e-13, atol=1e-13)

    # 2. _step_bytes: diag_g must NOT pay the 3-component ket_copies materialization!
    _, sb_diag = _step_bytes(geom, (op_diag,))
    _, sb_apply = _step_bytes(geom, (op_apply_ref,))
    assert sb_diag < sb_apply

    # 3. Complex scalar diag_g must NOT conjugate the diagonal operator weight!
    rng = np.random.default_rng(2519 + ns)
    w_complex = jnp.asarray(
        (rng.standard_normal((3,)) + 1j * rng.standard_normal((3,))),
        dtype=jnp.complex128,
    )
    op_cplx_diag = Operator(
        ncomp=0,
        diag_g=lambda g, m, k: jnp.sum((g.astype(jnp.float64) + k[None, :]) * w_complex[None, :], axis=-1) * m,
    )
    op_cplx_apply = Operator(
        ncomp=0,
        apply_g=lambda psi, g, m, k: psi * (
            jnp.sum((g.astype(jnp.float64) + k[None, :]) * w_complex[None, :], axis=-1) * m
        )[None, None, :],
    )
    Hc_diag = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom, operator=op_cplx_diag,
            gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
        ),
        nb=geom.nb,
    )
    Hc_apply = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom, operator=op_cplx_apply,
            gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
        ),
        nb=geom.nb,
    )
    np.testing.assert_allclose(Hc_diag, Hc_apply, rtol=1e-13, atol=1e-13)

    # 4. sum_operators combining diag_g + apply_g simultaneously
    op_kin = kinetic_operator(geom, bdot=B @ B.T)
    op_sum = sum_operators(op_cplx_diag, op_kin)
    assert op_sum.diag_g is not None and op_sum.apply_g is not None
    H_sum = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom, operator=op_sum,
            gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
        ),
        nb=geom.nb,
    )
    H_kin = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom, operator=op_kin,
            gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
        ),
        nb=geom.nb,
    )
    np.testing.assert_allclose(H_sum, Hc_diag + H_kin, rtol=1e-13, atol=1e-13)

    # 5. donate_psi=True gives exact match and emits jax.buffer_donor=true on arg0 (psi)
    from common import wfn_transforms
    before_keys = set(wfn_transforms._KERNEL_CACHE)
    psi_copy = jax.tree_util.tree_map(lambda x: x.copy(), psi_sh)
    out_don = sweep_matrix_elements(
        psi_copy, geom=geom, operator=op_diag,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs, donate_psi=True,
    )
    np.testing.assert_allclose(
        np.asarray(gather_to_host(out_don)),
        np.asarray(gather_to_host(out_diag)),
        rtol=0.0, atol=1e-14,
    )
    new_don_keys = [
        k for k in (set(wfn_transforms._KERNEL_CACHE) - before_keys)
        if k[0] == "sweep_matrix_elements" and k[-2] is True
    ]
    assert len(new_don_keys) == 1
    don_fn = wfn_transforms._KERNEL_CACHE[new_don_keys[0]]
    keep_key = (*new_don_keys[0][:-2], False, new_don_keys[0][-1])
    keep_fn = wfn_transforms._KERNEL_CACHE[keep_key]
    psi_probe = jax.tree_util.tree_map(lambda x: x.copy(), psi_sh)
    gvecs_j = jnp.asarray(gvecs, dtype=jnp.int32)
    gmask_j = jnp.asarray(gmask, dtype=jnp.float64)
    kvecs_j = jnp.asarray(kvecs, dtype=jnp.float64)
    op_c = tuple(jnp.asarray(c) for c in op_diag.consts)
    don_hlo = don_fn.lower(psi_probe, gvecs_j, gmask_j, kvecs_j, None, *op_c).as_text()
    keep_hlo = keep_fn.lower(psi_probe, gvecs_j, gmask_j, kvecs_j, None, *op_c).as_text()
    assert "jax.buffer_donor = true" in don_hlo
    assert "jax.buffer_donor = true" not in keep_hlo


# ---------------------------------------------------------------------------
# Task 2: Chunked V_NL projector assembly & contraction (R_chunk)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nspinor,soc", [(1, False), (2, True)])
def test_task2_vnl_chunked_projection_and_sweep_parity(mesh_2x2, monkeypatch, nspinor, soc):
    from common.mtxel_sweep import (
        blocks_to_host,
        dipole_operator,
        sweep_matrix_elements,
        vnl_operator,
    )
    from psp import vnl_ops

    setup = _make_vnl_setup(nspinor=nspinor, soc=soc, n_atoms=3, seed=2520 + nspinor)
    assert setup.total_R == 54
    rng = np.random.default_rng(2525 + nspinor)
    ng, nb = 31, 9
    gvecs = jnp.asarray(rng.integers(-2, 3, size=(ng, 3)), dtype=jnp.int32)
    gmask = jnp.ones((ng,), dtype=jnp.float64).at[-3:].set(0.0)
    kvec = jnp.asarray([0.13, -0.22, 0.07], dtype=jnp.float64)
    psi_g = jnp.asarray(_cgrand(rng, nb, nspinor, ng) * np.asarray(gmask)[None, None, :])

    # 1. Direct stacked Z_dZ projection parity across non-divisible, exact, and large chunks
    for include_phase_deriv in (False, True):
        kdata_ref = vnl_ops.build_vnl_kdata_traced(
            kvec, gvecs, setup, compute_dZ=True,
            include_phase_deriv=include_phase_deriv,
        )
        ref_stacked = np.asarray(vnl_ops.projector_coefficients_stacked(psi_g, kdata_ref.Z_dZ))
        for r_chunk in (5, 7, 18, 54, 128):
            got_stacked = np.asarray(vnl_ops.projector_coefficients_stacked_chunked(
                psi_g, kvec, gvecs, setup,
                include_phase_deriv=include_phase_deriv, r_chunk=r_chunk,
            ))
            assert got_stacked.shape == ref_stacked.shape
            np.testing.assert_allclose(got_stacked, ref_stacked, rtol=1e-13, atol=1e-13)

    # 2. Direct Z-only projection parity
    z_ref = vnl_ops.build_vnl_kdata_traced(kvec, gvecs, setup, compute_dZ=False).Z
    ref_z, _ = vnl_ops.projector_coefficients(psi_g, z_ref)
    ref_z = np.asarray(ref_z)
    for r_chunk in (5, 11, 54, 128):
        got_z = np.asarray(vnl_ops.projector_coefficients_chunked(
            psi_g, kvec, gvecs, setup, r_chunk=r_chunk,
        ))
        np.testing.assert_allclose(got_z, ref_z, rtol=1e-13, atol=1e-13)

    # 3. Full P=4 sweep parity for dipole_operator (p + i[r, V_NL]) and vnl_operator
    psi_sh, _, geom, gvecs_k, gmask_k, kvecs_k, bvec, blat = _make_sweep_inputs(
        mesh_2x2, nk=2, nb=11, ns=nspinor, ng=29, seed=2528 + nspinor,
    )
    monkeypatch.setattr(vnl_ops, "_VNL_PROJ_CHUNK", 512)
    H_dip_ref = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom,
            operator=dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=setup),
            gvecs=gvecs_k, gmask=gmask_k, box_index=None, kvecs=kvecs_k,
        ),
        nb=geom.nb,
    )
    H_vnl_ref = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom, operator=vnl_operator(geom, setup),
            gvecs=gvecs_k, gmask=gmask_k, box_index=None, kvecs=kvecs_k,
        ),
        nb=geom.nb,
    )

    monkeypatch.setattr(vnl_ops, "_VNL_PROJ_CHUNK", 5)
    H_dip_chk = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom,
            operator=dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=setup),
            gvecs=gvecs_k, gmask=gmask_k, box_index=None, kvecs=kvecs_k,
        ),
        nb=geom.nb,
    )
    H_vnl_chk = blocks_to_host(
        sweep_matrix_elements(
            psi_sh, geom=geom, operator=vnl_operator(geom, setup),
            gvecs=gvecs_k, gmask=gmask_k, box_index=None, kvecs=kvecs_k,
        ),
        nb=geom.nb,
    )
    np.testing.assert_allclose(H_dip_chk, H_dip_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(H_vnl_chk, H_vnl_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Task 3: Default parallel_transport band cap on large sum-band decks
# ---------------------------------------------------------------------------

def test_task3_default_parallel_transport_band_cap(monkeypatch):
    from tests._wave_fixtures import _lazy_import_driver

    gd = _lazy_import_driver("psp.get_dipole_mtxels")
    parser = argparse.ArgumentParser()

    # 8x8 MoS2 3x3x1 deck: 20,000 bands, protected window nelec+ncond = 1216
    wfn_big = SimpleNamespace(
        kgrid=(3, 3, 1), nbands=20_000, nelec=768, nspinor=1, ngkmax=260_000,
    )
    sym_big = SimpleNamespace(nk_tot=9, nk_red=5)

    # 1. Defaulted PT with cap_to_protected=True caps to protected=1216 -> pt_capped=True -> can_stream=True
    args = SimpleNamespace(
        parallel_transport_defaulted=True,
        parallel_transport_out="/tmp/parallel_transport.h5.partial",
        parallel_transport_velocity_only=False,
        parallel_transport_bands=0,
        dipole_band_rows=0,
    )
    nb_eff, head_nb = gd._parallel_transport_outer_bands(
        args, wfn_big, 20_000, parser,
        protected_nbands=1216, cap_to_protected=True,
    )
    assert head_nb == 20_000
    assert nb_eff == 20_000
    assert args.parallel_transport_sweep_bands == 1216
    assert args.parallel_transport_head_bands == 1216
    assert args.parallel_transport_sweep_bands < head_nb  # pt_capped == True
    assert gd.should_stream_dipole_k(
        5, 9, head_nb, 1, wfn_big.ngkmax, 16, 64.0 * (1 << 30), want_kinetic=False,
    )

    # 2. Explicit --parallel-transport-bands is ALWAYS honored even when cap_to_protected=True
    args_exp = SimpleNamespace(
        parallel_transport_defaulted=True,
        parallel_transport_out="/tmp/parallel_transport.h5.partial",
        parallel_transport_velocity_only=False,
        parallel_transport_bands=2048,
        dipole_band_rows=0,
    )
    gd._parallel_transport_outer_bands(
        args_exp, wfn_big, 20_000, parser,
        protected_nbands=1216, cap_to_protected=True,
    )
    assert args_exp.parallel_transport_sweep_bands == 2048

    # 3. Explicit --parallel-transport-out (parallel_transport_defaulted=False) stays uncapped
    args_user_out = SimpleNamespace(
        parallel_transport_defaulted=False,
        parallel_transport_out="/tmp/user_pt.h5",
        parallel_transport_velocity_only=False,
        parallel_transport_bands=0,
        dipole_band_rows=0,
    )
    gd._parallel_transport_outer_bands(
        args_user_out, wfn_big, 20_000, parser,
        protected_nbands=1216, cap_to_protected=True,
    )
    assert args_user_out.parallel_transport_sweep_bands == 20_000

    # 4. Small QSGW deck (na_sc on 3x3x3: nb=13, protected=8) keeps outer PT bands when cap_to_protected=False
    wfn_small = SimpleNamespace(
        kgrid=(3, 3, 3), nbands=20, nelec=5, nspinor=1, ngkmax=500,
    )
    args_small = SimpleNamespace(
        parallel_transport_defaulted=True,
        parallel_transport_out="/tmp/pt_small.h5.partial",
        parallel_transport_velocity_only=False,
        parallel_transport_bands=0,
        dipole_band_rows=0,
    )
    gd._parallel_transport_outer_bands(
        args_small, wfn_small, 13, parser,
        protected_nbands=8, cap_to_protected=False,
    )
    assert args_small.parallel_transport_sweep_bands == 17  # ceil(1.25 * 13)

    # 5. _should_cap_default_pt returns True for 8x8 MoS2 3x3x1 (16 GPUs, 64 GiB) & rectangular,
    #    and False for tiny na_sc
    mesh_16 = SimpleNamespace(size=16)
    monkeypatch.setattr(
        gd, "_dipole_wedge_spec",
        lambda w, s: ("ibz", object(), np.arange(s.nk_red, dtype=np.int32)),
    )
    from common import gpu_utils
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 64.0 * (1 << 30))
    assert gd._should_cap_default_pt(
        args, params={}, wfn=wfn_big, sym=sym_big,
        head_nbands=20_000, bispinor=False, mesh=mesh_16,
    ) is True
    sym_small = SimpleNamespace(nk_tot=8, nk_red=4)
    assert gd._should_cap_default_pt(
        args_small, params={}, wfn=wfn_small, sym=sym_small,
        head_nbands=13, bispinor=False, mesh=SimpleNamespace(size=4),
    ) is False
    args_rect_small = SimpleNamespace(**{**args_small.__dict__, "dipole_band_rows": 8})
    assert gd._should_cap_default_pt(
        args_rect_small, params={}, wfn=wfn_small, sym=sym_small,
        head_nbands=13, bispinor=False, mesh=SimpleNamespace(size=4),
    ) is True


# ---------------------------------------------------------------------------
# Task 4: End-to-end rectangular dipole.h5 (producer, readers, head, BSE)
# ---------------------------------------------------------------------------

def test_task4_rectangular_sweep_and_writer_parity(mesh_2x2, monkeypatch, tmp_path):
    from common.collectives import gather_to_host
    from common.mtxel_sweep import blocks_to_host, dipole_operator, sweep_matrix_elements
    from file_io.dipole import DIPOLE_BAND_ROWS_ATTR, DipoleSlabWriter, write_dipole
    from psp import vnl_ops

    setup = _make_vnl_setup(nspinor=1, soc=False, n_atoms=2, seed=2540)
    monkeypatch.setattr(vnl_ops, "_VNL_PROJ_CHUNK", 7)
    psi_sh, _, geom, gvecs, gmask, kvecs, bvec, blat = _make_sweep_inputs(
        mesh_2x2, nk=2, nb=11, ns=1, ng=29, seed=2541,
    )
    op = dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=setup)
    out_sq = sweep_matrix_elements(
        psi_sh, geom=geom, operator=op,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs,
    )
    H_sq = blocks_to_host(out_sq, nb=geom.nb)

    # Rectangular sweeps: non-divisible nb_rows=5, divisible nb_rows=6, full nb_rows=11
    for nb_rows in (5, 6, 11):
        out_rect = sweep_matrix_elements(
            psi_sh, geom=geom, operator=op,
            gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs, nb_rows=nb_rows,
        )
        px = int(mesh_2x2.shape["x"])
        py = int(mesh_2x2.shape["y"])
        nr_pad = (-(-nb_rows // px)) * px
        nc_pad = (-(-geom.nb // py)) * py
        assert out_rect.shape == (geom.nk, 3, nr_pad, nc_pad)
        raw = np.asarray(gather_to_host(out_rect))
        if nr_pad > nb_rows:
            np.testing.assert_array_equal(raw[:, :, nb_rows:, :], 0.0)
        if nc_pad > geom.nb:
            np.testing.assert_array_equal(raw[:, :, :, geom.nb:], 0.0)
        H_rect = blocks_to_host(out_rect, nb=geom.nb, nb_rows=nb_rows)
        assert H_rect.shape == (geom.nk, 3, nb_rows, geom.nb)
        np.testing.assert_allclose(H_rect, H_sq[:, :, :nb_rows, :], rtol=1e-13, atol=1e-13)

    # Write rectangular dipole.h5 via both write_dipole and DipoleSlabWriter
    out_rect5 = sweep_matrix_elements(
        psi_sh, geom=geom, operator=op,
        gvecs=gvecs, gmask=gmask, box_index=None, kvecs=kvecs, nb_rows=5,
    )
    energies = np.linspace(-3.0, 4.0, geom.nb)[None, :] + 0.05 * np.arange(geom.nk)[:, None]
    attrs = {"nbands": geom.nb, "nk": geom.nk, "basis": "dft", "prov_wfn_sha256": "w25_writer"}

    p_write = tmp_path / "dipole_write.h5"
    write_dipole(p_write, out_rect5, energies, mesh=mesh_2x2, attrs=attrs, nb_rows=5)
    p_stream = tmp_path / "dipole_stream.h5"
    with DipoleSlabWriter(p_stream, nk=geom.nk, nb=geom.nb, nb_rows=5, mesh=mesh_2x2) as w:
        w.write_k_slab(out_rect5[:1], k_offset=0, sync=True)
        w.write_k_slab(out_rect5[1:], k_offset=1, sync=True)
        w.finalize(energies, attrs=attrs)

    expected_written = np.moveaxis(H_sq[:, :, :5, :], 0, 1)  # (3, nk, 5, nb)
    for p in (p_write, p_stream):
        with h5py.File(p, "r") as f:
            assert f["dipole_cart"].shape == (3, geom.nk, 5, geom.nb)
            assert int(f.attrs[DIPOLE_BAND_ROWS_ATTR]) == 5
            np.testing.assert_allclose(f["dipole_cart"][:], expected_written, rtol=1e-13, atol=1e-13)


def test_task4_rectangular_readers_and_chi_from_dipole(mesh_2x2, tmp_path):
    from common import chi_from_dipole as cfd
    from common.collectives import gather_to_host
    from file_io.restart_bundle import (
        _q0_ncond_coverage,
        load_dipole_h5,
        read_dipole_cv_block,
        read_dipole_metadata,
        read_dipole_parent_window,
    )

    rng = np.random.default_rng(2545)
    nk, nb, nb_rows, nelec = 3, 13, 7, 5
    a = _cgrand(rng, 3, nk, nb, nb)
    v_sq = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    energies = np.stack([np.linspace(-4.0, 5.0, nb) + 0.04 * k for k in range(nk)])
    wfn_dummy = tmp_path / "WFN.h5"
    with h5py.File(wfn_dummy, "w"):
        pass
    p_sq = tmp_path / "dipole_sq.h5"
    p_rect = tmp_path / "dipole_rect.h5"
    _write_dipole_h5(p_sq, v_sq, energies)
    _write_dipole_h5(p_rect, v_sq, energies, nb_rows=nb_rows)

    # 1. read_dipole_metadata
    meta_r = read_dipole_metadata(p_rect)
    assert meta_r["stored_band_rows"] == nb_rows and meta_r["stored_bands"] == nb

    # 2. load_dipole_h5: direct read, Hermitian-transposed read, and refusal
    vr_dir, dr_dir, _ = load_dipole_h5(p_rect, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                                       band_rows=(0, 7), band_cols=(0, 13))
    vs_dir, ds_dir, _ = load_dipole_h5(p_sq, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                                       band_rows=(0, 7), band_cols=(0, 13))
    np.testing.assert_allclose(gather_to_host(vr_dir), gather_to_host(vs_dir), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(gather_to_host(dr_dir), gather_to_host(ds_dir))

    # Transposed read: rows=(7, 13) past nb_rows=7, cols=(2, 7) inside [0, 7)
    vr_tr, dr_tr, attrs_tr = load_dipole_h5(p_rect, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                                            band_rows=(7, 13), band_cols=(2, 7))
    vs_tr, ds_tr, _ = load_dipole_h5(p_sq, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                                     band_rows=(7, 13), band_cols=(2, 7))
    assert attrs_tr["stored_band_rows"] == nb_rows
    assert vr_tr.sharding.spec == P(None, None, "x", "y")
    np.testing.assert_allclose(gather_to_host(vr_tr), gather_to_host(vs_tr), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(gather_to_host(dr_tr), gather_to_host(ds_tr))

    # Uncovered block (rows=(8, 12), cols=(8, 12)) must refuse loudly
    with pytest.raises(ValueError, match="GATE dipole_band_window"):
        load_dipole_h5(p_rect, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                       band_rows=(8, 12), band_cols=(8, 12))

    # 3. read_dipole_cv_block parity + refusal when nb_rows < nelec
    cv_r, de_r = read_dipole_cv_block(p_rect, nelec=nelec, mesh=mesh_2x2, wfn_path=wfn_dummy)
    cv_s, de_s = read_dipole_cv_block(p_sq, nelec=nelec, mesh=mesh_2x2, wfn_path=wfn_dummy)
    np.testing.assert_allclose(gather_to_host(cv_r), gather_to_host(cv_s), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(gather_to_host(de_r), gather_to_host(de_s))
    with pytest.raises(ValueError, match="GATE dipole_band_window"):
        read_dipole_cv_block(p_rect, nelec=nb_rows + 1, mesh=mesh_2x2, wfn_path=wfn_dummy)

    # 4. read_dipole_parent_window (rectangular returns (3, n_parent, row_carrier, carrier))
    pw_r = read_dipole_parent_window(p_rect, [2, 0], 0, nb, nk_full=nk, mesh=mesh_2x2, carrier=14)
    pw_s = read_dipole_parent_window(p_sq, [2, 0], 0, nb, nk_full=nk, mesh=mesh_2x2, carrier=14)
    assert pw_r.shape == (3, 2, 8, 14)  # padded_axis(7, 2) == 8
    assert pw_s.shape == (3, 2, 14, 14)
    got_r = np.asarray(gather_to_host(pw_r))
    got_s = np.asarray(gather_to_host(pw_s))
    np.testing.assert_array_equal(got_r[:, :, :nb_rows, :nb], got_s[:, :, :nb_rows, :nb])
    np.testing.assert_array_equal(got_r[:, :, nb_rows:, :], 0.0)
    np.testing.assert_array_equal(got_r[:, :, :, nb:], 0.0)

    # 5. _q0_ncond_coverage
    with h5py.File(p_rect, "r+") as f:
        f.attrs["prov_nb_written"] = int(nb)
        f.attrs["prov_ncond"] = int(nb - nelec)
        f.attrs["prov_nband"] = int(nb)
    wfn_cov = SimpleNamespace(nbands=nb, nelec=nelec)
    with h5py.File(p_rect, "r") as f:
        ok, why = _q0_ncond_coverage(f, wfn=wfn_cov, ncond=nb - nelec, nband=nb)
        assert ok is True, why
        ok_bad, why_bad = _q0_ncond_coverage(
            f, wfn=SimpleNamespace(nbands=nb, nelec=nb_rows + 1),
            ncond=nb - (nb_rows + 1), nband=nb,
        )
        assert ok_bad is False and "rectangular rows" in why_bad

    # 6. chi_from_dipole.read_dipole_h5 (sharded + host) & compute_S_omega (sharded + unsharded)
    f_nk = np.zeros((nk, nb), dtype=np.float64)
    f_nk[:, :nelec] = 1.0
    omegas = jnp.asarray([0.15 + 0.2j, 0.0 + 0.5j, 1.1 + 0.05j], dtype=jnp.complex128)
    for use_mesh in (mesh_2x2, None):
        v_r_c, de_r_c = cfd.read_dipole_h5(p_rect, wfn_path=wfn_dummy, mesh=use_mesh)
        v_s_c, de_s_c = cfd.read_dipole_h5(p_sq, wfn_path=wfn_dummy, mesh=use_mesh)
        S_r = cfd.compute_S_omega(v_r_c, de_r_c, f_nk, cell_volume=100.0,
                                  nk_tot=nk, nspin=1, nspinor=1, omegas=omegas)
        S_s = cfd.compute_S_omega(v_s_c, de_s_c, f_nk, cell_volume=100.0,
                                  nk_tot=nk, nspin=1, nspinor=1, omegas=omegas)
        np.testing.assert_allclose(np.asarray(S_r), np.asarray(S_s), rtol=1e-13, atol=1e-13)


def test_task4_rectangular_head_s_wings_and_unfold_parity(mesh_2x2):
    from common.collectives import device_put_process_local, gather_to_host
    from gw import qsgw_head as QH
    from symmetry_maps import unfold_file_wedge_polar_matrix

    rng = np.random.default_rng(2548)
    nk, nb, nb_rows = 3, 13, 7
    carrier = QH.head_storage_extent(mesh_2x2, nb)  # 14 (divisible by 2)
    row_carrier = 8                                 # padded_axis(7, 2)
    mu = 8

    a = _cgrand(rng, 3, nk, nb, nb)
    v_sq_log = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    v_sq_pad = np.pad(v_sq_log, ((0, 0), (0, 0), (0, carrier - nb), (0, carrier - nb)))
    v_rect_pad = np.pad(
        v_sq_log[:, :, :nb_rows, :],
        ((0, 0), (0, 0), (0, row_carrier - nb_rows), (0, carrier - nb)),
    )
    v_sh = NamedSharding(mesh_2x2, P(None, None, "x", "y"))
    v_sq_d = device_put_process_local(v_sq_pad, v_sh)
    v_rect_d = device_put_process_local(v_rect_pad, v_sh)

    e = np.pad(
        np.sort(rng.uniform(-2.0, 3.0, (nk, nb)), axis=1) + (np.arange(nb) >= 5)[None, :] * 0.8,
        ((0, 0), (0, carrier - nb)),
    )
    psi_np = np.pad(_cgrand(rng, nk, 2, mu, nb), ((0, 0), (0, 0), (0, 0), (0, carrier - nb)))
    omegas = np.array([0.0 + 0.15j, 0.4 + 0.05j, 1.2 + 0.25j], dtype=np.complex128)

    # (a) Insulator: n_occ_hi = 5 <= nb_rows = 7
    f_ins = np.zeros((nk, carrier), dtype=np.float64)
    f_ins[:, :5] = 1.0
    wfns_ins = _make_face_wfns(mesh_2x2, psi_np, e, f_ins)
    S_sq = QH.head_s_tensor_sharded(
        v_sq_d, e, f_ins, omegas, mesh=mesh_2x2, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02,
    )
    S_rc = QH.head_s_tensor_sharded(
        v_rect_d, e, f_ins, omegas, mesh=mesh_2x2, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02,
        nb_rows_logical=nb_rows,
    )
    np.testing.assert_allclose(np.asarray(S_rc), np.asarray(S_sq), rtol=1e-13, atol=1e-13)

    Y_sq, Z_sq = QH.head_wings_sharded(
        v_sq_d, wfns_ins, e, f_ins, omegas, mesh=mesh_2x2, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02,
    )
    Y_rc, Z_rc = QH.head_wings_sharded(
        v_rect_d, wfns_ins, e, f_ins, omegas, mesh=mesh_2x2, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02, nb_rows_logical=nb_rows,
    )
    np.testing.assert_allclose(gather_to_host(Y_rc), gather_to_host(Y_sq), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(Z_rc), gather_to_host(Z_sq), rtol=1e-13, atol=1e-13)

    # (b) Partial occupations strictly inside [0, nb_rows): n_occ_hi = 6 <= 7
    f_part = np.zeros((nk, carrier), dtype=np.float64)
    f_part[:, :4] = 1.0
    f_part[:, 4] = 0.72
    f_part[:, 5] = 0.28
    wfns_part = _make_face_wfns(mesh_2x2, psi_np, e, f_part)
    Sp_sq = QH.head_s_tensor_sharded(
        v_sq_d, e, f_part, omegas, mesh=mesh_2x2, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02,
    )
    Sp_rc = QH.head_s_tensor_sharded(
        v_rect_d, e, f_part, omegas, mesh=mesh_2x2, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02,
        nb_rows_logical=nb_rows,
    )
    np.testing.assert_allclose(np.asarray(Sp_rc), np.asarray(Sp_sq), rtol=1e-13, atol=1e-13)

    Yp_sq, Zp_sq = QH.head_wings_sharded(
        v_sq_d, wfns_part, e, f_part, omegas, mesh=mesh_2x2, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02,
    )
    Yp_rc, Zp_rc = QH.head_wings_sharded(
        v_rect_d, wfns_part, e, f_part, omegas, mesh=mesh_2x2, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02, nb_rows_logical=nb_rows,
    )
    np.testing.assert_allclose(gather_to_host(Yp_rc), gather_to_host(Yp_sq), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(Zp_rc), gather_to_host(Zp_sq), rtol=1e-13, atol=1e-13)

    # (c) Loud ValueError when an occupied state lies >= nb_rows_logical (even if <= row_carrier!)
    f_bad = np.zeros((nk, carrier), dtype=np.float64)
    f_bad[:, :8] = 1.0  # n_occ_hi = 8 > nb_rows = 7 (even though row_carrier == 8!)
    with pytest.raises(ValueError, match="--dipole-band-rows"):
        QH.head_s_tensor_sharded(
            v_rect_d, e, f_bad, omegas, mesh=mesh_2x2, nb_logical=nb,
            cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=2, nb_rows_logical=nb_rows,
        )
    with pytest.raises(ValueError, match="--dipole-band-rows"):
        QH.head_wings_sharded(
            v_rect_d, wfns_ins, e, f_bad, omegas, mesh=mesh_2x2, nb_logical=nb,
            nk_tot=nk, nspin=1, nspinor=2, nb_rows_logical=nb_rows,
        )

    # (d) Loud ValueError when rectangular + metallic surface_weight_kn
    surf = np.zeros((nk, carrier), dtype=np.float64)
    surf[:, 4] = 0.3
    with pytest.raises(ValueError, match="surface_weight_kn"):
        QH.head_s_tensor_sharded(
            v_rect_d, e, f_part, omegas, mesh=mesh_2x2, nb_logical=nb,
            cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=2,
            surface_weight_kn=surf, nb_rows_logical=nb_rows,
        )

    # (e) Device-only _unfold_dipole_parent_tiles_kernel vs unfold_file_wedge_polar_matrix
    n_parent, nk_full, nss = 3, 6, 2
    irr = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    sidx = np.array([0, 1, 0, 2, 3, 2], dtype=np.int32)  # >= 2 are antiunitary (TRS)
    R_ops = np.stack([
        np.eye(3),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        -np.eye(3),
        -np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ])
    sym_fake = SimpleNamespace(
        nk_red=n_parent,
        nk_tot=nk_full,
        irr_idx_k=irr,
        sym_idx_k=sidx,
        sym_mats_k=np.zeros((2 * nss, 3, 3), dtype=np.int32),
        n_sym_spatial=nss,
        cartesian_action=lambda rows, axial, time_odd: R_ops[np.asarray(rows, dtype=np.int64)],
    )
    rep = NamedSharding(mesh_2x2, P())
    rot_np = sym_fake.cartesian_action(sidx, axial=False, time_odd=True)
    anti_np = (sidx >= nss)
    for tile_np in (v_sq_pad, v_rect_pad):
        tile_d = device_put_process_local(tile_np, v_sh)
        got_u = QH._unfold_dipole_parent_tiles_kernel(mesh_2x2)(
            tile_d,
            device_put_process_local(irr, rep),
            device_put_process_local(anti_np, rep),
            device_put_process_local(rot_np, rep),
        )
        # Reference takes (n_parent, 3, r, c) -> returns (nk_full, 3, r, c)
        ref_u = np.moveaxis(
            unfold_file_wedge_polar_matrix(sym_fake, np.moveaxis(tile_np, 0, 1), time_odd=True),
            0, 1,
        )
        np.testing.assert_allclose(gather_to_host(got_u), ref_u, rtol=1e-14, atol=1e-14)


def test_task4_rectangular_bse_window_and_qp_rotation(mesh_2x2, tmp_path):
    from bse import absorption_common as AC
    from bse.bse_qp_rotation import qp_window_dipoles
    from common.collectives import device_put_process_local, gather_to_host
    from file_io.restart_bundle import load_dipole_h5

    rng = np.random.default_rng(2549)
    nk, nb, nb_rows = 2, 17, 11
    a = _cgrand(rng, 3, nk, nb, nb)
    v_sq = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    e = np.stack([np.linspace(-4.0, 5.0, nb) + 0.03 * k for k in range(nk)])
    wfn_dummy = tmp_path / "WFN.h5"
    with h5py.File(wfn_dummy, "w"):
        pass
    p_sq = tmp_path / "bse_sq.h5"
    p_rect = tmp_path / "bse_rect.h5"
    _write_dipole_h5(p_sq, v_sq, e)
    _write_dipole_h5(p_rect, v_sq, e, nb_rows=nb_rows)

    # 1. BSE window_dipoles: n_occ=11, c in [11, 15) (> nb_rows=11!), v in [4, 11) (<= nb_rows)
    rep = NamedSharding(mesh_2x2, P())
    data = dict(
        psi_c_X=device_put_process_local(
            np.zeros((nk, 4, 1, 4), dtype=np.complex128),
            NamedSharding(mesh_2x2, P(None, None, None, ("x", "y"))),
        ),
        n_cond=4, n_val=7, n_cond_pad=4, n_val_pad=8,
        nkx=nk, nky=1, nkz=1,
        eps_c=device_put_process_local(e[:, 11:15], rep),
        eps_v=device_put_process_local(np.pad(e[:, 4:11], ((0, 0), (0, 1)), constant_values=-1000.0), rep),
    )
    with patch.object(AC, "_deck_wfn_fingerprint", return_value="fixture_w25"):
        d_r, de_r = AC.window_dipoles(data, p_rect, n_occ=11, wfn_path=wfn_dummy)
        d_s, de_s = AC.window_dipoles(data, p_sq, n_occ=11, wfn_path=wfn_dummy)
    np.testing.assert_allclose(gather_to_host(d_r), gather_to_host(d_s), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(gather_to_host(de_r), gather_to_host(de_s))

    # 2. bse_qp_rotation.qp_window_dipoles on both loaded active square and rectangular carrier (8, 12)
    q0, q1, nocc = 2, 9, 4
    n_act = q1 - q0  # 7
    u = np.stack([np.linalg.qr(_cgrand(rng, n_act, n_act))[0] for _ in range(nk)])
    eqp = np.tile(np.array([-2.0, -1.0, 0.6, 1.2, 2.0, 2.7, 3.1]), (nk, 1))
    qp = dict(
        band_range=(q0, q1), n_occ=nocc, n_val=2, n_cond=3,
        U_val=u[:, :, :2], U_cond=u[:, :, 2:5], eps_v=eqp[:, :2], eps_c=eqp[:, 2:5],
    )
    vel_r, del_r, _ = load_dipole_h5(p_rect, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                                     band_rows=(q0, q1), band_cols=(q0, q1))
    vel_s, del_s, _ = load_dipole_h5(p_sq, wfn_path=wfn_dummy, mesh_xy=mesh_2x2,
                                     band_rows=(q0, q1), band_cols=(q0, q1))
    got_r, gdel_r = qp_window_dipoles(vel_r, del_r, qp, mesh_xy=mesh_2x2, output_shape=(4, 2))
    got_s, gdel_s = qp_window_dipoles(vel_s, del_s, qp, mesh_xy=mesh_2x2, output_shape=(4, 2))
    np.testing.assert_allclose(gather_to_host(got_r), gather_to_host(got_s), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(gather_to_host(gdel_r), gather_to_host(gdel_s))

    # Explicit rectangular carrier (8, 12) with logical=7 <= min(8, 12)
    vel_rect_c = device_put_process_local(
        np.pad(v_sq[:, :, q0:q1, q0:q1], ((0, 0), (0, 0), (0, 1), (0, 5))),
        NamedSharding(mesh_2x2, P(None, None, "x", "y")),
    )
    del_rect_c = device_put_process_local(
        np.pad(e[:, q0:q1, None] - e[:, None, q0:q1], ((0, 0), (0, 1), (0, 5)), constant_values=np.inf),
        NamedSharding(mesh_2x2, P(None, "x", "y")),
    )
    got_rc, _ = qp_window_dipoles(vel_rect_c, del_rect_c, qp, mesh_xy=mesh_2x2, output_shape=(4, 2))
    np.testing.assert_allclose(gather_to_host(got_rc), gather_to_host(got_s), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Task 5: _strip_scatter_1q_program lax.cond donation + strip_bytes / px cap
# ---------------------------------------------------------------------------

def test_task5_strip_scatter_1q_cond_donation_and_strip_budget(mesh_2x2, tmp_path):
    from common.collectives import device_put_process_local, gather_to_host
    from file_io.restart_bundle import _strip_scatter_1q_program, read_1q_face_sharded
    from file_io.slab_io import SlabIO
    from runtime.padding import padded_mu_extent

    # 1. Inspect lowered HLO of _strip_scatter_1q_program: must use conditional + input_output_alias
    dst_s = device_put_process_local(
        np.zeros((1, 16, 16), dtype=np.complex128),
        NamedSharding(mesh_2x2, P(None, "x", "y")),
    )
    strip_s = device_put_process_local(
        np.zeros((1, 4, 16), dtype=np.complex128),
        NamedSharding(mesh_2x2, P(None, "x", "y")),
    )
    rep_i = NamedSharding(mesh_2x2, P())
    prog = _strip_scatter_1q_program(mesh_2x2)
    lowered = prog.lower(
        dst_s, strip_s,
        device_put_process_local(np.int32(0), rep_i),
        device_put_process_local(np.int32(0), rep_i),
    )
    hlo_txt = lowered.as_text()
    assert "stablehlo.case" in hlo_txt
    assert "tf.aliasing_output = 0" in hlo_txt
    # Must NOT emit a full-tensor select over tensor<1x8x8xcomplex<f64>>
    assert "stablehlo.select" not in hlo_txt.split("stablehlo.case")[0]
    compiled_hlo = lowered.compile().as_text()
    assert "conditional" in compiled_hlo.lower()
    assert "input_output_alias" in compiled_hlo

    # 2. Verify bit-exact parity across strip sizes AND that the post-x-gather tile
    #    (strip_rows * (mu_pad / py) * 16 = px * s * mu_pad * 16) stays <= strip_bytes.
    px = int(mesh_2x2.shape["x"])
    py = int(mesh_2x2.shape["y"])
    world = px * py
    rng = np.random.default_rng(2550)
    for mu_logical, strip_bytes in ((32, 2048), (19, 1024), (16, 512), (3, 512)):
        mu_pad = int(padded_mu_extent(mu_logical, mesh_2x2))
        ref = _cgrand(rng, 2, mu_logical, mu_logical)
        h5_path = tmp_path / f"face_{mu_logical}_{strip_bytes}.h5"
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("V_qmunu", data=ref)

        seen_shapes = []
        orig_read_slab = SlabIO.read_slab

        def _spy_read_slab(self, name, **kw):
            seen_shapes.append(tuple(kw["shape"]))
            return orig_read_slab(self, name, **kw)

        with patch.object(SlabIO, "read_slab", _spy_read_slab):
            with SlabIO(str(h5_path), mode="r", mesh=mesh_2x2) as io:
                for q_slot in range(2):
                    arr = read_1q_face_sharded(
                        io, "V_qmunu", q_slot, mu_logical, mu_pad, mesh_2x2,
                        strip_bytes=strip_bytes,
                    )
                    got = np.asarray(gather_to_host(arr))
                    np.testing.assert_array_equal(got[0, :mu_logical, :mu_logical], ref[q_slot])
                    if mu_pad > mu_logical:
                        np.testing.assert_array_equal(got[0, mu_logical:, :], 0.0)
                        np.testing.assert_array_equal(got[0, :, mu_logical:], 0.0)
        # When the multi-strip path ran (mu_pad // px >= world and face_per_rank > strip_bytes),
        # check the post-x-gather tile size s_strip * (mu_pad // py) * 16 <= strip_bytes
        # (unless clamped to the s = 1 floor where s_strip == world).
        face_per_rank = (mu_logical * mu_logical * 16) / world
        if (mu_pad // px) >= world and face_per_rank > strip_bytes:
            assert len(seen_shapes) > 2  # multi-strip actually executed
            for sh in seen_shapes:
                s_strip = int(sh[1])
                if s_strip > world:
                    assert s_strip * (mu_pad // py) * 16 <= strip_bytes
            if (mu_logical, strip_bytes) == (32, 2048):
                # Without /px in denom, s_strip would be 16 (4096 B); with /px it is 8 (2048 B).
                assert all(int(sh[1]) == 8 for sh in seen_shapes)


# ---------------------------------------------------------------------------
# Task 6: Auto kpp centroid cap in kmeans_isdf._decide_init_method
# ---------------------------------------------------------------------------

def test_task6_kmeans_decide_init_method_cap():
    from centroid.kmeans_isdf import _KPP_MAX_CENTROIDS, _decide_init_method

    assert _KPP_MAX_CENTROIDS == 8192
    # At or below 8192 and < 10% fraction -> 'kpp'
    assert _decide_init_method(8192, 500_000)[0] == "kpp"
    assert _decide_init_method(500, 10_000)[0] == "kpp"
    # Above 8192 -> 'random' even when fraction << 10% (e.g. 219k centroids on 8x8 MoS2)
    m_hi, reason_hi = _decide_init_method(8193, 500_000)
    assert m_hi == "random" and "8192" in reason_hi
    assert _decide_init_method(219_000, 10_000_000)[0] == "random"
    # Existing > 10% fraction rule preserved
    assert _decide_init_method(500, 2_000)[0] == "random"
    assert _decide_init_method(101, 1_000)[0] == "random"
    assert _decide_init_method(100, 1_000)[0] == "kpp"


# ---------------------------------------------------------------------------
# Auditor 25-A & 25-B regression tests (H1, H2, 25-B H3, H3, M1, M2, L1-L3)
# ---------------------------------------------------------------------------

def test_audit_h1_m1_require_square_refusal(mesh_2x2, tmp_path):
    """H1 & M1: require_square=True refuses rectangular dipole.h5 before I/O or unfold."""
    from file_io.restart_bundle import read_dipole_parent_window
    from file_io.slab_io import SlabIO
    from gw import qsgw_head as QH

    rng = np.random.default_rng(2560)
    nk, nb, nb_rows = 2, 12, 11  # 0 < nb - nb_rows = 1 < px = 2 (row_carrier == 12 == carrier!)
    a = _cgrand(rng, 3, nk, nb, nb)
    v_sq = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    e = np.stack([np.linspace(-3.0, 4.0, nb) + 0.02 * k for k in range(nk)])
    p_rect = tmp_path / "dipole_rect_11x12.h5"
    _write_dipole_h5(p_rect, v_sq, e, nb_rows=nb_rows)

    # H1: read_dipole_parent_window(require_square=True) refuses when b1 > nb_rows_file
    with patch.object(SlabIO, "read_slab", side_effect=AssertionError("must refuse before I/O")), \
            patch.object(SlabIO, "read_slabs", side_effect=AssertionError("must refuse before I/O")):
        with pytest.raises(ValueError, match="GATE dipole_band_window") as exc_info:
            read_dipole_parent_window(
                p_rect, [0, 1], 0, nb, nk_full=nk, mesh=mesh_2x2,
                carrier=12, require_square=True,
            )
    msg = str(exc_info.value)
    assert "[0,12)" in msg and "11" in msg

    # H1 positive: window [0, 11) <= nb_rows_file=11 IS square and succeeds with require_square=True
    pw_ok = read_dipole_parent_window(
        p_rect, [0, 1], 0, nb_rows, nk_full=nk, mesh=mesh_2x2,
        carrier=12, require_square=True,
    )
    assert pw_ok.shape == (3, nk, 12, 12)

    # M1: read_authenticated_dipole_velocity(require_square=True) refuses before SlabIO / unfold
    sym_fake = SimpleNamespace(
        nk_tot=nk, nk_red=nk, kirr_fullids=np.arange(nk, dtype=np.int32),
        irr_idx_k=np.arange(nk, dtype=np.int32), sym_idx_k=np.zeros(nk, dtype=np.int32),
        sym_mats_k=np.eye(3, dtype=np.int32)[None], n_sym_spatial=1,
    )
    wfn_fake = SimpleNamespace(symmetry=lambda: sym_fake, nspinor=1)
    meta_fake = SimpleNamespace(b_id_0=0, b_id_4_chi_user=nb, nspinor=1)
    cfg_fake = SimpleNamespace(nval=4, ncond=4, nband=nb, bispinor=False, bispinor_gw="bare_transverse")
    with patch("file_io.restart_bundle.check_dipole_provenance", return_value=True), \
            patch.object(QH, "head_dipole_operator_stamps", return_value={}), \
            patch.object(SlabIO, "read_slab", side_effect=AssertionError("must refuse before I/O")), \
            patch.object(SlabIO, "read_slabs", side_effect=AssertionError("must refuse before I/O")):
        with pytest.raises(ValueError, match="GATE dipole_band_window"):
            QH.read_authenticated_dipole_velocity(
                str(p_rect), wfn=wfn_fake, meta=meta_fake, config=cfg_fake,
                mesh=mesh_2x2, require_square=True,
            )


def test_audit_h2_populated_psi_band_range_gate(mesh_2x2, tmp_path):
    """H2: _require_populated_psi_bands guards read_wavefunctions, read_raw_parent_psi_slice, read_restart_state_from_h5."""
    from common.collectives import gather_to_host
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import (
        _require_populated_psi_bands,
        read_metadata,
        read_raw_parent_psi_slice,
        read_restart_state_from_h5,
        read_wavefunctions,
    )
    from file_io.slab_io import SlabIO

    rng = np.random.default_rng(2561)
    nk_p, nb_stored, ns, mu = 2, 8, 1, 8
    b0_parent = 2  # dataset band 0 == WFN band 2; dataset stores WFN [2, 10)
    pop_abs = (4, 8)  # populated WFN [4, 8) -> dataset-relative [2, 6)!
    psi_data = np.full((nk_p, nb_stored, ns, mu), np.nan + 1j * np.nan, dtype=np.complex128)
    psi_valid = _cgrand(rng, nk_p, 4, ns, mu)
    psi_data[:, 2:6, :, :] = psi_valid

    from file_io.tagged_arrays import BAND_WINDOW_SCHEMA_VERSION

    h5_path = tmp_path / "downfold_partial_psi.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("restart_format_version", data=np.int64(3))
        f.create_dataset("psi_parent_y", data=psi_data)
        f.create_dataset("psi_parent_k_rows", data=np.arange(nk_p, dtype=np.int64))
        f.create_dataset("V_qmunu", data=_cgrand(rng, nk_p, mu, mu))
        f.create_dataset("S_qmunu", data=_cgrand(rng, nk_p, mu, mu))
        f.create_dataset("band_window", data=np.asarray([b0_parent, b0_parent, 5, 10, 10], dtype=np.int64))
        f.create_dataset("band_window_schema", data=np.int64(BAND_WINDOW_SCHEMA_VERSION))
        f.create_dataset("n_rmu_logical", data=np.int64(mu))
        f.create_dataset("kgrid", data=np.asarray([2, 1, 1], dtype=np.int64))
        f.create_dataset("enk_full", data=np.linspace(-2.0, 2.0, nb_stored)[None, :].repeat(nk_p, axis=0))
        g = f.create_group("downfold_provenance")
        g.attrs["psi_populated_band_range"] = np.asarray(pop_abs, dtype=np.int64)
        set_commit_state(f, True)

    # 1. Direct helper check
    with h5py.File(h5_path, "r") as f:
        _require_populated_psi_bands(f, 2, 6, src=str(h5_path))
        _require_populated_psi_bands(f, 3, 5, src=str(h5_path))
        for bad_lo, bad_hi in ((1, 6), (2, 7), (0, 8)):
            with pytest.raises(ValueError, match="GATE psi_unpopulated_band_range"):
                _require_populated_psi_bands(f, bad_lo, bad_hi, src=str(h5_path))

    # 2. read_raw_parent_psi_slice: in-window passes, out-of-window refuses BEFORE SlabIO
    got_raw = read_raw_parent_psi_slice(str(h5_path), mesh_2x2, band_range=(2, 6))
    np.testing.assert_array_equal(np.asarray(gather_to_host(got_raw))[:, :4, :, :mu], psi_valid)
    with patch.object(SlabIO, "read_slab", side_effect=AssertionError("unpopulated read reached SlabIO")):
        for bad_rng in ((0, 6), (2, 7), None):
            with pytest.raises(ValueError, match="GATE psi_unpopulated_band_range"):
                read_raw_parent_psi_slice(str(h5_path), mesh_2x2, band_range=bad_rng)

    # 3. read_wavefunctions (both header=None and header=read_metadata): in-window passes, out refuses
    hdr = read_metadata(str(h5_path))
    assert hdr["psi_populated_band_range_rel"] == (2, 6)
    for use_hdr in (None, hdr):
        got_wfn = read_wavefunctions(
            str(h5_path), None, mesh_2x2, bands=np.arange(2, 6), header=use_hdr, unfold=False,
        )
        np.testing.assert_array_equal(np.asarray(gather_to_host(got_wfn))[:, :, :, :mu], psi_valid)
        with patch.object(SlabIO, "read_slab", side_effect=AssertionError("unpopulated read reached SlabIO")):
            for bad_bands in (np.arange(1, 5), np.arange(2, 7), None):
                with pytest.raises(ValueError, match="GATE psi_unpopulated_band_range"):
                    read_wavefunctions(
                        str(h5_path), None, mesh_2x2, bands=bad_bands, header=use_hdr, unfold=False,
                    )

    # 4. read_restart_state_from_h5 refuses partial-band downfolded file before any SlabIO read
    with patch.object(SlabIO, "read_slab", side_effect=AssertionError("unpopulated read reached SlabIO")):
        with pytest.raises(ValueError, match="GATE psi_unpopulated_band_range"):
            read_restart_state_from_h5(str(h5_path), mesh_2x2)


def test_audit_h3_compute_s_omega_padded_row_carrier_eq_nb(mesh_2x2, tmp_path):
    """H3: compute_S_omega(..., nb_rows_logical=11) handles nb - px < nb_rows_file < nb cleanly."""
    from common import chi_from_dipole as cfd
    from common.collectives import device_put_process_local

    rng = np.random.default_rng(2562)
    nk, nb, nb_rows_file, nelec = 2, 12, 11, 5  # px=2 => padded row_carrier == 12 == nb!
    a = _cgrand(rng, 3, nk, nb, nb)
    v_sq = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    e = np.stack([np.linspace(-3.0, 4.0, nb) + 0.03 * k for k in range(nk)])
    f_nk = np.zeros((nk, nb), dtype=np.float64)
    f_nk[:, :nelec] = 1.0
    omegas = jnp.asarray([0.1 + 0.25j, 0.8 + 0.1j], dtype=jnp.complex128)

    # Simulate px=2 padded rectangular tile: row 11 is zero-padded so shape is (3, nk, 12, 12)
    v_rect_pad = np.zeros_like(v_sq)
    v_rect_pad[:, :, :nb_rows_file, :] = v_sq[:, :, :nb_rows_file, :]
    sh = NamedSharding(mesh_2x2, P(None, None, "x", "y"))
    v_sq_d = device_put_process_local(v_sq, sh)
    v_rect_d = device_put_process_local(v_rect_pad, sh)
    e_j = jnp.asarray(e)

    S_sq = cfd.compute_S_omega(
        v_sq_d, e_j, f_nk, cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1, omegas=omegas,
    )
    S_rect = cfd.compute_S_omega(
        v_rect_d, e_j, f_nk, cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1, omegas=omegas,
        nb_rows_logical=nb_rows_file,
    )
    np.testing.assert_allclose(np.asarray(S_rect), np.asarray(S_sq), rtol=1e-13, atol=1e-13)

    # Also test unsharded host path + refusal when nb_rows_logical < nelec
    S_rect_host = cfd.compute_S_omega(
        jnp.asarray(v_rect_pad), e_j, f_nk, cell_volume=100.0, nk_tot=nk,
        nspin=1, nspinor=1, omegas=omegas, nb_rows_logical=nb_rows_file,
    )
    np.testing.assert_allclose(np.asarray(S_rect_host), np.asarray(S_sq), rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="compute_S_omega"):
        cfd.compute_S_omega(
            v_rect_d, e_j, f_nk, cell_volume=100.0, nk_tot=nk,
            nspin=1, nspinor=1, omegas=omegas, nb_rows_logical=nelec - 1,
        )


def test_audit_m2_dipole_band_rows_pt_cap_when_protected_eq_head():
    """M2: --dipole-band-rows caps default PT even when nelec + ncond == head_nbands."""
    from tests._wave_fixtures import _lazy_import_driver

    gd = _lazy_import_driver("psp.get_dipole_mtxels")
    parser = argparse.ArgumentParser()
    wfn = SimpleNamespace(kgrid=(3, 3, 1), nbands=20_000, nelec=768, nspinor=1, ngkmax=260_000)
    args = SimpleNamespace(
        parallel_transport_defaulted=True,
        parallel_transport_out="/tmp/pt_m2.h5.partial",
        parallel_transport_velocity_only=False,
        parallel_transport_bands=0,
        dipole_band_rows=1216,
    )
    # Even when protected_nbands == head_nbands == 20_000, dipole_band_rows=1216 caps default PT!
    nb_eff, head_nb = gd._parallel_transport_outer_bands(
        args, wfn, 20_000, parser,
        protected_nbands=20_000, cap_to_protected=True,
    )
    assert head_nb == 20_000 and nb_eff == 20_000
    assert args.parallel_transport_sweep_bands == 1216
    assert args.parallel_transport_head_bands == 1216
    assert args.parallel_transport_sweep_bands < head_nb


def test_audit_l2_l3_and_25b_h3(mesh_2x2, tmp_path):
    """L2: slice_dipole_to_bse_window rectangular parity; L3: no eager v pad to nb_full; 25-B H3: cached scalar puts."""
    from bse.absorption_common import slice_dipole_to_bse_window
    from common.collectives import device_put_process_local, gather_to_host
    from file_io import restart_bundle as RB
    from file_io.slab_io import SlabIO
    from gw import qsgw_head as QH
    from runtime.padding import padded_mu_extent

    rng = np.random.default_rng(2563)

    # L2: slice_dipole_to_bse_window rectangular parity (square dE & rectangular dE) + refusal
    nk, nb, nb_rows, n_occ, n_val, n_cond = 2, 13, 7, 6, 3, 4
    a = _cgrand(rng, 3, nk, nb, nb)
    v_sq = 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))
    e = np.stack([np.linspace(-3.0, 4.0, nb) + 0.02 * k for k in range(nk)])
    de_sq = e[:, :, None] - e[:, None, :]
    d_ref, de_ref = slice_dipole_to_bse_window(jnp.asarray(v_sq), jnp.asarray(de_sq), n_occ, n_val, n_cond)
    d_r1, de_r1 = slice_dipole_to_bse_window(
        jnp.asarray(v_sq[:, :, :nb_rows, :]), jnp.asarray(de_sq), n_occ, n_val, n_cond,
    )
    d_r2, de_r2 = slice_dipole_to_bse_window(
        jnp.asarray(v_sq[:, :, :nb_rows, :]), jnp.asarray(de_sq[:, :nb_rows, :]), n_occ, n_val, n_cond,
    )
    np.testing.assert_allclose(np.asarray(d_r1), np.asarray(d_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(de_r1), np.asarray(de_ref), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(d_r2), np.asarray(d_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(de_r2), np.asarray(de_ref), rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="GATE dipole_band_window"):
        slice_dipole_to_bse_window(
            jnp.asarray(v_sq[:, :, :n_occ - 1, :]), jnp.asarray(de_sq), n_occ, n_val, n_cond,
        )

    # L3: rectangular head_wings_sharded with nb_chi=14 < nb_full=20 does NOT eagerly pad v to 20
    carrier, row_carrier, nb_full, mu = 14, 8, 20, 8
    v_sq_pad = np.pad(v_sq, ((0, 0), (0, 0), (0, carrier - nb), (0, carrier - nb)))
    v_rect_pad = np.pad(v_sq[:, :, :nb_rows, :], ((0, 0), (0, 0), (0, row_carrier - nb_rows), (0, carrier - nb)))
    v_sh = NamedSharding(mesh_2x2, P(None, None, "x", "y"))
    v_sq_d = device_put_process_local(v_sq_pad, v_sh)
    v_rect_d = device_put_process_local(v_rect_pad, v_sh)
    e_c = np.pad(e, ((0, 0), (0, carrier - nb)))
    f_c = np.zeros((nk, carrier), dtype=np.float64)
    f_c[:, :5] = 1.0
    psi_wide = np.pad(_cgrand(rng, nk, 1, mu, nb), ((0, 0), (0, 0), (0, 0), (0, nb_full - nb)))
    wfns_wide = _make_face_wfns(mesh_2x2, psi_wide, np.pad(e_c, ((0, 0), (0, nb_full - carrier))),
                                np.pad(f_c, ((0, 0), (0, nb_full - carrier))))
    omegas = np.array([0.0 + 0.2j, 0.7 + 0.1j], dtype=np.complex128)
    v_kept, e_p, f_p, _ = QH._pad_head_band_manifold(
        v_rect_d, e_c, f_c, np.zeros_like(e_c), mesh=mesh_2x2, width=nb_full,
        place_tables=True, pad_v_to_width=False,
    )
    assert v_kept.shape == (3, nk, row_carrier, carrier)  # NOT expanded to nb_full=20!
    assert e_p.shape == (nk, nb_full) and f_p.shape == (nk, nb_full)
    Y_sq, Z_sq = QH.head_wings_sharded(
        v_sq_d, wfns_wide, e_c, f_c, omegas, mesh=mesh_2x2, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=1, eta_ry=0.02,
    )
    Y_rc, Z_rc = QH.head_wings_sharded(
        v_rect_d, wfns_wide, e_c, f_c, omegas, mesh=mesh_2x2, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=1, eta_ry=0.02, nb_rows_logical=nb_rows,
    )
    np.testing.assert_allclose(gather_to_host(Y_rc), gather_to_host(Y_sq), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gather_to_host(Z_rc), gather_to_host(Z_sq), rtol=1e-13, atol=1e-13)

    # 25-B H3 micro-fix: read_1q_face_sharded uses device_put_process_local_cached for strip scalars
    mu_l = 32
    mu_p = int(padded_mu_extent(mu_l, mesh_2x2))
    h5_face = tmp_path / "face_cached_scalars.h5"
    with h5py.File(h5_face, "w") as f:
        f.create_dataset("V_qmunu", data=_cgrand(rng, 1, mu_l, mu_l))
    cached_calls = []
    orig_cached = RB.device_put_process_local_cached

    def _spy_cached(arr, sh):
        cached_calls.append(np.asarray(arr).shape)
        return orig_cached(arr, sh)

    with patch.object(RB, "device_put_process_local_cached", _spy_cached), \
            patch.object(RB, "device_put_process_local", side_effect=AssertionError("uncached put in strip loop")):
        with SlabIO(str(h5_face), mode="r", mesh=mesh_2x2) as io:
            RB.read_1q_face_sharded(io, "V_qmunu", 0, mu_l, mu_p, mesh_2x2, strip_bytes=2048)
    assert len(cached_calls) >= 4  # at least 2 strips * 2 scalars (target_ix, local_r0)
