"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bgw_export.py``.

Covers: test_bgw_epsmat_cpu, test_bgw_w_import_cpu, test_epsmat_theta_basis_cpu, test_eqp_fullzone_cpu, test_eqp_receipt_file_rows_cpu.
"""

# ==========================================================================
# Source: tests/test_bgw_epsmat_cpu.py
# ==========================================================================
import functools

import numpy as np
import pytest
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

A_LAT, L_Z, SIG, N_MU, N_MU_PAD = 6.0, 18.0, 0.7, 10, 12
BVEC = 2 * np.pi * np.array([[1 / A_LAT, 1 / (np.sqrt(3) * A_LAT), 0.0],
                             [0.0, 2 / (np.sqrt(3) * A_LAT), 0.0],
                             [0.0, 0.0, 1 / L_Z]])
OMEGA = A_LAT ** 2 * np.sqrt(3) / 2 * L_Z
BDOT = BVEC @ BVEC.T
RNG = np.random.default_rng(11)
R_MU = RNG.random((N_MU, 3)) @ (2 * np.pi * np.linalg.inv(BVEC).T)
C_RESP = RNG.standard_normal((N_MU, 5)) + 1j * RNG.standard_normal((N_MU, 5))
MILLER = np.array([[h, k, l] for h in range(-4, 5) for k in range(-4, 5)
                   for l in range(-12, 13)])


def _mesh():
    # The CPU clause: an emulated 2x2 HOST mesh, also inside a GPU process (`lx test`), where
    # jax.devices() are CUDA devices and SlabIO's serial (emulation) tier refuses them.
    cpu = jax.devices("cpu")
    if len(cpu) < 4:
        pytest.skip("needs 4 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(cpu[:4]).reshape(2, 2), ("x", "y"))


def _cpu_mesh():
    """``_mesh()`` for a test that writes through SlabIO's serial tier: CPU only.

    The serial tier (``file_io._slab_io_serial``) refuses a non-``cpu`` mesh
    platform by design, so on a GPU node (``lx test``: four CUDA devices in
    one process) such a test skips by name instead of failing.
    """
    mesh = _mesh()
    platform = mesh.devices.flat[0].platform
    if platform != "cpu":
        pytest.skip(f"CPU only: SlabIO's serial tier refuses a {platform!r} mesh "
                    "platform (file_io._slab_io_serial); run with JAX_PLATFORMS=cpu "
                    "XLA_FLAGS=--xla_force_host_platform_device_count=4")
    return mesh


def v_slab(q, G):
    """Ismail-Beigi slab Coulomb over Ω (Ry), zero at q+G = 0; written independently."""
    K = (q[None, :] + G) @ BVEC
    k2 = np.sum(K * K, 1)
    zc = np.pi / np.linalg.norm(BVEC[2])
    f = 1 - np.exp(-zc * np.hypot(K[:, 0], K[:, 1])) * np.cos(K[:, 2] * zc)
    return np.where(k2 < 1e-12, 0.0, 8 * np.pi / np.where(k2 < 1e-12, 1, k2) * f) / OMEGA


@functools.lru_cache(maxsize=None)
def toy(qkey, e_zeta=5.0):
    """Sphere, ζ̃ (G, μ), v, χ₀, V, W at one q (prototype normalisation)."""
    q = np.asarray(qkey)
    K = (q[None, :] + MILLER) @ BVEC
    sphere = MILLER[np.sum(K * K, 1) <= e_zeta]
    Ks = (q[None, :] + sphere) @ BVEC
    Z = np.exp(-0.5 * SIG ** 2 * np.sum(Ks * Ks, 1))[:, None] * np.exp(-1j * Ks @ R_MU.T)
    Z = (Z + 0.05 * RNG.standard_normal(Z.shape)) / np.sqrt(OMEGA)
    v = v_slab(q, sphere)
    V = (Z.conj().T * v) @ Z
    chi0 = -(C_RESP @ C_RESP.conj().T)
    chi0 *= 0.6 / np.linalg.norm(np.sqrt(v)[:, None] * (Z @ chi0 @ Z.conj().T) * np.sqrt(v)[None, :], 2)
    W = np.linalg.solve(np.eye(N_MU) - V @ chi0, V)
    return sphere, Z, v, chi0, V, W


def dense_epsinv(Z, v, chi0):
    """The third evaluation: G-space RPA ε⁻¹ = (1 − diag(v) Z χ₀ Zᴴ)⁻¹ on the whole sphere."""
    return np.linalg.inv(np.eye(Z.shape[0]) - v[:, None] * (Z @ chi0 @ Z.conj().T))


def bgw_list(q, ecuts, is_q0=False):
    from file_io import bgw_epsmat as be
    rho = MILLER[np.sum((MILLER @ BVEC) ** 2, 1) <= 30.0]
    return rho, be.q_gspace(rho, BDOT, q, ecuts, is_q0=is_q0)


FACE_SPEC = P(None, "x", "y")


def faces(mesh, Z, V, W, rcond=1e-10):
    """ζ̃ μ-sharded and the toy's μ-space faces (V, W − V, B, K, χ) through the production path."""
    from gw import epsmat_export as ee
    ngk = Z.shape[0]
    zt = np.zeros((1, N_MU_PAD, ngk + 3), np.complex128)
    zt[0, :N_MU, :ngk] = Z.T
    zeta = jax.device_put(zt, NamedSharding(mesh, P(None, ("x", "y"), None)))
    face = NamedSharding(mesh, FACE_SPEC)
    pad = ((0, N_MU_PAD - N_MU), (0, N_MU_PAD - N_MU))
    Vf = jax.device_put(np.pad(V, pad)[None], face)
    Wcf = jax.device_put(np.pad(W - V, pad)[None], face)
    plan = ee.eigh_plan(mesh, N_MU_PAD)
    B, _ = ee.coulomb_whitener(Vf, rcond=rcond, plan=plan)
    K = ee.whitened_correlation(Wcf, B, mesh=mesh)
    chi = ee.response(B, K, mesh=mesh)
    return dict(zeta=zeta, Vf=Vf, Wcf=Wcf, B=B, K=K, chi=chi, plan=plan)


def export(mesh, q, ecuts, *, is_q0=False, head=None, rcond=1e-10):
    from gw import epsmat_export as ee
    sphere, Z, v, chi0, V, W = toy(tuple(q))
    rho, qg = bgw_list(np.asarray(q), ecuts, is_q0)
    miller = rho[qg.order[: qg.nmtx]]
    f = faces(mesh, Z, V, W, rcond)
    slots = ee.zeta_slots(np.vstack([sphere, np.zeros((3, 3), int)]), sphere.shape[0], miller,
                          fill=f["zeta"].shape[2])
    v_eps = v_slab(np.asarray(q), miller)
    n_pad = ee._pad_to(qg.nmtx, 4)
    Zf = ee.zeta_face(f["zeta"], slots, mesh=mesh, n_pad=n_pad)
    blk6, diag = ee.epsinv_block(Zf, f["chi"], v_eps, mesh=mesh, n_valid=qg.nmtx,
                                 q0_head_value=head)
    return dict(sphere=sphere, Z=Z, v=v, chi0=chi0, V=V, W=W, miller=miller, qg=qg, **f,
                Zf=Zf, slots=slots, v_eps=v_eps, n_pad=n_pad, blk6=blk6,
                blk=np.asarray(blk6)[0, 0, 0], diag=np.asarray(diag), n=qg.nmtx)


def rows_in_sphere(sphere, miller):
    idx = {tuple(g): i for i, g in enumerate(sphere)}
    return np.array([idx[tuple(g)] for g in miller])


def test_trs_restart_exports_full_q_grid_and_exact_parent_carriers(tmp_path, monkeypatch):
    """The SOC tutorial's TR wedge needs 8 nonzero rows, including antiunitary images."""
    import itertools
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import h5py
    from gw import epsmat_export as ee
    import symmetry_maps as sm
    from symmetry_maps import SymMaps, bgw_integer_q_to_fractional
    h = json.loads((Path(__file__).parents[1] / "fixtures/bsemat_mos2_trs_qgrid.json").read_text())
    sym = SymMaps.__new__(SymMaps)
    sym.sym_matrices = np.asarray(h["mtrx"], dtype=np.int64)
    spatial = sym.sym_matrices.transpose(0, 2, 1)
    sym.sym_mats_k = np.concatenate([spatial, -spatial])
    sym.translations = np.zeros((12, 3))
    sym.kvecs_asints = np.array(list(itertools.product(range(3), range(3), range(1))))
    q_full = bgw_integer_q_to_fractional(sym.kvecs_asints, np.array([3, 3, 1]))
    # Persisted producer metadata from the executed official SOC bundle.
    q_stored = np.vstack([np.zeros(3), h["native_eps_q"]])
    tables = SimpleNamespace(irr_idx_q=np.array([0, 1, 1, 1, 2, 1, 1, 1, 2]),
                             sym_idx_q=np.array([0, 0, 12, 15, 0, 2, 3, 14, 12]),
                             q_irr_frac=q_stored, n_q_full=9, n_sym_spatial=12)
    metadata_wfn = SimpleNamespace(kgrid=(3, 3, 1), symmetry=lambda: sym)
    monkeypatch.setattr(sm, "read_tensor", lambda *a, **k: (None, SimpleNamespace(table_hash="same")))
    monkeypatch.setattr(sm, "read_tables", lambda *a, **k: tables)
    assert np.array_equal(ee.export_q_metadata("unused", metadata_wfn, (3, 3, 1), "ibz")[1], q_full)
    with pytest.raises(ValueError, match="epsmat_q_grid"):
        ee.export_q_metadata("unused", metadata_wfn, (4, 3, 1), "ibz")
    tables.sym_idx_q[3] = 0
    with pytest.raises(ValueError, match="epsmat_q_action"):
        ee.export_q_metadata("unused", metadata_wfn, (3, 3, 1), "ibz")
    tables.sym_idx_q[3] = 15
    wfn = tmp_path / "WFN.h5"
    with h5py.File(wfn, "w") as f:
        f["mf_header/gspace/components"] = MILLER
        f["mf_header/crystal/bdot"] = np.asarray(h["bdot"])
        f["mf_header/kpoints/ecutwfc"] = 5.0
    src = SimpleNamespace(q_stored=q_stored, q_full=q_full,
                          q_tables=tables, sym=sym, wfn_file=str(wfn),
                          config=SimpleNamespace(head=SimpleNamespace(bare_coulomb_cutoff=None)))
    cfg = SimpleNamespace(files=("epsmat",), bgw_reference="", epsmat_ecut=2.5)
    plans, comps = ee.plan_export(cfg, src)
    q_file, _, rows = plans["epsmat"]
    assert len(rows) == 8
    assert len({tuple(np.rint(q * [3, 3, 1]).astype(int)) for q in q_file}) == 8
    assert sum(r.sym_row >= 12 for r in rows) == 4
    for r in rows:
        g = comps[r.gspace.order[:r.gspace.nmtx]]
        gp, phase, anti = ee.parent_gvectors(src, r, g)
        S = sym.sym_mats_k[r.sym_row]
        assert np.max(np.abs((src.q_stored[r.iq_store] + gp) @ S.T - (r.q_file + g))) < 1e-12
        assert phase is None and anti == (r.sym_row >= 12)
        if r.sym_row == 0:
            assert np.array_equal(gp, g + r.g0)
    with pytest.raises(ValueError, match="epsmat_q_unmatched"):
        ee.export_q_parent(src, np.array([0.125, 0., 0.]))


def test_reciprocal_tr_and_translation_match_independent_dense_rpa():
    """Two Fourier legs carry translation and antiunitary action; omitting either fails."""
    from types import SimpleNamespace
    from gw import epsmat_export as ee
    from symmetry_maps import SymMaps
    mesh = _mesh()
    qp = np.array([1/6, 1/3, 1/8])
    qc = np.array([1/6, 1/3, 7/8])
    sym = SymMaps.__new__(SymMaps)
    spatial = np.array([np.eye(3, dtype=int), np.diag([-1, -1, 1])])
    sym.sym_matrices = spatial
    sym.sym_mats_k = np.concatenate([spatial, -spatial])
    sym.translations = np.array([[0., 0., 0.], [np.pi, np.pi/3, 0.]])
    src = SimpleNamespace(sym=sym, q_stored=qp[None])
    row = ee.QPlan(0, 0, qc, np.zeros(3, int), None, 3)
    rho, qg = bgw_list(qc, 2.5)
    g = rho[qg.order[:qg.nmtx]]
    gp, phase, anti = ee.parent_gvectors(src, row, g)
    assert anti
    assert np.array_equal(gp, g * [1, 1, -1] + [0, 0, -1])
    phase_ref = np.exp(-1j * ((qc + g) @ sym.translations[1]))
    assert np.max(np.abs(phase - phase_ref)) < 1e-14
    sphere, Z, v, chi0, V, W = toy(tuple(qp))
    f = faces(mesh, Z, V, W)
    slots = rows_in_sphere(sphere, gp)
    n, n_pad = qg.nmtx, ee._pad_to(qg.nmtx, 4)
    Zf = ee.zeta_face(f["zeta"], slots, mesh=mesh, n_pad=n_pad)
    ph = np.ones(n_pad, np.complex128); ph[:n] = phase
    Zf = ee._scale_columns(mesh)[1](Zf, ph)
    block, _ = ee.epsinv_block(Zf, f["chi"].conj(), v_slab(qc, g), mesh=mesh, n_valid=n)
    raw = np.asarray(block)[0, 0, 0, :n, :n]
    emitted = (raw[..., 0] + 1j*raw[..., 1]).T
    parent = dense_epsinv(Z, v, chi0)[np.ix_(slots, slots)]
    independent = phase_ref[:, None] * parent.conj() * phase_ref.conj()[None, :]
    assert np.linalg.norm(emitted-independent) / np.linalg.norm(independent-np.eye(n)) < 1e-9
    assert np.linalg.norm(parent-independent) / np.linalg.norm(independent-np.eye(n)) > 1e-2
    assert np.linalg.norm(parent.conj()-independent) / np.linalg.norm(independent-np.eye(n)) > 1e-2


# ---------------------------------------------------------------------------

def test_block_equals_dense_rpa_inverse_and_red_twins():
    mesh = _mesh()
    q = (1 / 6, 1 / 3, 0.0)
    r = export(mesh, q, ecuts=2.5)
    n = r["n"]
    E = r["blk"][:n, :n, 0] + 1j * r["blk"][:n, :n, 1]        # E[a, b] = ε⁻¹(G_b, G_a)
    rows = rows_in_sphere(r["sphere"], r["miller"])
    ref = dense_epsinv(r["Z"], r["v"], r["chi0"])[np.ix_(rows, rows)]
    err = np.linalg.norm(E.T - ref) / np.linalg.norm(ref - np.eye(n))
    assert err < 1e-10, err
    assert np.allclose(r["diag"][:n], np.diag(ref), rtol=0, atol=1e-10)
    # Red twin 1: the untransposed block is not ε⁻¹ (ε⁻¹ is not symmetric).
    assert np.linalg.norm(E - ref) / np.linalg.norm(ref - np.eye(n)) > 1e-2
    # Red twin 2: the naive W(G,G') = Z W Zᴴ, read as ε⁻¹ = W / v(G'), is not ε⁻¹.
    Zr, W, v = r["Z"][rows], r["W"], r["v"][rows]
    naive = (Zr @ W @ Zr.conj().T) / v[None, :]
    assert np.linalg.norm(naive - ref) / np.linalg.norm(ref - np.eye(n)) > 1.0


# ==========================================================================
# Source: tests/test_bgw_w_import_cpu.py
# ==========================================================================
import numpy as np
import pytest
import jax
from jax.sharding import NamedSharding, PartitionSpec as P


jax.config.update("jax_enable_x64", True)


def _sym():
    from symmetry_maps import SymMaps
    sym = SymMaps.__new__(SymMaps)
    spatial = np.array([np.eye(3, dtype=int), np.diag([-1, -1, 1])])
    sym.sym_matrices = spatial
    sym.sym_mats_k = np.concatenate([spatial, -spatial])
    sym.translations = np.array([[0., 0., 0.], [np.pi, np.pi / 3, 0.]])
    sym.trs_allowed = True
    return sym


def test_symmetry_image_projection_equals_dense_and_red_twins():
    """A stored q reached from a file q by an antiunitary, translated row projects to
    Z_cᴴ(ε⁻¹_c − 1)vZ_c with ε⁻¹_c = φ conj(ε⁻¹_f) φ̄ (E7a); without φ or the
    conjugation it does not."""
    from types import SimpleNamespace
    from gw import epsmat_export as ee
    mesh = _mesh()
    qf = np.array([1 / 6, 1 / 3, 1 / 8])            # the file's (BerkeleyGW's) q
    qs = np.array([1 / 6, 1 / 3, 7 / 8])            # LORRAX's stored q = S qf, S = -diag(-1,-1,1)
    sym = _sym()
    src = SimpleNamespace(sym=sym, q_stored=qs[None])
    heads = {"epsmat": {"qpts": qf[None]}}
    plan = ee.import_q_plan(SimpleNamespace(sym=sym, q_stored=np.vstack([np.zeros(3), qs])), heads)
    assert plan[0].name == "eps0mat" and plan[1].sym_row != 0
    row = plan[1]._replace(iq_store=0)
    rho, qg = bgw_list(qf, 2.5)
    n = qg.nmtx
    g_f = rho[qg.order[:n]]
    g_s, phase, anti = ee.import_gvectors(src, row, qf, g_f)
    S = sym.sym_mats_k[row.sym_row]
    assert anti and np.max(np.abs((qf + g_f) @ S.T - (qs + g_s))) < 1e-12
    # The file block: the dense RPA ε⁻¹ at qf on its G list, file orientation [a, b] = ε⁻¹(G_b, G_a).
    sph_f, Z_f, v_f, chi_f, _, _ = toy(tuple(qf))
    E_f = dense_epsinv(Z_f, v_f, chi_f)[np.ix_(rows_in_sphere(sph_f, g_f), rows_in_sphere(sph_f, g_f))]
    n_pad = ee._pad_to(n, 4)
    blk = np.zeros((1, 1, 1, n_pad, n_pad, 2))
    blk[0, 0, 0, :n, :n, 0], blk[0, 0, 0, :n, :n, 1] = E_f.T.real, E_f.T.imag
    blk = jax.device_put(blk, NamedSharding(mesh, P(None, None, None, "x", "y", None)))
    # The stored q's own ζ̃ (an unrelated toy basis: the identity holds for any ζ̃).
    sph_s, Z_s, _, _, _, _ = toy(tuple(qs))
    slots = rows_in_sphere(sph_s, g_s)
    zt = np.zeros((1, N_MU_PAD, Z_s.shape[0] + 3), np.complex128)
    zt[0, :N_MU, :Z_s.shape[0]] = Z_s.T
    zeta = jax.device_put(zt, NamedSharding(mesh, P(None, ("x", "y"), None)))
    v_s = v_slab(qs, g_s)

    def imported(ph, conj):
        Zf = ee.import_zeta_face(zeta, slots, ph, conj, mesh=mesh, n=n, n_pad=n_pad)
        Wc = ee.project_block(blk, Zf, v_s, mesh=mesh, n_valid=n, drop_head=False)
        return np.asarray(jnp_conj(Wc) if conj else Wc)[0, :N_MU, :N_MU]

    E_c = phase[:, None] * E_f.conj() * phase.conj()[None, :]
    Zc = Z_s[slots]
    truth = Zc.conj().T @ ((E_c - np.eye(n)) * v_s[None, :]) @ Zc
    scale = np.linalg.norm(truth)
    assert np.linalg.norm(imported(phase, True) - truth) / scale < 1e-10
    assert np.linalg.norm(imported(None, True) - truth) / scale > 1e-2     # red twin: no φ
    assert np.linalg.norm(imported(phase, False) - truth) / scale > 1e-2   # red twin: no TR conj


def jnp_conj(a):
    import jax.numpy as jnp
    return jnp.conj(a)


def test_q_coverage_and_frequency_rules():
    """Every stored q needs a file row; only ω = 0 (and the GN iω_p) are read."""
    from types import SimpleNamespace
    from gw import epsmat_export as ee
    sym = _sym()
    sym.trs_allowed = False                          # no antiunitary rows: qs is unreachable
    src = SimpleNamespace(sym=sym, q_stored=np.array([[0., 0., 0.], [1 / 6, 1 / 3, 7 / 8]]))
    with pytest.raises(ValueError, match="GATE epsmat_project_q_coverage"):
        ee.import_q_plan(src, {"epsmat": {"qpts": np.array([[1 / 6, 1 / 3, 1 / 8]])}})
    static = {"freqs/freq_dep": 0, "freqs/freqs": np.zeros((1, 2))}
    hl = {"freqs/freq_dep": 1, "freqs/freqs": np.zeros((1, 2))}
    ff = {"freqs/freq_dep": 2, "freqs/freqs": np.array([[0., 0.], [1.0, 0.], [2.0, 0.]])}
    gn = {"freqs/freq_dep": 3, "freqs/freqs": np.array([[0., 0.], [0., 27.2114]])}
    rows = ee.projection_frequencies({"eps0mat": gn, "epsmat": gn})
    assert [r.dataset for r in rows] == ["W0_qmunu", "Wp_qmunu"]
    assert abs(rows[1].omega_ry - 2j) < 1e-5
    assert [r.dataset for r in ee.projection_frequencies({"eps0mat": static})] == ["W0_qmunu"]
    assert [r.dataset for r in ee.projection_frequencies({"eps0mat": hl, "epsmat": hl})] == ["W0_qmunu"]
    assert [r.dataset for r in ee.projection_frequencies({"eps0mat": ff, "epsmat": ff})] == ["W0_qmunu"]
    with pytest.raises(ValueError, match="GATE epsmat_project_freqs_differ"):
        ee.projection_frequencies({"eps0mat": gn, "epsmat": static})
    with pytest.raises(ValueError, match="GATE epsmat_project_freq_dep"):
        ee.projection_frequencies({"eps0mat": {"freqs/freq_dep": 4, "freqs/freqs": np.zeros((1, 2))}})
    with pytest.raises(ValueError, match="GATE epsmat_project_freqs"):
        ee.projection_frequencies({"eps0mat": {"freqs/freq_dep": 2, "freqs/freqs": np.array([[1.0, 0.]])}})
    real_axis = {"freqs/freq_dep": 3, "freqs/freqs": np.array([[0., 0.], [27.2114, 0.]])}
    with pytest.raises(ValueError, match="GATE epsmat_project_freqs"):
        ee.projection_frequencies({"eps0mat": real_axis})


def test_reader_serves_projected_rows_and_refuses_others(tmp_path, monkeypatch):
    """``read_projected_screening`` returns the stamped rows and heads; another W0 source,
    another frequency or a missing probe refuses by name."""
    import h5py
    from file_io import restart_bundle as rb
    mesh = _cpu_mesh()
    monkeypatch.setattr(rb, "_require_current", lambda f: None)
    rng = np.random.default_rng(3)
    nq, nmu = 3, 6
    W0 = rng.standard_normal((nq, nmu, nmu)) + 1j * rng.standard_normal((nq, nmu, nmu))
    Wp = rng.standard_normal((nq, nmu, nmu)) + 0j
    path = tmp_path / "isdf_tensors_6.h5"
    with h5py.File(path, "w") as f:
        f["V_qmunu"] = np.zeros((nq, nmu, nmu), np.complex128)
        for name, arr, om in (("W0_qmunu", W0, 0.0), ("Wp_qmunu", Wp, 2.0)):
            f[name] = arr
            f[name].attrs.update({"W0_source": "bgw_epsmat", "omega_ry_re": 0.0,
                                  "omega_ry_im": om, "bgw_reference": "/x", "bgw_files": "[]"})
        d = f.create_dataset("bgw_epsinv_head", data=np.array([0.08 + 0j, 0.5 + 0j]))
        d.attrs["omega_ry_re"] = np.zeros(2)
        d.attrs["omega_ry_im"] = np.array([0.0, 2.0])
    W, heads, _ = rb.read_projected_screening(str(path), {"static": 0j, "probe": 2j}, mesh,
                                              wedge=False)
    assert np.allclose(np.asarray(W["static"])[:, :nmu, :nmu], W0)
    assert np.allclose(np.asarray(W["probe"])[:, :nmu, :nmu], Wp)
    assert heads == {"static": 0.08 + 0j, "probe": 0.5 + 0j}
    with pytest.raises(ValueError, match="GATE screening_source_frequency"):
        rb.read_projected_screening(str(path), {"probe": 2.5j}, mesh, wedge=False)
    with h5py.File(path, "a") as f:
        f["W0_qmunu"].attrs["W0_source"] = "lorrax"
        del f["Wp_qmunu"]
    with pytest.raises(ValueError, match="GATE screening_source_provenance"):
        rb.read_projected_screening(str(path), {"static": 0j}, mesh, wedge=False)
    with pytest.raises(ValueError, match="GATE screening_source_dataset"):
        rb.read_projected_screening(str(path), {"probe": 2j}, mesh, wedge=False)


# ==========================================================================
# Source: tests/test_epsmat_theta_basis_cpu.py
# ==========================================================================
from types import SimpleNamespace as NS

import numpy as np
import pytest


def fixture(*, noise=1.e-6, trs=True, half=False):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw import epsmat_export as ee
    jax.config.update("jax_enable_x64", True)
    mesh = Mesh(np.array(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    q = np.array([[0., 0., 0.], [-.5, 0., 0.]]) if half else np.array(
        [[0., 0., 0.], [1./3, 0., 0.], [-1./3, 0., 0.]])
    gx = [0, 1, 2, -1] if half else [0, 1, -1, 2, -2]
    miller = np.column_stack([gx, np.zeros((len(gx), 2), int)])
    partner = np.array([1, 0, 3, 2] if half else [0, 2, 1, 4, 3])
    v = np.array([.7, .7, 1.3, 1.3] if half else [0., .7, .7, 1.3, 1.3])
    rng = np.random.default_rng(904)
    raw = rng.normal(size=(4, len(gx))) + 1j*rng.normal(size=(4, len(gx)))
    even = .5*(raw+raw[:, partner].conj())
    raw_noise = rng.normal(size=raw.shape) + 1j*rng.normal(size=raw.shape)
    Z = even + noise*.5*(raw_noise-raw_noise[:, partner].conj())
    gram = (Z.conj()*v[None])@Z.T
    V = gram.real if trs else gram
    chi = -np.eye(4)*(.2/np.linalg.eigvalsh(V).max())
    Wc = V@chi@V
    def operation_rows(rows):
        rows = np.asarray(rows)
        anti = rows.astype(bool)
        return (np.where(anti[..., None, None], -np.eye(3, dtype=int), np.eye(3, dtype=int)),
                np.zeros(rows.shape+(3,)), anti)
    from symmetry_maps import SymMaps
    sym = NS(trs_allowed=trs, q_irr_full_idx=np.arange(len(q)),
        active_symmetry_rows=np.arange(2 if trs else 1), operation_rows=operation_rows)
    sym.reciprocal_phase = lambda row, carriers: SymMaps.reciprocal_phase(sym, row, carriers)
    tables = NS(irr_idx_q=np.arange(len(q)), sym_idx_q=np.zeros(len(q), int),
                n_sym_spatial=1)
    src = NS(q_tables=tables, q_full=q, q_stored=q, kgrid=(len(q), 1, 1), sym=sym,
        zeta=NS(gvecs=lambda **_k: miller[None], ngk_valid=lambda **_k: np.array([len(gx)])),
        eigh=ee.eigh_plan(mesh, 4), n_mu=4)
    put = lambda a, spec: jax.device_put(np.asarray(a), NamedSharding(mesh, spec))
    arrays = (put(V[None].astype(complex), P(None, "x", "y")),
              put((V+Wc)[None].astype(complex), P(None, "x", "y")),
              put(Z[None], P(None, ("x", "y"), None)))
    return ee, src, mesh, arrays, even, v, Wc


def test_theta_even_basis_strict_metric_and_plane_wave_roundtrip(monkeypatch):
    ee, src, mesh, arrays, even, v, Wc = fixture()
    monkeypatch.setattr(ee, "read_q_rows", lambda *_a, **_k: arrays)
    monkeypatch.setattr(ee, "lorrax_v", lambda *_a: v)
    Z, _B, _K, chi, _V, _Wc, diag = ee.q_algebra(src, 0, mesh, rcond=1.e-8)
    np.testing.assert_allclose(np.asarray(Z)[0], even, atol=1.e-15, rtol=1.e-14)
    assert diag["err_v"] < ee.V_RECONSTRUCTION_TOL
    assert diag["zeta_anti_theta_removed"][0] > 1.e-8
    raw = np.asarray(arrays[2])[0]
    raw_gram = (raw.conj()*v[None])@raw.T
    assert np.linalg.norm(raw_gram-np.asarray(arrays[0])[0])/np.linalg.norm(raw_gram) > 1.e-8
    face = ee.zeta_face(Z, np.arange(len(v)), mesh=mesh, n_pad=len(v))
    block, _diagonal = ee.epsinv_block(face, chi, v, mesh=mesh, n_valid=len(v))
    back = np.asarray(ee.project_block(block, face, v, mesh=mesh,
                                     n_valid=len(v), drop_head=False))[0]
    np.testing.assert_allclose(back, Wc, atol=2.e-11, rtol=1.e-9)


def test_large_odd_basis_metric_refuses_at_unchanged_gate(monkeypatch):
    ee, src, mesh, arrays, _even, v, _Wc = fixture(noise=.1)
    monkeypatch.setattr(ee, "read_q_rows", lambda *_a, **_k: arrays)
    monkeypatch.setattr(ee, "lorrax_v", lambda *_a: v)
    with pytest.raises(ValueError, match="epsmat_v_reconstruction"):
        ee.q_algebra(src, 0, mesh, rcond=1.e-8)


def test_nonfixed_magnetic_and_independent_rows_keep_original_basis():
    ee, src, mesh, arrays, _even, _v, _Wc = fixture()
    original = arrays[2]
    def forbidden(*_args):
        raise AssertionError("No Θ image is allowed for this row")
    src.sym.operation_rows = forbidden
    assert ee.fixed_q_zeta_basis(src, 1, original, mesh=mesh) == (original, None)
    src.sym.trs_allowed = False
    src.sym.active_symmetry_rows = np.array([0])
    assert ee.fixed_q_zeta_basis(src, 0, original, mesh=mesh) == (original, None)
    src.q_tables = None
    assert ee.fixed_q_zeta_basis(src, 0, original, mesh=mesh) == (original, None)


def test_half_grid_fixed_q_uses_typed_umklapp_and_missing_partner_refuses():
    ee, src, mesh, arrays, even, _v, _Wc = fixture(half=True)
    result, removed = ee.fixed_q_zeta_basis(src, 1, arrays[2], mesh=mesh)
    np.testing.assert_allclose(np.asarray(result)[0], even, atol=1.e-15, rtol=1.e-14)
    assert np.asarray(removed)[0] > 1.e-8
    bad = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    src.zeta.gvecs = lambda **_k: bad[None]
    with pytest.raises(ValueError, match="epsmat_theta_sphere"):
        ee.fixed_q_zeta_basis(src, 1, arrays[2], mesh=mesh)


# ==========================================================================
# Source: tests/test_eqp_fullzone_cpu.py
# ==========================================================================
import os
from types import SimpleNamespace

import numpy as np
import pytest

from file_io.restart_bundle import (
    EQP_STAR_SPREAD_TOL_EV, _eqp_on_full_bz, apply_eqp_corrections,
    read_bgw_eqp)
from gw.eqp_bgw import write_bgw_eqp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WFN = os.path.join(HERE, "hsuite", "fixture_na", "WFN.h5")
RY = 13.6056980659          # apply_eqp_corrections' default ry_to_ev
NB_DFT, NB_EQP = 8, 6       # the file covers fewer bands than the spectrum


@pytest.fixture(scope="module")
def case():
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import (reduce_full_bz_to_file_wedge,
                               unfold_file_wedge_to_full_bz)
    from wfn_loader import WfnLoader

    sym = WfnLoader(WFN).symmetry()
    assert int(sym.nk_red) < int(sym.nk_tot)
    rng = np.random.default_rng(20261020)
    e_w = np.sort(rng.uniform(-5.0, 10.0, (int(sym.nk_red), NB_DFT)), axis=1)
    q_w = e_w[:, :NB_EQP] + rng.uniform(-0.5, 0.5, (int(sym.nk_red), NB_EQP))
    k_full = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    return SimpleNamespace(
        sym=sym, rng=rng, k_full=k_full,
        k_wedge=np.asarray(reduce_full_bz_to_file_wedge(sym, k_full)),
        e_wedge=e_w, q_wedge=q_w,
        e_full=np.asarray(unfold_file_wedge_to_full_bz(sym, e_w)),
        q_full=np.asarray(unfold_file_wedge_to_full_bz(sym, q_w)),
        unfold=unfold_file_wedge_to_full_bz)


def _deck(tmp_path):
    path = tmp_path / "deck.in"
    path.write_text(f"[cohsex]\nwfn_file = {WFN}\n")
    return str(path)


def _write(path, kpts, e_dft, e_qp):
    write_bgw_eqp(str(path), kpts, e_dft[:, :NB_EQP], e_qp, band_offset=0)
    return str(path)


def _pre_fix_rule(case, sym, enk_ry, eqp_file):
    """The reader before this change: every k takes its star parent's block."""
    _k, _d, q, _off = read_bgw_eqp(eqp_file)
    block = np.asarray(case.unfold(sym, q))[:, :NB_EQP]
    out = enk_ry.copy()
    out[:, :NB_EQP] = np.where(~np.isnan(block), block / RY, out[:, :NB_EQP])
    return out


def _k_off_its_parent(sym):
    """A full-BZ k whose star parent is another k: the pre-fix rule drops its block."""
    irr = _full_zone_wfn(sym).irr_idx_k
    return int(np.flatnonzero(irr != np.arange(irr.size))[0])


def _full_zone_wfn(sym):
    """``sym`` as a WFN storing every full-BZ k would carry it (Si 8³ eqpA case).

    The file wedge is the full BZ, and each k's parent row is its star
    representative's own row, so the wedge unfold reads one block per star.
    """
    kf = np.asarray(sym.kirr_fullids, dtype=np.int32)
    return SimpleNamespace(
        unfolded_kpts=np.asarray(sym.unfolded_kpts),
        irr_idx_k=kf[np.asarray(sym.irr_idx_k)],
        sym_idx_k=np.asarray(sym.sym_idx_k),
        sym_mats_k=np.asarray(sym.sym_mats_k),
        nk_tot=int(sym.nk_tot), nk_red=int(sym.nk_tot),
        kirr_fullids=np.arange(int(sym.nk_tot), dtype=np.int32))


def test_readers_agree_wedge_unfold_and_full_zone_blocks(case, tmp_path):
    """The routes that must agree on which QP block lands on which k.

    A wedge file is applied exactly as the pre-fix rule did (bit for bit); a
    symmetric full-zone file, shuffled and shifted by G, equals the unfold of
    the wedge file; and a full-zone file gives each k its own block, where
    the pre-fix wedge unfold would have read the star representative's block.
    """
    deck = _deck(tmp_path)
    enk = case.e_full / RY
    f_wedge = _write(tmp_path / "eqp_wedge.dat", case.k_wedge, case.e_wedge,
                     case.q_wedge)

    # Wedge file unchanged bit for bit.
    unfolded = apply_eqp_corrections(enk, f_wedge, deck)
    assert np.array_equal(unfolded, _pre_fix_rule(case, case.sym, enk, f_wedge))
    assert np.array_equal(unfolded[:, NB_EQP:], enk[:, NB_EQP:])

    # Symmetric full-zone file equals the unfold.
    nk = case.k_full.shape[0]
    perm = case.rng.permutation(nk)
    shift_g = case.rng.integers(-1, 2, (nk, 3))
    f_full = _write(tmp_path / "eqp_full.dat", case.k_full[perm] + shift_g,
                    case.e_full[perm], case.q_full[perm])
    per_k = apply_eqp_corrections(enk, f_full, deck)
    assert float(np.max(np.abs(per_k - unfolded))) <= 1.0e-12

    # Each k gets its own block (control: the pre-fix wedge unfold drops it).
    fz = _full_zone_wfn(case.sym)
    k_star = _k_off_its_parent(case.sym)
    q = case.q_full.copy()
    q[k_star, 2] += 0.4 * EQP_STAR_SPREAD_TOL_EV       # under the gate
    f = _write(tmp_path / "eqp_own.dat", case.k_full, case.e_full, q)
    _k, _d, q_file, _off = read_bgw_eqp(f)
    got = _eqp_on_full_bz(fz, f, case.e_full)
    assert np.array_equal(got, q_file)
    old = np.asarray(case.unfold(fz, q_file))
    assert abs(old[k_star, 2] - got[k_star, 2]) > 0.3 * EQP_STAR_SPREAD_TOL_EV



def test_eqp_writer_numeric_blocks_precede_metadata_and_roundtrip(tmp_path):
    """BGW's numeric-first reader reaches all nine k blocks before metadata."""
    import itertools

    k = np.array(list(itertools.product(range(3), range(3), range(1)))) / [3, 3, 1]
    dft = np.arange(9 * 4, dtype=float).reshape(9, 4) / 64 - 2
    qp = dft + np.arange(9)[:, None] / 16 + .125
    path = tmp_path / "eqp.dat"
    write_bgw_eqp(str(path), k, dft, qp, band_offset=20,
                  comments=("full-zone diagnostic",))
    records = iter(path.read_text().splitlines())
    # Like Common/eqpcor.f90: a numeric read, with no comment-skipping rule.
    for ik in range(9):
        header = next(records).split()
        np.testing.assert_allclose(np.asarray(header[:3], float), k[ik], atol=5e-10)
        assert int(header[3]) == 4
        for ib in range(4):
            row = next(records)
            assert int(row[:8]) == 1 and int(row[8:16]) == 21 + ib
            assert float(row[16:31]) == dft[ik, ib]
            assert float(row[31:46]) == qp[ik, ib]
    footer = list(records)
    assert footer[0].startswith("# Generated by LORRAX ")
    assert footer[-1] == "# full-zone diagnostic"
    assert all(line.startswith("#") for line in footer)
    k_read, dft_read, qp_read, offset = read_bgw_eqp(str(path))
    np.testing.assert_allclose(k_read, k, atol=5e-10)
    np.testing.assert_array_equal(dft_read, dft)
    np.testing.assert_array_equal(qp_read, qp)
    assert offset == 20


# ==========================================================================
# Source: tests/test_eqp_receipt_file_rows_cpu.py
# ==========================================================================
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io import read_eqp_assembly_receipt
from file_io import sigma_output as so


def test_file_wedge_receipt_reads_its_own_evaluation_energies(tmp_path):
    path = tmp_path / "sigma_mnk.h5"
    full = np.array([[i / 4, 0., 0.] for i in range(4)])
    rows = np.array([2, 0])
    energy = np.arange(8.).reshape(4, 2)
    with h5py.File(path, "w") as f:
        f["irr_idx_k"] = np.arange(4)
        f["sym_idx_k"] = np.zeros(4, dtype=int)
        f["kpoints_full_crys"] = full
        f[so.EQP_ASSEMBLY_EXPECTED_DATASET] = so.EQP_ASSEMBLY_SCHEMA_VERSION
        f["sigma_c_kij_ev"] = np.zeros((2, 4, 2, 2), complex)
        f[so.SIGMA_EVAL_DATASET] = energy
        for name in ("sigma_c_kij_ev", so.SIGMA_EVAL_DATASET):
            f[name].attrs.update(k_storage="ibz", k_storage_version=1, n_sym_spatial=1)
        f["sigma_c_kij_ev"].attrs[so.SIGMA_OPERATOR_STATE_ATTR] = so.SIGMA_OPERATOR_STATE_RAW
        f["sigma_c_kij_ev"].attrs[so.SIGMA_OPERATOR_STATE_VERSION_ATTR] = so.SIGMA_OPERATOR_STATE_VERSION
    val = energy[rows]
    assembly = SimpleNamespace(
        kpoints_irr_frac=full[rows], band_offset=0, z_factor=np.ones_like(val),
        hartree_diag_ev=val, sigma_x_diag_ev=val, sigma_c_at_dft_diag_ev=val,
        sigma_c_on_shell=np.stack([val] * 4), sigma_c_omega_diag_ev=None)
    options = dict(assembly=assembly, degeneracy_policy=so.EQP_ASSEMBLY_DEGENERACY_POLICIES[0],
                   degeneracy_tol_ry=1e-8, print_fn=None)
    with pytest.raises(ValueError, match="k_list_mismatch"):
        so.append_eqp_assembly_receipt_h5(path, file_wedge_full_bz_rows=rows[::-1], **options)
    so.append_eqp_assembly_receipt_h5(path, file_wedge_full_bz_rows=rows, **options)
    receipt = read_eqp_assembly_receipt(path)
    np.testing.assert_array_equal(receipt["file_wedge_full_bz_rows"], rows)
    np.testing.assert_array_equal(receipt["eval_energies_rel_ev"], val)
    # A raw star with no stored physical row for k=2 must still refuse.
    with h5py.File(path, "a") as f:
        del f[so.SIGMA_EVAL_DATASET]
        ds = f.create_dataset(so.SIGMA_EVAL_DATASET, data=energy[:2])
        ds.attrs.update(k_storage="ibz", k_storage_version=1, n_sym_spatial=1)
        f["irr_idx_k"][:] = [0, 1, 0, 1]
    with pytest.raises(ValueError, match="not stored rows"):
        read_eqp_assembly_receipt(path)


def test_midgap_ry_handles_metallic_kpoints_and_refuses_empty_side(tmp_path):
    """midgap_ry skips k-points with ifmax==0 or ifmax==nb instead of crashing on empty slices."""
    import h5py
    from file_io.bgw_epsmat import midgap_ry

    metal = tmp_path / "WFN_metal.h5"
    with h5py.File(metal, "w") as f:
        g = f.create_group("mf_header/kpoints")
        # 1 spin, 3 k-points, 4 bands: k=0 has 0 occ, k=1 has 2 occ, k=2 has all 4 occ.
        g["el"] = np.array([[[0.5, 0.8, 1.1, 1.4], [-0.4, 0.1, 0.3, 0.9], [-1.0, -0.5, -0.2, 0.0]]])
        g["ifmax"] = np.array([[0, 2, 4]], dtype=np.int32)
    # VBM over occ cells = max(0.1, 0.0) = 0.1; CBM over unocc cells = min(0.5, 0.3) = 0.3 -> mid = 0.2
    assert np.isclose(midgap_ry(str(metal), 4), 0.2)

    all_occ = tmp_path / "WFN_allocc.h5"
    with h5py.File(all_occ, "w") as f:
        g = f.create_group("mf_header/kpoints")
        g["el"] = np.array([[[-1.0, -0.5, 0.0, 0.2]]])
        g["ifmax"] = np.array([[4]], dtype=np.int32)
    with pytest.raises(ValueError, match="no unoccupied bands"):
        midgap_ry(str(all_occ), 4)


def test_coulomb_gram_g_strip_tiling_matches_unstripped():
    """G-strip tiled coulomb_gram and coulomb_gram_from_z match unstripped Gram to machine precision."""
    from gw import epsmat_export as ee

    mesh = _mesh()
    rng = np.random.default_rng(1214)
    mu_pad, ngk = 16, 44
    z_host = (rng.standard_normal((1, mu_pad, ngk)) + 1j * rng.standard_normal((1, mu_pad, ngk))) / np.sqrt(ngk)
    v_host = rng.uniform(0.1, 5.0, ngk)
    z_dev = jax.device_put(z_host, NamedSharding(mesh, P(None, ("x", "y"), None)))
    p = int(mesh.shape["x"])
    n_pad = -(-ngk // p) * p
    v_pad = np.zeros(n_pad, dtype=np.float64)
    v_pad[:ngk] = v_host
    zf = ee.zeta_face(z_dev, np.arange(ngk), mesh=mesh, n_pad=n_pad)

    ref = np.asarray(ee.coulomb_gram(zf, v_pad, mesh=mesh, strip_bytes=1 << 30))
    got_zf = np.asarray(ee.coulomb_gram(zf, v_pad, mesh=mesh, strip_bytes=512))
    got_z = np.asarray(ee.coulomb_gram_from_z(z_dev, np.arange(ngk), v_host, mesh=mesh, strip_bytes=512))
    np.testing.assert_allclose(got_zf, ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got_z, ref, rtol=1e-13, atol=1e-13)

    # export_price is O(1) in N_q and bounds one 1-q face envelope.
    pr = ee.export_price(mu_pad=4096, n_pad=4096, ngk_max=65536, ranks=4)
    assert pr.bytes() > 0 and pr.bytes() < 8 * (1 << 30)
