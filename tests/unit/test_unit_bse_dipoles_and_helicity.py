"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bse_dipoles_and_helicity.py``.

Covers: test_bse_kgrid_dipoles_cpu, test_bse_helicity_cpu, test_bse_q0_head_exact_overlap, test_stored_velocity_window_cpu.
"""

# ==========================================================================
# Source: tests/test_bse_kgrid_dipoles_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from bandstructure.bse_setup import compute_wfns_fi  # noqa: E402
from bse.absorption_common import window_dipoles  # noqa: E402
from bse.bse_densify import (DENSIFIED_POSITION_FORM,  # noqa: E402
                             _position_from_velocity_rule, densified_dipoles)
from ffi.fft import xla_reference  # noqa: E402
from isdf.galerkin import NodalInterp  # noqa: E402

KC, KF = (6, 6, 1), (9, 9, 1)          # non-nested: 3x3 shared points
ONSITE = np.r_[np.linspace(-1.6, -0.7, 4), np.linspace(0.6, 1.5, 4), 5.0, 5.3]
NB, B_MIN, B_MAX, N_VAL = 8, 2, 6, 2   # fitted window, BSE window, valence rows
NV, LO, HI = N_VAL, B_MIN, B_MAX
HOP, SHIFT = 0.02, 0.1                 # smooth model and QP shifts of test 3


def _mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices "
                    "(XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _model(seed=3, hop=0.05):
    rng = np.random.default_rng(seed)
    m = len(ONSITE)
    a = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    h = {(0, 0): np.diag(ONSITE) + 0.02 * (a + a.conj().T)}
    for r in ((1, 0), (0, 1), (1, 1), (1, -1)):
        b = hop * (rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m)))
        h[r], h[(-r[0], -r[1])] = b, b.conj().T
    return h


def _grid(n):
    axes = [np.arange(v) / v for v in n]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return (g + 0.5) % 1.0 - 0.5


def _states(h, kpts, phases=None):
    """C (nk, NB, M) = ⟨orbital|ψ⟩, E (nk, NB), v (nk, 3, NB, NB) = ⟨m|∂H|n⟩."""
    cs, es, vs = [], [], []
    for i, k in enumerate(kpts):
        hk = sum(np.exp(2j * np.pi * (k[0] * r[0] + k[1] * r[1])) * x
                 for r, x in h.items())
        dk = [sum(1j * r[a] * np.exp(2j * np.pi * (k[0] * r[0] + k[1] * r[1])) * x
                  for r, x in h.items()) for a in (0, 1)]
        e, u = np.linalg.eigh(hk)
        u = u[:, :NB] * (np.ones(NB) if phases is None else phases[i])[None]
        vk = np.stack([u.conj().T @ d @ u for d in dk] + [np.zeros((NB, NB))])
        cs.append(u.T); es.append(e[:NB]); vs.append(vk)
    return np.array(cs), np.array(es), np.array(vs)


def _sym(kpts):
    nk = len(kpts)
    return SimpleNamespace(
        irr_idx_k=np.arange(nk), sym_idx_k=np.zeros(nk, np.int32),
        sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk, nk_tot=nk,
        unfolded_kpts=np.asarray(kpts),
        cartesian_action=lambda rows, axial, time_odd: np.broadcast_to(
            np.eye(3), (len(np.asarray(rows)), 3, 3)))


def _nodes(c):
    """The toy's orbitals as co-located nodes; their nodal values are ``c``."""
    m = int(c.shape[2])
    return NodalInterp(jnp.asarray(c), np.zeros((m, 3)),
                       np.diag([1.0, 1.0, 10.0]), 2, 1)


def _densify(mesh, c, e, v, *, fh_energies=None, e_file=None, q_perm=None,
             gate_energies=None, band_offset=0, **kw):
    """``compute_wfns_fi`` + ``densified_dipoles`` on the toy, XLA backend.

    The rank axis is zero-padded to the mesh (the Galerkin carrier), as in
    :func:`_densify_qp`: ``compute_wfns_fi(return_coeffs=True)`` refuses a rank
    that does not divide over the mesh ranks, and the toy has ten orbitals.
    """
    kc = _grid(KC)
    c = np.pad(c, ((0, 0), (0, 0), (0, (-c.shape[2]) % int(mesh.size))))
    e_fh = e if fh_energies is None else fh_energies
    metadata_e = e if e_file is None else e_file
    if band_offset:
        metadata_e = np.concatenate((np.full((len(e), band_offset), -100.),
                                     metadata_e, np.full((len(e), 1), 100.)), axis=1)
    nodes = _nodes(c)
    with xla_reference():
        fine = compute_wfns_fi(
            ctilde=jnp.asarray(c), B_at_mu=nodes,
            enk_sigma=jnp.asarray(e_fh.T),
            kgrid_co=KC, kgrid_fine=KF, band_window_fi=(B_MIN, B_MAX),
            mesh_xy=mesh, return_coeffs=True)
        if q_perm is not None:
            fine.q_frac = fine.q_frac[q_perm]
        dip = densified_dipoles(
            (v, metadata_e, "toy dH/dk", "toy.h5"),
            sym=_sym(kc), fh_energies=e_fh if gate_energies is None else gate_energies,
            basis=SimpleNamespace(ctilde=jnp.asarray(c),
                                  band_range=(band_offset, band_offset+NB),
                                  basis_at_nodes=nodes),
            fine=fine, coarse_grid=KC, n_val=N_VAL, window_start=B_MIN,
            a_band_index=None,
            mesh_xy=mesh, log_fn=lambda *a: None, **kw)
    return dip, fine


def _exact_rotated(h, fine):
    """Exact d at the fine q, rotated into the densified states' own gauge."""
    ce, ee, ve = _states(h, fine.q_frac)
    lo, hi = B_MIN, B_MAX
    de = ee[:, lo + N_VAL:hi, None] - ee[:, None, lo:lo + N_VAL]
    dx = ve[:, :, lo + N_VAL:hi, lo:lo + N_VAL] / de[:, None]
    # The carrier's padded rank rows hold no orbital: keep the toy's own.
    w = np.einsum("qna,qam->qnm", ce[:, lo:hi].conj(),
                  np.asarray(fine.coeffs_fi)[:, :ce.shape[2]])
    return np.einsum("qcd,qxce,qef->xqdf", w[:, N_VAL:, N_VAL:].conj(), dx,
                     w[:, :N_VAL, :N_VAL]), dx


def _rel(a, b):
    return float(np.abs(a - b)[:2].max() / np.abs(b)[:2].max())


def test_on_grid_identity_and_off_grid_dipoles():
    mesh, h = _mesh(), _model()
    kc = _grid(KC)
    c, e, v = _states(h, kc, phases=np.exp(2j * np.pi * np.random.default_rng(
        11).random((np.prod(KC), NB))))
    dip, fine = _densify(mesh, c, e, v)
    assert dip["n_on_grid"] == 9 and dip["on_grid_rel"] < 1e-12
    ref, _ = _exact_rotated(h, fine)
    assert dip["d_alpha"].shape == (3, np.prod(KF), B_MAX - B_MIN - N_VAL, N_VAL)
    # The htransform's own interpolation error on this 6x6 toy is ~1%.
    assert _rel(dip["d_alpha"], ref) < 0.02
    assert np.all(dip["de_cv"] > 0)

    # A permuted fine q list fires the on-grid gate.
    perm = np.roll(np.arange(np.prod(KF)), 1)
    with pytest.raises(ValueError, match="GATE densified_dipole_on_grid"):
        _densify(mesh, c, e, v, q_perm=perm)

    # A QP ladder that moves a band across the window edge at a shared k.
    # The fH's own order picks the window there (MoS2 9x9 eqp1 at Gamma swaps
    # DFT bands 18-19 out of [18, 34) for 16-17), so the on-grid state
    # identity reads the window rows from ``fh_energies``; the red twin hands
    # the gate the DFT order and must fire.
    i0 = int(np.flatnonzero(np.all(np.abs(kc) < 1e-12, axis=1))[0])
    e_qp = e.copy()
    e_qp[i0, B_MIN - 1], e_qp[i0, B_MIN] = e[i0, B_MIN] + 0.02, e[i0, B_MIN - 1]
    assert list(np.argsort(e_qp[i0])[B_MIN:B_MAX]) != list(range(B_MIN, B_MAX))
    dip, _ = _densify(mesh, c, e, v, fh_energies=e_qp)
    assert dip["n_on_grid"] == 9
    assert dip["on_grid_state_dev"] < 1e-8 and dip["on_grid_rel"] < 1e-12
    with pytest.raises(ValueError, match="GATE densified_dipole_on_grid"):
        _densify(mesh, c, e, v, fh_energies=e_qp, gate_energies=e)


def _densify_qp(mesh, c, c_qp, e, e_qp, v, *, state_rows=True, rotated_nodes=True):
    """The densifier's QP route on the toy: fH on C_QP / E_QP and the QP states at
    the nodes (the back-map targets), velocity on C / E with the DFT nodes.

    The rank axis is zero-padded to the mesh (the Galerkin carrier).  The toy's
    orbitals are its nodes, so the node states are the compact rows.
    """
    kc = _grid(KC)
    pad = (-c.shape[2]) % int(mesh.size)
    c, c_qp = (np.pad(x, ((0, 0), (0, 0), (0, pad))) for x in (c, c_qp))
    nodes = _nodes(c)
    with xla_reference():
        fine = compute_wfns_fi(
            ctilde=jnp.asarray(c_qp), B_at_mu=_nodes(c_qp) if rotated_nodes else nodes,
            enk_sigma=jnp.asarray(e_qp.T),
            kgrid_co=KC, kgrid_fine=KF, band_window_fi=(B_MIN, B_MAX),
            mesh_xy=mesh, return_coeffs=True)
        dip = densified_dipoles(
            (v, e, "toy dH/dk", "toy.h5"), sym=_sym(kc), fh_energies=e_qp,
            basis=SimpleNamespace(ctilde=jnp.asarray(c), band_range=(0, NB),
                                  basis_at_nodes=nodes),
            fine=fine, coarse_grid=KC, n_val=N_VAL, window_start=B_MIN,
            a_band_index=None, mesh_xy=mesh, log_fn=lambda *a: None,
            qp_states=True,
            state_ctilde=jnp.asarray(c_qp) if state_rows else None)
    return dip, fine


def test_qp_rotated_compact_states_keep_the_dft_velocity():
    """``qp_rotations_file`` under ``kgrid_fine``: the fH takes C_QP = Uᵀ C (the
    production ``fh_interp`` overlay) and the velocity stays in its DFT rows.

    Cᵀ v C* = C_QPᵀ (Uᴴ v U) C_QP* for a unitary U, so the operator image needs no
    rotation.  At the shared k the fine states are the QP states with E_QP, and
    for a U inside the window's valence and conduction spans the r-form dipoles
    are the DFT ones rotated by U.  A U that mixes a band across the window edge
    passes the on-grid state identity against the QP rows and fires it against
    the DFT rows (the red twin).  A U across the gap gives fine psi at the shared
    k in the QP valence and conduction spans separately; with the unrotated
    states at the back-map targets (the red twin) psi stays the DFT orbitals.
    """
    from bandstructure.fh_interp import _apply_qp_block_to_compact_state
    mesh, h = _mesh(), _model()
    kc = _grid(KC)
    nk = len(kc)
    c, e, v = _states(h, kc)
    e_qp = e + SHIFT * (np.arange(NB) >= B_MIN + N_VAL)[None, :]
    for pairs, crosses in (([(2, 3, 0.4), (4, 5, 0.3)], False),
                           ([(1, 2, 0.35), (4, 5, 0.3)], True),
                           ([(3, 4, 0.3)], "gap")):
        U = np.tile(np.eye(NB, dtype=complex), (nk, 1, 1))
        for a, b, t in pairs:
            U[:, a, a] = U[:, b, b] = np.cos(t)
            U[:, a, b] = -np.exp(-0.7j) * np.sin(t)
            U[:, b, a] = np.exp(0.7j) * np.sin(t)
        np.testing.assert_allclose(np.einsum("kmn,kml->knl", U.conj(), U),
                                   np.tile(np.eye(NB), (nk, 1, 1)), atol=1e-14)
        c_qp, _ = _apply_qp_block_to_compact_state(
            jnp.asarray(c), jnp.asarray(e.T), jnp.asarray(U), jnp.asarray(e_qp),
            band_offset=0)
        c_qp = np.asarray(c_qp)
        v_qp = np.einsum("kmn,kxmp,kpl->kxnl", U.conj(), v, U)
        np.testing.assert_allclose(
            np.einsum("kma,kxmp,kpb->kxab", c_qp, v_qp, c_qp.conj()),
            np.einsum("kma,kxmp,kpb->kxab", c, v, c.conj()), atol=1e-13)
        dip, fine = _densify_qp(mesh, c, c_qp, e, e_qp, v)
        assert dip["n_on_grid"] == 9
        assert dip["on_grid_state_dev"] < 1e-8 and dip["on_grid_rel"] < 1e-12
        hit = [(i, np.flatnonzero(np.all(np.abs((kc - q + 0.5) % 1.0 - 0.5) < 1e-8,
                                         axis=1))) for i, q in enumerate(fine.q_frac)]
        shared = [i for i, j in hit if j.size]
        ko = [int(j[0]) for _, j in hit if j.size]
        np.testing.assert_allclose(np.asarray(fine.enk_full)[shared],
                                   np.sort(e_qp[ko], axis=1)[:, B_MIN:B_MAX], atol=1e-10)
        if crosses == "gap":
            def spans(f):
                psi = np.asarray(f.psi_rmu_Y)[shared][:, :, 0, :c.shape[2]]
                o = np.einsum("qna,qma->qnm", c_qp[ko, B_MIN:B_MAX].conj(), psi)
                return [np.linalg.svd(o[:, sl, sl], compute_uv=False)
                        for sl in (slice(0, N_VAL), slice(N_VAL, None))]
            for sv in spans(fine):
                np.testing.assert_allclose(sv, 1.0, atol=1e-8)
            _, twin = _densify_qp(mesh, c, c_qp, e, e_qp, v, rotated_nodes=False)
            assert min(float(sv.min()) for sv in spans(twin)) < 0.99
            continue
        if crosses:
            with pytest.raises(ValueError, match="GATE densified_dipole_on_grid"):
                _densify_qp(mesh, c, c_qp, e, e_qp, v, state_rows=False)
            continue
        cf = np.asarray(fine.coeffs_fi)[shared][:, :c.shape[2]]
        w = np.einsum("qna,qam->qnm", c[ko, B_MIN:B_MAX].conj(), cf)
        de = e[ko, B_MIN + N_VAL:B_MAX, None] - e[ko, None, B_MIN:B_MIN + N_VAL]
        dx = v[ko][:, :, B_MIN + N_VAL:B_MAX, B_MIN:B_MIN + N_VAL] / de[:, None]
        ref = np.einsum("qcd,qxce,qef->xqdf", w[:, N_VAL:, N_VAL:].conj(), dx,
                        w[:, :N_VAL, :N_VAL])
        assert _rel(np.asarray(dip["d_alpha"])[:, shared], ref) < 1e-8


def test_kgrid_fine_refuses_a_zero_head():
    """GATE kgrid_fine_zero_head fires on a head-off ISDF tensor file and passes a head-on one."""
    from bse.bse_loading import refuse_zero_head_densify
    with pytest.raises(ValueError, match="GATE kgrid_fine_zero_head"):
        refuse_zero_head_densify(0.0, (8, 8, 8))
    refuse_zero_head_densify(363.144629, (8, 8, 8))


# ==========================================================================
# Source: tests/test_bse_helicity_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from bandstructure.bse_setup import compute_wfns_fi  # noqa: E402
from bse.absorption_common import (exciton_dipole_projections,  # noqa: E402
                                   helicity_table_lines, inplane_helicity,
                                   slice_dipole_to_bse_window)
from bse.bse_densify import densified_dipoles  # noqa: E402
from ffi.fft import xla_reference  # noqa: E402
from isdf.galerkin import NodalInterp  # noqa: E402

A1, A2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3.0) / 2.0])
HALF_NN = ((1, 0), (0, 1), (-1, 1))            # the other three are -n
ONSITE__bse_helicity = np.array([-2.0, -1.0, 1.0, 1.0, 4.0, 4.6])   # s_a s_b p_x p_y s_c s_d
P_ROWS = (2, 3)
B_Z = 0.15                                     # orbital Zeeman on the p shell
NB__bse_helicity, B_MIN__bse_helicity, B_MAX__bse_helicity, N_VAL__bse_helicity, N_OCC = 6, 0, 4, 2, 2  # window [0,4): 2 v, 2 c
KC__bse_helicity, KF__bse_helicity = (6, 6, 1), (9, 9, 1)                  # Γ, K, K' and 6 more shared
L_Z = np.zeros((6, 6), complex)
L_Z[2, 3], L_Z[3, 2] = -1j, 1j                 # L_z on (p_x, p_y)


def _mesh__bse_helicity():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices "
                    "(XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _lattice():
    """{n: H_n}: H(k) = Σ_n H_n exp(2πi k·n), n in lattice coordinates."""
    t_ss = {(0, 0): 0.05, (1, 1): -0.06, (0, 1): 0.02, (4, 4): 0.04,
            (5, 5): -0.03, (4, 5): 0.01, (1, 4): 0.02}
    t_sp = {0: 0.10, 1: 0.18, 4: 0.12, 5: 0.07}
    t_sigma, t_pi = 0.20, -0.06
    h0 = np.diag(ONSITE__bse_helicity).astype(complex) + B_Z * L_Z
    hop = {(0, 0): h0}
    for n in HALF_NN:
        d = n[0] * A1 + n[1] * A2
        u = d / np.linalg.norm(d)
        h = np.zeros((6, 6), complex)
        for (i, j), t in t_ss.items():
            h[i, j] = h[j, i] = t
        for i, t in t_sp.items():               # Slater-Koster s-p: odd in u
            for a, p in enumerate(P_ROWS):
                h[i, p], h[p, i] = t * u[a], -t * u[a]
        for a, p in enumerate(P_ROWS):
            for b, q in enumerate(P_ROWS):
                h[p, q] = (t_sigma * u[a] * u[b]
                           + t_pi * (float(a == b) - u[a] * u[b]))
        hop[n], hop[(-n[0], -n[1])] = h, h.conj().T
    return hop


def _grid__bse_helicity(n):
    axes = [np.arange(v) / v for v in n]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return (g + 0.5) % 1.0 - 0.5


def _states__bse_helicity(kpts, hop=None):
    """C (nk, NB, 6) = ⟨orbital|ψ⟩ᵀ, E (nk, NB), v (nk, 3, NB, NB) =
    ⟨m|∂H/∂k|n⟩ with Cartesian x, y (z = 0), and ⟨L_z⟩ (nk, NB)."""
    hop = _lattice() if hop is None else hop
    cs, es, vs, lz = [], [], [], []
    for k in kpts:
        ph = {n: np.exp(2j * np.pi * (k[0] * n[0] + k[1] * n[1])) for n in hop}
        hk = sum(ph[n] * h for n, h in hop.items())
        dk = [sum(1j * (n[0] * A1 + n[1] * A2)[a] * ph[n] * h
                  for n, h in hop.items()) for a in (0, 1)]
        e, u = np.linalg.eigh(hk)
        cs.append(u.T)
        es.append(e)
        vs.append(np.stack([u.conj().T @ d @ u for d in dk]
                           + [np.zeros((NB__bse_helicity, NB__bse_helicity))]))
        lz.append(np.real(np.einsum("an,ab,bn->n", u.conj(), L_Z, u)))
    return np.array(cs), np.array(es), np.array(vs), np.array(lz)


def _window_dipoles(e, v):
    """Native route: the dipole.h5 slice, d_t = ⟨ck|v̂|vk⟩/ΔE, (3, nk, nc, nv)."""
    cart = np.moveaxis(v, 1, 0)                          # (3, nk, nb, nb)
    delta = e[:, :, None] - e[:, None, :]
    return slice_dipole_to_bse_window(cart, delta, N_OCC, N_VAL__bse_helicity,
                                      B_MAX__bse_helicity - B_MIN__bse_helicity - N_VAL__bse_helicity)[0]


def _transition_dipoles(d_alpha):
    """⟨0|r|S⟩ of every single transition, through THE contraction."""
    _, nk, nc, nv = d_alpha.shape
    eye = np.eye(nk * nc * nv).reshape(nk * nc * nv, nk, nc, nv)
    return exciton_dipole_projections(eye, d_alpha)      # (N, 3)


def _assert_named_helicity(eta, lz_c):
    """Each Γ transition into p± is pure σ±: η = sign⟨L_z⟩ of its c state."""
    assert np.all(np.abs(np.abs(lz_c) - 1.0) < 1e-12), lz_c
    np.testing.assert_allclose(eta, np.sign(lz_c), atol=1e-10)


def _gamma():
    _, e, v, lz = _states__bse_helicity(np.zeros((1, 3)))
    d = _window_dipoles(e, v)                             # (3, 1, 2, 2)
    lz_c = np.repeat(lz[0, N_OCC:B_MAX__bse_helicity], N_VAL__bse_helicity)           # per (c, v), C order
    return _transition_dipoles(d), lz_c


def test_c3_toy_states_take_the_field_defined_labels_and_flips_fail():
    dip, lz_c = _gamma()
    i_plus, i_minus, eta = inplane_helicity(dip, 1)
    _assert_named_helicity(eta, lz_c)
    np.testing.assert_allclose(i_plus + i_minus,
                               (np.abs(dip[:, :2]) ** 2).sum(1), rtol=1e-12)
    assert np.all(i_plus[lz_c > 0] > 1e-3) and np.all(i_minus[lz_c < 0] > 1e-3)
    # The report table prints the same labels in its last column.
    rows = [line for line in helicity_table_lines(
        np.array([1.5, 1.6, 2.0, 2.1]), dip, 1) if line.strip().startswith("S0")]
    assert len(rows) == 4
    for row, lz in zip(rows, lz_c):
        assert row.rstrip().endswith("+1.0000" if lz > 0 else "-1.0000"), row
    # Red twins: I+ and I- swapped, or D conjugated (the <S|r|0> spelling).
    swapped = eta * -1.0
    conjugated = inplane_helicity(np.conj(dip), 1)[2]
    for bad in (swapped, conjugated):
        with pytest.raises(AssertionError):
            _assert_named_helicity(bad, lz_c)


# ==========================================================================
# Source: tests/test_bse_q0_head_exact_overlap.py
# ==========================================================================
import inspect

import numpy as np
import jax.numpy as jnp
import pytest

from bse.bse_head import _inject_q0_head, head_shifted_eps_c, q0_head_diagonal
from bse.bse_loading import load_bse_data_from_restart_sharded
from gw.head_correction import apply_q0_head_rank1_sharded

NK, NC, NV__bse_q0_head_exact_overlap, NS, NMU = 4, 3, 2, 2, 24
WHEAD, VHEAD, OMEGA = 4171.918465, 9304.681621, 702.20


def _fixture(seed=7):
    rng = np.random.default_rng(seed)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    psi_c = cplx(NK, NC, NS, NMU) / np.sqrt(NS * NMU)        # (k, c, s, mu)
    psi_v = cplx(NK, NV__bse_q0_head_exact_overlap, NS, NMU) / np.sqrt(NS * NMU)
    g0 = 1.0 + 0.3 * rng.standard_normal(NMU)                # zeta(0, mu, G=0)
    A = cplx(NC, NV__bse_q0_head_exact_overlap, NK)
    A /= np.linalg.norm(A)                                   # normalised exciton
    return psi_c, psi_v, g0, A


def _w_term_expectation(A, psi_c, psi_v, W0):
    """<A|W A> for the q=0 tile W0 alone (k' = k), make_w_term's formula."""
    T = np.einsum("kctm,kvsn,cvk->ktmsn", psi_c, psi_v.conj(), A)
    WA = np.einsum("kctm,kvsn,mn,ktmsn->cvk", psi_c.conj(), psi_v, W0, T) / NK
    return complex(np.vdot(A, WA))


def test_q0_head_content_is_exact_and_the_isdf_head_is_not():
    psi_c, psi_v, g0, A = _fixture()
    ref = WHEAD / (OMEGA * NK)                     # Ry, the exact head weight
    V0 = jnp.zeros((NMU, NMU), jnp.complex128)
    W_q = jnp.zeros((NMU, NMU, 2, 2, 1), jnp.complex128)
    g0j = jnp.asarray(g0, jnp.complex128)
    whead = jnp.asarray([WHEAD], jnp.complex128)

    # ISDF rank-1 head (the former whead injection): content != 1.
    _, W_isdf = apply_q0_head_rank1_sharded(V0, W_q, g0j, g0j, None, whead, OMEGA)
    c_isdf = _w_term_expectation(A, psi_c, psi_v, np.asarray(W_isdf[:, :, 0, 0, 0])) / ref
    O_c = np.einsum("m,kctm,kdtm->kcd", g0, psi_c.conj(), psi_c)   # ISDF <c|c'>
    O_v = np.einsum("m,kvsm,kwsm->kvw", g0, psi_v.conj(), psi_v)
    c_oo = np.einsum("cvk,kcd,kvw,dwk->", A.conj(), O_c, O_v.conj(), A)
    assert abs(c_isdf - c_oo) < 1e-12 * abs(c_oo)
    assert abs(c_isdf - 1.0) > 1e-2, c_isdf

    # Default "rank1": the former injection, bit for bit, and no diagonal.
    V_r, W_r, q0_r, _ = _inject_q0_head(
        V0, W_q, g0j, g0j, VHEAD, whead, OMEGA, w0_ready=True, nk=NK)
    assert q0_r == 0.0
    np.testing.assert_array_equal(np.asarray(W_r), np.asarray(W_isdf))
    rank1 = {"q0_head": "rank1", "q0_head_ry": q0_r}
    assert inspect.signature(load_bse_data_from_restart_sharded).parameters[
        "q0_head"].default == "rank1"

    # "diagonal": V gets vhead, W stays head-free, whead -> diagonal.
    V_out, W_out, q0, _ = _inject_q0_head(
        V0, W_q, g0j, g0j, VHEAD, whead, OMEGA, w0_ready=True, nk=NK,
        q0_head="diagonal")
    assert W_out is W_q
    np.testing.assert_allclose(
        np.asarray(V_out), VHEAD / OMEGA * np.outer(g0, g0), rtol=1e-14)
    np.testing.assert_array_equal(np.asarray(V_out), np.asarray(V_r))
    assert abs(q0 - ref) <= 1e-15 * ref
    assert q0_head_diagonal(WHEAD, OMEGA, NK) == q0
    diag = {"q0_head": "diagonal", "q0_head_ry": q0}

    # The operator: D = eps_c - eps_v with the operand conduction leg;
    # H = D + V - W, so the head's W-sign content is <A|W0|A> - <A|dD|A>.
    rng = np.random.default_rng(3)
    eps_c, eps_v = rng.random((NK, NC)) + 0.5, -rng.random((NK, NV__bse_q0_head_exact_overlap))
    D = lambda ec: ec.T[:, None, :] - eps_v.T[None, :, :]     # (c, v, k)

    def content(W_tile, bundle):
        dD = D(np.asarray(head_shifted_eps_c(eps_c, bundle))) - D(eps_c)
        return (_w_term_expectation(A, psi_c, psi_v, np.asarray(
            W_tile[:, :, 0, 0, 0] - W_q[:, :, 0, 0, 0]))
            - np.vdot(A, dD * A)) / ref

    assert abs(content(W_out, diag) - 1.0) <= 1e-12
    assert abs(content(W_r, rank1) - c_isdf) <= 1e-12 * abs(c_isdf)
    assert head_shifted_eps_c(eps_c, rank1) is eps_c
    assert head_shifted_eps_c(eps_c, {}) is eps_c

    # Deferred (densifying) and unscreened loads carry no diagonal.
    for kw in (dict(w0_ready=True, defer_whead=True), dict(w0_ready=False)):
        assert _inject_q0_head(V0, W_q, g0j, g0j, VHEAD, whead, OMEGA,
                               nk=NK, q0_head="diagonal", **kw)[2] == 0.0

    # Guards: a scalar on a rank-1 bundle would count the head twice; a
    # diagonal bundle without its scalar, or an unknown mode, refuses.
    with pytest.raises(ValueError, match="q0_head_mode"):
        head_shifted_eps_c(eps_c, {"q0_head": "rank1", "q0_head_ry": q0})
    with pytest.raises(KeyError):
        head_shifted_eps_c(eps_c, {"q0_head": "diagonal"})
    with pytest.raises(ValueError, match="q0_head must be"):
        head_shifted_eps_c(eps_c, {"q0_head": "exact"})


# ==========================================================================
# Source: tests/test_stored_velocity_window_cpu.py
# ==========================================================================
from types import SimpleNamespace

import runtime
import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh

from bandstructure.orbital import stored_velocity
from file_io import dipole
from file_io.commit_state import set_commit_state
from file_io.slab_io import SlabIO

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('side', (2, 3))
def test_stored_velocity_reads_fit_before_gather_not_whole_file(tmp_path, monkeypatch, side):
    if jax.device_count() < side*side:
        pytest.skip('requires four or nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    path = tmp_path/'large-logical-dipole.h5'
    nb, lo, hi, nk = 20000, 10001, 10006, 2
    i, j = np.arange(lo, hi)[:, None], np.arange(lo, hi)[None, :]
    field = np.stack([np.stack([k+.1*a+.001*i+.00001*j
                               +1j*(.3+.02*a+.0001*i-.0003*j)
                               for k in range(nk)]) for a in range(3)])
    energy = np.stack([np.arange(nb)*.1+.01*k for k in range(nk)])
    with h5py.File(path, 'w') as f:
        f.attrs['format_version'] = 2
        # Sparse storage: the fixture never allocates or writes the full field.
        ds = f.create_dataset('dipole_cart', shape=(3, nk, nb, nb),
            chunks=(1, 1, 5, 5), dtype=np.complex128, fillvalue=99+17j)
        ds[:, :, lo:hi, lo:hi] = field
        set_commit_state(f, True)
    assert path.stat().st_size < 1 << 20
    # Authentication has separate real-file controls. Stub only its metadata
    # here; the actual format reader, SlabIO and parent gather remain intact.
    monkeypatch.setattr(dipole, 'velocity_stamp', lambda *a, **k: ('v_DFT', 'dft', energy))
    sym = SimpleNamespace(kirr_fullids=np.array([1, 0]), nk_tot=nk)
    reads = []
    original = SlabIO.read_slabs

    def read(self, name, **kw):
        assert name == 'dipole_cart'
        assert kw['shape'][-1] == hi-lo and kw['shape'][-2] <= hi-lo+side*side-1
        np.testing.assert_array_equal(np.asarray(kw['offsets'])[:, 2:], lo)
        np.testing.assert_array_equal(np.asarray(kw['valid_shapes'])[:, 2:], hi-lo)
        reads.append(kw['shape'])
        return original(self, name, **kw)

    monkeypatch.setattr(SlabIO, 'read_slabs', read)
    parents, energies, label = stored_velocity(path, wfn=None, wfn_path='metadata-fixture',
        sym=sym, mesh=mesh, band_range=(lo, hi))
    assert reads and label == 'v_DFT'
    np.testing.assert_array_equal(parents, np.moveaxis(field[:, [1, 0]], 0, 1))
    # Edge weighting still sees the first unfitted band; only the square
    # operator payload is narrowed, not its inexpensive energy metadata.
    np.testing.assert_array_equal(energies, energy[[1, 0]])
    assert energies[0, hi] == energy[1, hi]


def test_fitted_operator_absolute_origin_preserves_interpolated_dipoles():
    # This model has ten physical orbital nodes. P1 is its legal rank carrier;
    # the separate real-reader controls exercise distributed P4/P9 I/O.
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ('x', 'y'))
    h = _model()
    c, e, v = _states(h, _grid(KC))
    ordinary, fine = _densify(mesh, c, e, v)
    shifted, _ = _densify(mesh, c, e, v, band_offset=10001)
    np.testing.assert_allclose(shifted['d_alpha'], ordinary['d_alpha'], atol=1e-13, rtol=1e-12)
    np.testing.assert_array_equal(shifted['de_cv'], ordinary['de_cv'])
    reference, _ = _exact_rotated(h, fine)
    assert _rel(shifted['d_alpha'], reference) < .02
    assert shifted['on_grid_rel'] < 1e-12
