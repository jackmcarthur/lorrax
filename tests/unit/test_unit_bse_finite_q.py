"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bse_finite_q.py``.

Covers: test_bse_full_finite_q_cpu, test_bse_occupations_cpu, test_bse_outer_dtype_cpu, test_bse_physical_support_cpu, test_bse_seed_distributed_cpu, test_bse_spin_channels_cpu.
"""

# ==========================================================================
# Source: tests/test_bse_full_finite_q_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield

from bse import bse_nontda  # noqa: E402
from bse.bse_ring_comm import make_bse_shardings  # noqa: E402
from tests import bse_full_oracle as orc  # noqa: E402

KGRID = (2, 2, 2)
NK = 8
NC = NV = 4
NS = 2
NMU = 24
N = NC * NV * NK
HEAD_RY = 0.013                       # the exact screened head, a diagonal shift (Ry)
RY_EV = 13.6056980659


def _mesh(side):
    if jax.device_count() < side * side:
        pytest.skip("four host devices required (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))


def _orbitals(rng, nb):
    return (rng.standard_normal((NK, nb, NS, NMU))
            + 1j * rng.standard_normal((NK, nb, NS, NMU))) / np.sqrt(NS * NMU)


def _operands(seed=3, *, q0=False):
    """Host operands.  ``q0``: the four orbital sets collapse to two and V is real symmetric."""
    rng = np.random.default_rng(seed)
    c_plus, v, c, v_plus = (_orbitals(rng, nb) for nb in (NC, NV, NC, NV))
    ec_plus = np.sort(0.40 + 0.10 * rng.random((NK, NC)), axis=1)
    ec = np.sort(0.42 + 0.10 * rng.random((NK, NC)), axis=1)
    ev = -np.sort(0.06 * rng.random((NK, NV)), axis=1)
    ev_plus = -np.sort(0.07 * rng.random((NK, NV)), axis=1)
    W0 = 0.3 * rng.standard_normal((NMU, NMU) + KGRID)
    W_minus = np.roll(np.flip(W0, axis=(2, 3, 4)), 1, axis=(2, 3, 4))
    W_R = 0.5 * (W0 + np.transpose(W_minus, (1, 0, 2, 3, 4)))        # real, W(r, r') = W(r', r)
    Vh = (rng.standard_normal((NMU, NMU)) + 1j * rng.standard_normal((NMU, NMU))) / NMU
    V = 2.0 * (Vh @ Vh.conj().T) + 0.05 / NMU * np.eye(NMU)          # complex Hermitian PD
    D_head = 0.05 * (rng.standard_normal((NK, NC, NV, 3)) + 1j * rng.standard_normal((NK, NC, NV, 3)))
    Mh = rng.standard_normal((3, 3))
    M_head = Mh @ Mh.T + 0.5 * np.eye(3)                              # real symmetric
    if q0:
        c, v_plus, ec, ev_plus = c_plus, v, ec_plus, ev
        V = np.real(V)
        V = 0.5 * (V + V.T)
    return dict(c_plus=c_plus, v=v, c=c, v_plus=v_plus, ec_plus=ec_plus, ev=ev, ec=ec,
                ev_plus=ev_plus, W_R=W_R, W_q=np.fft.fftn(W_R, axes=(2, 3, 4), norm="ortho"),
                V=V, D_head=D_head, M_head=M_head)


def _payload(mesh, ops, *, head_tensor=False, partner=True, swap_partner=False):
    from lxkit import device_put_process_local
    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))  # noqa: E731
    x, y = P(None, None, None, "x"), P(None, None, None, "y")
    data = dict(
        psi_c_X=put(ops["c_plus"], x), psi_c_Y=put(ops["c_plus"], y),
        psi_v_X=put(ops["v"], x), psi_v_Y=put(ops["v"], y),
        eps_c=put(ops["ec_plus"], P(None, None)), eps_v=put(ops["ev"], P(None, None)),
        W_q=put(ops["W_q"], P("x", "y", None, None, None)), V_q0=put(ops["V"], P("x", "y")),
        q0_head="diagonal", q0_head_ry=HEAD_RY,
        nkx=KGRID[0], nky=KGRID[1], nkz=KGRID[2], n_cond=NC, n_val=NV,
        n_cond_pad=NC, n_val_pad=NV, n_rmu=NMU, densified=False)
    if head_tensor:
        data["head_tensor"] = (put(ops["D_head"], P()), put(ops["M_head"], P()))
    if partner:
        pc, pv = ("c_plus", "v") if swap_partner else ("c", "v_plus")
        data["partner"] = dict(
            psi_c_X=put(ops[pc], x), psi_c_Y=put(ops[pc], y),
            psi_v_X=put(ops[pv], x), psi_v_Y=put(ops[pv], y),
            eps_c=put(ops["ec"], P(None, None)), eps_v=put(ops["ev_plus"], P(None, None)))
    return data


# ---------------------------------------------------------------------------
# The reference: K from the definition (NumPy only)
# ---------------------------------------------------------------------------

def _k_index_difference():
    """``diff[k, k']`` = flat index of ``k - k'`` on the grid (C order, periodic)."""
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in KGRID], indexing="ij"), axis=-1).reshape(NK, 3)
    d = (grid[:, None, :] - grid[None, :, :]) % np.array(KGRID)
    return np.ravel_multi_index((d[..., 0], d[..., 1], d[..., 2]), KGRID)


def reference_K(ops, *, head_tensor=False, w_x=1.0):
    """``K`` (2N x 2N) on the pair functions, flat index (c, v, k) in C order, resonant first."""
    Wq = ops["W_q"].reshape(NMU, NMU, NK)
    diff = _k_index_difference()
    # pair functions F[k, c, v, t, mu, s, nu] at their own k
    F_res = np.einsum("kctm,kvsn->kcvtmsn", ops["c_plus"], np.conj(ops["v"]))
    F_anti = np.einsum("kvtm,kcsn->kcvtmsn", ops["v_plus"], np.conj(ops["c"]))
    F = np.stack([F_res, F_anti])                                    # (2, k, c, v, t, mu, s, nu)
    dens = np.einsum("pkcvsmsm->pkcvm", F)                           # phi_t(r, r): t = s, mu = nu
    d = np.conj(ops["D_head"])                                       # the dipole of a resonant pair
    g = np.stack([d, np.conj(d)])                                    # (2, k, c, v, 3)
    de = np.stack([(ops["ec_plus"] - HEAD_RY)[:, :, None] - ops["ev"][:, None, :],
                   (ops["ec"] - HEAD_RY)[:, :, None] - ops["ev_plus"][:, None, :]])   # (2, k, c, v)
    n_t = NC * NV
    K = np.zeros((2, NK, n_t, 2, NK, n_t), dtype=np.complex128)
    for p in range(2):
        for q in range(2):
            for k in range(NK):
                Fi = F[p, k].reshape(n_t, NS, NMU, NS, NMU)
                for kp in range(NK):
                    Fj = F[q, kp].reshape(n_t, NS, NMU, NS, NMU)
                    Kd = np.einsum("atmsn,mn,btmsn->ab", np.conj(Fi), Wq[:, :, diff[k, kp]], Fj,
                                   optimize=True) / NK
                    Kx = w_x / NK * np.conj(dens[p, k].reshape(n_t, NMU)) @ ops["V"] \
                        @ dens[q, kp].reshape(n_t, NMU).T
                    K[p, k, :, q, kp, :] = Kx - Kd
                    if head_tensor:
                        K[p, k, :, q, kp, :] += w_x / NK * np.conj(g[p, k].reshape(n_t, 3)) \
                            @ ops["M_head"] @ g[q, kp].reshape(n_t, 3).T
                if p == q:
                    K[p, k, :, p, k, :] += np.diag(de[p, k].reshape(n_t))
    # (p, k, cv) -> (p, c, v, k): the solver's flat order
    K = K.reshape(2, NK, NC, NV, 2, NK, NC, NV).transpose(0, 2, 3, 1, 4, 6, 7, 5)
    return K.reshape(2 * N, 2 * N)


def _production_K(mesh, ops, **kw):
    sh = make_bse_shardings(mesh)
    data = _payload(mesh, ops, **kw)
    pair, up, low = bse_nontda._operator(data, mesh, sh, include_W=True)
    A, B, B_low, A_low = bse_nontda._materialize_K(pair, up, low, sh, NC, NV, NK)
    return np.block([[A, B], [B_low, A_low]])


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ---------------------------------------------------------------------------
# 1. the operator
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("head_tensor", [False, True])
def test_finite_q_blocks_match_the_definition(side, head_tensor):
    ops = _operands()
    ref = reference_K(ops, head_tensor=head_tensor)
    assert _rel(ref, ref.conj().T) <= 1e-13                          # the reference is Hermitian
    got = _production_K(_mesh(side), ops, head_tensor=head_tensor)
    err = _rel(got, ref)
    assert err <= 1e-12, err
    B = ref[:N, N:]
    assert np.linalg.norm(B - B.T) > 0.1 * np.linalg.norm(B)         # no B = B^T at finite Q
    sig = np.concatenate([np.ones(N), -np.ones(N)])
    lam = np.linalg.eigvals(sig[:, None] * ref).real
    pos, neg = np.sort(lam[lam > 0]), np.sort(-lam[lam < 0])
    assert pos.size == neg.size == N and np.max(np.abs(pos - neg)) > 1e-3   # no +- pairs
    print(f"\nMEASURED finite-Q K, {side}x{side}, head tensor {head_tensor}: production against the "
          f"definition {err:.2e} (relative, max norm)")


def test_red_twins_miss_the_definition():
    ops = _operands()
    ref = reference_K(ops)
    mesh = _mesh(1)
    assert _rel(_production_K(mesh, ops, swap_partner=True), ref) > 1e-2
    # an applier that reads the resonant psi_v where the antiresonant exchange vertex belongs
    sh = make_bse_shardings(mesh)
    data = _payload(mesh, ops)
    pair, up, low = bse_nontda._operator(data, mesh, sh, include_W=True)
    up_bad = up[:10] + (up[3],) + up[11:]
    A, B, B_low, A_low = bse_nontda._materialize_K(pair, up_bad, low, sh, NC, NV, NK)
    assert _rel(np.block([[A, B], [B_low, A_low]]), ref) > 1e-3
    with pytest.raises(ValueError, match="GATE nontda_lower_row"):
        bse_nontda.solve_nontda_definite_pencil(A, B, 4, lower=(B_low, A_low))


# ---------------------------------------------------------------------------
# 2. the two routes against eig
# ---------------------------------------------------------------------------

def _host_pairs(evecs, n):
    Z = np.asarray(evecs).reshape(n, 2, N)
    return Z[:, 0].T, Z[:, 1].T


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("head_tensor", [False, True])
def test_finite_q_routes_match_eig(side, head_tensor):
    ops = _operands()
    mesh = _mesh(side)
    K = reference_K(ops, head_tensor=head_tensor)
    ref = orc.solve_general_pencil(K)
    assert ref["definite"]
    n_eig = 6
    om_d, ev_d, _ = bse_nontda.solve_bse_nontda_sharded(
        _payload(mesh, ops, head_tensor=head_tensor), mesh, n_eig=n_eig)
    om_d = np.asarray(om_d)
    assert np.max(np.abs(om_d - ref["omega"][:n_eig])) <= 1e-11
    X, Y = _host_pairs(ev_d, n_eig)
    assert np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(n_eig))) <= 1e-10
    assert np.max(orc.general_residuals(K, om_d, X, Y)) <= 1e-11

    om_v, ev_v, _ = bse_nontda.solve_bse_nontda_sharded(
        _payload(mesh, ops, head_tensor=head_tensor), mesh, n_eig=n_eig, solver="davidson")
    om_v = np.asarray(om_v)
    info = bse_nontda.LAST_DAVIDSON["info"]
    assert info["paired"] is False and info["status_name"] == "CONVERGED"
    err = float(np.max(np.abs(om_v - ref["omega"][:n_eig])))
    assert err <= 1e-9, err
    X, Y = _host_pairs(ev_v, n_eig)
    assert np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(n_eig))) <= 1e-8
    assert np.max(orc.general_residuals(K, om_v, X, Y)) <= 1e-5
    assert tuple(ev_v.sharding.spec) == (None, None, "x", "y", None)
    print(f"\nMEASURED finite-Q routes, {side}x{side}, head tensor {head_tensor}: dense against eig "
          f"{np.max(np.abs(om_d - ref['omega'][:n_eig])) * RY_EV:.1e} eV; Davidson {err * RY_EV:.1e} eV, "
          f"{info['iterations']} iterations, {info['pair_calls']} pair calls "
          f"({info['pair_calls_per_root']:.1f} per root), lam_min {info['lam_min']:.4f} Ry "
          f"(lam_min(K) = {ref['k_min']:.4f})")


def test_finite_q_olsen_correction_gives_the_same_roots():
    ops = _operands()
    mesh = _mesh(2)
    ref = orc.solve_general_pencil(reference_K(ops))
    n_eig = 6
    for kw in (dict(davidson_olsen=True), dict(davidson_olsen=True, davidson_eps_shift_Ry=1e-6)):
        om, _, _ = bse_nontda.solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=n_eig,
                                                       solver="davidson", **kw)
        info = bse_nontda.LAST_DAVIDSON["info"]
        assert info["paired"] is False
        assert np.max(np.abs(np.asarray(om) - ref["omega"][:n_eig])) <= 1e-9, kw
        print(f"\nMEASURED finite-Q Olsen {kw}: {info['iterations']} iterations, "
              f"{info['pair_calls']} pair calls")


# ---------------------------------------------------------------------------
# 3. Q = 0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("head_tensor", [False, True])
def test_q0_partner_reproduces_the_paired_route(head_tensor):
    ops = _operands(q0=True)
    mesh = _mesh(2)
    K = reference_K(ops, head_tensor=head_tensor)
    A, B = K[:N, :N], K[:N, N:]
    orc.assert_bse_structure(A, B, tol=1e-12)                        # B = B^T with the head tensor too
    assert _rel(K[N:, N:], A.conj()) <= 1e-12
    ref = orc.reference_roots(A, B)
    n_eig = 6
    # the paired route (no partner): dense A, B and both solvers
    sh = make_bse_shardings(mesh)
    pair, args = bse_nontda._full_matvec_and_args(
        _payload(mesh, ops, head_tensor=head_tensor, partner=False), mesh, sh, include_W=True)
    A_p, B_p = bse_nontda._materialize_A_B(pair, args, sh, NC, NV, NK)
    assert _rel(A_p, A) <= 1e-12 and _rel(B_p, B) <= 1e-12 * np.max(np.abs(A)) / np.max(np.abs(B))
    roots = {}
    for label, partner, solver in (("paired dense", False, "dense"), ("paired davidson", False, "davidson"),
                                   ("partner dense", True, "dense"), ("partner davidson", True, "davidson")):
        om, _, _ = bse_nontda.solve_bse_nontda_sharded(
            _payload(mesh, ops, head_tensor=head_tensor, partner=partner), mesh, n_eig=n_eig, solver=solver)
        roots[label] = np.asarray(om)
        tol = 1e-11 if solver == "dense" else 1e-9
        assert np.max(np.abs(roots[label] - ref["omega"][:n_eig])) <= tol, label
        if solver == "davidson":
            assert bse_nontda.LAST_DAVIDSON["info"]["paired"] is (not partner)
            roots[label + " calls"] = bse_nontda.LAST_DAVIDSON["info"]["pair_calls"]
    print(f"\nMEASURED Q = 0, head tensor {head_tensor}: paired Davidson {roots['paired davidson calls']} "
          f"pair calls, unpaired (partner = own orbitals) {roots['partner davidson calls']}")


# ==========================================================================
# Source: tests/test_bse_occupations_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: E402

from bse import bse_solve, bse_nontda  # noqa: E402
from bse.bse_preconditioner import MASKED_PAIR_RY, occupation_weight_cv_k  # noqa: E402
from bse.bse_ring_comm import make_bse_shardings  # noqa: E402
from bse.bse_window import PAD_EPS_GUARD_RY  # noqa: E402
from tests import bse_full_oracle as orc  # noqa: E402
import sys as _sys_fq  # noqa: E402
fq = _sys_fq.modules[__name__]  # noqa: E402

N__bse_occupations, NK__bse_occupations, NC__bse_occupations, NV__bse_occupations = fq.N, fq.NK, fq.NC, fq.NV
RY_EV__bse_occupations = 13.6056980659


def _occupations(seed=17):
    """``(f_c_plus, f_v, f_c, f_v_plus)`` (nk, n): occupations of c at k+Q, v at k, c at k, v at k+Q."""
    rng = np.random.default_rng(seed)

    def cond():
        f = np.zeros((NK__bse_occupations, NC__bse_occupations))
        f[:, :2] = 0.1 + 0.6 * rng.random((NK__bse_occupations, 2))            # two partly filled bands
        return f

    def val():
        f = np.ones((NK__bse_occupations, NV__bse_occupations))
        f[:, 2:] = 0.3 + 0.6 * rng.random((NK__bse_occupations, 2))            # two partly emptied bands
        return f
    return cond(), val(), cond(), val()


def _weights(q0=False):
    """Host ``(w, wb)`` (n_c, n_v, nk): resonant and antiresonant pairs."""
    fcp, fv, fc, fvp = _occupations()
    w = np.asarray(occupation_weight_cv_k(fcp, fv))
    wb = w if q0 else np.asarray(occupation_weight_cv_k(fc, fvp))
    assert 0 < np.sum(w == 0) < 0.3 * w.size and 0 < np.sum(wb == 0) < 0.3 * wb.size   # some pairs masked
    return w, wb


def _reference(ops, w, wb, *, head_tensor=False):
    """``K`` with occupation weights from the unweighted definition: the diagonal energies stay,
    the kernel part is scaled on both sides, masked pairs get ``MASKED_PAIR_RY``."""
    K0 = fq.reference_K(ops, head_tensor=head_tensor)
    d_res = ((ops["ec_plus"] - fq.HEAD_RY)[:, :, None] - ops["ev"][:, None, :]).transpose(1, 2, 0).reshape(-1)
    d_anti = ((ops["ec"] - fq.HEAD_RY)[:, :, None] - ops["ev_plus"][:, None, :]).transpose(1, 2, 0).reshape(-1)
    d = np.concatenate([d_res, d_anti])
    W = np.concatenate([w.reshape(-1), wb.reshape(-1)])
    return np.diag(np.where(W > 0, d, MASKED_PAIR_RY)) + W[:, None] * (K0 - np.diag(d)) * W[None, :], W


def _payload__bse_occupations(mesh, ops, w, wb, *, partner=True, **kw):
    from lxkit import device_put_process_local
    wsh = NamedSharding(mesh, P("x", "y", None))
    data = fq._payload(mesh, ops, partner=partner, **kw)
    data["occupation_weights"] = device_put_process_local(w, wsh)
    if partner:
        data["partner"]["occupation_weights"] = device_put_process_local(wb, wsh)
    return data


def _blocks(mesh, data):
    sh = make_bse_shardings(mesh)
    pair, up, low = bse_nontda._operator(data, mesh, sh, include_W=True)
    if low is None:
        return bse_nontda._materialize_A_B(pair, up, sh, NC__bse_occupations, NV__bse_occupations, NK__bse_occupations)
    A, B, B_low, A_low = bse_nontda._materialize_K(pair, up, low, sh, NC__bse_occupations, NV__bse_occupations, NK__bse_occupations)
    return np.block([[A, B], [B_low, A_low]])


def test_the_masked_diagonal_is_the_pad_guard():
    assert MASKED_PAIR_RY == PAD_EPS_GUARD_RY


# ---------------------------------------------------------------------------
# 1. the operator
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("head_tensor", [False, True])
def test_weighted_blocks_at_finite_q(side, head_tensor):
    ops = fq._operands()
    w, wb = _weights()
    ref, _ = _reference(ops, w, wb, head_tensor=head_tensor)
    assert fq._rel(ref, ref.conj().T) <= 1e-13
    got = _blocks(fq._mesh(side), _payload__bse_occupations(fq._mesh(side), ops, w, wb, head_tensor=head_tensor))
    # relative to the largest unmasked entry (the masked diagonal, 1e3 Ry, would hide an error)
    err = float(np.max(np.abs(got - ref)) / np.max(np.abs(np.where(np.abs(ref) < 1e2, ref, 0.0))))
    assert err <= 1e-12, err
    # red twins: weights of one are the unweighted operator; one side of the weight alone is not the reference
    ones = np.ones_like(w)
    plain = _blocks(fq._mesh(side), _payload__bse_occupations(fq._mesh(side), ops, ones, ones, head_tensor=head_tensor))
    assert fq._rel(plain, fq.reference_K(ops, head_tensor=head_tensor)) <= 1e-12
    assert fq._rel(plain, ref) > 1e-3
    print(f"\nMEASURED weighted finite-Q K, {side}x{side}, head tensor {head_tensor}: {err:.2e} from the "
          f"definition; {int(np.sum(w == 0))} + {int(np.sum(wb == 0))} masked pairs of {2 * N__bse_occupations}")


def test_weighted_blocks_at_q0_and_tamm_dancoff():
    from lxkit import device_put_process_local
    from bse.bse_stack_matvec import build_bse_stack_matvec, factorized_v_slices
    ops = fq._operands(q0=True)
    w, _ = _weights(q0=True)
    ref, _ = _reference(ops, w, w)
    mesh = fq._mesh(2)
    A, B = _blocks(mesh, _payload__bse_occupations(mesh, ops, w, w, partner=False))
    assert fq._rel(A, ref[:N__bse_occupations, :N__bse_occupations]) <= 1e-12
    assert np.max(np.abs(B - ref[:N__bse_occupations, N__bse_occupations:])) <= 1e-12 * np.max(np.abs(ref))
    orc.assert_bse_structure(A, B, tol=1e-12)
    # the Tamm-Dancoff matvec on identity columns is the same A
    data = _payload__bse_occupations(mesh, ops, w, w, partner=False)
    sh = make_bse_shardings(mesh)
    W_R = bse_nontda.payload_w_r(data, mesh, sh, include_W=True)
    mv = build_bse_stack_matvec(mesh, *fq.KGRID, kernel="bse", occupations=True)
    from bse.bse_head import head_shifted_eps_c
    eye = device_put_process_local(np.eye(N__bse_occupations, dtype=complex).reshape(N__bse_occupations, NC__bse_occupations, NV__bse_occupations, NK__bse_occupations), sh.X)
    pc_yx, pv_xy = factorized_v_slices(data, mesh)
    out = mv(eye, data["psi_c_X"], data["psi_v_Y"], pc_yx, pv_xy,
             head_shifted_eps_c(data["eps_c"], data), data["eps_v"], W_R, data["V_q0"],
             data["occupation_weights"])
    A_tda = np.asarray(out).reshape(N__bse_occupations, N__bse_occupations).T
    assert fq._rel(A_tda, ref[:N__bse_occupations, :N__bse_occupations]) <= 1e-12


# ---------------------------------------------------------------------------
# 2. the solves
# ---------------------------------------------------------------------------

def _host(evecs, n):
    Z = np.asarray(evecs).reshape(n, -1, N__bse_occupations)
    return [Z[:, i].T for i in range(Z.shape[1])]


@pytest.mark.parametrize("side", [1, 2])
def test_weighted_full_solves_match_eig(side):
    mesh = fq._mesh(side)
    n_eig = 6
    for q0 in (False, True):
        ops = fq._operands(q0=q0)
        w, wb = _weights(q0=q0)
        K, W = _reference(ops, w, wb)
        ref = orc.solve_general_pencil(K)
        assert ref["definite"] and ref["omega"][n_eig] < 0.5 * MASKED_PAIR_RY
        masked_x, masked_y = (w.reshape(-1) == 0), (wb.reshape(-1) == 0)
        for solver, tol in (("dense", 1e-10), ("davidson", 1e-9)):
            om, ev, _ = bse_nontda.solve_bse_nontda_sharded(
                _payload__bse_occupations(mesh, ops, w, wb, partner=not q0), mesh, n_eig=n_eig, solver=solver)
            err = float(np.max(np.abs(np.asarray(om) - ref["omega"][:n_eig])))
            assert err <= tol, (q0, solver, err)
            X, Y = _host(ev, n_eig)
            if solver == "davidson":
                assert bse_nontda.LAST_DAVIDSON["info"]["paired"] is q0
                assert np.max(np.abs(X[masked_x])) == 0.0 and np.max(np.abs(Y[masked_y])) == 0.0
            else:
                assert np.max(np.abs(X[masked_x])) <= 1e-10 and np.max(np.abs(Y[masked_y])) <= 1e-10
            assert np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(n_eig))) <= 1e-8
            print(f"\nMEASURED weighted {'Q = 0' if q0 else 'finite Q'} {solver} {side}x{side}: "
                  f"{err * RY_EV__bse_occupations:.1e} eV from eig"
                  + (f", {bse_nontda.LAST_DAVIDSON['info']['pair_calls']} pair calls"
                     if solver == "davidson" else ""))


def test_weighted_tamm_dancoff_davidson_matches_eigvalsh():
    mesh = fq._mesh(1)                    # the planned Davidson's CPU thread gate allows one device here
    ops = fq._operands(q0=True)
    w, _ = _weights(q0=True)
    K, _ = _reference(ops, w, w)
    exact = np.linalg.eigvalsh(K[:N__bse_occupations, :N__bse_occupations])
    n_eig = 6
    om, ev, _ = bse_solve.solve_bse_sharded(_payload__bse_occupations(mesh, ops, w, w, partner=False), mesh, n_eig=n_eig)
    err = float(np.max(np.abs(np.asarray(om) - exact[:n_eig])))
    assert err <= 1e-9, err
    X = np.asarray(ev).reshape(n_eig, N__bse_occupations).T
    assert np.max(np.abs(X[w.reshape(-1) == 0])) == 0.0
    # the unweighted operator's lowest roots are different numbers (the weights do something)
    plain = np.linalg.eigvalsh(fq.reference_K(ops)[:N__bse_occupations, :N__bse_occupations])
    assert np.max(np.abs(plain[:n_eig] - exact[:n_eig])) > 1e-5
    print(f"\nMEASURED weighted Tamm-Dancoff Davidson: {err * RY_EV__bse_occupations:.1e} eV from eigvalsh")


# ---------------------------------------------------------------------------
# 3. refusals
# ---------------------------------------------------------------------------

def test_occupation_refusals():
    mesh = fq._mesh(1)
    ops = fq._operands()
    w, wb = _weights()
    data = _payload__bse_occupations(mesh, ops, w, wb)
    del data["partner"]["occupation_weights"]
    with pytest.raises(ValueError, match="GATE nontda_occupation_weights"):
        bse_nontda.solve_bse_nontda_sharded(data, mesh, n_eig=4)


# ==========================================================================
# Source: tests/test_bse_outer_dtype_cpu.py
# ==========================================================================
import runtime

from pathlib import Path
import pytest


def test_c64_outer_reference_composition_remains_available():
    """The native-only restriction does not change the public XLA composition."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ffi import fft as F

    rng = np.random.default_rng(731)
    rand = lambda shape: (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
    left, right, w = rand((4, 1, 3, 2)), rand((4, 2, 1, 5)), rand((3, 5, 4))
    with F.xla_reference():
        conv = F.make_local_kconv_klead_outer(None, (2, 2, 1), norm='ortho')
        got = jax.jit(lambda l, r, v: conv(l, r, v, conj_r=True))(
            jnp.asarray(left), jnp.asarray(right), jnp.asarray(w))
    t = np.einsum('kaxK,kKby->kaxby', left, right.conj()).reshape(2, 2, 1, 1, 3, 1, 5)
    wr = np.moveaxis(w, -1, 0)[:, None, :, None, :].reshape(t.shape)
    expected = np.fft.fftn(np.fft.ifftn(t, axes=(0, 1, 2), norm='ortho')*wr,
                          axes=(0, 1, 2), norm='ortho').reshape(4, 1, 3, 1, 5)
    assert got.dtype == jnp.complex64
    np.testing.assert_allclose(np.asarray(got), expected, rtol=3e-5, atol=3e-6)


def test_outer_dtype_owner_and_c64_production_stage(monkeypatch):
    import runpy
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from ffi import fft as F
    from bse import bse_stack_matvec as B
    from common.collectives import gather_to_host
    calls=[];token=object()
    route=lambda rank:(calls.append(rank) or token)
    monkeypatch.setattr(B,'klead_outer_decode_refusal',lambda *a:'storedU test')
    assert B._w_route(route,4,None,(16,16,1),4,operand_dtypes=(jnp.complex128,)*4)==('xla',None,None)
    assert calls==[4]
    for dtypes in ((jnp.complex64,)*4,(jnp.complex128,jnp.complex64,jnp.complex128,jnp.complex128),()):
        assert B._w_route(route,4,None,(16,16,1),4,operand_dtypes=dtypes)==('xla',None,None)
    assert calls==[4]
    if jax.device_count()<4:pytest.skip('four virtual devices required for C64 production stage')
    mesh=Mesh(np.asarray(jax.devices()[:4]).reshape(2,2),('x','y'))
    rng=np.random.default_rng(719);grid=(2,2,1);nk=4;nc=nv=4;ns=2;mu=12
    rand=lambda shape:(rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(np.complex64)/np.float32(4)
    pc,pv=rand((nk,nc,ns,mu)),rand((nk,nv,ns,mu));x=rand((3,nc,nv,nk));w=rand((mu,mu)+grid)
    put=lambda a,s:jax.device_put(np.asarray(a),NamedSharding(mesh,s))
    ec0,ev0=put(np.zeros((nk,nc),np.float32),P()),put(np.zeros((nk,nv),np.float32),P())
    wdev,v0=put(w,P('x','y',None,None,None)),put(np.zeros((mu,mu),np.complex64),P('x','y'))
    op_tda=(put(pc,P(None,None,None,'x')),put(pv,P(None,None,None,'y')),put(pc,P(None,'x',None,'y')),put(pv,P(None,'y',None,'x')),ec0,ev0,wdev,v0)
    op_pair=(put(pc,P(None,None,None,'x')),put(pc,P(None,None,None,'y')),put(pv,P(None,None,None,'x')),put(pv,P(None,None,None,'y')),ec0,ev0,wdev,v0)
    xdev=put(x,P(None,'x','y',None))
    def forbidden(rank):raise AssertionError('C64 production stage queried unsupported native outer')
    monkeypatch.setattr(B,'_make_outer_router',lambda *a:forbidden)
    refs=runpy.run_path(str((Path(__file__).resolve().parents[1] / 'gates/gate_bse_w_blocks.py')))
    a=refs['_w_reference'](x,pc,pv,w,grid)
    b=refs['_w_reference_B'](x.conj(),pc,pv,pc,pv,w,grid)
    assert np.max(abs(a))>1e-5
    with F.xla_reference():
        tda=B.build_bse_stack_matvec(mesh,*grid)
        got=tda(xdev,*op_tda)
        assert got.dtype==jnp.complex64
        np.testing.assert_allclose(gather_to_host(got),-a,rtol=3e-5,atol=3e-6)
        pair=B.build_bse_stack_pair_matvec(mesh,*grid)
        got=pair(xdev,put(np.asarray(1,np.complex64),P()),*op_pair)
        assert got.dtype==jnp.complex64
        np.testing.assert_allclose(gather_to_host(got),-a-b,rtol=3e-5,atol=3e-6)


# ==========================================================================
# Source: tests/test_bse_physical_support_cpu.py
# ==========================================================================
from pathlib import Path
import re

import runtime
import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from bse.bse_window import pad_zone_mask, restrict_to_physical_transitions
from distrib_la.subspace import DistributedSubspacePlan
from solvers.lanczos import _supported_start_block

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).parents[2]


def _seed_program(mesh, logical, carrier, bs=2):
    sh = NamedSharding(mesh, P(None, 'x', 'y', None))
    # The real distributed layout owner; no QR/provider call is needed to
    # isolate generation, support embedding, and their compiled storage.
    plan = DistributedSubspacePlan(local=None, vector_sharding=sh)
    n = int(np.prod(carrier))

    def seed():
        q, count = _supported_start_block(
            n, bs, 42, None, vector_shape=carrier,
            support_shape=logical, constrain=plan.constrain)
        return q.T.reshape(bs, *carrier), jnp.int64(count)

    return jax.jit(seed, out_shardings=(sh, NamedSharding(mesh, P())))


def _local_hlo_bound(compiled, local_entries):
    text = compiled.as_text()
    # Optimized computations (not HloModule global-layout annotations).
    shapes = re.findall(r'^\s*(?:ROOT\s+)?%[^\n=]+ = (?:c128|f64|u64|u32)\[([0-9,]+)\]',
                        text, re.MULTILINE)
    sizes = [int(np.prod(tuple(map(int, shape.split(','))))) for shape in shapes]
    assert sizes and max(sizes) <= max(local_entries, 8)
    assert not re.search(r'= .*\ball-gather(?:-start)?\(', text)
    return text


@pytest.mark.parametrize('side', (2, 3))
def test_rectangular_seeds_match_old_physical_draw_and_stay_local(side, monkeypatch):
    if jax.device_count() < side*side:
        pytest.skip('requires four or nine virtual CPU devices')
    mesh = Mesh(np.array(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    logical, bs = (3, 5, 7), 2
    carrier = tuple((-(-n//side)*side if axis < 2 else n)
                    for axis, n in enumerate(logical))
    program = _seed_program(mesh, logical, carrier, bs)
    old_mask = np.zeros(carrier, dtype=bool)
    old_mask[:logical[0], :logical[1], :] = True
    old, count = _supported_start_block(int(np.prod(carrier)), bs, 42, old_mask)
    expected = np.asarray(old.T.reshape(bs, *carrier))

    def no_host_indices(*args, **kwargs):
        raise AssertionError('rectangular support must not create host transition indices')

    monkeypatch.setattr(np, 'flatnonzero', no_host_indices)
    compiled = program.lower().compile()
    actual, actual_count = compiled()
    np.testing.assert_array_equal(actual, expected)
    assert int(actual_count) == count == int(np.prod(logical))
    _local_hlo_bound(compiled, bs*int(np.prod(carrier))//(side*side))


def test_large_abstract_support_has_only_local_rng_and_no_host_support(monkeypatch):
    if jax.device_count() < 9:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.array(jax.devices()[:9]).reshape(3, 3), ('x', 'y'))
    logical, carrier = (257, 263, 73), (258, 264, 73)
    def no_host_indices(*args, **kwargs):
        raise AssertionError('abstract support must not materialize a host index list')
    monkeypatch.setattr(np, 'flatnonzero', no_host_indices)
    compiled = _seed_program(mesh, logical, carrier).lower().compile()
    local = 2*int(np.prod(carrier))//9
    _local_hlo_bound(compiled, local)
    assert compiled.memory_analysis().output_size_in_bytes <= 16*local + 32


def test_supported_start_block_refuses_malformed_support():
    logical, carrier, bs = (2, 3, 2), (3, 4, 2), 2
    n = int(np.prod(carrier))
    mask = np.zeros(carrier, dtype=bool)
    mask[:2, :3, :] = True
    for shape in ((0, 3, 2), (2, 5, 2), (2.0, 3, 2), (2, 3)):
        with pytest.raises(ValueError, match='support_shape'):
            _supported_start_block(n, bs, 42, None, vector_shape=carrier, support_shape=shape)
    with pytest.raises(ValueError, match='not both'):
        _supported_start_block(n, bs, 42, mask, vector_shape=carrier, support_shape=logical)


def test_the_bse_solvers_hold_no_host_padding_masks():
    for name in ('bse_gmres.py', 'bse_solve.py', 'exciton_bands.py'):
        assert 'pad_zone_mask_np' not in (ROOT/'src/bse'/name).read_text()


def test_physical_masks_preserve_empty_support_and_refuse_noninteger_counts():
    x = jnp.ones((2, 4, 6, 7), jnp.complex128)
    data = dict(nkx=7, nky=1, nkz=1, n_cond_pad=4, n_val_pad=6,
                eps_c=jnp.zeros((7, 4), jnp.float64))
    for nc, nv in ((0, 5), (3, 0), (0, 0)):
        assert not np.any(restrict_to_physical_transitions(x, nc, nv))
        mask = pad_zone_mask(dict(data, n_cond=nc, n_val=nv))
        assert mask.shape == (1, 4, 6, 7) and mask.dtype == jnp.float64
        assert not np.any(mask)
    for nc, nv in ((-1, 5), (3, -1), (5, 5), (3, 7), (2.5, 5), (3, 4.5), (True, 5)):
        with pytest.raises(ValueError, match='transition counts'):
            restrict_to_physical_transitions(x, nc, nv)


# ==========================================================================
# Source: tests/test_bse_seed_distributed_cpu.py
# ==========================================================================
import math
import re
import gc
import weakref
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from bse.bse_davidson_helpers import init_bse_subspace, _bse_seed_program
from bse import bse_davidson_helpers as B

jax.config.update('jax_enable_x64', True)


def _mesh__bse_seed_distributed(side):
    if jax.device_count() < side*side:
        pytest.skip(f'requires {side*side} virtual CPU devices')
    return Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))


def _energies(nk, nc, nv, logical):
    ec = np.full((nk, nc), np.nan)
    ev = np.full((nk, nv), np.nan)
    ec[:, :logical[0]] = .4 + .07*np.arange(logical[0])[None] + .009*np.arange(nk)[:, None]
    ev[:, :logical[1]] = -.2 - .013*np.arange(logical[1])[None] + .001*np.arange(nk)[:, None]
    return ec, ev


def test_repeated_seed_calls_reuse_compilation_without_retaining_inputs(monkeypatch):
    mesh = _mesh__bse_seed_distributed(2)
    shape = (4, 6, 7)
    ec, ev = _energies(7, 4, 6, (3, 5, 7))
    sc, sv = NamedSharding(mesh, P(None, 'x')), NamedSharding(mesh, P(None, 'y'))
    sh = NamedSharding(mesh, P(None, 'x', 'y', None))
    source_program = B._bse_seed_program
    calls = []

    def lower(*args, **kwargs):
        lowered = source_program.lower(*args, **kwargs)
        def compile():
            calls.append(1)
            return lowered.compile()
        return SimpleNamespace(compile=compile)

    if hasattr(B, '_compiled_bse_seed'):
        B._compiled_bse_seed.cache_clear()
    monkeypatch.setattr(B, '_bse_seed_program', SimpleNamespace(lower=lower))
    results = []
    references = []
    for trial, seed in enumerate((37, 37, 38)):
        current = ec.copy()
        if trial:
            current[:, :2] = current[:, [1, 0]]
        c, v = jax.device_put(current, sc), jax.device_put(ev, sv)
        references.extend((weakref.ref(c), weakref.ref(v)))
        value = B.init_bse_subspace(c, v, 11, n_cond=3, n_val=5,
            n_random=3, seed=seed, mesh=mesh, sharding=sh)
        result = np.asarray(value)
        delta = (current[:, :3, None]-ev[:, None, :5]).reshape(-1)
        selected = np.lexsort((np.arange(delta.size), delta))[:8]
        k, ci, vi = np.unravel_index(selected, (7, 3, 5))
        expected = np.zeros((8, *shape), np.complex128)
        expected[np.arange(8), ci, vi, k] = 1
        np.testing.assert_array_equal(result[:8], expected)
        results.append(result)
        del c, v, value
    assert len(calls) == 1, 'identical abstract geometry must lower/compile once'
    assert not np.array_equal(results[0][:8], results[1][:8])
    np.testing.assert_array_equal(results[0][8:], results[1][8:])
    assert not np.array_equal(results[1][8:], results[2][8:])
    gc.collect()
    assert all(reference() is None for reference in references)


def test_selected_transitions_random_support_and_grid_invariance(monkeypatch):
    logical = (3, 5, 2)
    reference = None
    for side in (1, 2, 3):
        if jax.device_count() < side*side:
            continue
        mesh = _mesh__bse_seed_distributed(side)
        nc, nv = (((n+side-1)//side)*side for n in logical[:2])
        ec, ev = _energies(logical[2], nc, nv, logical)
        # Nonpositive/NaN physical energies remain behind valid transitions;
        # poison in padding must never be selected, irrespective of its value.
        ec[1, 2] = np.nan
        sh = NamedSharding(mesh, P(None, 'x', 'y', None))
        shape = (8, nc, nv, logical[2])
        original = np.zeros

        def no_host_bank(shape_arg, *args, **kwargs):
            assert tuple(np.atleast_1d(shape_arg)) != shape, 'global host seed bank'
            return original(shape_arg, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(np, 'zeros', no_host_bank)
            rows = np.asarray(init_bse_subspace(ec, ev, 8, n_cond=3, n_val=5,
                n_random=3, seed=37, mesh=mesh, sharding=sh))
        delta = (ec[:, :3, None]-ev[:, None, :5]).reshape(-1)
        ids = np.arange(delta.size)
        picks = np.lexsort((ids, np.where(np.isfinite(delta) & (delta > 1e-12), delta, np.inf)))[:5]
        k, c, v = np.unravel_index(picks, (logical[2], 3, 5))
        expected = np.zeros(shape[:1]+shape[1:], np.complex128)
        expected[np.arange(5), c, v, k] = 1
        np.testing.assert_array_equal(rows[:5], expected[:5])
        assert np.max(np.abs(rows[:, 3:]), initial=0.) == 0.
        assert np.max(np.abs(rows[:, :, 5:]), initial=0.) == 0.
        np.testing.assert_allclose(np.sum(np.abs(rows)**2, axis=(1, 2, 3)), 1., atol=3e-15)
        assert np.all(np.abs(rows[5:, :3, :5]) > 0), 'physical sectors must all receive random support'
        repeat = init_bse_subspace(ec, ev, 8, n_cond=3, n_val=5,
            n_random=3, seed=37, mesh=mesh, sharding=sh)
        np.testing.assert_array_equal(rows, repeat)
        physical = rows[:, :3, :5]
        if reference is None:
            reference = physical
        else:
            np.testing.assert_allclose(physical, reference, atol=3e-16, rtol=3e-15)
    # If a request exceeds the finite-positive count, physical +Inf-score
    # entries still precede every padded coordinate (the old count semantics).
    rows = np.asarray(init_bse_subspace(ec, ev, 29, n_cond=3, n_val=5,
        n_random=0, mesh=mesh, sharding=sh))
    selected = np.lexsort((ids, np.where(np.isfinite(delta) & (delta > 1e-12), delta, np.inf)))[:29]
    k, c, v = np.unravel_index(selected, (logical[2], 3, 5))
    expected = np.zeros(rows.shape, np.complex128)
    expected[np.arange(29), c, v, k] = 1
    np.testing.assert_array_equal(rows, expected)
    # A requested alternate output layout belongs to that same priced program,
    # rather than an extra unpriced copy after the canonical band-face kernel.
    alternate = NamedSharding(mesh, P(None, 'y', 'x', None))
    changed = init_bse_subspace(ec, ev, 29, n_cond=3, n_val=5,
        n_random=0, mesh=mesh, sharding=alternate)
    assert changed.sharding.is_equivalent_to(alternate, 4)
    np.testing.assert_array_equal(changed, expected)


@pytest.mark.parametrize('side', (2, 3, 12))
def test_seed_optimized_hlo_keeps_transition_and_random_fields_owned(side):
    mesh = _mesh__bse_seed_distributed(side)
    nc_log, nv_log, nk, n_eig, n_random = 128, 128, 144, 128, 5
    nc = ((nc_log+side-1)//side)*side
    nv = ((nv_log+side-1)//side)*side
    sc, sv = NamedSharding(mesh, P(None, 'x')), NamedSharding(mesh, P(None, 'y'))
    ec = jax.ShapeDtypeStruct((nk, nc), jnp.float64, sharding=sc)
    ev = jax.ShapeDtypeStruct((nk, nv), jnp.float64, sharding=sv)
    exe = _bse_seed_program.lower(ec, ev, jax.ShapeDtypeStruct((), jnp.int64),
        sharding=NamedSharding(mesh, P(None, 'x', 'y', None)),
        nc_log=nc_log, nv_log=nv_log, n_eig=n_eig,
        n_random=n_random, dtype=jnp.complex128).compile()
    text = exe.as_text()
    local_seed = n_eig*nc*nv*nk//mesh.size
    local_transitions = nc*nv*nk//mesh.size
    candidate_bound = mesh.size*(n_eig-n_random)
    found = False
    for line in text.splitlines():
        match = re.match(r'\s*(?:ROOT )?%\S+ = (c128|f64|s64)\[([\d,]*)\]', line)
        if match:
            shape = tuple(int(s) for s in match[2].split(',') if s)
            count = math.prod(shape)
            if match[1] == 'c128':
                found = True
                assert count <= local_seed, line
            else:
                # Scalar energy/index candidates and RNG temporaries can be
                # larger than the local transition tile, never the full field.
                assert count <= max(local_seed, candidate_bound, local_transitions), line
                if match[1] == 'f64' and len(shape) == 3:
                    assert count <= max(local_transitions, candidate_bound), line
        if re.search(r'\ball-gather(?:-start)?\(', line):
            assert 'c128[' not in line, line
    assert found
    assert exe.memory_analysis().output_size_in_bytes <= 16*local_seed


# ==========================================================================
# Source: tests/test_bse_spin_channels_cpu.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys


def _spin_embedding(f):
    """Embed each scalar orbital into independent up/down spin orbitals."""
    import numpy as np
    spinor = dict(f, ns=2, nc=2*f['nc'], nv=2*f['nv'])
    for key in ('psi_c', 'psi_v'):
        x=f[key][:,:,0]
        out=np.zeros((f['nk'],2*x.shape[1],2,f['nmu']),complex)
        out[:,0::2,0]=x;out[:,1::2,1]=x
        spinor[key]=out
    for key in ('eps_c','eps_v'):
        spinor[key]=np.repeat(f[key],2,axis=1)
    # Columns are normalized S,T0,T+,T- in electron/hole spin-pair space.
    spin=np.array([[1,1,0,0],[0,0,1,0],[0,0,0,1],[1,-1,0,0]],float)
    spin[:,:2]/=np.sqrt(2)
    n=2*f['nc']*f['nv']*f['nk']
    projectors=[]
    for column in spin.T:
        u=np.zeros((4*n,n),complex)
        for b in range(2):
            for c in range(f['nc']):
                for v in range(f['nv']):
                    for k in range(f['nk']):
                        j=((b*f['nc']+c)*f['nv']+v)*f['nk']+k
                        for t,(sc,sv) in enumerate(((0,0),(0,1),(1,0),(1,1))):
                            if b:
                                sc,sv=sv,sc  # A=(v,c): physical spin legs reverse
                            i=((b*spinor['nc']+2*c+sc)*spinor['nv']+2*v+sv)*f['nk']+k
                            u[i,j]=column[t]
        projectors.append(u)
    return spinor,projectors


def _vertices(f,data,sh,mesh):
    """Execute the production two-leg seed and readout on unit columns."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from bse.bse_ring_comm import (build_realspace_random_transition_generator,
        build_density_snapshot_operator)
    from bse.bse_w_exact import build_probe_rhs,_project_screening_actions
    nc,nv=int(data['n_cond_pad']),int(data['n_val_pad'])
    mu=int(data['V_q0'].shape[0]);n=2*f['nc']*f['nv']*f['nk']
    gen=build_realspace_random_transition_generator(mesh,f['nk'],1,1,nc,nv)
    snapshot=build_density_snapshot_operator(mesh,f['nk'],1,1,scatter_nu_on_y=True,
                                              exchange_channel='singlet')
    rhs=np.asarray(build_probe_rhs(np.eye(mu),data,gen,sh))
    B=rhs[:,:,:f['nc'],:f['nv']].transpose(0,2,3,4,1).reshape(n,mu)[:,:f['nmu']]
    trial=np.zeros((2,n,nc,nv,f['nk']),complex)
    labels=np.indices((2,f['nc'],f['nv'],f['nk'])).reshape(4,-1)
    trial[tuple([labels[0],np.arange(n),*labels[1:]])]=1
    C=np.asarray(_project_screening_actions({'value':jax.device_put(jnp.asarray(trial),sh.X_full)},
        data,snapshot)['value'])[:f['nmu']]
    return B,C


def _check(p):
    from unittest.mock import patch
    import runpy
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
    from ffi.fft import xla_reference
    from bse.bse_ring_comm import build_bse_ring_matvec_full
    from bse.bse_stack_matvec import build_bse_stack_matvec,build_bse_stack_matvec_full,factorized_v_slices
    from bse.bse_davidson_helpers import build_bse_exact_diagonal
    from bse.bse_gmres import matvec_operands
    from bse.head_resolvent import build_head_operator
    from bse.w_ladder import build_ladder_resolvent
    jax.config.update('jax_enable_x64',True)
    h=runpy.run_path(str((Path(__file__).resolve().parents[1] / 'unit/test_unit_ladder_screening.py')))
    f=h['fixture'](1);two,U=_spin_embedding(f)
    mesh=Mesh(np.array(jax.devices('cpu')[:p*p]).reshape(p,p),('x','y'))
    with xla_reference(),patch('common.contract_bands.bands_gemm_ffi_enabled',lambda:False):
        data,sh=h['_production_payload'](f,mesh)
        doubled,sh2=h['_production_payload'](two,mesh)
        for q in range(f['nk']):
            hs,dq=h['_materialize_physical'](f,data,sh,mesh,q,True)
            h2,dq2=h['_materialize_physical'](two,doubled,sh2,mesh,q,True)
            triplet=build_bse_ring_matvec_full(mesh,f['nk'],1,1,
                include_W=True,physical_branches=True,exchange_channel='triplet')
            ht,_=h['_materialize_physical'](f,data,sh,mesh,q,True,triplet)
            assert np.linalg.norm(hs-ht)>1e-3
            for i,u in enumerate(U):
                np.testing.assert_allclose(u.conj().T@h2@u,hs if i==0 else ht,atol=4e-13,rtol=3e-12)
                for v in U[i+1:]:
                    np.testing.assert_allclose(u.conj().T@h2@v,0,atol=4e-13)
            B,C=_vertices(f,dq,sh,mesh);B2,C2=_vertices(two,dq2,sh2,mesh)
            np.testing.assert_allclose(U[0].conj().T@B2,np.sqrt(2)*B,atol=4e-14,rtol=3e-12)
            np.testing.assert_allclose(C2@U[0],C/np.sqrt(2),atol=4e-14,rtol=3e-12)
            for u in U[1:]:
                np.testing.assert_allclose(u.conj().T@B2,0,atol=4e-14)
                np.testing.assert_allclose(C2@u,0,atol=4e-14)
            z=.31+.42j
            np.testing.assert_allclose(C@np.linalg.solve(z*np.eye(len(hs))-hs,B),
                C2@np.linalg.solve(z*np.eye(len(h2))-h2,B2),atol=4e-13,rtol=3e-12)

        # SAME arrays, S -> T -> S; no JAX/memo/head-cache clearing.
        nc,nv=int(data['n_cond_pad']),int(data['n_val_pad']);n=f['nc']*f['nv']*f['nk']
        trial=np.zeros((n,nc,nv,f['nk']),complex)
        cvk=np.indices((f['nc'],f['nv'],f['nk'])).reshape(3,-1)
        trial[tuple([np.arange(n),*cvk])]=1
        unit=jax.device_put(jnp.asarray(trial),sh.X)
        args=matvec_operands(data);w0=data['W_q'][:,:,0,0,0]
        pc_yx,pv_xy=factorized_v_slices(data,mesh)
        tda_args=(data['psi_c_X'],data['psi_v_Y'],pc_yx,pv_xy,data['eps_c'],data['eps_v'],data['W_R'],data['V_q0'])
        diag_args=(data['eps_c'],data['eps_v'],data['psi_c_X'],data['psi_v_Y'],w0,data['psi_c_Y'],data['psi_v_X'],data['V_q0'],f['nk'])
        matrices={};diagonals={}
        for channel in ('singlet','triplet','singlet'):
            apply=build_bse_stack_matvec(mesh,f['nk'],1,1,exchange_channel=channel)
            out=np.asarray(apply(unit,*tda_args))[:,:f['nc'],:f['nv']].reshape(n,n).T
            diag=build_bse_exact_diagonal(*diag_args,sharding=NamedSharding(mesh,P('x','y',None)),
                                          exchange_channel=channel)
            logical=np.asarray(diag)[:f['nc'],:f['nv']].reshape(-1)
            np.testing.assert_allclose(logical,np.diag(out).real,atol=4e-13,rtol=3e-12)
            if channel in matrices:
                np.testing.assert_array_equal(out,matrices[channel])
                np.testing.assert_array_equal(logical,diagonals[channel])
            matrices[channel]=out;diagonals[channel]=logical
            # The optical full wrapper must forward the same static choice.
            full=build_bse_stack_matvec_full(mesh,f['nk'],1,1,exchange_channel=channel)
            block=jnp.stack((unit,jnp.zeros_like(unit)))
            top=np.asarray(full(block,*args))[0,:,:f['nc'],:f['nv']].reshape(n,n).T
            np.testing.assert_allclose(top,out,atol=4e-13,rtol=3e-12)
        assert np.linalg.norm(matrices['singlet']-matrices['triplet'])>1e-3
        # Revisiting the same explicit S metadata may hit the one-slot memo.
        assert build_bse_exact_diagonal(*diag_args,sharding=NamedSharding(mesh,P('x','y',None)),
                                       exchange_channel='singlet') is diag

        borrowed=dict(data,exchange_channel='triplet')
        op=build_head_operator(mesh,borrowed,include_w=True)
        same=build_head_operator(mesh,dict(data,exchange_channel='singlet'),include_w=True)
        assert op.key==same.key and op.matvec is same.matvec
        charge,dq=h['_materialize_physical'](f,borrowed,sh,mesh,0,True,op.matvec)
        expected=h['dense'](f,0)['H']
        np.testing.assert_allclose(charge,expected,atol=4e-13,rtol=3e-12)
        head_diag=np.asarray(op.diag_h)[:,:, :f['nc'],:f['nv']].reshape(-1)
        np.testing.assert_allclose(head_diag,np.diag(charge),atol=4e-13,rtol=3e-12)
        fresh,diag,*_=build_ladder_resolvent(mesh,borrowed,include_w=True)
        charge,_=h['_materialize_physical'](f,borrowed,sh,mesh,0,True,fresh)
        np.testing.assert_allclose(charge,expected,atol=4e-13,rtol=3e-12)
        assert borrowed['exchange_channel']=='triplet'


def test_explicit_spin_blocks_and_interleaved_channel_ownership():
    env=dict(os.environ,JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    flags=[x for x in env.get('XLA_FLAGS','').split() if not x.startswith('--xla_force_host_platform_device_count')]
    env['XLA_FLAGS']=' '.join(flags+['--xla_force_host_platform_device_count=4'])
    root=Path(__file__).resolve().parents[2]
    env['PYTHONPATH']=str(root/'src')+os.pathsep+env.get('PYTHONPATH','')
    worker="import runtime,runpy,sys; from runtime.source_closure import ensure_source_closure; ensure_source_closure(); x=runpy.run_path(sys.argv[1]); [x['_check'](p) for p in (1,2)]; print('SPIN_CHANNELS_P1_P4_PASS')"
    result=subprocess.run([sys.executable,'-c',worker,str(Path(__file__).resolve())],
        cwd=root,env=env,text=True,capture_output=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'SPIN_CHANNELS_P1_P4_PASS' in result.stdout
