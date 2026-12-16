"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bispinor.py``.

Covers: test_bispinor_pauli_carrier, test_bispinor_transverse_terms, test_bispinor_v_resident_cpu, test_oneshot_sigma_lorentz_output, test_hsuite_bispinor_null, test_hsuite_full_bse.
"""
# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401


# ==========================================================================
# Source: tests/test_bispinor_pauli_carrier.py
# ==========================================================================
import pytest

HALFALPHA = 0.00364867628215


def _oracle_raw_lift(psi_L, cart):
    """[psi_L; (alpha/2) sigma.K psi_L] with explicit Pauli matrices."""
    import numpy as np
    x, y, z = (cart[..., i][:, None, :] for i in range(3))
    up, down = psi_L[:, :, 0], psi_L[:, :, 1]
    small = HALFALPHA * np.stack(
        (z * up + (x - 1j * y) * down, (x + 1j * y) * up - z * down), axis=2)
    return np.concatenate((psi_L, small), axis=2)


def test_carrier_blocks_and_norms():
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from common.bispinor_init import (
        ALPHA_FS, LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT,
        apply_dirac_velocity_to_ket, lift_to_4spinor)
    from common.four_current_model import (
        PAULI_FOUR_CURRENT_REPRESENTATION, SOURCE_WFN_CHARGE_REPRESENTATION,
        resolve_four_current_representation)
    from wfn_loader.loader import _check_bispinor_lift

    # The resolver: one carrier for every bispinor_gw model.
    for model in ("bare_transverse", "full_static_cohsex", "full_tangential"):
        rep = resolve_four_current_representation(True, model)
        assert (rep.charge_bispinor, rep.charge_lift) == (True, LARGE_BLOCK_LIFT)
        assert (rep.current_bispinor, rep.current_lift) == (
            True, RAW_KINETIC_BALANCE_LIFT)
        assert rep.scalar_head_bispinor is False
        assert rep.charge_representation == PAULI_FOUR_CURRENT_REPRESENTATION
    rep = resolve_four_current_representation(False, None)
    assert (rep.charge_lift, rep.current_lift, rep.scalar_head_bispinor) == (
        None, None, False)
    assert rep.charge_representation == SOURCE_WFN_CHARGE_REPRESENTATION

    rng = np.random.default_rng(20261111)
    nk, nb, ng = 2, 3, 40
    psi_L = rng.normal(size=(nk, nb, 2, ng)) + 1j * rng.normal(size=(nk, nb, 2, ng))
    gvecs = rng.integers(-6, 7, size=(nk, ng, 3)).astype(np.float64)
    kvecs = rng.uniform(-0.5, 0.5, size=(nk, 3))
    bvec = np.array([[1.1, 0.0, 0.0], [0.2, 0.9, 0.0], [0.1, -0.3, 1.3]])
    cart = (gvecs + kvecs[:, None, :]) @ bvec            # (nk, ng, 3) bohr^-1
    args = (jnp.asarray(psi_L), jnp.asarray(gvecs), jnp.asarray(kvecs),
            jnp.asarray(bvec))

    # Charge carrier: [psi_L; 0], so Psi^dagger Psi = psi_L^dagger psi_L exactly.
    charge = np.asarray(lift_to_4spinor(*args, representation=LARGE_BLOCK_LIFT))
    assert np.array_equal(charge[:, :, :2], psi_L)
    assert not np.any(charge[:, :, 2:])
    pair = lambda a: np.einsum("kmsg,knsg->kmn", a.conj(), a)
    assert np.array_equal(pair(charge), pair(psi_L))

    # Current carrier: the raw kinetic-balance lift, not normalized.
    current = np.asarray(lift_to_4spinor(
        *args, representation=RAW_KINETIC_BALANCE_LIFT))
    np.testing.assert_allclose(current, _oracle_raw_lift(psi_L, cart),
                               rtol=0, atol=1e-14)
    per_g = np.sum(np.abs(current) ** 2, axis=2)
    np.testing.assert_allclose(
        per_g, np.sum(np.abs(psi_L) ** 2, axis=2)
        * (1.0 + HALFALPHA ** 2 * np.sum(cart ** 2, axis=-1))[:, None, :],
        rtol=1e-13, atol=0)

    # q = 0 current = two-spinor velocity: <Psi_m| (2/alpha) alpha_i |Psi_n>
    # = <psi_m| 2 (k+G)_i |psi_n> (Rydberg), i.e. the charge head's kinetic
    # dipole and the current vertex are the same operator on this carrier.
    v_dirac = np.asarray(apply_dirac_velocity_to_ket(jnp.asarray(current)))
    lhs = np.einsum("kmsg,iknsg->ikmn", current.conj(), v_dirac)
    rhs = np.einsum("kmsg,kgi,knsg->ikmn", psi_L.conj(), 2.0 * cart, psi_L)
    np.testing.assert_allclose(lhs, rhs, rtol=0,
                               atol=1e-12 * np.max(np.abs(rhs)))
    assert ALPHA_FS == 2.0 * HALFALPHA

    # Refusals: a lift is named or the load refuses; the normalized lift is gone.
    with pytest.raises(TypeError):
        lift_to_4spinor(*args)
    with pytest.raises(ValueError):
        lift_to_4spinor(*args, representation="normalized_rkb")
    with pytest.raises(ValueError, match="requires bispinor_lift"):
        _check_bispinor_lift(True, None)
    with pytest.raises(ValueError, match="requires bispinor=True"):
        _check_bispinor_lift(False, RAW_KINETIC_BALANCE_LIFT)
    _check_bispinor_lift(False, None)
    _check_bispinor_lift(True, LARGE_BLOCK_LIFT)


def main():
    """P4: bispinor direct-field charge part == two-spinor V_H (hsuite fixture)."""
    import runtime
    stack = runtime.initialize_communicator_stack()
    import json
    from dataclasses import replace
    import numpy as np
    from pathlib import Path
    import jax
    from common.meta import Meta
    from gw.hartree import direct_field_matrices
    from wfn_loader import WfnLoader

    ry_mev = 13605.693122994
    fixture = Path(__file__).parents[1] / "hsuite/fixture/WFN.h5"
    with WfnLoader(fixture, mesh=stack.mesh, backend="phdf5") as wfn:
        assert int(wfn.nspinor) == 2, "the carrier check needs a two-spinor fixture"
        sym = wfn.symmetry()
        nb = int(wfn.nbands)
        nval = min(int(wfn.nelec), nb)
        meta2 = Meta.from_system(wfn, sym, nval, nb - nval, nb, 1, False)
        meta4 = replace(meta2, nspinor=4, npol=4)
        common = dict(truncation_2d=False, nb=nb, mesh=stack.mesh)
        v_h_2c = np.asarray(direct_field_matrices(wfn, sym, meta2, **common))
        exact = direct_field_matrices(wfn, sym, meta4, include_transverse=True,
                                      **common)
        charge = np.asarray(exact.charge)
        transverse = np.asarray(exact.transverse)
    scale = float(np.max(np.abs(v_h_2c)))
    diff_mev = float(np.max(np.abs(charge - v_h_2c))) * ry_mev
    # Round-off on a ~|V_H| scale; the old four-component charge moved this by
    # meV (Fe 3d: -5.5 meV Darwin alone).
    assert diff_mev <= 1e-9 * scale * ry_mev + 1e-9, (diff_mev, scale)
    assert np.all(np.isfinite(transverse)) and np.any(transverse != 0)
    print("BISPINOR_PAULI_DIRECT_FIELD " + json.dumps(dict(
        status="PASS", rank=jax.process_index(), max_charge_minus_vh_mev=diff_mev,
        vh_scale_mev=scale * ry_mev,
        max_alpha_A_mev=float(np.max(np.abs(transverse))) * ry_mev)), flush=True)
    runtime.finalize_process(0)


def test_direct_field_requires_distributed_launcher():
    pytest.skip("run directly under the configured MPI launcher (P4)")


# ==========================================================================
# Source: tests/test_bispinor_transverse_terms.py
# ==========================================================================
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gw.gw_config import LorraxConfig

_BISPINOR = """[cohsex]
sys_dim = 3
compute_mode = tangential
qp_solver = one_shot_dft
number_bands = 30
nval = 4
ncond = 4
bispinor = true
"""


def _config(tmp_path, text):
    path = tmp_path / "gw.in"
    path.write_text(text)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu",
                                       print_fn=lambda *_a: None)


def test_keys_route_gates_and_stamp(tmp_path):
    from gw.gw_config import bispinor_transverse_terms_stamp
    default = _config(tmp_path, _BISPINOR)
    assert bispinor_transverse_terms_stamp(default) == (
        "hartree=on; exchange=on; semicore=none")
    off = _config(tmp_path, _BISPINOR + "bispinor_transverse_hartree = false\n"
                  "bispinor_transverse_exchange = false\n")
    assert bispinor_transverse_terms_stamp(off) == (
        "hartree=off; exchange=off; semicore=none")
    semicore = _config(tmp_path, _BISPINOR + "bispinor_transverse_exchange_skip_bands = 8\n"
                       "bispinor_semicore_fold = true\n")
    assert semicore.bispinor_transverse_exchange_skip_bands == 8
    assert bispinor_transverse_terms_stamp(semicore).endswith(
        "semicore=excluded_bands:8+fold")
    scalar = _config(tmp_path, _BISPINOR.replace("bispinor = true", "bispinor = false"))
    assert bispinor_transverse_terms_stamp(scalar) is None

    # Controls that make each gate fire.
    for key in ("bispinor_transverse_hartree = true", "bispinor_semicore_fold = false",
                "bispinor_transverse_exchange_skip_bands = 0"):
        with pytest.raises(ValueError, match="GATE bispinor_transverse_terms_route"):
            _config(tmp_path, _BISPINOR.replace("bispinor = true", "bispinor = false")
                    + key + "\n")
    with pytest.raises(ValueError, match="GATE bispinor_transverse_exchange_skip_bands"):
        _config(tmp_path, _BISPINOR + "bispinor_transverse_exchange_skip_bands = -1\n")
    full = _BISPINOR + "bispinor_gw = full_tangential\n"
    for key in ("bispinor_transverse_exchange = false",
                "bispinor_transverse_exchange_skip_bands = 2"):
        with pytest.raises(ValueError, match="GATE bispinor_transverse_exchange_route"):
            _config(tmp_path, full + key + "\n")
    # The direct field has one producer for every route.
    assert not _config(tmp_path, full + "bispinor_transverse_hartree = false\n"
                       ).bispinor_transverse_hartree


def test_direct_field_key_is_an_exact_zero_at_the_producer():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from psp.dft_operators import transverse_potential_from_current
    from vcoul import COULOMB_GAUGE_TT_SIGN

    rng = np.random.default_rng(11)
    current = jnp.asarray(rng.normal(size=(3, 6, 6, 6)))
    bvec = np.eye(3)
    blat = 1.1
    bdot = (bvec * blat) @ (bvec * blat).T
    args = (current, jnp.asarray(bdot), jnp.asarray(bvec), blat, False)
    sign = float(COULOMB_GAUGE_TT_SIGN)
    live = np.asarray(transverse_potential_from_current(
        *args, tt_metric_sign=sign, transverse_hartree=True))
    assert live.shape == (3, 6, 6, 6) and np.max(np.abs(live)) > 0.0
    off = np.asarray(transverse_potential_from_current(
        *args, tt_metric_sign=sign, transverse_hartree=False))
    assert off.shape == live.shape and off.dtype == live.dtype
    assert not np.any(off)


def test_exchange_keys_act_on_sigma_b_alone():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from gw.cohsex_sigma import _occ_diag_full
    from gw.sigma_x_bispinor import (compute_sigma_x_bispinor,
                                     transverse_exchange_occupations)

    nk, nb, nocc = 3, 7, 5
    occ = np.zeros((nk, nb, nb))
    occ[:, np.arange(nocc), np.arange(nocc)] = 1.0
    occ[1, nocc - 1, nocc - 1] = 0.25                        # a fractional row
    Gij = jnp.asarray(occ)
    slices = SimpleNamespace(b0=0, nb_sigma=nb)
    assert transverse_exchange_occupations(
        Gij, SimpleNamespace(transverse_exchange_skip_bands=0), slices) is Gij
    masked = transverse_exchange_occupations(
        Gij, SimpleNamespace(transverse_exchange_skip_bands=2), slices)
    assert masked.shape == Gij.shape and masked.dtype == Gij.dtype
    weights = np.asarray(_occ_diag_full(masked, nb, nb + 1))
    expected = np.asarray(_occ_diag_full(Gij, nb, nb + 1)).copy()
    expected[:, :2] = 0.0
    assert np.array_equal(weights, expected)
    assert np.array_equal(np.asarray(Gij), occ)              # input untouched
    for bad in (nb, nb + 3):
        with pytest.raises(ValueError, match="skip_bands"):
            transverse_exchange_occupations(
                Gij, SimpleNamespace(transverse_exchange_skip_bands=bad), slices)

    # Exchange off: an exact zero of the production shape; nothing else of
    # the transverse family is touched (no plan, no V file).
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    zero = compute_sigma_x_bispinor(
        wfns_transverse=SimpleNamespace(slices=slices), Gij=Gij,
        bispinor_v_q_path=None, meta=SimpleNamespace(transverse_exchange=False,
                                                     nk_tot=nk),
        mesh_xy=mesh, mu_bases=None, verbose=False)
    assert zero.shape == (nk, nb, nb) and zero.dtype == jnp.complex128
    assert not np.any(np.asarray(zero))


def test_skip_count_must_close_a_semicore_manifold():
    from gw.gw_init import transverse_exchange_skip_bands
    from common.units import RYD_TO_EV

    # Two k-points: 2 bands at -50 eV, 3 valence bands near -5 eV, 2 empty.
    e_ev = np.array([[-50.1, -50.0, -6.0, -5.5, -5.0, 1.0, 2.0],
                     [-50.2, -49.9, -6.1, -5.4, -4.9, 1.1, 2.1]])
    wfn = SimpleNamespace(nelec=5, energies=(e_ev / RYD_TO_EV)[None])
    said = []
    take = lambda n: transverse_exchange_skip_bands(
        SimpleNamespace(bispinor_transverse_exchange_skip_bands=n), wfn, said.append)
    assert take(0) == 0 and not said
    assert take(2) == 2 and "bands 1-2" in said[-1]
    for bad in (1, 3, 5, 6):                                 # inside a manifold, or not semicore
        with pytest.raises(ValueError, match="GATE bispinor_transverse_exchange_skip_bands"):
            take(bad)


def test_alpha_switch_grammar_and_two_component_refusal(monkeypatch):
    from common import bispinor_diag as diag
    from common.bispinor_init import ALPHA_FS, HALFALPHA

    monkeypatch.delenv("LORRAX_DIAG_ALPHA_FS_SCALE", raising=False)
    assert HALFALPHA == 0.00364867628215 and ALPHA_FS == 2.0 * 0.00364867628215
    assert diag.alpha_fs_scale() == 1.0 and diag.active_switches() is None
    diag.refuse_on_two_component(bispinor=False)              # unset: nothing to refuse
    monkeypatch.setenv("LORRAX_DIAG_ALPHA_FS_SCALE", "0.5")
    assert diag.active_switches() == "LORRAX_DIAG_ALPHA_FS_SCALE=0.5"
    diag.refuse_on_two_component(bispinor=True)
    with pytest.raises(ValueError, match="GATE bispinor_diag_switch_route"):
        diag.refuse_on_two_component(bispinor=False)
    monkeypatch.delenv("LORRAX_DIAG_ALPHA_FS_SCALE")
    for name, key in diag.RETIRED_SWITCHES.items():
        monkeypatch.setenv(name, "off")
        with pytest.raises(ValueError, match="GATE bispinor_diag_switch_retired") as err:
            diag.refuse_on_two_component(bispinor=True)
        assert key in str(err.value)
        monkeypatch.delenv(name)
    diag.refuse_on_two_component(bispinor=True)
    for bad in ("0", "nan", "two", "-1"):
        monkeypatch.setenv("LORRAX_DIAG_ALPHA_FS_SCALE", bad)
        with pytest.raises(ValueError, match="LORRAX_DIAG_ALPHA_FS_SCALE"):
            diag.active_switches()


def test_alpha_scale_reaches_the_lift_only_in_the_small_block(tmp_path):
    """A fresh interpreter: the scale is read where the constant is defined."""
    code = (
        "import sys\n"
        "import numpy as np, jax\n"
        "jax.config.update('jax_enable_x64', True)\n"
        "from common.bispinor_init import (HALFALPHA, LARGE_BLOCK_LIFT,\n"
        "    RAW_KINETIC_BALANCE_LIFT, lift_to_4spinor)\n"
        "rng = np.random.default_rng(7)\n"
        "psi = rng.normal(size=(1, 2, 2, 5)) + 1j * rng.normal(size=(1, 2, 2, 5))\n"
        "g = rng.integers(-3, 4, size=(1, 5, 3)).astype(float)\n"
        "k = np.array([[0.1, 0.2, 0.3]])\n"
        "b = np.eye(3) * 1.3\n"
        "raw = np.asarray(lift_to_4spinor(psi, g, k, b,\n"
        "    representation=RAW_KINETIC_BALANCE_LIFT))\n"
        "big = np.asarray(lift_to_4spinor(psi, g, k, b,\n"
        "    representation=LARGE_BLOCK_LIFT))\n"
        "np.save(sys.argv[1], np.concatenate((raw.ravel(), big.ravel(),\n"
        "    np.array([HALFALPHA]))))\n")
    out = {}
    for label, scale in (("one", None), ("half", "0.5")):
        env = dict(os.environ)
        env.pop("LORRAX_DIAG_ALPHA_FS_SCALE", None)
        if scale is not None:
            env["LORRAX_DIAG_ALPHA_FS_SCALE"] = scale
        path = tmp_path / f"{label}.npy"
        subprocess.run([sys.executable, "-c", code, str(path)], check=True, env=env)
        out[label] = np.load(path)
    n = (out["one"].size - 1) // 2
    raw_one, big_one = out["one"][:n].reshape(1, 2, 4, 5), out["one"][n:2 * n]
    raw_half, big_half = out["half"][:n].reshape(1, 2, 4, 5), out["half"][n:2 * n]
    assert out["one"][-1].real == 0.00364867628215
    assert out["half"][-1].real == 0.5 * 0.00364867628215
    assert np.array_equal(big_one, big_half)                 # charge carrier
    assert np.array_equal(raw_one[:, :, :2], raw_half[:, :, :2])
    assert np.array_equal(0.5 * raw_one[:, :, 2:], raw_half[:, :, 2:])
    assert np.max(np.abs(raw_one[:, :, 2:])) > 0.0


# ==========================================================================
# Source: tests/test_bispinor_v_resident_cpu.py
# ==========================================================================
import os
from types import SimpleNamespace

import numpy as np
import pytest

N_Q, KGRID = 2, (2, 1, 1)
N_C, N_T = 5, 3                     # logical extents; the 2x2 carrier pads to 8 and 4
C_C, C_T = 8, 4


def _mesh():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    devices = jax.devices("cpu")
    if len(devices) < 4:
        pytest.skip("needs 4 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    from jax.sharding import Mesh
    return Mesh(np.array(devices[:4]).reshape(2, 2), ("x", "y"))


class _Parked:
    """Stands in for ``ParkedVTiles``: fresh device copies of fixed host tiles."""

    def __init__(self, tiles, mesh):
        self.tiles, self.mesh = tiles, mesh

    def restore(self):
        import jax
        from jax.sharding import NamedSharding, PartitionSpec as P
        put = lambda a, spec: None if a is None else jax.device_put(a, NamedSharding(self.mesh, spec))
        return [(put(V, P(None, "x", "y")), put(g0, P(*([None] * (g0.ndim - 1)), "x")) if g0 is not None else None)
                for V, g0 in self.tiles]


def _fixture(monkeypatch, mesh, *, seed=7):
    from gw import v_q_bispinor as vqb
    from gw import v_q_g_flat
    from symmetry_maps import verify_centroid_orbit_closure

    rng = np.random.default_rng(seed)
    cplx = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)
    # Junk in the carrier pad: the file clips it on write and zero-fills on read.
    cc = [(cplx(N_Q, C_C, C_C), cplx(1, C_C))]
    tt = [(cplx(N_Q, C_T, C_T), cplx(3, 1, C_T) if mu == nu else None)
          for mu, nu in vqb.UNIQUE_TILES[1:]]
    verdict = {}
    for n in (N_C, N_T):
        frac = (np.arange(3 * n).reshape(n, 3) % 4) / 4.0
        verdict[n] = verify_centroid_orbit_closure(frac, np.eye(3)[None], tnp=np.zeros((1, 3)))

    def resolve(*, centroid_indices, **_kw):
        n = len(centroid_indices)
        pad = C_C if n == N_C else C_T
        q_irr_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        return (None, q_irr_frac, np.arange(N_Q), None,
                np.arange(pad)[None, :], np.zeros((1, pad, 3), np.int32), True,
                SimpleNamespace(verdict=verdict[n]))

    monkeypatch.setattr(v_q_g_flat, "_resolve_ibz_q_list", resolve)
    monkeypatch.setattr(v_q_g_flat, "v_head_fn_in_V", lambda **_kw: None)
    monkeypatch.setattr(vqb, "_bispinor_qgrid_policy",
                        lambda **_kw: SimpleNamespace(unfold_sym_idx=np.zeros(N_Q, np.int64),
                                                      n_sym_spatial=1))
    monkeypatch.setattr(vqb, "_bispinor_tile_spec",
                        lambda mu, nu, **_kw: {"use_ibz": True, "is_charge_cc": mu == nu == 0})
    return cc, tt


def _build(cc, tt, mesh, path, *, resident):
    from gw.v_q_bispinor import compute_V_q_bispinor_g_flat_to_h5
    return compute_V_q_bispinor_g_flat_to_h5(
        zeta_C_loader=None, zeta_T_loaders=(None, None, None), output_h5_path=path,
        mesh_xy=mesh, kgrid=KGRID, fft_grid=(4, 4, 4), bvec=np.eye(3), cell_volume=1.0,
        sys_dim=3, n_rmu_C=N_C, n_rmu_T=N_T, sym=object(),
        centroid_C_idx=np.arange(N_C), centroid_T_idx=np.arange(N_T), use_ibz=True,
        cc_tile=_Parked(cc, mesh), tt_tiles=_Parked(tt, mesh), mc_average_vcoul_body=False,
        policy={"coulomb": "fixture", "tt_head": False}, resident=resident)


def test_key_false_writes_no_file_and_reads_the_file_tiles_bit_for_bit(monkeypatch, tmp_path):
    mesh = _mesh()
    from file_io.restart_bundle import BispinorVqReader, read_photon_charge
    from gw.v_q_bispinor import ResidentBispinorV, bispinor_v_source
    cc, tt = _fixture(monkeypatch, mesh)

    (tmp_path / "true").mkdir()
    (tmp_path / "false").mkdir()
    file_path = str(tmp_path / "true" / "v_q_bispinor.h5")
    label = str(tmp_path / "false" / "v_q_bispinor.h5")
    written, g0_file = _build(cc, tt, mesh, file_path, resident=False)
    held, g0_held = _build(cc, tt, mesh, label, resident=True)

    # Key false: nothing under tmp/, and the run's consumers resolve the held V.
    assert os.listdir(tmp_path / "false") == []
    assert isinstance(held, ResidentBispinorV) and str(held) == label
    assert bispinor_v_source(label) is held
    assert bispinor_v_source(file_path) == file_path
    assert os.path.exists(file_path)

    for a, b in zip(g0_file, g0_held):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    with BispinorVqReader(written, mesh) as rf, BispinorVqReader(held, mesh) as rh:
        assert (rf.kgrid, rf.n_rmu_C, rf.n_rmu_T, rf.n_q_total) == (
            rh.kgrid, rh.n_rmu_C, rh.n_rmu_T, rh.n_q_total)
        for family in (0, 1):
            assert rf.q_tables[family].digest() == rh.q_tables[family].digest()
            assert rf.q_headers[family].centroid_hash == rh.q_headers[family].centroid_hash
        for mu in range(4):
            for nu in range(4):
                x, y = rf.get_tile(mu, nu), rh.get_tile(mu, nu)
                assert x.shape == y.shape and x.sharding == y.sharding, (mu, nu)
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=str((mu, nu)))
    np.testing.assert_array_equal(
        np.asarray(getattr(read_photon_charge(written, mesh, retain_wedge=True), "values",
                           read_photon_charge(written, mesh, retain_wedge=True))),
        np.asarray(getattr(read_photon_charge(held, mesh, retain_wedge=True), "values",
                           read_photon_charge(held, mesh, retain_wedge=True))))
    # A second read of the held V is the same (host copy, not consumed).
    with BispinorVqReader(held, mesh) as rh:
        np.testing.assert_array_equal(np.asarray(rh.get_tile(1, 2)), np.asarray(rh.get_tile(1, 2)))


def test_resident_identity_is_content_bound(monkeypatch, tmp_path):
    mesh = _mesh()
    from gw.response_bank import authenticate_coulomb
    from gw.sigma_x_bispinor import _packed_key
    from gw.v_q_bispinor import forget_resident_bispinor_v
    cc, tt = _fixture(monkeypatch, mesh)
    a, _ = _build(cc, tt, mesh, str(tmp_path / "a" / "v.h5"), resident=True)
    b, _ = _build(cc, tt, mesh, str(tmp_path / "b" / "v.h5"), resident=True)
    assert a.digest() == b.digest()                     # deterministic for the same tiles
    tt[3] = (tt[3][0] * (1 + 1e-15), tt[3][1])
    c, _ = _build(cc, tt, mesh, str(tmp_path / "c" / "v.h5"), resident=True)
    assert c.digest() != a.digest()

    resource = dict(path=str(a), basis="photon", q_irr_full_idx=[0, 1], sha256=a.digest(),
                    resident=True)
    authenticate_coulomb({"coulomb": resource}, [0, 1])
    with pytest.raises(ValueError, match="resident photon V"):
        authenticate_coulomb({"coulomb": dict(resource, sha256=c.digest())}, [0, 1])
    forget_resident_bispinor_v(str(a))
    with pytest.raises(ValueError, match="resident photon V"):
        authenticate_coulomb({"coulomb": resource}, [0, 1])

    plan = SimpleNamespace(sym_perm=np.arange(3), L_table=np.zeros((1, 3, 3)))
    basis = SimpleNamespace(canonical_indices=np.arange(3))
    layout = SimpleNamespace(packed_extent=12)
    assert _packed_key(a, plan, basis, layout, mesh) != _packed_key(b, plan, basis, layout, mesh)


# ==========================================================================
# Source: tests/test_oneshot_sigma_lorentz_output.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np


def test_oneshot_writes_sector_matrices_with_identity_rotation(tmp_path, caplog):
    import h5py
    from common.units import RYD_TO_EV
    from gw.gw_output import write_oneshot_sigma_lorentz
    from gw.sigma_dispatch import SIGMA_KSET_FULL_BZ

    nk, nb = 2, 3
    rng = np.random.default_rng(5)
    parts = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    result = SimpleNamespace(sigma_lorentz_skij_ry=parts, kset=SIGMA_KSET_FULL_BZ)
    sym = SimpleNamespace(unfolded_kpts=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]))
    slices = SimpleNamespace(b0=0)
    said = []
    cfg = lambda bisp, debug: SimpleNamespace(
        bispinor=bisp, debug=SimpleNamespace(sigma_lorentz_debug_output=debug))
    for bisp, debug in ((False, True), (True, False)):
        assert write_oneshot_sigma_lorentz(cfg(bisp, debug), str(tmp_path), result,
                                            sym, slices, said.append) is None
    assert not list(tmp_path.iterdir())
    from common.provenance import set_run_provenance
    stamp = "hartree=on; exchange=off; semicore=excluded_bands:8"
    set_run_provenance(four_current_carrier="pauli_charge_rkb_current_v1",
                       bispinor_transverse_terms=stamp)
    try:
        with caplog.at_level("INFO", logger="lorrax.card"):
            path = write_oneshot_sigma_lorentz(cfg(True, True), str(tmp_path), result, sym,
                                                slices, said.append)
    finally:
        set_run_provenance()
    with h5py.File(path, "r") as h5:
        assert h5.attrs["basis"] == "dft"
        assert h5.attrs["bispinor_transverse_terms"].decode() == stamp
        assert h5.attrs["four_current_carrier"].decode() == "pauli_charge_rkb_current_v1"
        assert np.allclose(h5["sigma_lorentz_skij_ev"][()], parts * RYD_TO_EV, rtol=0, atol=1e-12)
        assert np.array_equal(h5["U_dft_to_qp_kij"][()],
                              np.broadcast_to(np.eye(nb), (nk, nb, nb)))
        assert h5.attrs["role"] == "one_shot" and int(h5.attrs["call_index"]) == 0
        assert list(h5.attrs["sectors"]) == ["CC", "CT+TC", "TT"]
    assert any("sigma_lorentz_oneshot.h5" in r.getMessage() for r in caplog.records)


def test_debug_writer_runs_after_the_primary_outputs():
    """In ``gw_jax._write_gw_results`` the sector writer follows ``write_results``.

    Read from the source (the driver needs the native library to import): a
    raising debug writer must not cost the run its eqp and sigma files.
    """
    import ast
    from pathlib import Path
    src = Path(__file__).resolve().parents[2] / "src" / "gw" / "gw_jax.py"
    tree = ast.parse(src.read_text())
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "_write_gw_results")
    calls = [(n.lineno, n.func.id) for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id in ("write_results", "write_oneshot_sigma_lorentz")]
    order = [name for _line, name in sorted(calls)]
    assert order == ["write_results", "write_oneshot_sigma_lorentz"], order


# ==========================================================================
# Source: tests/test_hsuite_bispinor_null.py
# ==========================================================================
import numpy as np
import pytest


def _deck_keys(text):
    keys = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            keys[key] = value
    return keys


def test_null_decks_differ_by_the_representation_only():
    from tests.hsuite import chain

    twin = _deck_keys(chain.RESTART_DECKS["bt_twin.in"])
    null = _deck_keys(chain.RESTART_DECKS["bisp_bt_null.in"])
    ref = _deck_keys(chain.RESTART_DECKS["bisp_bt.in"])
    assert null["bispinor_gw"] == "bare_transverse" and null["bispinor"] == "true"
    assert null["bispinor_transverse_hartree"] == "false"
    assert null["bispinor_transverse_exchange"] == "false"
    assert "bispinor_transverse_hartree" not in ref
    diff = {k for k in set(twin) | set(null) if twin.get(k) != null.get(k)}
    per_file = {"sigma_diag_file", "eqp0_file", "eqp1_file", "report_file",
                "sigma_omega_h5_file"}
    assert diff - per_file == {
        "bispinor", "bispinor_gw", "centroids_file_current", "kin_ion_file",
        "bispinor_transverse_hartree", "bispinor_transverse_exchange"}
    assert twin["centroids_file"] == null["centroids_file"]
    names = [name for name, _module, _argv in chain.STAGES]
    # bt_twin reads dipole_bisp's file (the window the head authenticates).
    assert (names.index("kin_ion") < names.index("dipole_bisp") < names.index("bt_twin")
            < names.index("bisp_bt") < names.index("bisp_bt_null") < names.index("bisp_sc"))
    # Each is a fresh tangential one-shot after another one (tmp/screening + legacy tmp/mpa cleared).
    assert all(chain._CLEAR_BEFORE[n] == ("tmp/screening", "tmp/mpa")
               for n in ("bt_twin", "bisp_bt", "bisp_bt_null"))
    for deck in ("bt_twin.in", "bisp_bt.in", "bisp_bt_null.in"):
        keys = _deck_keys(chain.RESTART_DECKS[deck])
        dip = _deck_keys(chain.RESTART_DECKS["bisp_sc.in"])     # dipole_bisp's input file
        assert all(keys[k] == dip[k] for k in ("nval", "ncond", "number_bands",
                                               "wfn_file", "sys_dim")), deck


def test_twin_comparator_fails_on_a_carrier_sized_difference(tmp_path, capsys):
    import h5py
    from tests.hsuite import chain

    rng = np.random.default_rng(1)
    m = rng.normal(size=(2, 3, 3)) + 1j * rng.normal(size=(2, 3, 3))
    pair = rng.normal(size=(2, 2, 3, 3)) + 0j

    def write(name, **members):
        with h5py.File(tmp_path / name, "w") as h5:
            for key, value in members.items():
                h5[key] = value

    write("twin.h5", hartree_kij_ev=m, sigma_sx_kij_ev=m, sigma_c_kij_ev=pair)
    rule = chain.CHECKS["bisp_bt_null"]["twin"]
    rule = ("mine.h5", "twin.h5") + rule[2:]
    write("mine.h5", hartree_scalar_kij_ev=m + 1e-6, sigma_sx_kij_ev=m,
          sigma_c_kij_ev=pair, hartree_transverse_kij_ev=np.zeros_like(m))
    assert chain.twin_problems(tmp_path, "bisp_bt_null", rule) == []
    assert "hartree_scalar_kij_ev max|diff|" in capsys.readouterr().out
    # The old carrier moved V_H by meV; 0.1 meV must already fail.
    write("mine.h5", hartree_scalar_kij_ev=m, sigma_sx_kij_ev=m + 1e-4,
          sigma_c_kij_ev=pair, hartree_transverse_kij_ev=1e-12 + np.zeros_like(m))
    problems = chain.twin_problems(tmp_path, "bisp_bt_null", rule)
    assert any("sigma_sx_kij_ev differs" in p for p in problems)
    assert any("hartree_transverse_kij_ev is not exactly zero" in p for p in problems)


def test_linearity_law_is_s_squared():
    from tests.hsuite.bispinor_linearity import linearity_problems

    rng = np.random.default_rng(2)
    h, b, vh, c = (rng.normal(size=(2, 3, 3)) for _ in range(4))
    x = rng.normal(size=(2, 3, 3))
    s = 2.0 ** -0.5
    full = dict(hartree_transverse_kij_ev=h, sigma_sx_kij_ev=x + b,
                hartree_scalar_kij_ev=vh, sigma_c_kij_ev=c)
    charge = dict(full, sigma_sx_kij_ev=x)
    good = dict(full, hartree_transverse_kij_ev=s**2 * h, sigma_sx_kij_ev=x + s**2 * b)
    assert linearity_problems(full, good, charge, scale=s, rtol=1e-10) == []
    linear = dict(good, sigma_sx_kij_ev=x + s * b)
    assert any("Sigma^B" in p for p in linearity_problems(full, linear, charge,
                                                          scale=s, rtol=1e-6))
    moved = dict(good, sigma_c_kij_ev=c + 1e-3)
    assert any("sigma_c" in p for p in linearity_problems(full, moved, charge,
                                                          scale=s, rtol=1e-6))
    with pytest.raises(KeyError):
        linearity_problems({}, good, charge, scale=s, rtol=1e-6)


def test_missing_reference_is_reported_not_passed():
    from tests.hsuite import chain
    written = chain.reference_missing_line("bisp_bt", written=True)
    assert "reference missing" in written and "numeric review" in written
    failed = chain.reference_missing_line("bisp_bt", written=False)
    assert failed.startswith("bisp_bt: reference missing")


def test_unwritten_h5_is_a_comparison_failure_not_a_crash(tmp_path):
    from tests.hsuite import chain
    got = chain.captured(tmp_path, "bisp_bt", {"h5": ["sigma_lorentz_oneshot.h5"]})
    assert list(got) == ["sigma_lorentz_oneshot.h5:FILE_NOT_WRITTEN"]
    problems = chain.compare("bisp_bt", got, {"sigma_lorentz_oneshot.h5:sigma_lorentz_skij_ev": got[
        "sigma_lorentz_oneshot.h5:FILE_NOT_WRITTEN"]})
    assert any("missing" in p for p in problems) and any("not in the reference" in p for p in problems)
    assert chain.twin_problems(tmp_path, "bisp_bt_null", ("a.h5", "b.h5", (), ())) == [
        "bisp_bt_null: a.h5 was not written", "bisp_bt_null: b.h5 was not written"]


# ==========================================================================
# Source: tests/test_hsuite_full_bse.py
# ==========================================================================
import shutil
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "hsuite" / "fixture"


def _keys(text):
    keys = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            keys[key] = value
    return keys


@pytest.fixture()
def run(tmp_path):
    from tests.hsuite import chain
    shutil.copy(FIXTURE / "WFN.h5", tmp_path)
    (tmp_path / "centroids_frac_6.txt").write_text("0 0 0\n")
    chain.write_decks(tmp_path)
    return tmp_path


def test_the_full_bse_decks_differ_from_the_bse_deck_by_the_full_bse_keys(run):
    base = _keys((run / "gnppm.in").read_text())
    davidson = _keys((run / "bse_full.in").read_text())
    dense = _keys((run / "bse_full_dense.in").read_text())
    assert {k: v for k, v in davidson.items() if base.get(k) != v} == {
        "eqp_corrections": "full_bse_eqp.dat", "full_bse": "true",
        "full_bse_solver": "davidson"}
    # the dense solve reads no iteration cap (bse_jax refuses one): the only key it drops
    assert set(base) - set(dense) == {"solver_max_iter"}
    assert {k: v for k, v in dense.items() if base.get(k) != v} == {
        "eqp_corrections": "full_bse_eqp.dat", "full_bse": "true",
        "full_bse_solver": "dense"}
    exb, exb_full = (_keys((run / n).read_text()) for n in ("excited.in", "excited_full.in"))
    assert {k: v for k, v in exb_full.items() if exb.get(k) != v} == {
        "eqp_corrections": "full_bse_eqp.dat", "full_bse": "true",
        "full_bse_solver": "davidson"}
    assert set(exb) <= set(exb_full)


def test_bse_jax_parses_both_full_bse_decks(run):
    from tests._wave_fixtures import import_bse_jax
    bse_jax = import_bse_jax()
    _, dav = bse_jax.parse_args(["-i", str(run / "bse_full.in")])
    _, den = bse_jax.parse_args(["-i", str(run / "bse_full_dense.in")])
    for args, solver in ((dav, "davidson"), (den, "dense")):
        assert args.tda is False and args.full_bse_solver == solver
        assert args.full_bse_instability == "refuse"
        assert (args.n_val, args.n_cond, args.n_eig) == (1, 2, 2)
        assert not args.rpa and Path(args.eqp).name == "full_bse_eqp.dat"
    assert dav.max_lanczos_iter == 40 and den.max_lanczos_iter is None
    # the Tamm-Dancoff stage's own deck still parses as before
    _, tda = bse_jax.parse_args(["-i", str(run / "gnppm.in")])
    assert tda.tda is True and tda.eqp is None


def test_exciton_bands_parses_the_full_bse_deck(run):
    from tests._wave_fixtures import import_exciton_bands
    exb = import_exciton_bands()
    parser = exb.build_parser()

    def parse(name):
        args = parser.parse_args(["-i", str(run / name)])
        exb.deck_settings(parser, args)
        return args
    full, tda = parse("excited_full.in"), parse("excited.in")
    assert full.full_bse and full.full_solver == "davidson" and full.full_instability == "refuse"
    assert full.solver == "davidson" and full.max_iter == 40 and not tda.full_bse
    assert (full.n_val, full.n_cond, full.n_eig) == (1, 1, 1) and Path(full.eqp).name == "full_bse_eqp.dat"


def test_scissor_eqp_file(tmp_path):
    from file_io.restart_bundle import read_bgw_eqp
    from gw.eqp_bgw import write_bgw_eqp
    from tests.hsuite import chain
    rng = np.random.default_rng(0)
    kpts = np.array([[0, 0, 0], [0.2, 0, 0], [0.4, 0.4, 0]])
    e_dft = np.sort(rng.normal(size=(3, 5)), axis=1) * 3
    write_bgw_eqp(str(tmp_path / "gnppm_eqp1.dat"), kpts, e_dft, e_dft + 0.37, band_offset=0,
                  comments=("footer",))
    chain.write_full_bse_eqp(tmp_path)
    k, dft, qp, offset = read_bgw_eqp(str(tmp_path / chain.FULL_BSE_EQP))
    assert offset == 0 and np.allclose(k, kpts) and dft.shape == (3, 5)
    assert np.allclose(dft, e_dft, atol=1e-8)
    assert np.allclose(qp[:, :3], e_dft[:, :3], atol=1e-8)
    assert np.allclose(qp[:, 3:], e_dft[:, 3:] + chain.FULL_BSE_SCISSOR_EV, atol=1e-8)


def test_roots_row_and_the_dense_against_davidson_comparator(tmp_path, capsys):
    import re
    from tests.hsuite import chain
    sample = "  state       energy (eV)\n  S001        4.12346\n  S002        4.50011\n"
    assert [float(v) for v in re.findall(chain.BSE_ROOT_ROW, sample, re.MULTILINE)] == [4.12346, 4.50011]

    def log(name, roots):
        (tmp_path / f"{name}.rank0.log").write_text(
            "  state       energy (eV)\n" + "".join(
                f"  S{i + 1:03d}  {r:15.5f}\n" for i, r in enumerate(roots)))
    log("bse_full", [4.12346, 4.50011])
    log("bse_full_dense", [4.12346, 4.50011])
    assert chain.stdout_twin_problems(tmp_path, "bse_full_dense", "bse_full") == []
    log("bse_full_dense", [4.12346, 4.50011 + 2e-4])           # beyond ATOL["bse_ev"]
    assert "differ" in chain.stdout_twin_problems(tmp_path, "bse_full_dense", "bse_full")[0]
    log("bse_full_dense", [4.12346 + 5e-5, 4.50011])           # within it
    assert chain.stdout_twin_problems(tmp_path, "bse_full_dense", "bse_full") == []
    log("bse_full_dense", [4.12346])                            # a root missing
    assert "roots" in chain.stdout_twin_problems(tmp_path, "bse_full_dense", "bse_full")[0]
    (tmp_path / "bse_full.rank0.log").unlink()
    assert "--only" in chain.stdout_twin_problems(tmp_path, "bse_full_dense", "bse_full")[0]
    assert "roots max|diff|" in capsys.readouterr().out


def test_stage_order_and_rules():
    from tests.hsuite import chain
    names = [name for name, _module, _argv in chain.STAGES]
    assert (names.index("gnppm") < names.index("bse") < names.index("bse_full")
            < names.index("bse_full_dense") < names.index("htransform")
            < names.index("exciton_bands") < names.index("exciton_bands_full")
            < names.index("cohsex"))
    assert len([n for n in names if n not in chain.OPT_IN]) == 22
    argv = {name: a for name, _module, a in chain.STAGES}
    assert argv["exciton_bands_full"][-4:] == ["--out-prefix", "exciton_full",
                                               "--report-file", "exciton_full.out"]
    assert "--vq-mode" in argv["exciton_bands_full"] and "ongrid" in argv["exciton_bands_full"]
    assert chain.CHECKS["bse_full_dense"]["stdout_twin"] == "bse_full"
    assert chain.CHECKS["exciton_bands_full"]["rows"] == [("exciton_full.dat", 6)]
    assert set(chain._PREPARE) == {"bse_full", "bse_full_dense", "exciton_bands_full", "kmeans_auto_refine"}


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_bispinor_pauli_carrier.py
if __name__ == "__main__":
    main()
