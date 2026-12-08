"""Consolidated LORRAX test suite: ``tests/unit/test_unit_tdagw.py``.

Covers: test_checkpoint_restart_cpu, test_prop_integrators_cpu, test_validation_rabi_cpu, test_tdgw_checkpoint_crash_cpu, test_tdgw_checkpoint_interrupt_cpu.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/tdagw/test_checkpoint_restart_cpu.py
# ==========================================================================
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
h5py = pytest.importorskip("h5py")

from tests.tdagw import _validation_systems as vs  # noqa: E402
from tdagw import tdgw_io  # noqa: E402


def _main_write_checkpoint(path, *, it_next, tchkp, lessG, carry=None):
    """``tdgw_io.write_checkpoint`` as on main before 2026-11-22 (the old format)."""
    with h5py.File(path, "a") as f:
        c = f["tdgw_data/checkpoint"]
        c["it_next"][...] = it_next
        c["tchkp"][...] = tchkp
        c["lessG_knn"][...] = lessG
        if carry is not None:
            if "lorrax" in c:
                del c["lorrax"]
            g = c.create_group("lorrax")
            for i, leaf in enumerate(carry["leaves"]):
                g.create_dataset(f"leaf_{i:03d}", data=np.asarray(leaf))
            g.attrs["n_leaves"] = len(carry["leaves"])
            g.attrs["step"] = int(carry["step"])
            g.attrs["fingerprint"] = carry["fingerprint"]


def _run(outdir, header, system, *, tf_as, load_from=""):
    from common.collectives import resolve_mesh
    from tdagw import stages
    from tdagw.td_config import parse_td_deck
    nb = int(system["e_ev"].shape[1])
    raw = {"control": {"calc_type": "IP",
                       "timesteps": {"t0": 0, "tf": float(tf_as), "dt_measure": 100.0, "ntcheck": 5},
                       "ivp": {"rtol": 1e-10, "atol": 1e-14},
                       "files": {"outdir": str(outdir), "load_header_from": str(header),
                                 "load_checkpoint_from": str(load_from)}},
           "system": {"ibndmin": 1, "ibndmax": nb, "ivbm": int(system["n_val"]),
                      "geometry": "slab", "depopulation": 0.005, "dephasing": 0.02},
           "measurements": {"types": ["density_matrix"]},
           "lorrax": {"method": "rk4", "dt": 10.0, "n_corr": 2, "intraband": False,
                      "trials": [vs.circular_trial(2.0e9, 2.0, sign=+1)]}}
    deck = parse_td_deck(raw, source=str(outdir))
    mesh = resolve_mesh(None)
    sysd = stages.load_system(deck, mesh)
    model = stages.build_self_energy(deck, sysd, mesh)
    outs = stages.open_outputs(deck, sysd)
    stages.propagate(deck, sysd, model, tdgw_io.efield_function(deck.trials), outs, mesh,
                     say=lambda s: None)
    path = outs.paths[0]
    with h5py.File(path, "r") as f:
        rows = f["tdgw_data/time_domain/density_matrix/data"][()]
    return path, rows, tdgw_io.read_checkpoint(path)


def test_restart_from_both_formats_is_bitwise(tmp_path, monkeypatch):
    tl = vs.two_level()
    header = vs.write_header(str(tmp_path / "hdr"), tl)
    _, rows_c, rec_c = _run(tmp_path / "C", header, tl, tf_as=4000.0)
    for fmt in ("slotted", "before"):
        with monkeypatch.context() as mp:
            if fmt == "before":
                mp.setattr(tdgw_io, "write_checkpoint", _main_write_checkpoint)
            path_a, rows_a, rec_a = _run(tmp_path / f"A_{fmt}", header, tl, tf_as=2000.0)
        with h5py.File(path_a, "r") as f:
            has = sorted(k for k in f["tdgw_data/checkpoint"])
        assert ("lorrax" in has) == (fmt == "before") and ("lorrax_record" in has) == (fmt == "slotted"), has
        assert rec_a["it_next"] == rows_a.shape[0] > 5 and not rec_a["torn"], rec_a["it_next"]
        _, rows_b, rec_b = _run(tmp_path / f"B_{fmt}", header, tl, tf_as=4000.0,
                                load_from=tmp_path / f"A_{fmt}")
        assert rows_b.shape == rows_c.shape and np.array_equal(rows_b, rows_c), (
            fmt, float(np.max(np.abs(rows_b - rows_c))))
        assert rec_b["it_next"] == rec_c["it_next"] and rec_b["step"] == rec_c["step"]
        assert all(np.array_equal(a, b) for a, b in zip(rec_b["leaves"], rec_c["leaves"])), fmt


def test_restart_without_carry_refuses(tmp_path):
    tl = vs.two_level()
    header = vs.write_header(str(tmp_path / "hdr"), tl)
    os.makedirs(tmp_path / "plain", exist_ok=True)
    # A TDGW-style file: init_output alone, no LORRAX carry.
    os.symlink(os.path.join(header, "tdgw.h5"), tmp_path / "plain" / "tdgw.h5")
    with pytest.raises(ValueError, match="td_restart_carry"):
        _run(tmp_path / "R", header, tl, tf_as=2000.0, load_from=tmp_path / "plain")


# ==========================================================================
# Source: tests/tdagw/test_prop_integrators_cpu.py
# ==========================================================================
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

from solvers import time_integrators as ti   # noqa: E402

N, NOCC, T_END = 6, 3, 2.0


def _problem(gamma=0.0, amp=0.4, g=0.3, intra=0.0):
    rng = np.random.default_rng(7)
    eps = np.sort(rng.uniform(0.0, 3.0, N))
    d = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    d = 0.5 * (d + d.conj().T)
    np.fill_diagonal(d, 0.0)
    w = rng.uniform(0.2, 1.0, (N, N))
    w = 0.5 * (w + w.T)
    rho_eq = np.diag((np.arange(N) < NOCC).astype(float)).astype(complex)
    gam = np.full((N, N), gamma) * (1 - np.eye(N)) + 0.5 * gamma * np.eye(N)
    s, _ = np.linalg.qr(np.eye(N) + 0.3 * (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))))
    return dict(eps=eps, d=d, w=g * w, rho_eq=rho_eq, gam=gam, amp=amp, s=s, intra=intra)


def _parts(p):
    eps = jnp.asarray(p["eps"])
    dlt = eps[:, None] - eps[None, :]
    h0 = jnp.diag(eps.astype(jnp.complex128))
    d, w, req, gam, s = (jnp.asarray(p[k]) for k in ("d", "w", "rho_eq", "gam", "s"))
    fld = lambda t: p["amp"] * jnp.sin(1.3 * t) * jnp.exp(-0.3 * (t - 1.0) ** 2)
    field = lambda t: fld(t) * d
    state_part = lambda t, x: w * x
    comm = lambda a, r: a @ r - r @ a
    lmap = lambda t, x: p["intra"] * fld(t) * (s @ x @ s.conj().T - x)     # intraband-like
    rhs = lambda t, r: (-1j * comm(h0 + field(t) + w * (r - req), r) - gam * (r - req)
                        + lmap(t, r - req) + lmap(t, req))
    nonlin = lambda t, r: -1j * comm(field(t) + w * (r - req), r) + lmap(t, r) + gam * req
    lam = -1j * dlt - gam
    free = lambda m, sft: jnp.exp(-1j * sft * dlt) * m
    f = jnp.real(jnp.diag(req))

    def conj_dev(wm, x, tau):
        wm = 0.5 * (wm + wm.conj().T)
        e, v = jnp.linalg.eigh(wm)
        vh = v.conj().T
        ph = jnp.exp(-1j * tau * e)
        em1 = -2.0 * jnp.sin(0.5 * tau * e) ** 2 - 1j * jnp.sin(tau * e)
        g = v @ (em1[:, None] * vh)
        ux = v @ ((vh @ x @ v) * (ph[:, None] * jnp.conj(ph)[None, :])) @ vh
        gf = g * f[None, :]
        return ux + gf + gf.conj().T + gf @ g.conj().T

    def conj_full(wm, x, tau):
        """The Schroedinger-picture conjugation of the whole state (wm includes H0)."""
        e, v = jnp.linalg.eigh(0.5 * (wm + wm.conj().T))
        u = (v * jnp.exp(-1j * tau * e)[None, :]) @ v.conj().T
        return u @ (req + x) @ u.conj().T - req

    def remainder(t, x, tau):
        decay = jnp.exp(-0.5 * gam * tau)
        x = decay * x
        if p["intra"]:
            x = ti.rk4_step(lambda sft, y: lmap(sft, y) + lmap(sft, req), t, x, tau)
        return decay * x

    return dict(field=field, state_part=state_part, rhs=rhs, nonlin=nonlin, lam=lam,
                free=free, conj_dev=conj_dev, conj_full=conj_full, remainder=remainder,
                rho_eq=req, h0=h0)


def _rho0(p, small=0.2):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    q, _ = np.linalg.qr(np.eye(N) + small * a)
    return q @ p["rho_eq"] @ q.conj().T


def _scipy_reference(p, r0, method="DOP853", rtol=1e-13, atol=1e-15, **kw):
    f = _parts(p)
    fun = lambda t, y: np.asarray(f["rhs"](t, jnp.asarray(y.reshape(N, N)))).ravel()
    return solve_ivp(fun, (0.0, T_END), r0.ravel(), method=method, rtol=rtol, atol=atol, **kw)


# ---------------------------------------------------------------- G1 / R1 ----

def _dp54_vs_scipy():
    p = _problem(gamma=0.02)
    f = _parts(p)
    r0 = _rho0(p)
    times = np.linspace(0.0, T_END, 21)
    ref = _scipy_reference(p, r0, method="RK45", rtol=1e-6, atol=1e-9,
                           t_eval=times, first_step=0.01)

    @jax.jit
    def run(y0):
        st = ti.dp54_initial_state(f["rhs"], 0.0, y0, 0.01)
        return ti.dp54_advance(f["rhs"], st, t_bound=T_END, max_step=np.inf, atol=1e-9,
                               rtol=1e-6, count=N * N, sample_times=jnp.asarray(times),
                               sample_fn=lambda t, y: y)

    st, samples = run(jnp.asarray(r0))
    got = np.asarray(samples).reshape(len(times), -1)
    rel = np.max(np.abs(got - ref.y.T)) / np.max(np.abs(ref.y))
    return int(st.n_rhs), int(ref.nfev), rel


def _check_dp54_reproduces_scipy_rk45():
    n_rhs, nfev, rel = _dp54_vs_scipy()
    assert n_rhs == nfev and rel <= 1e-12, (n_rhs, nfev, rel)


def _check_red_twin_dp54_wrong_safety_factor(monkeypatch):
    monkeypatch.setattr(ti, "DP54_SAFETY", 0.8)
    n_rhs, nfev, rel = _dp54_vs_scipy()
    assert not (n_rhs == nfev and rel <= 1e-12), (n_rhs, nfev, rel)


# ---------------------------------------------------------------- G2 / R2 ----

# ---------------------------------------------------------------- G3 / R3 ----

# ------------------------------------------------------ G4 / G5 / R4 / R5 ----

@pytest.fixture(scope="module", params=["gamma", "intraband"])
def split(request):
    p = _problem(gamma=0.4) if request.param == "gamma" else _problem(intra=0.8)
    r0 = _rho0(p)
    ref = _scipy_reference(p, r0).y[:, -1].reshape(N, N)
    return p, r0, ref


# ---------------------------------------------------------------- G6 / R6 ----

@pytest.fixture(scope="module")
def weak():
    p = _problem(gamma=0.0, amp=1e-9)
    r0 = _rho0(p, small=1e-9)
    ref = _scipy_reference(p, r0, atol=1e-24).y[:, -1].reshape(N, N)
    return p, r0, ref, np.linalg.norm(ref - p["rho_eq"])


# ---------------------------------------------------------------- G7 / R7 ----

# ---------------------------------------------------------------- G8 / R8 ----

def test_dp54_reproduces_scipy_rk45(monkeypatch):
    """G1 and R1: DP54 takes RK45 steps; the wrong safety factor does not."""
    _check_dp54_reproduces_scipy_rk45()
    with monkeypatch.context() as mp:
        _check_red_twin_dp54_wrong_safety_factor(mp)


# ==========================================================================
# Source: tests/tdagw/test_validation_rabi_cpu.py
# ==========================================================================
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from tests.tdagw import _validation_systems as vs  # noqa: E402
from tests.tdagw._validation_systems import record  # noqa: E402,F401  (fixture)
from common.units import RYD_TO_EV  # noqa: E402

TF_AS, MDT_AS = 48000.0, 100.0
W_EV, E0_CW = 2.0, 2.0e9
TAU_AS = 4000.0
TC_AS = 6 * TAU_AS
GAMMA_EV = (0.005, 0.02)                 # depopulation, dephasing

#: (method, coarse step, fine step, nominal order at Gamma = 0, at Gamma != 0, tol)
SCHEMES = [("dp54", 1e-8, 1e-10, None, None, 1e-8),
           ("rk4", 10.0, 5.0, 4, 4, 1e-7),
           ("etdrk4", 20.0, 10.0, 4, 4, 1e-7),
           ("magnus2", 5.0, 2.5, 2, 2, 3e-5),
           ("cfm4", 20.0, 10.0, 4, 4, 1e-7)]


def _setup():
    tl = vs.two_level()
    tau = TAU_AS / vs.T_AS
    g0 = np.sqrt(np.pi) / (2 * tau)                # int g dt = pi/2: full inversion
    e0_pulse = g0 * np.sqrt(2) / tl["d"] * vs.E_VM
    trials = [vs.circular_trial(E0_CW, W_EV, sign=+1), vs.circular_trial(E0_CW, W_EV, sign=-1),
              vs.circular_trial(e0_pulse, W_EV, sign=+1,
                                envelope=vs.gaussian_env(TC_AS, TAU_AS))]
    g = E0_CW / vs.E_VM * tl["d"] / np.sqrt(2)
    w = (W_EV / vs.HBAR_EV_AS) * vs.T_AS
    gfun = lambda t: g0 * np.exp(-((t - TC_AS / vs.T_AS) / tau) ** 2)   # noqa: E731
    return tl, trials, g, w, gfun


def _reference(gap, g, w, gfun, t, gam):
    g1, g2 = (x / vs.HA_IN_EV for x in gam)
    ref = np.zeros((3, t.size, gap.size, 2, 2), complex)
    for k in range(gap.size):
        ref[0, :, k] = vs.rabi_exact(gap[k], g, w, t, sign=+1, gamma1=g1, gamma2=g2)
        ref[1, :, k] = vs.rabi_exact(gap[k], g, w, t, sign=-1, gamma1=g1, gamma2=g2)
        ref[2, :, k] = vs.rabi_pulse_reference(gap[k], gfun, w, t, gamma1=g1, gamma2=g2)
    return ref


def _run__validation_rabi(tmp, hdr, tl, trials, method, step, gam):
    kw = dict(rtol=step) if method == "dp54" else dict(dt_as=step)
    res, stats = vs.run_deck(os.path.join(tmp, f"{method}_{step}_{gam[0]}"), hdr, tl,
                             trials=trials, tf_as=TF_AS, dt_measure_as=MDT_AS, method=method,
                             atol=1e-14, depopulation_ev=gam[0], dephasing_ev=gam[1],
                             measurements=("Efield", "density_matrix"), **kw)
    t = res[0]["density_matrix"][0]
    return t, np.stack([r["density_matrix"][1] for r in res]), stats


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    tmp = str(tmp_path_factory.mktemp("rabi"))
    tl, trials, g, w, gfun = _setup()
    hdr = vs.write_header(os.path.join(tmp, "hdr"), tl)
    gap = vs.energies_ha(tl)[:, 1]
    out = dict(tl=tl, trials=trials, g=g, w=w, gfun=gfun, tmp=tmp, hdr=hdr, gap=gap, runs={})
    for gam in ((0.0, 0.0), GAMMA_EV):
        ref = None
        for method, coarse, fine, *_ in SCHEMES:
            for step in (coarse, fine):
                t, rho, stats = _run__validation_rabi(tmp, hdr, tl, trials, method, step, gam)
                if ref is None:
                    ref = _reference(gap, g, w, gfun, t, gam)
                out["runs"][(gam, method, step)] = dict(t=t, rho=rho, stats=stats, ref=ref)
    return out


def _error(rho, ref):
    return float(np.abs(rho - ref).max())


def _passes(e_coarse, e_fine, *, order, tol, dp54=False):
    if dp54:
        return e_fine <= tol and 20.0 <= e_coarse / e_fine <= 500.0
    return e_fine <= tol and abs(np.log2(e_coarse / e_fine) - order) < 0.3


def _check_rabi_exact_every_integrator(ladder, scheme, gam, record):
    method, coarse, fine, p0, p1, tol = scheme
    rc, rf = ladder["runs"][(gam, method, coarse)], ladder["runs"][(gam, method, fine)]
    assert rf["stats"]["mesh"] == (2, 2) and rf["stats"]["nk_pad"] == 8
    ec, ef = _error(rc["rho"], rc["ref"]), _error(rf["rho"], rf["ref"])
    record(f"{method}:{gam[0]}:max_abs_rho_minus_exact_fine", ef)
    record(f"{method}:{gam[0]}:" + ("observed_order" if method != "dp54" else "error_ratio_rtol"),
           float(np.log2(ec / ef)) if method != "dp54" else float(ec / ef))
    order = p0 if gam == (0.0, 0.0) else p1
    assert _passes(ec, ef, order=order, tol=tol, dp54=method == "dp54"), \
        (method, gam, ec, ef, None if method == "dp54" else np.log2(ec / ef))
    # the physics the runs show: full inversion by sigma+ and by the pi pulse, none by sigma-
    if gam == (0.0, 0.0):
        pop = rf["rho"][..., 1, 1].real
        assert pop[0, :, 2].max() > 0.999 and pop[2, -1, 2] > 0.999999
        assert pop[1].max() < 2e-3


def _check_red_twin_swapped_dipole_header(ladder, tmp_path):
    tl = dict(ladder["tl"])
    tl["r"] = np.swapaxes(tl["r"], -1, -2)              # <c|r|v> = d (1, +i)/sqrt2: sigma-
    hdr = vs.write_header(str(tmp_path / "hdr_swap"), tl)
    t, rho, _ = _run__validation_rabi(str(tmp_path), hdr, tl, ladder["trials"], "dp54", 1e-10, (0.0, 0.0))
    ref = ladder["runs"][((0.0, 0.0), "dp54", 1e-10)]["ref"]
    err = _error(rho[0], ref[0])
    assert not err <= 1e-8 and err > 0.5, err


def _check_red_twin_rydberg_hartree_trap(ladder, record):
    """The gap converted with Ha = 2 Ry (BerkeleyGW's Ry) instead of the header's arithmetic."""
    lad = ladder
    gap_bad = lad["tl"]["e_ev"][:, 1] / (2.0 * RYD_TO_EV)
    assert 1e-7 < np.max(np.abs(gap_bad / lad["gap"] - 1)) < 1e-6
    rc = lad["runs"][((0.0, 0.0), "cfm4", 20.0)]
    rf = lad["runs"][((0.0, 0.0), "cfm4", 10.0)]
    ref = _reference(gap_bad, lad["g"], lad["w"], lad["gfun"], rf["t"], (0.0, 0.0))
    ec, ef = _error(rc["rho"], ref), _error(rf["rho"], ref)
    assert not _passes(ec, ef, order=4, tol=1e-7), (ec, ef)
    # the run sits exactly the reference shift away: the 0.36 ppm is resolved, not noise
    shift = _error(rf["ref"], ref)
    record("twin_error", ef)
    assert ef > 50 * 1e-7 and abs(ef / shift - 1) < 0.05 and abs(np.log2(ec / ef)) < 0.3, \
        (ec, ef, shift)


def test_rabi_exact_every_integrator(ladder, tmp_path, record):
    """G1, R1, R2: every integrator against the exact Rabi solution, with and without relaxation, and the twins."""
    for gam in ((0.0, 0.0), GAMMA_EV):
        for scheme in SCHEMES:
            _check_rabi_exact_every_integrator(ladder, scheme, gam, record)
    _check_red_twin_swapped_dipole_header(ladder, tmp_path)
    _check_red_twin_rydberg_hartree_trap(ladder, record)


# ==========================================================================
# Source: tests/test_tdgw_checkpoint_crash_cpu.py
# ==========================================================================
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")


def _main_write_checkpoint__tdgw_checkpoint_crash(path, *, it_next, tchkp, lessG, carry=None):
    """``tdgw_io.write_checkpoint`` as on main before 2026-11-22."""
    with h5py.File(path, "a") as f:
        c = f["tdgw_data/checkpoint"]
        c["it_next"][...] = it_next
        c["tchkp"][...] = tchkp
        c["lessG_knn"][...] = lessG
        if carry is not None:
            if "lorrax" in c:
                del c["lorrax"]
            g = c.create_group("lorrax")
            for i, leaf in enumerate(carry["leaves"]):
                g.create_dataset(f"leaf_{i:03d}", data=np.asarray(leaf))
            g.attrs["n_leaves"] = len(carry["leaves"])
            g.attrs["step"] = int(carry["step"])
            g.attrs["fingerprint"] = carry["fingerprint"]


def _staged_write_checkpoint(path, *, it_next, tchkp, lessG, carry=None):
    """The unlanded 2026-11-22 staged writer (claude/io-hazards-20261122-r2), for the record."""
    with h5py.File(path, "a") as f:
        c = f["tdgw_data/checkpoint"]
        if carry is not None:
            if "lorrax_staged" in c:
                del c["lorrax_staged"]
            g = c.create_group("lorrax_staged")
            for i, leaf in enumerate(carry["leaves"]):
                g.create_dataset(f"leaf_{i:03d}", data=np.asarray(leaf))
            g.attrs["n_leaves"] = len(carry["leaves"])
            g.attrs["step"] = int(carry["step"])
            g.attrs["fingerprint"] = carry["fingerprint"]
            g.attrs["it_next"] = int(it_next)
            g.attrs["tchkp"] = float(tchkp)
            g.attrs["complete"] = True
            f.flush()
            if "lorrax" in c:
                del c["lorrax"]
            c.move("lorrax_staged", "lorrax")
            f.flush()
        c["it_next"][...] = it_next
        c["tchkp"][...] = tchkp
        c["lessG_knn"][...] = lessG
        f.flush()


def _blank(path):
    with h5py.File(path, "w") as f:
        c = f.create_group("tdgw_data/checkpoint")
        c.create_dataset("it_next", data=-1, dtype=np.int64)
        c.create_dataset("tchkp", data=0.0, dtype=np.float64)
        c.create_dataset("lessG_knn", shape=(2, 2, 2), dtype=np.complex128)


def _carry(i, n):
    return dict(leaves=[np.full(n, float(i)), np.full((4, 4), 10.0 * i)], step=10 * i,
                fingerprint="fp")


def test_fifty_checkpoints_do_not_grow_the_file(tmp_path):
    from tdagw import tdgw_io
    n = 10 * 2 ** 20 // 8                                  # 10 MiB leaf
    sizes = {}
    for name, write in (("slotted", tdgw_io.write_checkpoint), ("before", _main_write_checkpoint__tdgw_checkpoint_crash),
                        ("staged", _staged_write_checkpoint)):
        path = tmp_path / f"{name}.h5"
        _blank(path)
        for i in range(1, 51):
            write(path, it_next=i, tchkp=0.5 * i, lessG=np.full((2, 2, 2), 1j * i),
                  carry=_carry(i, n))
        sizes[name] = os.path.getsize(path)
    rec = tdgw_io.read_checkpoint(tmp_path / "slotted.h5")
    assert rec["it_next"] == 50 and rec["step"] == 500 and float(rec["leaves"][0][0]) == 50.0
    print(f"tdgw.h5 after 50 checkpoints of a 10 MiB carry: slotted {sizes['slotted']} B, "
          f"before (main) {sizes['before']} B, staged (unlanded r2) {sizes['staged']} B")
    assert sizes["slotted"] <= 2 * 8 * n + 2 ** 20, sizes


_WRITER = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from tdagw import tdgw_io
path, n = sys.argv[2], int(sys.argv[3])
i = 0
while True:
    i += 1
    tdgw_io.write_checkpoint(path, it_next=i, tchkp=0.5 * i, lessG=np.full((2, 2, 2), 1j * i),
                             carry=dict(leaves=[np.full(n, float(i)), np.full((4, 4), 10.0 * i)],
                                        step=10 * i, fingerprint="fp"))
    print(i, flush=True)
"""


def test_sigkill_anywhere_leaves_one_checkpoint(tmp_path):
    from tdagw import tdgw_io
    rng = np.random.default_rng(20261122)
    n = 2 ** 20 // 8                                       # 1 MiB leaf
    bad, done = [], []
    for trial in range(100):
        path = str(tmp_path / f"k{trial}.h5")
        _blank(path)
        p = subprocess.Popen([sys.executable, "-c", _WRITER, SRC, path, str(n)],
                             stdout=subprocess.PIPE, text=True,
                             env={**os.environ, "HDF5_USE_FILE_LOCKING": "FALSE"})
        first = p.stdout.readline()                        # one checkpoint committed
        while first.strip() and not first.strip().isdigit():
            first = p.stdout.readline()                    # the source-closure banner of a first file_io import
        assert first.strip(), "writer died before its first checkpoint"
        time.sleep(float(rng.uniform(0.0, 0.05)))
        p.send_signal(signal.SIGKILL)
        p.wait()
        p.stdout.close()
        try:
            rec = tdgw_io.read_checkpoint(path)
            got = (rec["it_next"], rec["tchkp"] / 0.5, rec["step"] / 10,
                   float(rec["leaves"][0][0]), float(rec["leaves"][0][-1]),
                   float(rec["leaves"][1][0, 0]) / 10)
            if len(set(got)) != 1:
                bad.append((trial, got))
            done.append(rec["it_next"])
        except Exception as exc:                           # noqa: BLE001
            bad.append((trial, repr(exc)[:200]))
        os.remove(path)
    print(f"SIGKILL trials: 100, consistent {100 - len(bad)}, resumed indices "
          f"{min(done) if done else None}..{max(done) if done else None}")
    assert not bad, bad[:5]


# ==========================================================================
# Source: tests/test_tdgw_checkpoint_interrupt_cpu.py
# ==========================================================================
import types

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")


class _Stop(RuntimeError):
    pass


def _mutators():
    from h5py._hl import attrs, dataset, files, group
    return [(dataset.Dataset, "__setitem__"), (group.Group, "__delitem__"),
            (group.Group, "create_group"), (group.Group, "create_dataset"),
            (group.Group, "move"), (attrs.AttributeManager, "__setitem__"),
            (files.File, "flush")]


class _StopAt:
    """Raise :class:`_Stop` at the n-th HDF5 mutation (n = None: count only)."""

    def __init__(self, monkeypatch, n):
        self.n, self.count = n, 0
        for cls, name in _mutators():
            orig = getattr(cls, name)
            monkeypatch.setattr(cls, name, self._wrap(orig))

    def _wrap(self, orig):
        def call(*a, **kw):
            self.count += 1
            if self.n is not None and self.count == self.n:
                raise _Stop(f"stopped at mutation {self.n}")
            return orig(*a, **kw)
        return call


def _blank__tdgw_checkpoint_interrupt(path, nk=2, nb=2, measurements=()):
    with h5py.File(path, "w") as f:
        c = f.create_group("tdgw_data/checkpoint")
        c.create_dataset("it_next", data=-1, dtype=np.int64)
        c.create_dataset("tchkp", data=0.0, dtype=np.float64)
        c.create_dataset("lessG_knn", shape=(nk, nb, nb), dtype=np.complex128)
        td = f.create_group("tdgw_data/time_domain")
        for name, n in measurements:
            m = td.create_group(name)
            m.create_dataset("times", data=np.arange(n, dtype=np.float64))
            m.create_dataset("data", shape=(n, 3), dtype=np.float64)


def _carry__tdgw_checkpoint_interrupt(i):
    """A carry whose every field names the measurement index it goes with."""
    return dict(leaves=[np.full(3, float(i)), np.full((2, 2), 10.0 * i)], step=10 * i,
                fingerprint="fp")


def _checkpoint(tdgw_io, path, i):
    tdgw_io.write_checkpoint(path, it_next=i, tchkp=0.5 * i,
                             lessG=np.full((2, 2, 2), 1j * i), carry=_carry__tdgw_checkpoint_interrupt(i))


def _pair(rec):
    """(it_next, tchkp, step, leaf value): one index if the record is consistent."""
    return (rec["it_next"], rec["tchkp"] / 0.5, rec["step"] / 10,
            float(rec["leaves"][0][0]), float(rec["leaves"][1][0, 0]) / 10)


def test_checkpoint_stopped_anywhere_reads_one_checkpoint(tmp_path, monkeypatch):
    from tdagw import tdgw_io
    with pytest.MonkeyPatch.context() as mp:
        probe = _StopAt(mp, None)
        _blank__tdgw_checkpoint_interrupt(tmp_path / "count.h5")
        _checkpoint(tdgw_io, tmp_path / "count.h5", 10)
        start = probe.count
        _checkpoint(tdgw_io, tmp_path / "count.h5", 20)
        n_ops = probe.count - start
    assert n_ops >= 5, n_ops
    seen = set()
    for n in range(1, n_ops + 1):
        path = tmp_path / f"stop_{n}.h5"
        _blank__tdgw_checkpoint_interrupt(path)
        _checkpoint(tdgw_io, path, 10)
        with pytest.MonkeyPatch.context() as mp:
            stopper = _StopAt(mp, None)
            stopper.n = n
            with pytest.raises(_Stop):
                _checkpoint(tdgw_io, path, 20)
        rec = tdgw_io.read_checkpoint(path)
        got = _pair(rec)
        assert len(set(got)) == 1 and got[0] in (10, 20), (
            f"stop at mutation {n} of {n_ops}: it_next, tchkp, step and carry disagree: {got}")
        seen.add(got[0])
    path = tmp_path / "whole.h5"
    _blank__tdgw_checkpoint_interrupt(path)
    _checkpoint(tdgw_io, path, 10)
    _checkpoint(tdgw_io, path, 20)
    rec = tdgw_io.read_checkpoint(path)
    assert set(_pair(rec)) == {20} and not rec.get("torn", False)
    assert seen == {10, 20}, seen


def test_first_checkpoint_stopped_anywhere_reads_none_or_it(tmp_path):
    """The first carry: a stop before its commit reads as no carry, never a partial one."""
    from tdagw import tdgw_io
    with pytest.MonkeyPatch.context() as mp:
        probe = _StopAt(mp, None)
        _blank__tdgw_checkpoint_interrupt(tmp_path / "count.h5")
        start = probe.count
        _checkpoint(tdgw_io, tmp_path / "count.h5", 10)
        n_ops = probe.count - start
    outcomes = set()
    for n in range(1, n_ops + 1):
        path = tmp_path / f"first_{n}.h5"
        _blank__tdgw_checkpoint_interrupt(path)
        with pytest.MonkeyPatch.context() as mp:
            stopper = _StopAt(mp, None)
            stopper.n = n
            with pytest.raises(_Stop):
                _checkpoint(tdgw_io, path, 10)
        rec = tdgw_io.read_checkpoint(path)
        if rec["leaves"] is None:
            outcomes.add("none")
            continue
        got = _pair(rec)
        assert len(set(got)) == 1 and got[0] == 10, (n, got)
        outcomes.add(10)
    assert outcomes == {"none", 10}, outcomes


def test_write_chunk_rows_precede_the_carry(tmp_path, monkeypatch):
    """Two trials: the resumed it_next never runs past rows on disk in either file."""
    stages = pytest.importorskip("tdagw.stages")
    from tdagw import tdgw_io
    monkeypatch.setattr(stages, "process_rank", lambda: 0)
    n_meas = 8
    paths = tuple(str(tmp_path / f"trial{t}.h5") for t in range(2))
    meas = (("obs", "scalar", {}, range(0, n_meas)),)
    outs = types.SimpleNamespace(paths=paths, meas=meas)
    system = types.SimpleNamespace(nk=2)

    def chunk(i0, i1):
        samples = {"obs": np.stack([np.full((2, 3), float(i)) + np.arange(2)[:, None]
                                    for i in range(i0, i1)])}
        rho = np.zeros((2, 2, 2, 2), dtype=np.complex128)
        stages._write_chunk(outs, system, i0, i1, samples,
                            lambda: (rho, _carry__tdgw_checkpoint_interrupt(i1)["leaves"], 10 * i1), 0.5 * i1, "fp")

    def fresh():
        for p in paths:
            _blank__tdgw_checkpoint_interrupt(p, measurements=(("obs", n_meas),))
        chunk(0, 4)

    with pytest.MonkeyPatch.context() as mp:
        fresh()
        probe = _StopAt(mp, None)
        chunk(4, 8)
        n_ops = probe.count
    for n in range(1, n_ops + 1):
        fresh()
        with pytest.MonkeyPatch.context() as mp:
            stopper = _StopAt(mp, None)
            stopper.n = n
            with pytest.raises(_Stop):
                chunk(4, 8)
        rec = tdgw_io.read_checkpoint(paths[0])
        got = _pair(rec)
        assert len(set(got)) == 1 and got[0] in (4, 8), (n, got)
        for t, p in enumerate(paths):
            with h5py.File(p, "r") as f:
                rows = f["tdgw_data/time_domain/obs/data"][: rec["it_next"], 0]
            want = np.arange(rec["it_next"], dtype=np.float64) + t
            assert np.array_equal(rows, want), (
                f"stop at mutation {n} of {n_ops}: resume at it_next {rec['it_next']} but "
                f"trial {t} holds rows {rows}")
