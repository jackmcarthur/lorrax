"""Consolidated LORRAX test suite: ``tests/unit/test_unit_sigma_and_ppm.py``.

Covers: test_sigma_on_shell_cpu, test_sigma_accumulator_capacity_cpu, test_sigma_compact_windows_cpu, test_sigma_fullzone_rows_cpu, test_sigma_kernel_ownership_cpu, test_sigma_mnk_run_stamp, test_ppm_consumed_lifetimes_cpu, test_ppm_fit_blocks_cpu, test_shared_green_operands_cpu, test_subtile_window_schedule, test_band_request_every_tool.
"""

# ==========================================================================
# Source: tests/test_sigma_on_shell_cpu.py
# ==========================================================================
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

NK, NB = 3, 4


def _mesh():
    devices = jax.devices("cpu")
    n = 2 if len(devices) >= 4 else 1
    return Mesh(np.array(devices[:n * n]).reshape(n, n), ("x", "y"))


def _tau_kernel(A, lam, t, active_count):
    """``sigma(t) = sum_j A_j exp(-i lam_j t)``, (..., k, nb, nb)."""
    return jnp.einsum("j...,j->...", A, jnp.exp(-1j * lam * t))


def _windows(rng):
    """Two windows: (half sign, omega_sign, prefactor, e_ref, t, alpha, antihermitian)."""
    def nodes(n):
        t = (0.4 + 0.07j) * np.arange(1, n + 1)
        return t, rng.normal(size=n) + 1j * rng.normal(size=n)
    return ((+1, -1, 0.7, 0.31, *nodes(5), False),
            (-1, +1, -1.3, -0.12, *nodes(4), True))


def _reference(A, lam, windows, omega_signed):
    """The quadrature in NumPy at each signed omega: ``(n_omega, ..., nb, nb)``."""
    S = lambda t: np.einsum("j...,j->...", A, np.exp(-1j * lam * t))
    out = np.zeros((omega_signed.size,) + A.shape[1:], np.complex128)
    for ext, sign, pref, e_ref, t, alpha, anti in windows:
        on = (omega_signed < 0) if ext < 0 else (omega_signed >= 0)
        w = ext * omega_signed[on]
        Z = sum((pref * a) * np.exp(-1j * (e_ref - sign * w) * ti)[(...,) + (None,) * (A.ndim - 1)]
                * S(ti)[None] for ti, a in zip(t, alpha))
        if anti:
            Z = (Z - np.conj(np.swapaxes(Z, -1, -2))) / 2j
        out[on] += Z
    return out


def _derivative(A, lam, windows, omega_signed):
    """The closed form's exact omega derivative, ``(n_omega, ..., nb, nb)``."""
    S = lambda t: np.einsum("j...,j->...", A, np.exp(-1j * lam * t))
    out = np.zeros((omega_signed.size,) + A.shape[1:], np.complex128)
    for ext, sign, pref, e_ref, t, alpha, anti in windows:
        on = (omega_signed < 0) if ext < 0 else (omega_signed >= 0)
        w = ext * omega_signed[on]
        Z = sum((1j * sign * ext * ti * pref * a)
                * np.exp(-1j * (e_ref - sign * w) * ti)[(...,) + (None,) * (A.ndim - 1)]
                * S(ti)[None] for ti, a in zip(t, alpha))
        if anti:
            Z = (Z - np.conj(np.swapaxes(Z, -1, -2))) / 2j
        out[on] += Z
    return out


def _request(rng):
    """Two tables (pair, dft0) of per-state energies straddling omega = 0."""
    from gw.ppm_sigma import on_shell_request
    from common.units import RYD_TO_EV
    e_eval = rng.uniform(-0.6, 0.6, size=(NK, NB)) * RYD_TO_EV
    e_dft = e_eval + rng.uniform(-0.05, 0.05, size=(NK, NB)) * RYD_TO_EV
    grid = np.linspace(-1.0, 1.0, 9) * RYD_TO_EV
    return on_shell_request(e_eval_rel_ev=e_eval, e_dft_rel_ev=e_dft,
                            omega_range_ev=grid, out_of_grid="cover",
                            irr_idx=np.arange(NK), n_parent=NK)


def _fold(acc, A, lam, windows, frequencies, mesh):
    from common.collectives import device_put_process_local
    rep = NamedSharding(mesh, P())
    A_d, lam_d = (device_put_process_local(np.asarray(x), rep) for x in (A, lam))
    for ext, sign, pref, e_ref, t, alpha, anti in windows:
        cols = np.nonzero(frequencies < 0)[0] if ext < 0 else np.nonzero(frequencies >= 0)[0]
        acc.integrate_window(
            _tau_kernel, (A_d, lam_d), t, alpha, active_count=None, capacity=max(6, len(t)), omega_sign=sign, prefactor=pref,
            e_ref_sum=e_ref, antihermitian=anti, omega_indices=cols,
            omega_values=ext * frequencies[cols])
    return acc.finalize()


def _parts(n_br, rng):
    lam = rng.uniform(-0.5, 0.5, size=3)
    shape = (3,) + ((n_br,) if n_br else ()) + (NK, NB, NB)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape), lam


def test_on_shell_fold_matches_the_closed_form(capsys):
    """The on-shell fold equals the closed form (pair, slots, derivative, per bracket), the grid fold is the same quadrature, the head on-shell value is grid independent, and a single pole through the production box rule matches 1/(omega - E + i eta) and its derivative."""
    # --- on_shell_fold_matches_closed_form
    for n_br in [None, 3]:
        from gw.mpa.sigma import _on_shell_reduce
        from gw.ppm_accumulators import DeviceOmegaAccumulator
        from gw.ppm_sigma import OnShellSigma

        rng = np.random.default_rng(7)
        mesh = _mesh()
        p_y = int(mesh.shape["y"])
        request = _request(rng)
        A, lam = _parts(n_br, rng)
        windows = _windows(rng)
        F = request.frequencies_ry
        spec = NamedSharding(mesh, P(None, None, "x", "y"))

        n_counts = n_br or 1
        shape = (((2, NK, NB, NB),) * (2 if n_counts > 1 else 1),
                 ((request.n_slot, NK, NB, p_y),) * n_counts)
        acc = DeviceOmegaAccumulator(request, carrier=NB, shape=shape, sharding=spec,
                                     reduce=_on_shell_reduce(mesh, n_br))
        matrices, diagonals = _fold(acc, A, lam, windows, F, mesh)

        # The closed form at every list frequency, cumulative over brackets.
        ref = _reference(A, lam, windows, F)
        dref = _derivative(A, lam, windows, F)
        if n_br:
            ref, dref = np.cumsum(ref, axis=1), np.cumsum(dref, axis=1)
            kept = (0, n_br - 1)
        else:
            ref, dref = ref[:, None], dref[:, None]
            kept = (0,)
        k = np.arange(NK)[:, None, None]
        m = np.arange(NB)[None, :, None]
        n = np.arange(NB)[None, None, :]
        I = request.parent_index[0]
        for slot_m, b in zip(matrices, kept):
            got = np.asarray(slot_m)
            np.testing.assert_allclose(got[0], ref[I[:, :, None], b, k, m, n], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got[1], ref[I[:, None, :], b, k, m, n], rtol=1e-12, atol=1e-12)
        kk, bb = np.arange(NK)[:, None], np.arange(NB)[None, :]
        for b, slots in enumerate(diagonals):
            point = OnShellSigma(pair=None, slots=slots, request=request, mesh_xy=mesh)
            for name in request.names:
                Ii = request.parent_index[request.slot(name)]
                np.testing.assert_allclose(point.diagonal(name), ref[Ii, b, kk, bb, bb],
                                           rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(point.diagonal("derivative"), dref[I, b, kk, bb, bb],
                                       rtol=1e-11, atol=1e-11)
            # Every slot column but the owner's is an exact zero.
            owner = (np.arange(NB)[:, None] // (NB // p_y)) == np.arange(p_y)[None, :]
            assert not np.any(np.asarray(slots)[..., ~owner])

        # The exact derivative is the central difference of the closed form.
        h = 1.0e-6
        E = request.tables_ry[0]
        fd = (_reference(A, lam, windows, (E + h).ravel()) - _reference(A, lam, windows, (E - h).ravel())) / (2 * h)
        fd = fd.reshape(E.shape + fd.shape[1:])              # (k, b, [bracket,] k, nb, nb)
        if n_br:
            fd = fd.sum(axis=2)                                  # the last cumulative count
        np.testing.assert_allclose(dref[I, -1, kk, bb, bb], fd[kk, bb, kk, bb, bb],
                                   rtol=1e-6, atol=1e-6)

    # --- grid_fold_matches_closed_form
    # The grid fold (``sigma_omega_grid_debug``) is the same closed form.
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    rng = np.random.default_rng(3)
    mesh = _mesh()
    A, lam = _parts(None, rng)
    windows = _windows(rng)
    F = np.linspace(-0.5, 0.5, 7)
    spec = NamedSharding(mesh, P(None, None, "x", "y"))
    acc = DeviceOmegaAccumulator.grid(F, shape=(F.size, NK, NB, NB), sharding=spec, omega_axis=0)
    np.testing.assert_allclose(np.asarray(_fold(acc, A, lam, windows, F, mesh)),
                               _reference(A, lam, windows, F), rtol=1e-12, atol=1e-12)

    # --- grid_cube_diagonal_at_on_shell_energies_is_the_on_shell_slots
    # The debug cube and the on-shell slots are one quadrature: folded on the grid
    #     of the request's own frequencies, the grid reader (``qsgw_utils.
    #     interp_sigma_diag_along_omega``, the eqp0 at-E_DFT read) at each table's
    #     energies returns the on-shell diagonal of that table, to round-off.
    from common.units import RYD_TO_EV
    from gw.mpa.sigma import _on_shell_reduce
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from gw.ppm_sigma import OnShellSigma
    from gw.qsgw_utils import interp_sigma_diag_along_omega
    rng = np.random.default_rng(11)
    mesh = _mesh()
    p_y = int(mesh.shape["y"])
    request = _request(rng)
    A, lam = _parts(None, rng)
    windows = _windows(rng)
    F = request.frequencies_ry
    spec = NamedSharding(mesh, P(None, None, "x", "y"))
    on_shell = DeviceOmegaAccumulator(
        request, carrier=NB, sharding=spec, reduce=_on_shell_reduce(mesh, None),
        shape=(((2, NK, NB, NB),), ((request.n_slot, NK, NB, p_y),)))
    (pair,), (slots,) = _fold(on_shell, A, lam, windows, F, mesh)
    point = OnShellSigma(pair=pair, slots=slots, request=request, mesh_xy=mesh)
    grid = DeviceOmegaAccumulator.grid(F, shape=(F.size, NK, NB, NB), sharding=spec, omega_axis=0)
    cube = _fold(grid, A, lam, windows, F, mesh)
    for name in request.names:
        e_ev = request.tables_ry[request.slot(name)] * RYD_TO_EV
        read = interp_sigma_diag_along_omega(cube, mesh, F * RYD_TO_EV, e_ev)
        np.testing.assert_allclose(read, point.diagonal(name), rtol=1e-12, atol=1e-12)
    # The pair: Sigma_mn at the row and the column state's energy.
    I = request.parent_index[0]
    k = np.arange(NK)[:, None, None]
    m, n = np.arange(NB)[None, :, None], np.arange(NB)[None, None, :]
    full = np.asarray(cube)
    np.testing.assert_allclose(np.asarray(pair)[0], full[I[:, :, None], k, m, n], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(pair)[1], full[I[:, None, :], k, m, n], rtol=1e-12, atol=1e-12)

    # --- head_on_shell_is_its_cells_and_derivative
    from gw.head_correction import HeadSigmaDiag
    rng = np.random.default_rng(11)
    enk = rng.uniform(-0.5, 0.5, size=(NK, NB))
    occ = (enk < 0.0).astype(np.float64)
    head = HeadSigmaDiag.build(
        omega_grid_ry=np.linspace(-1, 1, 5), enk_ry=enk, efermi_ry=0.0, occupations=occ,
        poles_ry=np.asarray([0.8 - 1e-6j, 1.3 - 0.2j]), residues_ry=np.asarray([0.4, -0.1]),
        cell_volume=12.0, nk_tot=NK)
    omega = rng.uniform(-0.4, 0.4, size=(NK, NB))
    value, deriv = head.on_shell(omega)
    probe = HeadSigmaDiag.build(
        omega_grid_ry=np.sort(omega.ravel()), enk_ry=enk, efermi_ry=0.0, occupations=occ,
        poles_ry=head.poles_ry, residues_ry=head.residues_ry, cell_volume=12.0, nk_tot=NK)
    np.testing.assert_array_equal(value, probe.on_shell(omega)[0])
    h = 1e-6
    fd = (head.on_shell(omega + h)[0] - head.on_shell(omega - h)[0]) / (2 * h)
    np.testing.assert_allclose(deriv, fd, rtol=1e-6, atol=1e-8)

    # --- single_pole_derivative_at_production_eps_eta
    # dQ/domega of one pole against -1/(omega - E + i eta)^2 (production eps, eta).
    #
    #     Frequencies span [0, 10] eV: ``E = 5`` eV is a crossing box, ``E = -3`` eV
    #     a sign-definite one.  The value slot is certified by the rule; the
    #     derivative slot is not, and this measures it on the same nodes.
    for pole_ev in [5.0, -3.0]:
        from common.units import RYD_TO_EV
        from gw.gw_config import _DEFAULTS
        from gw.mpa.sigma import _on_shell_reduce
        from gw.ppm_accumulators import DeviceOmegaAccumulator
        from gw.ppm_sigma import OnShellSigma, on_shell_request

        eps = float(_DEFAULTS["sigma_quadrature_eps"])
        eta = float(_DEFAULTS["sigma_regularization_ev"]) / RYD_TO_EV
        mesh = _mesh()
        p_y = int(mesh.shape["y"])
        omega_ev = np.linspace(0.0, 10.0, NK * NB).reshape(NK, NB)
        request = on_shell_request(e_eval_rel_ev=omega_ev, e_dft_rel_ev=omega_ev,
                                   omega_range_ev=np.asarray([-1.0, 11.0]), out_of_grid="cover",
                                   irr_idx=np.arange(NK), n_parent=NK)
        F = request.frequencies_ry
        pole = pole_ev / RYD_TO_EV
        t, alpha, kind = _production_pole_nodes(F, pole, eta, eps)

        spec = NamedSharding(mesh, P(None, None, "x", "y"))
        acc = DeviceOmegaAccumulator(
            request, carrier=NB, shape=(((2, NK, NB, NB),), ((request.n_slot, NK, NB, p_y),)),
            sharding=spec, reduce=_on_shell_reduce(mesh, None))
        A = np.ones((1, NK, NB, NB), np.complex128)
        window = ((+1, +1, 1.0, 0.0, t, alpha, False),)
        _, (slots,) = _fold(acc, A, np.asarray([pole]), window, F, mesh)
        point = OnShellSigma(pair=None, slots=slots, request=request, mesh_xy=mesh)

        w = request.table_ev("pair") / RYD_TO_EV
        d = w - pole + 1j * eta
        value, deriv = point.diagonal("pair"), point.diagonal("derivative")
        rho = eta if kind == "crossing" else np.abs(d)          # the value's box currency
        value_err = float(np.max(np.abs(value - 1.0 / d) * rho))
        deriv_err = np.abs(deriv + 1.0 / d ** 2)
        deriv_box = float(np.max(deriv_err * rho ** 2))
        deriv_rel = float(np.max(deriv_err * np.abs(d) ** 2))
        with capsys.disabled():
            print(f"\n  single pole E={pole_ev:+.1f} eV ({kind}, {t.size} nodes, eps={eps:g}, "
                  f"eta={eta * RYD_TO_EV:g} eV): value err {value_err:.2e}, dSigma/domega err "
                  f"{deriv_box:.2e} (box currency); dSigma/domega max relative {deriv_rel:.2e}")
        assert value_err <= 1.05 * eps
        assert deriv_box <= DERIVATIVE_TOL_EPS * eps


def _production_pole_nodes(frequencies_ry, pole_ry, eta_ry, eps):
    """The production Sigma box rule for one pole ``pole_ry``, ``(t, alpha)``.

    The planner's chain for one conduction window at one live state of energy
    zero: :func:`gw.sigma_box_plan.make_sigma_box_spec` -> the built rule
    (``analytic_box_rule`` on the outward-snapped build box) ->
    :func:`gw.sigma_box_plan._accept_rule` -> the executor nodes, so that
    ``sum_i alpha_i exp(i t_i (omega - E))`` approximates ``1/(omega - E + i eta)``.
    """
    from gw import sigma_box_plan as plan
    spec = plan.make_sigma_box_spec(
        name="single-pole", frequencies=frequencies_ry, states=np.zeros(1),
        pole_stats=[(pole_ry, pole_ry, 0.0, 0.0)], pole_sign=+1, eta_ry=eta_ry)
    rule = plan._BOX_RULE_BUILDER(plan._build_box(spec["box"], eta_ry, widen=True), eps,
                                  mass_cap=plan._noise_amplification_cap())
    fit = plan._accept_rule(spec, rule, eps, rule_source="built")
    nodes = plan.sigma_box_executor_nodes(fit, +1, eta_ry)
    return np.asarray(nodes.t), np.asarray(nodes.alpha), spec["kind"]


#: The derivative slot's error bound, in the derivative's box currency (eta^-2
#: crossing, |d|^-2 sign-definite: the square of the value's currency), as a
#: multiple of eps.  Measured 1.3 eps (crossing) and 0.18 eps (sign-definite).
DERIVATIVE_TOL_EPS = 10.0


# ==========================================================================
# Source: tests/test_sigma_accumulator_capacity_cpu.py
# ==========================================================================
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("side", [2, 3])
@pytest.mark.parametrize("grid", [False, True])
def test_outputs_are_admitted_before_dispatch_beside_prior_accumulators(monkeypatch, side, grid):
    from gw import ppm_accumulators as owner
    from gw import tangential_execution
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes

    monkeypatch.setattr(memory, "_RUN", dict(memory.run()))
    monkeypatch.setattr(memory, "_WARNED", {})
    if len(jax.devices("cpu")) < side * side:
        pytest.skip("requires nine virtual CPU devices")
    mesh = Mesh(np.array(jax.devices("cpu")[:side * side]).reshape(side, side), ("x", "y"))
    sharding = NamedSharding(mesh, P(None, None, "x", "y"))
    nk, nb, slots, nf = 3, 12, 3, 7
    shapes = ((nf, nk, nb, nb),) if grid else ((2, nk, nb, nb), (slots, nk, nb, side))
    payload = sum(np.prod(sharding.shard_shape(shape)) * 16 for shape in shapes)
    # A real live allocation must survive both admissions; no allocator override.
    prior = jax.device_put(np.ones((132, 132)), NamedSharding(mesh, P("x", "y")))
    prior.block_until_ready()
    original_program = owner._zeros_program
    program = original_program(sharding, shapes)
    if hasattr(program, "lower"):
        program = program.lower().compile()
    expected = compiled_new_bytes(program)
    assert expected >= payload
    assert not any(target in program.as_text() for target in ("custom-call(", "all-to-all(", "all-gather("))
    seen, dispatched = [], []
    real_admit = memory.admit
    real_book = memory.book
    budget = 1 << 30
    memory.set_budget(budget)

    def observe_admit(stage, price, room, **kwargs):
        if stage == "Sigma accumulator outputs":
            assert len(dispatched) == len(seen)  # no unadmitted zero dispatch
            assert price.bytes() == expected
            assert memory.run()["budget"] == budget
            seen.append(dict(room=room, price=price.bytes()))
        return real_admit(stage, price, room, **kwargs)

    def observe_book(price, *args, **kwargs):
        if price.label == "Sigma accumulator outputs":
            assert price.increment and len(seen) == len(dispatched) + 1
        return real_book(price, *args, **kwargs)

    class ObservedProgram:
        def __getattr__(self, name):
            return getattr(program, name)

        def __call__(self):
            assert len(seen) == len(dispatched) + 1, "output allocated before its admission"
            dispatched.append(True)
            return program()

    monkeypatch.setattr(memory, "admit", observe_admit)
    monkeypatch.setattr(memory, "book", observe_book)
    monkeypatch.setattr(owner, "_zeros_program", lambda *args: ObservedProgram())
    monkeypatch.setattr(tangential_execution, "compiled_for", lambda *_: ObservedProgram())

    def allocate():
        if grid:
            return owner.DeviceOmegaAccumulator.grid(np.linspace(-1, 1, nf),
                shape=shapes[0], sharding=sharding, omega_axis=0)
        request = SimpleNamespace(frequencies_ry=np.linspace(-1, 1, nf),
            parent_ry=np.zeros((slots - 1, nk, nb)),
            parent_index=np.zeros((slots - 1, nk, nb), np.int64), n_slot=slots)
        return owner.DeviceOmegaAccumulator(request, carrier=nb,
            shape=((shapes[0],), (shapes[1],)), sharding=sharding, reduce=None)

    first, second = allocate(), allocate()
    assert len(seen) == len(dispatched) == 2
    # The CPU reader divides this process's actual live bytes over all its
    # virtual devices, including devices outside this test's smaller mesh.
    resident_share = payload * mesh.size / jax.local_device_count()
    assert seen[1]["room"] <= seen[0]["room"] - resident_share
    for accumulator in (first, second):
        values = jax.tree.leaves(accumulator.finalize())
        assert [a.shape for a in values] == list(shapes)
        for value in values:
            assert value.sharding.is_equivalent_to(sharding, value.ndim)
            for shard in value.addressable_shards:
                np.testing.assert_array_equal(np.asarray(shard.data), 0)
    np.testing.assert_array_equal(np.asarray(prior), 1)

    # Preserve warn-and-run below the actual output price; a low budget is not
    # an injected allocation failure and the complete output still returns.
    memory.set_budget(1)
    budget = 1
    with pytest.warns(RuntimeWarning, match="priced over the limit"):
        low = allocate()
    assert len(seen) == len(dispatched) == 3 and seen[-1]["room"] == 0
    assert all(np.all(np.asarray(shard.data) == 0)
               for value in jax.tree.leaves(low.finalize()) for shard in value.addressable_shards)


def test_sigma_state_forecast_preserves_replicated_energy_storage(monkeypatch):
    """The mixed state has replicated band energies beside centroid faces."""
    from gw import ppm_accumulators as owner
    from gw.ppm_sigma import _sigma_state_program
    from gw.tangential_execution import compiled_for
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes

    if len(jax.devices('cpu')) < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    rep, face = NamedSharding(mesh, P()), NamedSharding(mesh, P(None, 'x', 'y'))
    energies = np.tile(np.array([-2., -1., 1., 2.]), (3, 1))
    occupations = (energies < 0).astype(float)
    args = (jax.device_put(energies, rep), jax.device_put(occupations, rep),
            jax.device_put(np.ones((3, 8, 8), complex), face),
            jax.device_put(np.full((3, 8, 8), 2.), face),
            jax.device_put(np.ones((3, 8, 8), bool), face),
            jax.device_put(np.asarray(False), rep))
    program = _sigma_state_program(False)
    executable = compiled_for(program, args)
    prices = []
    real_admit = memory.admit
    def observe(stage, price, room, **kwargs):
        prices.append(price)
        return real_admit(stage, price, room, **kwargs)
    monkeypatch.setattr(memory, 'admit', observe)
    memory.set_budget(1 << 30)
    actual = owner._run_priced(program, *args, mesh=mesh, label='Sigma state forecast')
    np.testing.assert_array_equal(np.asarray(actual.E_cond), np.maximum(energies, 0))
    np.testing.assert_array_equal(np.asarray(actual.H_val), np.maximum(-energies, 0))
    assert actual.E_cond.sharding.is_equivalent_to(rep, 2)
    assert actual.Omega_abs.sharding.is_equivalent_to(face, 3)
    assert len(prices) == 1
    assert prices[0].bytes() == compiled_new_bytes(executable)
    # Recompiling at more ranks may reduce face fields; this current-program
    # forecast must not claim that the replicated energies also scale as 1/P.
    assert prices[0].bytes(16) == prices[0].bytes(4)


# ==========================================================================
# Source: tests/test_sigma_compact_windows_cpu.py
# ==========================================================================
from functools import partial
from types import SimpleNamespace

import runtime
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


def _mesh__sigma_compact_windows(side):
    if jax.device_count() < side * side:
        pytest.skip('requires nine virtual CPU devices')
    return Mesh(np.array(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))


def _plan():
    from gw.ppm_windows import _SigmaBranch
    from gw.mpa.sigma_windows import summarize_tangential_poles
    from gw.sigma_box_plan import plan_sigma_windows
    # Exact ties at the ordinary state edge .55 and its adjacent float;
    # a signed MP weight, a dead state, and nonfinite energy sentinels.
    energy = np.tile([0., .15, .55, np.nextafter(.55, np.inf), 1.,
                      .2, np.nan, np.inf, -np.inf], (6, 1))
    base = np.tile([1, 1, 1, 1, 1, 0, 1, 1, 1], (6, 1)).astype(bool)
    weight = np.tile([.1, -.2, .7, 1., 2., 3., .3, .4, .5], (6, 1))
    omega = np.array([.05, .15, .3, .4])
    branch = _SigmaBranch('positive cond', energy, base, 'cond', False,
                          omega, np.arange(4), weight)
    summary = summarize_tangential_poles(np.array([[.1, .55, .56, 2.]])**2,
        np.array([4]), [branch], regularization_width_ry=.1, edge_factor=1.5)
    rows, geometry = plan_sigma_windows(summary, [branch], omega, .1,
        eps=1e-3, scope=None, print_fn=lambda *_: None,
        omega_group=np.array([-1, 0, 1, 0]), omega_eta_ry=np.full(4, .1),
        group_fixed=(True, True))
    return rows, geometry, energy, base, weight, omega


def test_parent_selection_keeps_host_payload_off_devices(monkeypatch):
    from gw import centroid_k_unfold as owner
    irr = np.array([2, 0, 1, 2, 1, 0], np.int32)
    values = np.arange(6*9).reshape(6, 9)
    expected = values[[5, 4, 3, 0]]  # last child per raw parent; unused parent →row0
    owner._PARENT_SOURCE.clear()
    with monkeypatch.context() as patch:
        patch.setattr(owner.jnp, 'asarray', lambda *_a, **_kw:
            (_ for _ in ()).throw(AssertionError('host parent selection placed a payload')))
        got = owner.parent_rows(irr, 4, values)
    assert isinstance(got, np.ndarray)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(owner.parent_rows(irr, 4, jnp.asarray(values)), expected)
    np.testing.assert_array_equal(owner.parent_rows(irr, 4, values.T, axis=1), expected.T)
    with pytest.raises(ValueError, match='full-k axis'):
        owner.parent_rows(irr, 4, values[:5])


def test_frequency_pieces_share_exact_state_indices_and_escape_attribution(monkeypatch):
    from gw import sigma_box_plan as owner
    specs = []
    original = owner.fit_sigma_box_specs

    def fit(rows, *args, **kwargs):
        specs.extend(rows)
        return original(rows, *args, **kwargs)

    monkeypatch.setattr(owner, 'fit_sigma_box_specs', fit)
    _, _, energy, base, weight, _ = _plan()
    live = (base & np.isfinite(energy) & np.isfinite(weight) & (np.abs(weight) > 0))
    groups = {}
    for spec in specs:
        lo, hi = spec['state_interval']
        indices = np.flatnonzero((live & (energy > lo) & (energy <= hi)).reshape(-1))
        np.testing.assert_array_equal(spec['state_indices'], indices)
        np.testing.assert_array_equal(spec['states'], energy.reshape(-1)[indices])
        assert spec['state_shape'] == energy.shape
        groups.setdefault((lo, hi), []).append(spec)
        # An exact clipped certificate must still name the same physical
        # state, including ties and the band immediately above the edge.
        low, high = 0., .1
        values = energy.reshape(-1)[indices]
        outside = np.flatnonzero((values < low) | (values > high))
        worst = outside[np.argmax(np.maximum(low-values[outside], values[outside]-high))]
        k, n = np.unravel_index(indices[worst], energy.shape)
        entry = dict(certified=dict(states_ry=(low, high),
            poles_ry=spec['pole_extent'][:2],
            omega_ry=(spec['frequencies'].min(), spec['frequencies'].max())))
        text = owner._escape_attribution(entry, spec)
        assert f'state k={k} band={n+1} (Sigma band carrier)' in text
        assert f'({outside.size} state(s) outside)' in text
    repeated = [rows for rows in groups.values() if len(rows) > 1]
    assert repeated
    for rows in repeated:
        assert all(row['state_indices'] is rows[0]['state_indices'] for row in rows)
        assert all(np.shares_memory(row['states'], rows[0]['states']) for row in rows)
    # Geometry retains only the physical shape, not a full energy array
    # merely to recover that shape later; E_A's own lifetime is unchanged.
    shape, _, _, support = owner._live_states(specs[0]['branch'])
    assert isinstance(shape, tuple) and shape == energy.shape
    np.testing.assert_array_equal(support, live)


def check_compact_window_fold(mesh, observe=None):
    from gw.centroid_k_unfold import parent_rows
    from gw.greens_function_kernel import _weighted_tau_phases
    from gw.mpa.sigma import _sigma_window_table, _window_parent_inputs, _window_selector
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from common.collectives import device_put_process_local
    rep = NamedSharding(mesh, P())
    side = int(mesh.shape['x'])
    carrier = -(-6 // side) * side
    rows, geometry, energy, base, weight, omega = _plan()
    assert len(rows) > 3  # coarse support really split; no inferred omega interval
    assert len({id(row.window.mask_A) for row in rows}) == 1
    assert any(np.any(np.diff(row.omega_idx) > 1) for row in rows)
    bounds = {(row.window.E_min, row.window.E_max) for row in rows}
    assert (-np.inf, .55) in bounds and (.55, np.inf) in bounds
    assert geometry['n_windows'] == len(rows)
    plan = SimpleNamespace(parent_rows=partial(parent_rows,
        np.array([2, 0, 1, 2, 1, 0], np.int32), 4))
    source_rows = [5, 4, 3, 0]
    rng = np.random.default_rng(651)
    psi = rng.normal(size=(4, 9, carrier)) + 1j*rng.normal(size=(4, 9, carrier))
    psi[..., 6:] = 0
    psi_d = device_put_process_local(psi, rep)
    acc = DeviceOmegaAccumulator.grid(device_put_process_local(omega, rep),
        shape=(4, 4, carrier, carrier), sharding=NamedSharding(mesh, P(None, None, 'x', 'y')),
        omega_axis=0)
    table = _sigma_window_table(acc, SimpleNamespace(window_intervals=None), rows,
                                max(len(row.window.nodes.t) for row in rows))
    assert 'x_mask' not in table.fields and table.fields['x_state_bounds'].shape == (len(rows), 2)
    counter = acc.window_counter();expected = np.zeros((4, 4, carrier, carrier), complex)
    selector_error = fold_error = 0.

    @jax.jit
    def tau(e, selector, psi, ref, t, _active):
        phases = _weighted_tau_phases(e, 1j*t, band_weight=selector, e_ref=ref)
        return jnp.einsum('knm,kn,knl->kml', psi, phases, psi.conj())

    for row in rows:
        t, coeff, n_active, operands, counter = acc.window_pick(table, counter)
        e, support, w = _window_parent_inputs(row, plan, rep)
        selector = _window_selector(True, True)(support, e, w, operands['state_bounds'])
        literal = np.zeros_like(weight)
        for k in range(6):
            for n in range(9):
                if (base[k, n] and np.isfinite(energy[k, n])
                        and np.isfinite(weight[k, n]) and abs(weight[k, n]) > 0
                        and row.window.E_min < energy[k, n] <= row.window.E_max):
                    literal[k, n] = weight[k, n]
        for shard in selector.addressable_shards:
            np.testing.assert_array_equal(np.asarray(shard.data), literal[source_rows][shard.index])
        if observe is not None:
            observe('selector', _window_selector(True, True).lower(
                support, e, w, operands['state_bounds']).compile())
            observe('fold', acc.run_window(tau, (e, selector, psi_d, operands['e_ref_a']),
                t, coeff, n_active, operands['active'], compile_only=True))
        acc.run_window(tau, (e, selector, psi_d, operands['e_ref_a']),
            t, coeff, n_active, operands['active'])
        win = row.window
        for ti, alpha in zip(win.nodes.t, win.nodes.alpha):
            sigma = np.zeros((4, carrier, carrier), complex)
            for k in range(4):
                for n in range(9):
                    selected = literal[source_rows[k], n]
                    if selected:
                        phase = selected*np.exp(-1j*(energy[source_rows[k], n]-win.E_ref_A)*ti)
                        sigma[k] += phase*np.outer(psi[k, n], psi[k, n].conj())
            for index, value in zip(row.omega_idx, row.omega_abs):
                expected[index] += (win.prefactor*alpha
                    *np.exp(-1j*(win.E_ref_A+win.E_ref_B-win.omega_sign*value)*ti))*sigma
    for shard in acc.finalize().addressable_shards:
        actual, reference = np.asarray(shard.data), expected[shard.index]
        np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=2e-12)
        fold_error = max(fold_error, float(np.max(np.abs(actual-reference), initial=0.)))
    explicit = np.array([[True, False, True]])
    # An existing explicit one-window selector is not reinterpreted by a
    # synthetic interval, even at nonfinite sentinel energies.
    np.testing.assert_array_equal(_window_selector(False, False)(
        explicit, np.array([[-np.inf, 0., np.nan]]), None, np.array([-np.inf, np.inf])), explicit)
    return dict(windows=len(rows), shared_support_arrays=len({id(r.window.mask_A) for r in rows}),
        table_bytes=int(table.nbytes), parent_selector_shape=list(e.shape),
        physical_targets=6, target_carrier=carrier, max_abs_fold_error=fold_error,
        noncontiguous_frequency_owner=True, signed_weights=True, exact_edge_ties=True)


@pytest.mark.parametrize('side', [2, 3])
def test_compact_planner_selectors_and_window_fold_match_literal(side):
    check_compact_window_fold(_mesh__sigma_compact_windows(side))


def check_window_table_storage(mesh, monkeypatch):
    from gw.mpa.sigma import _sigma_window_table
    from gw.ppm_accumulators import DeviceOmegaAccumulator
    from common.collectives import device_put_process_local
    rep = NamedSharding(mesh, P());side = int(mesh.shape['x'])
    # Shape-only 20^3/20k support: a one-byte broadcast view, never allocated.
    support = np.broadcast_to(np.array(True), (8000, 20000))
    row = SimpleNamespace(window=SimpleNamespace(mask_A=support, E_min=-np.inf,
        E_max=np.inf, E_ref_A=0., E_ref_B=0., omega_sign=1, prefactor=1.,
        nodes=SimpleNamespace(t=np.array([.2+.1j]), alpha=np.array([.5+.2j]))),
        pole_indices=np.array([0]), bounds=np.zeros((1, 6)), omega_idx=np.array([0, 2]),
        omega_abs=np.array([.1, .3]))
    acc = DeviceOmegaAccumulator.grid(device_put_process_local(np.array([.1, .2, .3]), rep),
        shape=(3, 1, side, side), sharding=NamedSharding(mesh, P(None, None, 'x', 'y')),
        omega_axis=0)
    original = np.asarray
    def guarded(value, *args, **kwargs):
        if value is support:
            raise AssertionError('all-window table inspected a full-k summed-band mask')
        return original(value, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(np, 'asarray', guarded)
        table = _sigma_window_table(acc, SimpleNamespace(window_intervals=None), [row]*14, 1)
    assert table.nbytes < 4096
    assert all(value.size < 200 for value in table.fields.values())

    return dict(full_k=8000, summed_bands=20000, windows=14, table_bytes=int(table.nbytes),
        old_x_mask_bytes=14*8000*20000, state_bounds_bytes=int(table.fields['x_state_bounds'].nbytes),
        full_mask_accessed=False)


def test_window_table_never_reads_full_k_summed_band_masks(monkeypatch):
    check_window_table_storage(_mesh__sigma_compact_windows(2), monkeypatch)


# ==========================================================================
# Source: tests/test_sigma_fullzone_rows_cpu.py
# ==========================================================================
from dataclasses import replace
from pathlib import Path
import runpy
from types import SimpleNamespace

import runtime

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('side,ns,ordered,layout,stored', [
    (2, 1, False, 'axis', False), (2, 2, True, 'face', False),
    (3, 1, True, 'face', False), (3, 2, False, 'axis', False),
    (2, 4, True, 'face', False), (2, 4, True, 'face', True),
    (2, 2, True, 'axis', True), (2, 4, True, 'face', 2),
    (2, 2, True, 'axis', 2)])
def test_untyped_full_q_matches_typed_rows_and_literal_sum(monkeypatch, side, ns, ordered, layout, stored):
    """Same complete public Sigma, ragged carriers and several orbit windows."""
    from common.centroid_basis import PackedCentroidBasis
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from gw.mpa import sigma as M
    from gw import subtile_stream as S
    from gw.ppm_tau_kernel import sigma_pass_price
    from runtime import tiles
    from symmetry_maps import SymMaps, QirrOperator
    from ffi import fft as F
    from lxkit import memory
    helpers = runpy.run_path(str((Path(__file__).resolve().parents[1] / 'gates/gate_tdagw_dynsig_sigma.py')))
    _WfnStub, _dense_sigma, KGRID = (helpers[n] for n in ('_WfnStub','_dense_sigma','KGRID'))

    if jax.device_count() < side * side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    nk, logical_mu, logical_bands, nqp = int(np.prod(KGRID)), 73 if stored else 27, 11, 4
    nb = ((logical_bands + side - 1) // side) * side
    kfrac = np.stack(np.unravel_index(np.arange(nk), KGRID), 1) / np.asarray(KGRID)
    sym = SymMaps(_WfnStub(kfrac))
    fft_grid = (73, 1, 1) if stored else (3, 3, 3)
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh, nspinor=ns,
        parent_k_frac=kfrac, layout=basis.layout)
    rng = np.random.default_rng(41271 + side + ns)
    psi = (rng.normal(size=(nk,logical_bands,ns,logical_mu))
           + 1j*rng.normal(size=(nk,logical_bands,ns,logical_mu))) / np.sqrt(logical_mu*logical_bands)
    energy = np.tile(np.r_[np.linspace(-.8,-.5,3),np.linspace(.3,1.2,logical_bands-3)],(nk,1))
    occupation = np.zeros_like(energy); occupation[:,:3] = 1
    packed = basis.pack_host(psi, axis=3)
    padded = np.pad(packed, ((0,0),(0,nb-logical_bands),(0,0),(0,0)))
    e = np.pad(energy, ((0,0),(0,nb-logical_bands)), constant_values=3.)
    f = np.pad(occupation, ((0,0),(0,nb-logical_bands)))
    put = lambda x,s: jax.device_put(x, NamedSharding(mesh,s))
    nmu = put(padded,P(None,'x',None,'y'))
    mun = put(padded.transpose(0,2,3,1),P(None,None,'x','y'))
    enk,occ = put(e,P()),put(f,P())
    parent = ParentGreenCarrier(nmu,mun,enk,occ,plan)
    slices = BandSlices.from_band_edges(0,0,3,nqp,nb,b4_logical=logical_bands)
    wfns = Wavefunctions(enk,occ,slices,green_parent=parent)
    meta = SimpleNamespace(nkx=KGRID[0],nky=KGRID[1],nkz=KGRID[2],mu_basis=basis)
    u = rng.normal(size=(nk,logical_mu)) + 1j*rng.normal(size=(nk,logical_mu))
    B = .1*u[:,:,None]*u[:,None,:].conj()/logical_mu
    D = .08*B if ordered else np.zeros_like(B)
    Omega = np.broadcast_to((1.3 + .02*np.arange(nk))[:,None,None],B.shape).copy()
    field = lambda x: put(np.pad(x[None],((0,0),(0,0),(0,basis.n_canonical-logical_mu),
        (0,basis.n_canonical-logical_mu))),P(None,None,'x','y'))
    fields = field(Omega.astype(complex)),field(B),field(D) if ordered else None
    identity = replace(QirrOperator.whole_zone(jax.ShapeDtypeStruct(
        (nk,basis.n_packed,basis.n_packed),jnp.complex128)),values=None)
    omega = np.array([-.2,.25])
    E = np.broadcast_to(omega,(nk,nqp,len(omega)))
    reference = np.moveaxis(_dense_sigma(psi,energy,occupation,psi[:,:nqp],E,
        (Omega,B,D,np.ones_like(B,bool),np.zeros_like(B)),.08),0,1)
    monkeypatch.setattr(tiles,'TILE_BYTES',1024)
    monkeypatch.setattr(memory,'room',lambda **kw: 1<<40)
    if stored:
        # Exercise the native stored-output contract through the independent
        # reference implementation on a tiny, conservatively indivisible
        # input window. This changes neither values nor the literal oracle.
        from common import fft_helpers
        real_conv = fft_helpers.make_kconv_klead_unfold
        def bounded_conv(*args, **kwargs):
            conv = real_conv(*args, **kwargs)
            conv.stores_rows_in_kernel = True
            return conv
        monkeypatch.setattr(fft_helpers,'make_kconv_klead_unfold',bounded_conv)
        # Two unequal orbit spans give the final input window a nonzero
        # live-row offset, independently of its strided stored-output blocks.
        cuts = (3*(basis.n_packed//side)//5,) if stored == 2 else ()
        monkeypatch.setattr(S,'orbit_cuts',lambda *a,**kw: cuts)
    original = S.prepare_green_operands
    calls = []
    def prepare(operands,mesh,build,**kwargs):
        def inspect(chosen,abstract):
            context,programs,native = build(chosen,abstract)
            price = sigma_pass_price(context)
            calls.append((chosen,price['passes'],price['output_blocks']))
            return context,programs,native
        return original(operands,mesh,inspect,**kwargs,_force_layout=layout)
    monkeypatch.setattr(S,'prepare_green_operands',prepare)
    values=[]
    with F.xla_reference():
        for wedge in (None,identity):
            source=M.MemoryPoleSource(*fields,n_mu_logical=logical_mu,mesh_xy=mesh,
                provenance={'screening_diagrams':'w_rpa'},q_wedge=wedge)
            result=M.compute_sigma_c_mpa_omega_grid(wfns,source,meta,mesh,
                omega_grid_ry=omega,efermi_ry=0.,regularization_width_ry=.08,
                quadrature_eps=1e-6,omega_grid_step_ry=.05,pole_batch_size=1,
                odd_reference=False,print_fn=lambda *a,**k: None)
            value=np.asarray(result.sigma_c_kij)[...,:nqp,:nqp]
            assert np.isfinite(value).all()
            np.testing.assert_allclose(value,reference,rtol=3e-5,atol=1e-10)
            values.append(value)
            assert source.q_wedge is wedge
            assert source.ledger['q_storage']==('full' if wedge is None else 'ibz')
            assert not source.B.is_deleted()
    np.testing.assert_array_equal(values[0],values[1])
    assert len(calls)==2 and all(chosen==layout for chosen,_,_ in calls)
    if stored:
        assert all(passes==(2 if stored == 2 else 1) and blocks>1 for _,passes,blocks in calls)
    else:
        assert all(passes>1 and blocks==1 for _,passes,blocks in calls)


def test_stored_rows_live_mask_uses_stored_coordinates_with_complex_partner():
    """A nonzero stored block, padding and a complex antiunitary partner."""
    from common import fft_helpers
    from ffi import fft as F
    if jax.device_count() < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2,2),('x','y'))
    helpers = runpy.run_path(str((Path(__file__).resolve().parents[1] / 'unit/test_unit_response_and_minimax.py')))
    grid,plan,_,_,_,_ = helpers['fixture'](mesh,4,True)
    nr,nk,mu,ns = plan.n_parent,plan.n_full,plan.layout.axis.n_padded,4
    rng = np.random.default_rng(620491)
    complex_array = lambda shape: (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(mu)
    g = complex_array((nr,mu,ns,mu,ns))
    gt = complex_array(g.shape)  # deliberately not conj(g)
    w = complex_array((nk,mu,mu))
    put = lambda x,s: jax.device_put(x,NamedSharding(mesh,s))
    fields = (put(g,P(None,'x',None,'y',None)),put(gt,P(None,'x',None,'y',None)),
              put(w,P(None,'x','y')))
    full=[]
    for k in range(nk):
        parent,op = int(plan.irr_idx[k]),int(plan.sym_idx[k])
        idx = plan.sym_perm[op]; good=idx>=0; idx=np.maximum(idx,0)
        anti=op>=plan.n_sym_spatial
        value=(gt if anti else g)[parent][idx][:,:,idx]
        phase=np.exp(2j*np.pi*(plan.L_table[op]@plan.k_parent_frac[parent]))
        if anti:phase=phase.conj()
        value=value*phase[:,None,None,None]*phase.conj()[None,None,:,None]
        value=np.where(good[:,None,None,None]&good[None,None,:,None],value,0)
        spin=plan.spin_action_full[k]
        full.append(np.einsum('ab,mbnc,dc->mand',spin,value,spin.conj()))
    real=np.fft.ifftn(np.asarray(full).reshape(grid+(mu,ns,mu,ns)),axes=(0,1,2),norm='ortho')
    product=real*w.reshape(grid+(mu,1,mu,1))
    expected=np.fft.fftn(product,axes=(0,1,2),norm='ortho').reshape(nk,mu,ns,mu,ns)
    expected=(-1/np.sqrt(nk))*expected.transpose(0,2,1,4,3)
    mx=mu//2
    # The last piece deliberately extends beyond the local input. Live rows
    # exclude the first/last valid pieces in the STORED output positions.
    block=(1,2,max(3,mx//2-1),3)
    source=fft_helpers.x_block_rows(block)
    live=np.array([1,len(source)-1],np.int32)
    stored=np.arange(len(source))
    valid=(source<mx)&(stored>=live[0])&(stored<live[1])
    expected=np.concatenate([np.where(valid[None,None,:,None,None],
        np.take(expected,x*mx+np.minimum(source,mx-1),axis=2),0) for x in range(2)],axis=2)
    with F.xla_reference():
        conv=fft_helpers.make_kconv_klead_unfold(mesh,grid,plan.unfold_load_tables(),
            store_rows=tuple(range(nk)),norm='ortho',mult=-1/np.sqrt(nk))
        assert not conv.stores_rows_in_kernel
        actual=np.asarray(conv(*fields,rows=block,live=put(live,P())))
    np.testing.assert_allclose(actual,expected,rtol=5e-12,atol=2e-11)


# ==========================================================================
# Source: tests/test_sigma_kernel_ownership_cpu.py
# ==========================================================================
import gc
import weakref

import numpy as np
import pytest


def test_tau_identity_price_and_custom_lifetime_with_literal_pole_sum(monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw import ppm_tau_kernel as owner
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    cache = {}
    monkeypatch.setattr(owner, '_sigma_shared_tau_kernel_cache', cache)

    def spatial():
        fn = jax.jit(lambda *args: args[8])  # expose the actual W(tau) synthesis
        fn.price = dict(scratch=0, passes=1, new=64)
        return fn

    current = [spatial()]
    # Resolve only the spatial factory in this owner test; tau synthesis,
    # program compilation, metadata and all runtime fields remain real.
    monkeypatch.setattr(owner, '_get_sigma_kij_kernel', lambda **kw: current[0])
    options = dict(mesh_xy=mesh, kgrid=(1, 1, 1), face_shape=(1, 4, 4, 1))
    tau = owner.get_shared_sigma_tau_kernel(**options)
    assert owner.get_shared_sigma_tau_kernel(**options) is tau
    assert owner.sigma_pass_price(tau) is tau.price is current[0].price
    current[0] = spatial()  # a different resolved geometry/provider program
    assert owner.get_shared_sigma_tau_kernel(**options) is not tau

    custom = spatial()
    custom_tau = owner.get_shared_sigma_tau_kernel(**options, _sigma_kij=custom)
    assert owner.get_shared_sigma_tau_kernel(**options, _sigma_kij=custom) is not custom_tau
    assert owner.sigma_pass_price(custom_tau) is custom_tau.price is custom.price
    assert len(cache) == 2  # only the two normal resolved programs are held
    residue = np.arange(16).reshape(1, 1, 4, 4)/20 + .1j
    omega = np.full_like(residue, 1.3-.07j)
    sharding = NamedSharding(mesh, P(None, None, 'x', 'y'))
    bounds = jnp.asarray([[-np.inf, np.inf, -np.inf, -np.inf, np.inf, np.inf]])
    t, reference = .23+.02j, .17
    value = custom_tau(None, None, None, None, None, None,
        jax.device_put(residue, sharding), jax.device_put(omega, sharding),
        jnp.asarray([0], jnp.int32), bounds, jnp.asarray([False]),
        0., reference, None, t)
    np.testing.assert_allclose(np.asarray(value),
        residue[0]*np.exp(-1j*(omega[0]-reference)*t), rtol=2e-14, atol=2e-14)
    ref = weakref.ref(custom_tau)
    custom_ref = weakref.ref(custom)
    del custom_tau, custom
    gc.collect()
    assert ref() is None and custom_ref() is None


# ==========================================================================
# Source: tests/test_sigma_mnk_run_stamp.py
# ==========================================================================
import ast
from pathlib import Path


def test_writer_queues_run_provenance_on_the_root_group():
    src = (Path(__file__).resolve().parents[2] / "src" / "file_io"
           / "sigma_output.py").read_text()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "write_sigma_omega_h5")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)]
    stamps = [c for c in calls if c.func.attr == "stamp_dataset_attrs"
              and isinstance(c.args[0], ast.Constant) and c.args[0].value == "/"]
    assert len(stamps) == 1
    # No run identity goes through write_attr (a dataset) any more.
    names = {ast.unparse(c.args[0]) for c in calls if c.func.attr == "write_attr"}
    assert "key" not in names


def test_root_stamp_lands_as_root_attributes(tmp_path):
    import h5py
    from file_io._slab_io_ffi import _apply_dataset_attrs, _host_attr_value
    stamp = "hartree=off; exchange=on; semicore=excluded_bands:16"
    path = tmp_path / "sigma_mnk.h5"
    with h5py.File(path, "w") as h5:
        h5["sigma_sx_kij_ev"] = [[0.0]]
    with h5py.File(path, "a") as h5:
        _apply_dataset_attrs(h5, [("/", {
            "four_current_carrier": "pauli_charge_rkb_current_v1",
            "bispinor_transverse_terms": stamp})])
    with h5py.File(path, "r") as h5:
        got = {k: (v.decode() if isinstance(v, bytes) else str(v))
               for k, v in h5.attrs.items()}
        assert got["bispinor_transverse_terms"] == stamp
        assert got["four_current_carrier"] == "pauli_charge_rkb_current_v1"
        assert "bispinor_transverse_terms" not in h5
    assert _host_attr_value(stamp) is not None


# ==========================================================================
# Source: tests/test_ppm_consumed_lifetimes_cpu.py
# ==========================================================================
from types import SimpleNamespace as NS
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


def case(side, identity, odd):
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import (build_square_grouped_shard_layout,
                                      identity_square_grouped_shard_layout)
    from runtime.padding import padded_mu_extent
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.array(jax.devices()[:side*side]).reshape(side,side), ('x','y'))
    logical = 19
    canonical = padded_mu_extent(logical, mesh)
    layout = (identity_square_grouped_shard_layout(logical, canonical, (side,side))
              if identity else build_square_grouped_shard_layout(np.arange(logical)%5, (side,side)))
    basis = PackedCentroidBasis(mesh, layout, np.zeros((logical,3), np.int32), canonical, (1, 1, 1))
    mu = basis.n_packed
    r = np.arange(mu)
    block = basis.active_mask[:,None] & basis.active_mask[None,:]
    wc = -.02/(1+(r[:,None]-r[None,:])**2)
    om = .6+(r[:,None]+r[None,:])/20
    wi = wc*om**2/(om**2+4)
    wi[:3,:3] = 2*wc[:3,:3]
    d = 1j*.001/(1+(r[:,None]-r[None,:])**2) if odd else 0
    v = .2*np.eye(mu)
    sh = NamedSharding(mesh,P(None,'x','y'))
    put = lambda a: jax.device_put(np.broadcast_to(np.where(block,a,0),(2,mu,mu)).astype(complex).copy(),sh)
    V, W0, Wp = put(v),put(v+wc),put(v+wi+d)
    return mesh,basis,V,W0,Wp


def fit(mesh,basis,V,W0,Wp,odd,consume=False):
    from gw.ppm_sigma import fit_ppm
    return fit_ppm(W0,Wp,V,2j,mesh,n_mu_logical=basis.n_logical,
        mu_active_mask=basis.active_mask,ordered_orientations=odd,
        coarsen_extreme_tails=False,consume_supports=consume)


@pytest.mark.parametrize('side,identity,odd',[(2,False,False),(2,True,True),(2,False,True),(3,False,True)])
def test_owned_and_borrowed_source_fields_and_static_readers(monkeypatch,side,identity,odd):
    from gw import ppm_sigma as S
    from gw.mpa import sigma as M
    source_calls=[]; static_calls=[]
    plan=NS(n_brackets=2,bounds=((0,2),(2,4)),counts=(2,4))
    monkeypatch.setattr(S,'_resolve_ppm_band_plan',lambda *a,**k:plan)

    def static(wfns,wc,invalid,meta,mesh,**kwargs):
        assert not wc.is_deleted()
        value=float(np.sum(np.abs(np.asarray(wc))*np.asarray(invalid)))
        static_calls.append(value)
        return np.array([value])
    def bracket(wfns,wc,invalid,meta,mesh,bounds,**kwargs):
        value=static(wfns,wc,invalid,meta,mesh,**kwargs)[0]
        return np.array([[value/3],[2*value/3]])
    monkeypatch.setattr(S,'_compute_invalid_static_sigma',static)
    monkeypatch.setattr(S,'_invalid_static_coh_by_bracket',bracket)
    monkeypatch.setattr(S,'_add_static_ppm_term',lambda body,term,*a:body+term.sum())

    def executor(wfns,poles,meta,mesh,**kwargs):
        assert poles.already_packed is True
        assert poles.Omega.dtype == jnp.float64
        fields=tuple(None if a is None else np.asarray(a).copy()
                     for a in (poles.Omega,poles.B,poles.B_odd))
        source_calls.append(fields)
        # Independent one-pole resolvent, sensitive to masked frequencies,
        # both ordered residues, packed active mask and exact pad zeros.
        o,b,d=fields; d=0 if d is None else d
        z=.2+.7j
        body=np.array([np.sum((b+d)/(z-o)+(b-d)/(z+o))])
        return NS(sigma_c_kij=body,band_axis=None,sigma_c_odd_kij=None,
                  band_counts=(2,4),omega_ry=np.array([.2]),omega_ev=np.array([.2]),branches=None)
    monkeypatch.setattr(M,'compute_sigma_c_mpa_omega_grid',executor)
    results=[]
    for mode in ('zero','2ry','static_limit'):
        pair=[]
        for consume in (False,True):
            mesh,basis,V,W0,Wp=case(side,identity,odd)
            beforeV=np.asarray(V).copy()
            ppm=fit(mesh,basis,V,W0,Wp,odd,consume)
            model=tuple(None if a is None else np.asarray(a).copy() for a in
                        (ppm.Omega_q,ppm.B_q,ppm.valid_mask_q,ppm.B_odd_q,ppm.Wc0_q))
            wfns=NS(slices=NS(full=slice(0,4)),enk=np.array([[-1,-.6,.5,1],[-.9,-.5,.6,1.1]]),
                    occ=np.array([[1,1,0,0],[1,1,0,0]]))
            meta=NS(nk_tot=2,n_rmu=basis.n_logical,mu_basis=basis)
            out=S.compute_sigma_c_ppm_omega_grid(wfns,ppm,meta,mesh,
                ppm_cfg=NS(invalid_mode=mode),sigma_cfg=NS(regularization_ev=.1,
                    window_edge_factor=1.,quadrature_eps=1e-4,omega_step_ev=.1),
                mpa_cfg=NS(pole_batch_size=1),ansatz='gn_ppm',screening_diagrams='w_rpa',
                omega_grid_ry=np.array([.2]),plan=plan,consume_ppm=consume)
            np.testing.assert_array_equal(np.asarray(V),beforeV)
            inv=basis.layout.axis.canonical_to_packed
            active2d=basis.active_mask[:,None]&basis.active_mask[None,:]
            o,b,valid,d,_=model
            live=(o>1e-14)&(valid|(mode=='2ry'))
            for got,raw in zip(source_calls[-1],(o,b,d)):
                if raw is None:
                    assert got is None
                    continue
                expected_packed=np.where(live&active2d,raw,0)[None]
                np.testing.assert_array_equal(got,expected_packed)
                canonical=np.where(live,raw,0)[:,inv][:,:,inv]
                np.testing.assert_array_equal(got[0][:,inv][:,:,inv],canonical)
            if consume:
                assert W0.is_deleted() and Wp.is_deleted()
                assert all(a is None or a.is_deleted() for a in
                           (ppm.Omega_q,ppm.B_q,ppm.valid_mask_q,ppm.B_odd_q,ppm.Wc0_q))
            else:
                assert not W0.is_deleted() and not Wp.is_deleted()
                for a,before in zip((ppm.Omega_q,ppm.B_q,ppm.valid_mask_q,ppm.B_odd_q,ppm.Wc0_q),model):
                    if a is not None:np.testing.assert_array_equal(np.asarray(a),before)
            pair.append(out)
        np.testing.assert_array_equal(pair[0].sigma_c_kij,pair[1].sigma_c_kij)
        if mode=='static_limit':
            np.testing.assert_array_equal(pair[0].static_coh_at_counts,pair[1].static_coh_at_counts)
            assert len(static_calls)==4 and static_calls[0]>0
        results.append(pair)


def test_owned_supports_refuse_aliases_before_touching_borrowed_v():
    from gw.ppm_sigma import _require_owned_ppm_supports
    mesh,basis,V,W0,Wp=case(2,False,True)
    for a,b,v in ((W0,W0,V),(W0,W0.reshape(W0.shape),V),(V,Wp,V),(W0,V.reshape(V.shape),V)):
        with pytest.raises(ValueError,match='ppm_support_ownership'):
            _require_owned_ppm_supports(a,b,v)
        assert all(not x.is_deleted() for x in (V,W0,Wp))


def test_real_pipeline_observers_disable_support_and_model_consumption(monkeypatch):
    from gw import ppm_pipeline as PP
    from gw.ppm_sigma import SigmaOmegaResult
    seen=[]
    plan=NS(enabled=False,n_brackets=1,bounds=((0,4),),counts=(4,))
    monkeypatch.setattr(PP,'plan_sigma_band_brackets',lambda *a,**k:plan)
    monkeypatch.setattr(PP,'band_count_point',lambda a,i:a[i])
    monkeypatch.setattr(PP,'_fit_head_correction',lambda *a,**k:None)
    monkeypatch.setattr(PP,'_compute_analytic_head_diag',lambda *a,**k:None)
    def executor(wfns,ppm,meta,mesh,**kwargs):
        seen.append(kwargs['consume_ppm'])
        assert not ppm.B_q.is_deleted() and not ppm.Wc0_q.is_deleted()
        return SigmaOmegaResult(np.zeros((1,1,1,1)),band_axis=None,efermi_ry=0.)
    monkeypatch.setattr(PP,'compute_sigma_c_ppm_omega_grid',executor)
    for observing in (None,False,True):
        mesh,basis,V,W0,Wp=case(2,False,True)
        meta=NS(kgrid=(2,1,1),n_rmu=basis.n_logical,mu_solve_extent=basis.n_packed,
                mu_active_mask=basis.active_mask)
        config=NS(do_screened=True,compute_mode=NS(ppm_model='gn',value='gn_ppm'),
            ppm=NS(omega_p=2.,fallback_omega=2.),
            debug=NS(sigma_omega_grid_debug=True,sigma_freq_debug_output=False),
            omega_grid_ry=np.array([.2]),sigma=None,mpa=None,screening=NS(diagrams='w_rpa'))
        import contextlib
        context=contextlib.nullcontext(None) if observing is None else PP.observe_window_sigma_source(screening=observing)
        with context as published:
            PP.compute_ppm_sigma_pipeline(wfns=NS(),V_q=V,W_static_q=W0,W_probe_q=Wp,
                quad=NS(node_count=3),config=config,meta=meta,mesh_xy=mesh,
                head_resolver=None,band_slices=None,wfn=NS(num_electrons=2),
                sym=NS(trs_allowed=False),consume_screening=True,print_fn=lambda *a:None)
        assert seen[-1] == (observing is None)
        assert W0.is_deleted() == (observing is None)
        assert Wp.is_deleted() == (observing is None)
        assert not V.is_deleted()
        if observing is not None:
            assert not published['poles'].B_q.is_deleted()
            np.testing.assert_array_equal(np.asarray(published['poles'].Wc0_q),np.asarray(W0-V))
            assert ('W_supports' in published)==observing


def test_owned_single_pole_axis_has_no_second_field_allocation():
    from gw.ppm_sigma import _ppm_single_pole_program
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    mesh=Mesh(np.array(jax.devices()[:4]).reshape(2,2),('x','y'))
    sh=NamedSharding(mesh,P(None,'x','y'))
    host=np.arange(2*20*20).reshape(2,20,20).astype(complex)
    field=jax.device_put(host,sh)
    program=_ppm_single_pole_program()
    compiled=program.lower(field).compile()
    ma=compiled.memory_analysis()
    assert ma.alias_size_in_bytes==ma.output_size_in_bytes
    result=compiled(field)
    result.block_until_ready()
    assert field.is_deleted()
    np.testing.assert_array_equal(np.asarray(result),host[None])


@pytest.mark.parametrize('side,identity',[(2,False),(2,True),(3,False)])
def test_final_source_read_retires_canonical_fields_after_census(monkeypatch,side,identity):
    from gw.mpa import sigma as M
    mesh,basis,*_=case(side,identity,True)
    sh=NamedSharding(mesh,P(None,None,'x','y'))
    mu=basis.n_canonical
    host=(1+np.arange(2*mu*mu).reshape(1,2,mu,mu)/10000).astype(complex)
    p2c=basis.layout.axis.packed_to_canonical
    take=np.maximum(p2c,0)
    mask=(p2c>=0)[:,None]&(p2c>=0)[None,:]
    outputs=[]
    for consume in (False,True):
        arrays=[jax.device_put((host*v).copy(),sh) for v in (1,-.1,.01)]
        source=M.MemoryPoleSource(*arrays,n_mu_logical=basis.n_logical,
            mesh_xy=mesh,provenance={},consume=True)
        census=tuple(np.asarray(a).copy() for a in source.read(return_sharded=True,include_odd=True))
        for got in census:
            assert np.all(got[...,basis.n_logical:,:]==0)
        # Model the real reader generator: it keeps the canonical fields
        # while yielded. The pack transfer must retire those exact buffers.
        def execute(wfns,batches,n_poles,plan,request,meta,mesh,**kwargs):
            result=[]
            for lo,o,b,d in batches:
                packed=M._pack_pole_fields(meta.mu_basis,o,b,d,consume=kwargs['consume_poles'])
                for a,can in zip(packed,census):
                    expected=np.where(mask,can[:,:,take][:,:,:,take],0)
                    np.testing.assert_array_equal(np.asarray(a),expected)
                result.append(tuple(np.asarray(a).copy() for a in packed))
            return result
        monkeypatch.setattr(M,'_integrate_sigma_batches',execute)
        result=M.integrate_sigma_store(None,source,1,None,None,NS(mu_basis=basis),mesh,
                                       consume_source=consume)
        if consume and not identity:
            assert all(a.is_deleted() for a in (source.Omega,source.B,source.B_odd))
        else:
            for a,can in zip(source.read(return_sharded=True,include_odd=True),census):
                np.testing.assert_array_equal(np.asarray(a),can)
        outputs.append(result)
    for a,b in zip(outputs[0][0],outputs[1][0]):np.testing.assert_array_equal(a,b)

    # The generic batch mover also preserves every distinct leading batch,
    # and chunks the flattened pole*q axis INSIDE its jit.
    block=np.concatenate([host,2*host],axis=0)
    block[...,basis.n_logical:,:]=0
    block[...,:,basis.n_logical:]=0
    field=jax.device_put(block.copy(),sh)
    packed=basis._operator_kernel(P(None,None,'x','y'),False,
                                  q_tile_bytes=1,consume=True)(field)
    expected=np.where(mask,block[:,:,take][:,:,:,take],0)
    np.testing.assert_array_equal(np.asarray(packed),expected)


def test_final_read_contract_refuses_reread_and_nonmemory_owners():
    from gw.mpa import sigma as M
    mesh,basis,*_=case(2,False,True)
    sh=NamedSharding(mesh,P(None,None,'x','y'))
    make=lambda npoles:M.MemoryPoleSource(*[jax.device_put(np.full((npoles,2,basis.n_canonical,basis.n_canonical),v,complex),sh)
        for v in (1,-.1,.01)],n_mu_logical=basis.n_logical,mesh_xy=mesh,provenance={})
    for source,odd in ((make(1),True),(make(2),False),('store.h5',False)):
        with pytest.raises(ValueError,match='sigma_source_final_read'):
            M.compute_sigma_c_mpa_omega_grid(None,source,None,mesh,efermi_ry=0.,
                regularization_width_ry=.01,quadrature_eps=1e-4,omega_grid_step_ry=.1,
                omega_grid_ry=np.array([.2]),consume_source=True,odd_reference=odd)
    with pytest.raises(ValueError,match='sigma_source_final_read'):
        M.integrate_sigma_store(None,make(2),2,None,None,None,mesh,consume_source=True)


# ==========================================================================
# Source: tests/test_ppm_fit_blocks_cpu.py
# ==========================================================================
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


@pytest.mark.parametrize('side,ordered', [(2, False), (2, True), (3, True)])
def test_q_windows_preserve_point_fit_and_weighted_census(side, ordered):
    from common.collectives import xy_tile_mesh
    from gw import minimax_screening as M
    if jax.device_count() < side * side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.array(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    sh = NamedSharding(mesh, P(None, 'x', 'y'))
    nq, mu, logical = 5, 24, 19
    r = np.arange(mu)
    active = np.ones(mu, bool); active[[1, 6, 12, 17, 23]] = False
    wc = -.03 / (1 + (r[:, None] - r[None, :])**2)
    om = .5 + (r[:, None] + r[None, :]) / 20
    w0 = np.broadcast_to(wc, (nq, mu, mu)).copy().astype(complex)
    wi = np.broadcast_to(wc*om**2/(om**2+4), w0.shape).copy().astype(complex)
    wi[0, :3, :3] = 2*w0[0, :3, :3]  # invalid modes are kept in the fit census
    if ordered:
        wi += 1j * (.002/(1+(r[:, None]-r[None, :])**2))[None]
    put = lambda a: jax.device_put(a, sh)
    w0, wi = put(w0), put(wi)
    xy = xy_tile_mesh(wi)
    z, fb = jnp.asarray(2j), jnp.asarray(2.)
    point = M._gn_ppm_fit_kernel_ordered if ordered else M._gn_ppm_fit_kernel
    pa = (z, fb, logical, active) + ((xy,) if ordered else ())
    ref = point(w0, wi, *pa)
    stars = np.array([1, 2, 1, 3, 2], np.int64)
    wanted_good = int(np.sum(np.asarray(ref[2])*stars[:, None, None]))
    for qb in (1, 2, 3, 5):
        got = M._gn_ppm_fit_blocks(w0, wi, z, fb, active, jnp.asarray(stars),
            q_block=qb, n_log=logical, ordered=ordered, xy_mesh=xy)
        for i in range(3):
            np.testing.assert_array_equal(np.asarray(got[i]), np.asarray(ref[i]))
        if ordered:
            np.testing.assert_array_equal(np.asarray(got[3]), np.asarray(ref[8]))
        else:
            assert got[3] is None
        assert float(got[4]) == wanted_good
        assert float(got[5]) == logical**2*stars.sum()
        for i in range(3):
            assert float(got[6+i]) == float(ref[5+i])


def test_q_scan_temporary_size_does_not_duplicate_the_full_outputs():
    """Doubling q doubles the output, while a one-q work arena stays bounded."""
    from gw import minimax_screening as M
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    sh = NamedSharding(mesh, P(None, 'x', 'y'))
    records = []
    for nq in (7, 14):
        a = jax.ShapeDtypeStruct((nq, 96, 96), jnp.complex128, sharding=sh)
        prog = M._gn_ppm_fit_blocks.lower(a, a, jnp.asarray(2j), jnp.asarray(2.),
            None, jnp.ones(nq, jnp.int64), q_block=1, n_log=91, ordered=True,
            xy_mesh=mesh).compile()
        ma = prog.memory_analysis()
        records.append((ma.output_size_in_bytes, ma.temp_size_in_bytes))
    assert records[1][0] > 1.9*records[0][0]
    # Scalar metadata can grow with q; another full field set cannot.
    assert records[1][1] - records[0][1] < (records[1][0]-records[0][0])/8


# ==========================================================================
# Source: tests/test_shared_green_operands_cpu.py
# ==========================================================================
import gc
from pathlib import Path
import runpy
import weakref

import runtime

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('side,projection', [(2, False), (3, True)])
def test_admission_execution_and_no_payload_cache(monkeypatch, side, projection):
    from gw import greens_function_kernel as GFK
    from gw import subtile_stream as S
    from gw.greens_function_kernel import build_G_parents
    from distrib_la import gemm_plan
    from ffi import fft as F
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes
    fixture = runpy.run_path(str((Path(__file__).resolve().parents[1] / 'unit/test_unit_response_and_minimax.py')))["fixture"]

    if jax.device_count() < side * side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side * side]).reshape(side, side), ('x', 'y'))
    # Wave 34 raised green_panel_bytes to a 64 MiB floor for GPU efficiency (preventing
    # narrow-window SUMMA collapse). Cap panels to one Green output tile on this tiny
    # ~230 KB CPU fixture so face stays in the production panel-streaming regime
    # (panel_bytes < retained axis banks) exercised by the axis->face admission test.
    def _toy_panel_bytes(*, n_rows, m, n, mesh, room=None):
        px, py = int(mesh.shape['x']), int(mesh.shape['y'])
        col = 16 * int(n_rows) * (int(m) // px + int(n) // py)
        tile = 16 * int(n_rows) * (int(m) // px) * (int(n) // py)
        return int(max(col, tile))
    monkeypatch.setattr(GFK, 'green_panel_bytes', _toy_panel_bytes)
    grid, plan, psi, e, _, _ = fixture(mesh, 2, True)
    # A substantial sum-band carrier makes the two retained placement sizes
    # distinct, while the ragged μ geometry and zero carrier tails stay real.
    psi = np.tile(psi, (1, 1, 1, 10))
    np_, ns, mu, nb = psi.shape
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    left = put(psi, P(None, None, 'x', 'y'))
    right = put(psi.transpose(0, 3, 1, 2), P(None, 'x', None, 'y'))
    faces = (left, right)
    if projection:
        faces += (put(psi[..., :6].transpose(0, 3, 1, 2), P(None, 'y', None, 'x')),
                  put(psi[..., :6], P(None, None, 'x', 'y')))
    phase = np.arange(np_ * nb).reshape(np_, nb)
    weight_host = np.cos(phase) + .1j * np.sin(phase)
    weights = put(weight_host, P())
    monkeypatch.setattr(memory, 'room', lambda **_: 1 << 40)
    compiled = {}
    needs = {}

    def build(layout, abstract):
        gm = gemm_plan(mesh, m=mu * ns, k=nb, n=mu * ns, nq=np_,
                       dtype=jnp.complex128, layout=layout, warmup=False)

        @jax.jit
        def product(prepared, weights):
            l, r, *projectors = prepared
            if layout == 'axis':
                l = S.window_green_rows(l, mesh)
            value = build_G_parents(l, r if layout == 'face' else None,
                phases=weights, layout=layout, gemm=gm, k_unfold_plan=plan,
                real_weights=False, right=r if layout == 'axis' else None)
            # Both antiunitary operands matter. Optional projection faces are
            # returned too, so their exact placement is tested independently.
            return value.G, value.transpose, tuple(projectors)

        ex = product.lower(abstract, weights).compile()
        compiled[layout] = ex
        place = S.green_operand_program(mesh, layout).lower(*faces).compile()
        ma = place.memory_analysis()
        needs[layout] = max(compiled_new_bytes(place),
            max(0, ma.output_size_in_bytes - ma.alias_size_in_bytes)
            + compiled_new_bytes(ex))
        return ex, [ex], 0

    expected = np.einsum('pamb,pb,pcnb->pmanc', psi, weight_host, psi.conj())
    expected_partner = np.einsum('pamb,pb,pcnb->pmanc', psi.conj(), weight_host, psi)
    with F.xla_reference():
        for layout in ('axis', 'face'):
            chosen, prepared, ex = S.prepare_green_operands(
                faces, mesh, build, label='test Green', _force_layout=layout)
            assert chosen == layout
            if layout == 'face':
                assert prepared[0] is faces[0] and prepared[1] is faces[1]
                placed = S.green_operand_program(mesh, layout).lower(*faces).compile()
                assert len(placed.out_info) == (2 if projection else 0)
                if not projection:
                    assert compiled_new_bytes(placed) == 0
            got, partner, projectors = ex(prepared, weights)
            np.testing.assert_allclose(got, expected, rtol=3e-12, atol=2e-11)
            np.testing.assert_allclose(partner, expected_partner, rtol=3e-12, atol=2e-11)
            for actual, original in zip(projectors, faces[2:]):
                np.testing.assert_array_equal(actual, original)
            # A cached placement/executable must not retain this call's banks.
            refs = [weakref.ref(a) for a in prepared if not any(a is f for f in faces)]
            if projection:
                del actual, original
            del prepared, got, partner, projectors
            gc.collect()
            assert all(ref() is None for ref in refs)

        assert needs['axis'] > needs['face'], needs
        room = (needs['axis'] + needs['face']) // 2
        monkeypatch.setattr(memory, 'room', lambda **_: room)
        admitted, booked, entry = [], [], []
        actual_admit, actual_book = memory.admit, memory.book
        def observe_admit(stage, routes, room, **kwargs):
            selected = actual_admit(stage, routes, room, **kwargs)
            admitted.append(next(price for name, price in routes if name == selected))
            return selected
        def observe_book(price, stage=None):
            booked.append((price, stage))
            floor = memory._in_use()
            result = actual_book(price, stage=stage)
            entry.append((floor, tracker['parts'][memory.ENTRY].bytes()))
            return result
        with monkeypatch.context() as observation:
            observation.setattr(memory, 'admit', observe_admit)
            observation.setattr(memory, 'book', observe_book)
            tracker = memory.open_tracker('test Sigma sweep')
            try:
                for _ in range(2):  # Warm program reuse still needs this call's receipt.
                    chosen, prepared, ex = S.prepare_green_operands(
                        faces, mesh, build, label='test Green', receipt_stage='test Sigma sweep')
                    assert chosen == 'face' and needs[chosen] <= room
                    np.testing.assert_allclose(ex(prepared, weights)[0], expected, rtol=3e-12, atol=2e-11)
                    del prepared
            finally:
                memory.close_tracker(tracker)
        assert len(booked) == len(admitted) == 2
        assert entry[0][0] == entry[0][1]  # The floor was captured before placement.
        assert len(tracker['parts']) == 2  # One selected price plus its entry floor.
        for (price, stage), selected in zip(booked, admitted):
            assert stage == 'test Sigma sweep' and price.increment
            assert price.bytes() == selected.bytes() == needs['face']
            assert price.label == selected.label

        # A compile-only call must not execute even the selected placement.
        original = S.green_operand_program
        executed = []

        class Program:
            def __init__(self, inner):
                self.inner = inner
            def lower(self, *args):
                lowered = self.inner.lower(*args)
                class Lowered:
                    def compile(self):
                        inner = lowered.compile()
                        class Executable:
                            def __getattr__(self, name):
                                return getattr(inner, name)
                            def __call__(self, *args):
                                executed.append(True)
                                return inner(*args)
                        return Executable()
                return Lowered()

        monkeypatch.setattr(S, 'green_operand_program', lambda mesh, layout: Program(original(mesh, layout)))
        chosen, prepared, ex = S.prepare_green_operands(
            faces, mesh, build, label='test Green', compile_only=True,
            receipt_stage='compile-only must not book')
        assert chosen == 'face' and prepared is None and not executed
        assert 'compile-only must not book' not in memory._PLANNED


def test_response_wrapper_uses_prepared_operands(monkeypatch):
    from types import SimpleNamespace
    from ffi import fft as F
    from gw import subtile_stream as S, w_isdf as W
    from gw.minimax_screening import MinimaxNodes
    from lxkit import memory
    helpers = runpy.run_path(str((Path(__file__).resolve().parents[1] / 'unit/test_unit_response_and_minimax.py')))
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ('x', 'y'))
    grid, plan, psi, e, v, c = helpers['fixture'](mesh, 2, True)
    np_, ns, mu, nb = psi.shape
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    pm = put(psi, P(None, None, 'x', 'y'))
    pn = put(psi.transpose(0, 3, 1, 2), P(None, 'x', None, 'y'))
    parent = SimpleNamespace(psi_mun=pm, psi_nmu=pn, layout='face', plan=plan)
    wfns = SimpleNamespace(layout='face', psi_mun=None, green_parent=parent,
                           slices=SimpleNamespace(nb_full=nb))
    meta = SimpleNamespace(nkx=grid[0], nky=grid[1], nkz=grid[2])
    t = np.array([.1, .4], complex)
    alpha = np.array([-.3+.2j, .12-.03j])
    nodes = MinimaxNodes(jnp.asarray(t), jnp.asarray(alpha))
    args = (nodes, pm, pn, put(v, P()), put(c, P()), put(e, P()),
            jnp.asarray(e[v].max()), jnp.asarray(e[c].min()))
    expected = helpers['numpy_response'](grid, plan, psi, e, v, c, t, alpha[None], False, True)[0]
    original = S.prepare_green_operands
    monkeypatch.setattr(memory, 'room', lambda **_: 1 << 40)
    with F.xla_reference():
        for layout in ('axis', 'face'):
            def prepare(*args, **kwargs):
                return original(*args, **kwargs, _force_layout=layout)
            monkeypatch.setattr(S, 'prepare_green_operands', prepare)
            assert W._run_minimax_chi(wfns, meta, mesh, args,
                complex_contour=True, compile_only=True) is None
            got = W._run_minimax_chi(wfns, meta, mesh, args, complex_contour=True)
            np.testing.assert_allclose(got, expected, rtol=5e-12, atol=3e-11)


# ==========================================================================
# Source: tests/test_subtile_window_schedule.py
# ==========================================================================
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gw.subtile_stream import scan_passes

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("count", [2, 4, 5, 16])
@pytest.mark.parametrize("ns", [1, 2])
def test_constant_schedule_with_geometry_lookup_and_overlapping_tail(count, ns):
    rows, width = 3 * count - 1, 7 * ns
    windows = tuple((3 * p, 0, 3) for p in range(count - 1)) + ((rows - 3, 1, 3),)
    geometry = np.arange(rows - 1, -1, -1, dtype=np.int32)

    @jax.jit
    def accumulate(a):
        def step(start, lo, hi, total):
            indices = jax.lax.dynamic_slice_in_dim(jnp.asarray(geometry), start, 3)
            block = a[indices]
            live = (jnp.arange(3) >= lo) & (jnp.arange(3) < hi)
            block = jnp.where(live[:, None], block, 0)
            return total + block.T @ block
        return scan_passes(windows, step, jnp.zeros((width, width), jnp.float64))

    data = np.arange(rows * width, dtype=np.float64).reshape(rows, width) / 100
    got = np.asarray(accumulate(data))
    np.testing.assert_allclose(got, data.T @ data, rtol=2e-14, atol=2e-13)


@pytest.mark.parametrize('only', [None, 2])
def test_streamed_node_chunks_share_opaque_schedule_and_exact_dead_rows(only):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.subtile_stream import Block, PassPlan, stream_passes
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ('x', 'y'))
    rows, width, block, cap, count = 11, 5, 3, 5, 3
    windows = ((0, 0, 3), (3, 0, 3), (6, 0, 3), (8, 1, 3))
    plan = PassPlan(passes=tuple((s+lo, hi-lo) for s,lo,hi in windows),
                    chunk=2, rows=block, windows=windows, blocks=(Block(),))
    rng = np.random.default_rng(241024)
    values = rng.normal(size=(cap, 2, rows, width)) + 1j*rng.normal(size=(cap, 2, rows, width))
    weights = rng.normal(size=(1, 3, cap)) + 1j*rng.normal(size=(1, 3, cap))
    weights[:, -1] = 0  # inactive output prefix; unused nodes deliberately nonzero
    spec = NamedSharding(mesh, P(None, None, 'x', 'y'))

    @jax.jit
    def run(values, weights):
        def prepare(window):
            start, lo, hi = window
            chunk = jax.lax.dynamic_slice_in_dim(values, start, block, axis=2)
            live = (jnp.arange(block) >= lo) & (jnp.arange(block) < hi)
            return jnp.where(live[None, None, :, None], chunk, 0)
        def node_rows(prepared, index):
            return prepared[index][None, None]
        output_rows = rows if only is None else block
        carry = jax.lax.with_sharding_constraint(
            jnp.zeros((3, 2, output_rows, width), jnp.complex128), spec)
        return stream_passes(carry, mesh=mesh, plan=plan, weights=weights,
                             count=jnp.int32(count), node_rows=node_rows,
                             prepare=prepare, only=only)

    got = np.asarray(run(jax.device_put(values, spec), jnp.asarray(weights)))
    reference = np.einsum('on,nqrc->oqrc', weights[0, :, :count], values[:count])
    if only is not None:
        start, lo, hi = windows[only]
        reference = reference[:, :, start:start+block].copy()
        reference[:, :, :lo] = 0
        reference[:, :, hi:] = 0
    np.testing.assert_allclose(got, reference, rtol=3e-14, atol=2e-13)


# ==========================================================================
# Source: tests/test_band_request_every_tool.py
# ==========================================================================
from types import SimpleNamespace

import pytest

DECK = "[cohsex]\nsys_dim = 3\nnumber_bands = 304\ncentroids_file = c.txt\n"


class _Reached(Exception):
    pass


@pytest.mark.parametrize("request_lines, expected", [
    ("number_bands_protected = 40\n", (18, 22)),
    ("nval = 5\nncond = 7\n", (5, 7)),
])
def test_band_request_every_tool(tmp_path, monkeypatch, request_lines, expected):
    from gw.gw_config import LorraxConfig, read_lorrax_input, resolve_band_request
    deck = tmp_path / "gw.in"
    deck.write_text(DECK + request_lines)
    wfn = SimpleNamespace(nelec=18, nbands=304, fft_grid=(4, 4, 4))
    quiet = lambda *a, **k: None
    seen = {}

    cfg = LorraxConfig.from_input_file(
        str(deck), print_fn=quiet, resolve_hardware=False).with_band_request(wfn, quiet)
    seen["gw / kin-ion / dipole"] = (cfg.nval, cfg.ncond)

    params = resolve_band_request(read_lorrax_input(str(deck)), wfn, quiet)
    seen["read_lorrax_input"] = (params["nval"], params["ncond"])

    import file_io.qp_wfn
    from bandstructure import fh_interp
    import file_io.centroids
    monkeypatch.setattr(file_io.qp_wfn, "refuse_conflicting_qp_state_sources",
                        lambda **k: None)

    def _stop(*a, **k):
        raise _Reached
    monkeypatch.setattr(file_io.centroids, "load_centroid_basis", _stop)
    params = read_lorrax_input(str(deck))
    with pytest.raises(_Reached):
        fh_interp.initialize_wfns(str(deck), params, quiet, mesh_xy=object(),
                                  wfn_sym=(wfn, None))
    seen["htransform / bse / exciton-bands"] = (params["nval"], params["ncond"])

    # kmeans_cli._resolve_weight: the input file's parameters, then the
    # left pair window [0, nelec + ncond) (kmeans_cli itself starts the runtime).
    from centroid.production_output import prune_band_ranges, resolve_sigma_ncond
    args = SimpleNamespace(fit_window=None, sigma_ncond=None,
                           sigma_deck=read_lorrax_input(str(deck)))
    resolve_sigma_ncond(args, wfn, quiet)
    left, _, _ = prune_band_ranges(args, wfn.nelec, wfn.nbands - wfn.nelec)
    seen["centroids (left window)"] = left

    from gw.gw_config import _DECK_NAMED_KEYS, missing_deck_keys
    named = read_lorrax_input(str(deck))[_DECK_NAMED_KEYS]
    assert missing_deck_keys(named, "number_bands", "band_request",
                             "ncond_request", "centroids_file") == []
    assert missing_deck_keys({"nval"}, "band_request", "number_bands") == [
        "ncond is required (or number_bands_protected)", "number_bands is required"]

    # The BSE parent restart reader (restart_bundle.unfold_parent_faces, which
    # the ladder W reload reaches) counts its band window from the same
    # request; it stops at Meta.from_system, where the window is built.
    import h5py
    import numpy as np
    import common
    import file_io.wfn_basis
    import wfn_loader
    from common import centroid_basis
    from file_io import restart_bundle
    from gw import gw_init
    restart = tmp_path / "restart.h5"
    with h5py.File(restart, "w") as f:
        f["psi_parent_k_rows"] = np.arange(1)
        f.attrs["centroids_charge_md5"] = "md5"
    sym = SimpleNamespace(nk_red=1, nk_tot=1)
    wfn_r = SimpleNamespace(nelec=18, nbands=304, fft_grid=(4, 4, 4),
                            symmetry=lambda: sym)
    centroids = SimpleNamespace(centroid_indices=np.zeros((1, 3), dtype=int),
                                lattice=(4, 4, 4), orbit_closed=True, n_rmu=1)
    monkeypatch.setattr(restart_bundle, "_require_current", lambda f: None)
    monkeypatch.setattr(wfn_loader, "WfnLoader", lambda path, **k: wfn_r)
    monkeypatch.setattr(file_io.qp_wfn, "authenticate_restart_qp_state_source_for_wfn",
                        lambda **k: None)
    monkeypatch.setattr(file_io.centroids, "load_centroid_basis",
                        lambda *a, **k: centroids)
    monkeypatch.setattr(file_io.wfn_basis, "centroid_table_md5", lambda *a: "md5")
    monkeypatch.setattr(centroid_basis.PackedCentroidBasis, "build",
                        lambda *a, **k: SimpleNamespace(describe=lambda: ""))
    monkeypatch.setattr(gw_init, "coarse_class_for_deck", lambda *a: None)

    def _meta(wfn_, sym_, nval, ncond, *a, **k):
        seen["BSE parent restart"] = (nval, ncond)
        raise _Reached
    monkeypatch.setattr(common.Meta, "from_system", _meta)
    raw = LorraxConfig.from_input_file(str(deck), print_fn=quiet, resolve_hardware=False)
    if raw.number_bands_protected is not None:
        # An unresolved request is a named refusal, not a TypeError.
        with pytest.raises(ValueError, match="GATE band_request_unresolved"):
            gw_init.prepare_band_metadata(None, raw, None, 1, quiet, sym, wfn_r,
                                          lattice=(4, 4, 4))
    with pytest.raises(_Reached):
        restart_bundle.unfold_parent_faces(
            (np.zeros(1),), str(restart), str(deck), mesh_xy=None)

    windows = {k: v for k, v in seen.items() if k != "centroids (left window)"}
    assert set(windows.values()) == {expected}, seen
    assert left == (0, 18 + expected[1]), seen


# ==========================================================================
# Phase-3 P3-Sigma: Near-vs-coarse pole-edge splitting & tangential schedule
# ==========================================================================

def _assert_exact_pole_partition(plan, branches, frequencies, n_omega):
    from gw.mpa.sigma_windows import tangential_intervals
    seen_spaces = {}
    for b in branches:
        if b.space not in seen_spaces:
            E = np.asarray(b.E_A, dtype=np.float64).reshape(-1)
            mask = np.asarray(b.base_mask_A, dtype=bool).reshape(-1)
            seen_spaces[b.space] = E[mask & np.isfinite(E)]
    for space, live_E in seen_spaces.items():
        for q, vals in enumerate(frequencies):
            win_rows = []
            for row in plan:
                if row.space != space:
                    continue
                win = row.window
                e_lo = -np.inf if win.E_min is None else float(win.E_min)
                e_hi = np.inf if win.E_max is None else float(win.E_max)
                s_sel = (live_E > e_lo) & (live_E <= e_hi)
                iv = tangential_intervals(frequencies, row.pole_indices, row.bounds)[q]
                if np.any(s_sel) and iv[1] > iv[0]:
                    win_rows.append((set(map(int, row.omega_idx)), s_sel, int(iv[0]), int(iv[1])))
            for iw in range(n_omega):
                active = [(s_sel, lo, hi) for oset, s_sel, lo, hi in win_rows if iw in oset]
                for is_ in range(live_E.size):
                    ivs = sorted((lo, hi) for s_sel, lo, hi in active if s_sel[is_])
                    cur = 0
                    for lo, hi in ivs:
                        assert lo == cur, f"gap/overlap space={space} q={q} iw={iw} s={is_}: {ivs}"
                        cur = hi
                    assert cur == vals.size, f"incomplete space={space} q={q} iw={iw} s={is_}: {cur}!={vals.size}"


def test_sigma_piece_pole_edge_splitting_cri3_and_si_invariance():
    from common.units import RYD_TO_EV
    from gw.mpa.sigma_windows import (
        summarize_tangential_poles,
        tangential_frequencies,
        tangential_intervals,
    )
    from gw.ppm_windows import branches_for_omega_grid
    from gw.qp_support import window_labels
    from gw.sigma_box_plan import (
        augment_tangential_pole_summaries,
        crossing_pole_edges,
        plan_sigma_windows,
    )

    eta_ev, eps = 0.25, 1e-4
    eta_ry = eta_ev / RYD_TO_EV

    # 1. CrI3-like spectrum: semicore [-175.2, -41.2] eV + near [-13.5, +13.9] eV
    semicore = np.array([-175.21, -129.85, -118.90, -72.0, -43.5])
    near_v = np.linspace(-13.53, -0.46, 12)
    cond = np.concatenate([np.linspace(0.46, 13.86, 12), np.linspace(15.0, 41.6, 6)])
    enk_ev = np.concatenate([semicore, near_v, cond])[None, :]
    occ = enk_ev < 0.0
    omega_ev = np.unique(np.concatenate([semicore, near_v, np.linspace(0.46, 13.86, 8)]))
    cw = (
        (-177.5, -173.0, 5.0, False), (-132.0, -127.5, 5.0, False),
        (-121.0, -116.5, 5.0, False), (-75.5, -68.0, 5.0, False),
        (-48.5, -39.0, 5.0, False),
    )
    eta_grid_ev, grp = window_labels(omega_ev, cw, eta_ev)
    omega_ry = omega_ev / RYD_TO_EV
    enk_ry = enk_ev / RYD_TO_EV
    branches = branches_for_omega_grid(
        omega_ry, E_cond=enk_ry, H_val=-enk_ry, cond_mask=~occ, val_mask=occ)
    poles_ev = np.geomspace(1.13, 308.3, 400)[None, :]
    p2 = (poles_ev / RYD_TO_EV) ** 2
    cnt = np.array([poles_ev.shape[1]], dtype=np.int64)
    freqs = tangential_frequencies(p2, cnt)
    base = summarize_tangential_poles(
        p2, cnt, branches, regularization_width_ry=eta_ry, edge_factor=1.5)
    extra = crossing_pole_edges(
        branches, omega_ry, eta_ry, edge_factor=1.5, omega_group=grp)
    assert len(extra) >= 1
    aug = augment_tangential_pole_summaries(base, freqs, extra)

    plan_new, geom_new = plan_sigma_windows(
        aug, branches, omega_ry, eta_ry, eps=eps, scope=None,
        print_fn=lambda *_: None, omega_eta_ry=eta_grid_ev / RYD_TO_EV,
        omega_group=grp, group_fixed=(False,) * len(cw))
    plan_old, _ = plan_sigma_windows(
        base, branches, omega_ry, eta_ry, eps=eps, scope=None,
        print_fn=lambda *_: None, omega_eta_ry=eta_grid_ev / RYD_TO_EV,
        omega_group=grp, group_fixed=(False,) * len(cw))

    _assert_exact_pole_partition(plan_new, branches, freqs, omega_ry.size)
    vr_new = next(r for r in plan_new if r.window.name == "ω<E_F val:resonant")
    vr_old = next(r for r in plan_old if r.window.name == "ω<E_F val:resonant")
    assert len(vr_new.window.nodes.t) < 170 and len(vr_old.window.nodes.t) > 250
    iv_new = tangential_intervals(freqs, vr_new.pole_indices, vr_new.bounds)[0]
    iv_old = tangential_intervals(freqs, vr_old.pole_indices, vr_old.bounds)[0]
    assert (iv_new[1] - iv_new[0]) < 0.6 * (iv_old[1] - iv_old[0])
    assert "piece_pole_edges_ry" in geom_new

    # Near-grid quadrature accuracy vs exact Lorentzian sum (< 0.05 meV)
    a_eval = freqs[0]
    raw_R = 1.0 / ((a_eval - 15.0 / RYD_TO_EV) ** 2 + (8.0 / RYD_TO_EV) ** 2)
    raw_R = raw_R / np.sum(raw_R) * 0.04
    near_mask = grp < 0
    sig_ex = np.zeros(omega_ry.size, dtype=np.complex128)
    sig_new = np.zeros(omega_ry.size, dtype=np.complex128)
    for space, E_s, ps in (("cond", enk_ry[~occ], 1.0), ("val", -enk_ry[occ], -1.0)):
        M_s = np.full(E_s.size, 4.0 / E_s.size)
        for iw in np.flatnonzero(near_mask):
            sig_ex[iw] += np.sum(
                M_s[:, None] * raw_R[None, :]
                / (omega_ry[iw] - ps * (E_s[:, None] + a_eval[None, :]) + 1j * ps * eta_ry))
        for row in plan_new:
            if row.space != space:
                continue
            w = row.window
            e_lo = -np.inf if w.E_min is None else float(w.E_min)
            e_hi = np.inf if w.E_max is None else float(w.E_max)
            ss = (E_s > e_lo) & (E_s <= e_hi)
            iv = tangential_intervals(freqs, row.pole_indices, row.bounds)[0]
            if not np.any(ss) or iv[1] <= iv[0]:
                continue
            t_n, a_n = np.asarray(w.nodes.t), np.asarray(w.nodes.alpha)
            G_v = M_s[ss] @ np.exp(-1j * (E_s[ss, None] - w.E_ref_A) * t_n[None, :])
            W_v = raw_R[iv[0]:iv[1]] @ np.exp(
                -1j * (a_eval[iv[0]:iv[1], None] - w.E_ref_B) * t_n[None, :])
            ph = np.exp(-1j * (w.E_ref_A + w.E_ref_B - w.omega_sign * row.omega_abs[:, None]) * t_n[None, :])
            sig_new[row.omega_idx] += (ph * a_n[None, :]) @ (G_v * W_v)
    near_err_mev = float(np.max(np.abs(sig_new[near_mask] - sig_ex[near_mask])) * RYD_TO_EV * 1e3)
    assert near_err_mev < 0.05

    # 2. Si-like (no semicore, omega_group=None): bit-for-bit identical
    si_enk = np.concatenate([np.linspace(-12.0, -0.55, 8), np.linspace(0.55, 20.0, 12)])[None, :]
    si_occ = si_enk < 0.0
    si_om = np.linspace(-12.0, 12.0, 17)
    si_om_ry, si_enk_ry = si_om / RYD_TO_EV, si_enk / RYD_TO_EV
    si_br = branches_for_omega_grid(
        si_om_ry, E_cond=si_enk_ry, H_val=-si_enk_ry, cond_mask=~si_occ, val_mask=si_occ)
    assert crossing_pole_edges(si_br, si_om_ry, eta_ry, edge_factor=1.5, omega_group=None) == ()
    si_s = summarize_tangential_poles(
        p2, cnt, si_br, regularization_width_ry=eta_ry, edge_factor=1.5)
    si_p0, _ = plan_sigma_windows(si_s, si_br, si_om_ry, eta_ry, eps=eps, scope=None, print_fn=lambda *_: None)
    si_p1, _ = plan_sigma_windows(
        augment_tangential_pole_summaries(si_s, freqs, ()),
        si_br, si_om_ry, eta_ry, eps=eps, scope=None, print_fn=lambda *_: None)
    assert [r.window.name for r in si_p0] == [r.window.name for r in si_p1]
    for r0, r1 in zip(si_p0, si_p1):
        np.testing.assert_array_equal(r0.window.nodes.t, r1.window.nodes.t)
        np.testing.assert_array_equal(r0.window.nodes.alpha, r1.window.nodes.alpha)


def test_sigma_coarse_held_runs_no_overlap_and_admissibility():
    from common.units import RYD_TO_EV
    from gw.mpa.sigma_windows import summarize_tangential_poles, tangential_frequencies
    from gw.ppm_windows import branches_for_omega_grid
    from gw.sigma_box_plan import (
        _group_coarse_runs,
        augment_tangential_pole_summaries,
        crossing_pole_edges,
        plan_sigma_windows,
    )

    # 1. Direct unit check of _group_coarse_runs: nested spans, mixed eta, fixed, non-contiguous
    eta5, eta2 = 5.0 / RYD_TO_EV, 2.0 / RYD_TO_EV
    # Nested spans g0-1 and g0-0 -> widest g0-1 wins, group 0 covered once (zero double-counting!)
    runs, rep = _group_coarse_runs(
        [0, 1], {0: eta5, 1: eta5}, (False, False), lambda r: 10, ["eta5g0-0", "eta5g0-1"], "w")
    assert runs == [[0, 1]] and rep is None
    # Mixed eta under held span g0-1 -> inadmissible -> falls back to singletons at true eta
    runs, _ = _group_coarse_runs(
        [0, 1], {0: eta5, 1: eta2}, (False, False), lambda r: 10, ["eta5g0-1"], "w")
    assert runs == [[0], [1]]
    # Fixed group under held span g0-1 -> inadmissible -> singletons
    runs, _ = _group_coarse_runs(
        [0, 1], {0: eta5, 1: eta5}, (True, False), lambda r: 10, ["eta5g0-1"], "w")
    assert runs == [[0], [1]]
    # Non-contiguous groups [0, 2] under held span g0-2 -> inadmissible -> singletons
    runs, _ = _group_coarse_runs(
        [0, 2], {0: eta5, 2: eta5}, (False, False, False), lambda r: 10, ["eta5g0-2"], "w")
    assert runs == [[0], [2]]

    # 2. End-to-end SC multi-map: Map 0 [0,1] -> Map 1 [0] -> Map 2 [0,1]
    eta_ry = 0.25 / RYD_TO_EV
    enk_ev = np.array([[-90.0, -55.0, -8.0, -4.0, -0.5, 0.5, 5.0, 12.0]])
    occ = enk_ev < 0.0
    enk_ry = enk_ev / RYD_TO_EV
    p2 = (np.geomspace(1.0, 160.0, 80)[None, :] / RYD_TO_EV) ** 2
    cnt = np.array([p2.shape[1]], dtype=np.int64)
    freqs = tangential_frequencies(p2, cnt)
    session = {}

    def _run_sc_map(om_ev, grp_arr, eta_arr):
        om_ry = om_ev / RYD_TO_EV
        br = branches_for_omega_grid(
            om_ry, E_cond=enk_ry, H_val=-enk_ry, cond_mask=~occ, val_mask=occ)
        s = summarize_tangential_poles(
            p2, cnt, br, regularization_width_ry=eta_ry, edge_factor=1.5)
        ex = crossing_pole_edges(
            br, om_ry, eta_ry, edge_factor=1.5, omega_group=grp_arr)
        s = augment_tangential_pole_summaries(s, freqs, ex)
        plan, _ = plan_sigma_windows(
            s, br, om_ry, eta_ry, eps=1e-3, scope=None, print_fn=lambda *_: None,
            fixed_rule_session=session, material_class="insulator",
            omega_eta_ry=eta_arr / RYD_TO_EV, omega_group=grp_arr,
            group_fixed=(False, False))
        _assert_exact_pole_partition(plan, br, freqs, om_ry.size)
        return plan

    om_01 = np.array([-90.0, -55.0, -8.0, -0.5, 0.5, 5.0])
    grp_01 = np.array([0, 1, -1, -1, -1, -1], dtype=np.int64)
    eta_01 = np.array([5.0, 5.0, 0.25, 0.25, 0.25, 0.25])
    om_0 = np.array([-90.0, -8.0, -0.5, 0.5, 5.0])
    grp_0 = np.array([0, -1, -1, -1, -1], dtype=np.int64)
    eta_0 = np.array([5.0, 0.25, 0.25, 0.25, 0.25])

    _run_sc_map(om_01, grp_01, eta_01)           # Map 0: stores g0-1
    _run_sc_map(om_0, grp_0, eta_0)              # Map 1: stores g0-0 alongside g0-1!
    assert any("g0-1" in k for k in session["rules"])
    assert any("g0-0" in k for k in session["rules"])
    plan_2 = _run_sc_map(om_01, grp_01, eta_01)  # Map 2: must cover group 0 EXACTLY ONCE!
    assert any("g0-1" in r.window.name for r in plan_2)
    assert not any("g0-0" in r.window.name for r in plan_2)


def test_sigma_piece_edges_empty_cert_fallback_mpa_batch_and_sc_resume(monkeypatch):
    import copy
    from common.units import RYD_TO_EV
    from gw.mpa.sigma import _augment_mpa_pole_summaries
    from gw.mpa.sigma_windows import (
        summarize_sigma_poles,
        summarize_tangential_poles,
        tangential_frequencies,
    )
    from gw.ppm_windows import branches_for_omega_grid
    from gw.sc_iteration import _held_session
    from gw.sigma_box_plan import (
        augment_tangential_pole_summaries,
        crossing_pole_edges,
        plan_sigma_windows,
    )

    eta_ry = 0.25 / RYD_TO_EV
    enk_ev = np.array([[-80.0, -8.0, -4.0, -0.5, 0.5, 5.0, 12.0]])
    occ = enk_ev < 0.0
    enk_ry = enk_ev / RYD_TO_EV
    om_ev = np.array([-80.0, -8.0, -0.5, 0.5, 5.0])
    om_ry = om_ev / RYD_TO_EV
    grp = np.array([0, -1, -1, -1, -1], dtype=np.int64)
    om_eta = np.array([5.0, 0.25, 0.25, 0.25, 0.25]) / RYD_TO_EV
    br = branches_for_omega_grid(
        om_ry, E_cond=enk_ry, H_val=-enk_ry, cond_mask=~occ, val_mask=occ)
    p2 = (np.geomspace(1.0, 150.0, 60)[None, :] / RYD_TO_EV) ** 2
    cnt = np.array([p2.shape[1]], dtype=np.int64)
    freqs = tangential_frequencies(p2, cnt)
    base = summarize_tangential_poles(
        p2, cnt, br, regularization_width_ry=eta_ry, edge_factor=1.5)
    extra = crossing_pole_edges(br, om_ry, eta_ry, edge_factor=1.5, omega_group=grp)
    aug = augment_tangential_pole_summaries(base, freqs, extra)

    # 1. Empty certificate_pole_summaries=() must not raise IndexError
    plan_ec, _ = plan_sigma_windows(
        aug, br, om_ry, eta_ry, eps=1e-3, scope=None, print_fn=lambda *_: None,
        certificate_pole_summaries=(), omega_eta_ry=om_eta,
        omega_group=grp, group_fixed=(False,))
    _assert_exact_pole_partition(plan_ec, br, freqs, om_ry.size)

    # 2. Unaugmented 7-key summary gracefully falls back to global half edge
    plan_fb, geom_fb = plan_sigma_windows(
        base, br, om_ry, eta_ry, eps=1e-3, scope=None, print_fn=lambda *_: None,
        omega_eta_ry=om_eta, omega_group=grp, group_fixed=(False,))
    assert "piece_pole_edges_ry" not in geom_fb
    _assert_exact_pole_partition(plan_fb, br, freqs, om_ry.size)

    # 3. _augment_mpa_pole_summaries batches all 2*E device reads into ONE jax.device_get call
    Omega = jnp.asarray((np.geomspace(1.0, 150.0, 6) / RYD_TO_EV - 0.05j).reshape(6, 1, 1))
    B = jnp.ones_like(Omega)
    slab = summarize_sigma_poles(
        Omega, B, br, regularization_width_ry=eta_ry, edge_factor=1.5)
    sync_calls = [0]
    real_dg = jax.device_get

    def _count_dg(x):
        sync_calls[0] += 1
        return real_dg(x)

    monkeypatch.setattr(jax, "device_get", _count_dg)
    slab_aug = _augment_mpa_pole_summaries(slab, Omega, B, (extra[0], 30.0 / RYD_TO_EV))
    assert sync_calls[0] == 1
    assert len(slab_aug[0][1]) == len(slab[0][1]) + 4

    # 4. SC _held_session checkpoint round-trip preserves piece_edge_branches & exact nodes
    monkeypatch.undo()
    session = {}
    plan0, _ = plan_sigma_windows(
        aug, br, om_ry, eta_ry, eps=1e-3, scope=None, print_fn=lambda *_: None,
        fixed_rule_session=session, material_class="insulator",
        omega_eta_ry=om_eta, omega_group=grp, group_fixed=(False,))
    assert "ω<E_F val" in session["piece_edge_branches"]
    plan1, geom1 = plan_sigma_windows(
        aug, br, om_ry, eta_ry, eps=1e-3, scope=None, print_fn=lambda *_: None,
        fixed_rule_session=session, material_class="insulator",
        omega_eta_ry=om_eta, omega_group=grp, group_fixed=(False,))
    resumed = _held_session(copy.deepcopy(session))
    assert resumed["piece_edge_branches"] == session["piece_edge_branches"]
    plan_res, geom_res = plan_sigma_windows(
        aug, br, om_ry, eta_ry, eps=1e-3, scope=None, print_fn=lambda *_: None,
        fixed_rule_session=resumed, material_class="insulator",
        omega_eta_ry=om_eta, omega_group=grp, group_fixed=(False,))
    assert geom1["sc_fixed_escaped_windows"] == 0
    assert geom_res["sc_fixed_escaped_windows"] == 0
    assert "resume:" in geom_res["sc_plan_event"]
    for r1, rr in zip(plan1, plan_res):
        assert r1.window.name == rr.window.name
        np.testing.assert_allclose(r1.window.nodes.t, rr.window.nodes.t, rtol=1e-12)


def test_tangential_schedule_nq_local_guard_and_padded_gamma_supercell(monkeypatch):
    from gw.mpa import sigma as mpa_sigma
    from lxkit import memory

    mesh = _mesh()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    assert px * py == 4

    class _DummyCap:
        def __init__(self, nq_full, nmu, avail):
            self.live_stages = ()
            self.entries = []
            self.geometry = dict(nq=nq_full, nspinor=1, nmu=nmu, px=px, py=py)
            self.U_bytes_per_rank = 16 * nq_full * nmu * nmu // (px * py)
            self.baseline_bytes_per_rank = 0
            self._avail = int(avail)

        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, concurrent_with=()):
            agg = int(resident_bytes_per_rank) + int(workspace_bytes_per_rank)
            return dict(
                aggregate_bytes_per_rank=agg,
                available_device_bytes_per_rank=self._avail,
                device_budget_status="PASS" if agg <= self._avail else "OVER",
                resident_bytes_per_rank=int(resident_bytes_per_rank),
                workspace_bytes_per_rank=int(workspace_bytes_per_rank),
            )

        def price(self, row):
            return memory.Price(xla=memory.Term(float(row["aggregate_bytes_per_rank"]), source="test"))

        def reserve(self, stage, *, resident_bytes_per_rank, workspace_bytes_per_rank, concurrent_with=()):
            row = self.preview(
                resident_bytes_per_rank=resident_bytes_per_rank,
                workspace_bytes_per_rank=workspace_bytes_per_rank,
                concurrent_with=concurrent_with,
            )
            row["status"] = row["device_budget_status"]
            return row

    monkeypatch.setattr(memory, "_WARNED", {})

    # 1. nq >= (px * py) guard on layout='local' (Wave 35 S4: all ranks stay busy)
    nmu, kmax = 64, 8192
    for nq_irr, expect_local in ((1, False), (2, False), (4, True)):
        hdr = dict(n_mu_logical=nmu, nspinor=1, n_q_full=nq_irr, n_q_irr=nq_irr,
                   Kmax=kmax, factor_components=1)
        meta = SimpleNamespace(n_rmu=nmu, mu_basis=SimpleNamespace(n_packed=nmu), tangential_capacity=None)
        tot_ax = (mpa_sigma._tangential_resident_bytes(meta, hdr, mesh_xy=mesh, layout="axis", extents=(nmu, nmu))
                  + mpa_sigma._tangential_panel_cost(meta, hdr, nq_irr, kmax, mesh_xy=mesh, layout="axis", extents=(nmu, nmu))["workspace_bytes_per_rank"])
        res_loc, ws_loc = mpa_sigma._tangential_local_price(meta, hdr, mesh_xy=mesh, extents=(nmu, nmu), factors=1)
        tot_fa = (mpa_sigma._tangential_resident_bytes(meta, hdr, mesh_xy=mesh, layout="face", extents=(nmu, nmu))
                  + mpa_sigma._tangential_panel_cost(meta, hdr, nq_irr, kmax, mesh_xy=mesh, layout="face", extents=(nmu, nmu))["workspace_bytes_per_rank"])
        budget = max(res_loc + ws_loc, tot_fa) + 1024
        assert budget < tot_ax
        meta.tangential_capacity = _DummyCap(nq_irr, nmu, budget)
        sched = mpa_sigma._tangential_memory_schedule(
            meta, hdr, mesh_xy=mesh, layout="face",
            extents=(nmu, nmu), factors=1)
        assert sched["factor_layout"] == ("local" if expect_local else "face")

    # 2. Padded Gamma-only scalar supercell (nq=1, nspinor=1, n_rmu=4001, n_packed=4004, extents=None):
    #    must keep b=1 eligible and size c == Kmax (1 chunk), never c == multiple!
    nmu_s, npack_s, kmax_s = 4001, 4004, 4000
    hdr_s = dict(n_mu_logical=nmu_s, nspinor=1, n_q_full=1, n_q_irr=1,
                 Kmax=kmax_s, factor_components=1)
    meta_s = SimpleNamespace(
        n_rmu=nmu_s, mu_basis=SimpleNamespace(n_packed=npack_s),
        tangential_capacity=_DummyCap(1, nmu_s, 32 << 30))
    # Route directly (axis and face both eligible at b=1 with eff_tile > U)
    lay_r, best_r = mpa_sigma.tangential_panel_route(
        meta_s, hdr_s, mesh_xy=mesh, layout="face", budget=32 << 30,
        unit=meta_s.tangential_capacity.U_bytes_per_rank, extents=None, prefer_axis=False)
    assert lay_r == "face" and best_r is not None
    assert best_r[0] == 1 and best_r[2] == 1 and best_r[3] == kmax_s
    # Also verify full _tangential_memory_schedule with linalg='local' declines local (nq=1 < P//2)
    # and sizes column_capacity == Kmax (1 chunk) under a face-fitting, axis-exceeding budget
    res_fa_s = mpa_sigma._tangential_resident_bytes(meta_s, hdr_s, mesh_xy=mesh, layout="face")
    ws_fa_s = mpa_sigma._tangential_panel_cost(meta_s, hdr_s, 1, kmax_s, mesh_xy=mesh, layout="face")["workspace_bytes_per_rank"]
    res_ax_s = mpa_sigma._tangential_resident_bytes(meta_s, hdr_s, mesh_xy=mesh, layout="axis")
    ws_ax_s = mpa_sigma._tangential_panel_cost(meta_s, hdr_s, 1, kmax_s, mesh_xy=mesh, layout="axis")["workspace_bytes_per_rank"]
    budget_s = res_fa_s + ws_fa_s + (16 << 20)
    assert budget_s < res_ax_s + ws_ax_s
    meta_s.tangential_capacity = _DummyCap(1, nmu_s, budget_s)
    from gw.mpa import sigma_tangential as mpa_sigma_tangential
    monkeypatch.setattr(mpa_sigma_tangential, "_tangential_panel_tables", lambda *a, **k: dict(certificates={}))
    monkeypatch.setattr(mpa_sigma_tangential, "_require_local_maps", lambda *a, **k: None)
    sched_s = mpa_sigma._tangential_memory_schedule(
        meta_s, hdr_s, mesh_xy=mesh, layout="face",
        extents=None, allow_row_window=False)
    assert sched_s["factor_layout"] == "face"
    assert sched_s["parent_capacity"] == 1
    assert sched_s["column_capacity"] == kmax_s

