"""Consolidated LORRAX test suite: ``tests/unit/test_unit_ladder_heads.py``.

Covers: test_ladder_response_actions, test_ladder_scalar_head_fit_cpu, test_ladder_tangential_head_cpu, test_ladder_tangential_wiring, test_ladder_trial_scan_cpu, test_resolvent_dense_head_refusal_cpu, test_scalar_head_loewner_rank_cpu, test_scalar_head_ritz_cpu, test_reciprocal_ritz_cpu, test_hessenberg_lstsq_cpu.
"""

# ==========================================================================
# Source: tests/test_ladder_response_actions.py
# ==========================================================================
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _actions():
    def scan(function, carry, _xs, *, length, unroll):
        values = []
        for _ in range(length):
            carry, value = function(carry, None)
            values.append(value)
        return carry, np.stack(values)

    source = Path(__file__).parents[2] / "src/bse/bse_w_exact.py"
    tree = ast.parse(source.read_text())
    names = {"_resolvent_response_actions", "_moment_response_actions"}
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"jnp": np, "jax": SimpleNamespace(lax=SimpleNamespace(
        scan=scan, cond=lambda condition, yes, no, *, operand:
        (yes if condition else no)(operand)))}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return tuple(namespace[name] for name in
                 ("_resolvent_response_actions", "_moment_response_actions"))


def _dense_ladder():
    rng = np.random.default_rng(27)
    density = rng.normal(size=(4, 3)) * 0.15
    v = np.diag([0.6, 0.8, 1.1])
    ring = density @ v @ density.T
    direct = rng.normal(size=(4, 4)) * 0.015
    direct = direct @ direct.T
    coupling = 0.01 * np.ones((4, 4))
    a = np.diag([1.5, 1.9, 2.3, 2.8]) + ring - direct
    b = ring - coupling
    h = np.block([[a, b], [-b, -a]])
    assert np.linalg.eigvalsh(np.diag([1.] * 4 + [-1.] * 4) @ h).min() > 0
    # A complex transition-basis change preserves every response, but catches
    # an accidental adjoint in the complex-frequency derivative contraction.
    u = np.diag(np.exp(1j * np.array([0.1, 0.7, -0.3, 1.2])))
    transform = np.kron(np.eye(2), u)
    h = transform @ h @ transform.conj().T
    seed = transform @ np.vstack([density @ v, -density @ v])
    vertex = v @ density.T @ u.conj().T
    readout = np.hstack([vertex, vertex])
    return h, seed, readout, vertex


def test_exact_slope_zero_limit_evenness_and_ladder_moments():
    slope_actions, moment_actions = _actions()
    h, seed, readout, vertex = _dense_ladder()

    def pack(value):
        return value.reshape(2, 4, -1).transpose(0, 2, 1)

    def flat(value):
        return value.transpose(0, 2, 1).reshape(8, -1)

    def solve(rhs, z, *, reflected=False):
        answer = np.linalg.solve(z * np.eye(8) - h, flat(rhs))
        return pack(answer), 0., 1

    rhs = pack(seed)
    fields = moment_actions(lambda x: pack(h @ flat(x)), rhs)
    for order in range(4):
        actual = vertex @ fields[f"M{order}"].T
        expected = readout @ np.linalg.matrix_power(h, order) @ seed / 2
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=2e-14)
        if order in (0, 2):
            np.testing.assert_allclose(actual, 0, atol=2e-15)

    for z in (0j, 0.2j, 0.3 + 0.7j):
        r = np.linalg.inv(z * np.eye(8) - h)
        value, _, _ = solve(rhs, z)
        slope, reflected, residual, iterations = slope_actions(solve, rhs, z, value)
        actual = vertex @ (slope[0] + slope[1]).T
        expected = (readout @ r @ r @ r @ seed if z == 0
                    else -readout @ r @ r @ seed / (2 * z))
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=2e-14)
        np.testing.assert_allclose(vertex @ (reflected[0] + reflected[1]).T,
                                   readout @ r @ seed, atol=2e-15, rtol=2e-14)
        # Independent central difference in s, including s=0, checks the sign
        # and the factor 2z without differentiating the action expression.
        def at_s(s):
            return readout @ np.linalg.solve(np.sqrt(complex(s)) * np.eye(8) - h, seed)
        step = 1e-4
        finite_difference = (at_s(z*z + step) - at_s(z*z - step)) / (2 * step)
        np.testing.assert_allclose(actual, finite_difference, atol=2e-11, rtol=2e-8)
        assert residual == 0. and iterations == 1


def test_odd_response_is_exposed_instead_of_projected_away():
    slope_actions, moment_actions = _actions()
    h, seed, readout, vertex = _dense_ladder()
    # A deliberately wrong anti-resonant source must remain visible to the
    # bank's evenness/odd-moment gates, rather than being Hermitized here.
    seed[4:] *= -1
    rhs = seed.reshape(2, 4, -1).transpose(0, 2, 1)
    def flat(x):
        return x.transpose(0, 2, 1).reshape(8, -1)
    def pack(x):
        return x.reshape(2, 4, -1).transpose(0, 2, 1)
    def solve(b, z, *, reflected=False):
        return pack(np.linalg.solve(z * np.eye(8) - h, flat(b))), 0., 1
    fields = moment_actions(lambda x: pack(h @ flat(x)), rhs)
    assert np.linalg.norm(vertex @ fields["M0"].T) > 1e-3
    z = 0.3 + 0.7j
    value = solve(rhs, z)[0]
    _, reflected, _, _ = slope_actions(solve, rhs, z, value)
    assert np.linalg.norm(vertex @ (reflected.sum(axis=0) - value.sum(axis=0)).T) > 1e-3


def test_compiled_shared_gmres_actions_against_dense_reference():
    import __future__
    import pytest
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    jax.config.update("jax_enable_x64", True)
    root = Path(__file__).parents[2]
    from distrib_la import lstsq_hessenberg_local
    namespace = {"jax": jax, "jnp": jnp, "_BLOCK_GMRES_CACHE": {},
                 "lstsq_hessenberg_local": lstsq_hessenberg_local}
    selections = {
        "src/bse/bse_gmres.py": {"_apply_shifted_matvec", "_gmres_solve_core"},
        "src/bse/bse_w_exact.py": {"_resolvent_response_actions", "_moment_response_actions",
                                   "_get_block_gmres_solver", "_get_block_moment_actions",
                                   "_bind_tol"},
    }
    for relative, names in selections.items():
        tree = ast.parse((root / relative).read_text())
        nodes = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec",
                     flags=__future__.annotations.compiler_flag), namespace)

    h, seed, readout, vertex = _dense_ladder()
    seed = np.pad(seed, ((0, 0), (0, 1)))  # a real zero-RHS padding column
    rhs = seed.reshape(2, 4, -1).transpose(0, 2, 1)
    device = jax.devices("cpu")[0]
    mesh = Mesh(np.array([device]), ("unit",))
    sh = SimpleNamespace(X=NamedSharding(mesh, PartitionSpec()))
    def matvec(value, operator):
        return (operator @ value.reshape(8, -1)).reshape(value.shape)
    with jax.default_device(device):
        operand = (jnp.asarray(h),)
        rhs = jnp.asarray(rhs)
        diagonal = jnp.asarray(np.diag(h).reshape(2, 1, 4))
        solver = namespace["_get_block_gmres_solver"](
            matvec, sh, 12, 1e-12, rhs.dtype, with_slope=True)
        plain = namespace["_get_block_gmres_solver"](
            matvec, sh, 12, 1e-12, rhs.dtype)
        for z in (0j, 0.2j, 0.3 + 0.7j):
            value, residuals, iterations, fields = solver(
                rhs, diagonal, jnp.asarray(z), operand)
            old_value = plain(rhs, diagonal, jnp.asarray(z), operand)[0]
            np.testing.assert_allclose(value, old_value, atol=2e-14, rtol=2e-13)
            r = np.linalg.inv(z * np.eye(8) - h)
            expected_slope = (readout @ r @ r @ r @ seed if z == 0
                              else -readout @ r @ r @ seed / (2*z))
            np.testing.assert_allclose(vertex @ np.asarray(fields["dWc_ds"]).T,
                                       expected_slope, atol=2e-12, rtol=2e-11)
            np.testing.assert_allclose(vertex @ np.asarray(fields["Wc_minus_z"]).T,
                                       readout @ r @ seed, atol=2e-12, rtol=2e-11)
            assert np.max(residuals) < 1e-10 and np.max(iterations) < 12
            np.testing.assert_array_equal(np.asarray(fields["dWc_ds"])[-1], 0)
        moments = namespace["_get_block_moment_actions"](matvec, sh, rhs.dtype)
        for name, action in moments(rhs, operand).items():
            order = int(name[1])
            np.testing.assert_allclose(vertex @ np.asarray(action).T,
                readout @ np.linalg.matrix_power(h, order) @ seed / 2,
                atol=2e-14, rtol=2e-13)


def test_streamed_facade_releases_all_moments_after_first_sample():
    import __future__
    import builtins
    import weakref

    def imports(name, *args, **kwargs):
        if name == "runtime.padding":
            return SimpleNamespace(padded_axis=lambda n, *a, **k: SimpleNamespace(carrier=n))
        return builtins.__import__(name, *args, **kwargs)

    input_rows = []

    def accumulate(old, tile, start, count, size, _mesh):
        if old is None:
            old = np.zeros((size, size), complex)
            input_rows.append(weakref.ref(old))
        old[:, start:start+count] = tile[:, :count]
        return old

    def zero_padding(value, logical):
        assert np.all(value[..., logical:, :] == 0) and np.all(value[..., :, logical:] == 0)

    source = Path(__file__).parents[2] / "src/bse/w_ladder.py"
    nodes = [node for node in ast.parse(source.read_text()).body
             if isinstance(node, ast.FunctionDef)
             and node.name in {"compute_wc_qwedge", "_identity_probe_blocks"}]
    sym = SimpleNamespace(q_irr_kgrid_int=np.zeros((2, 3), int),
                          irr_idx_q=np.arange(2), sym_idx_q=np.zeros(2, int),
                          q_irr_full_idx=np.arange(2))
    load_policies = []
    def load(*_args, **kwargs):
        load_policies.append(kwargs)
        return {"V_q0": np.zeros((8, 8)), "n_rmu": 7, "W_q": np.ones((8, 8, 2, 1, 1))}

    namespace = {"__builtins__": dict(vars(builtins), __import__=imports), "np": np, "jnp": np,
        "jax": SimpleNamespace(lax=SimpleNamespace(with_sharding_constraint=lambda a, _s: a)),
        "P": lambda *args: args, "NamedSharding": lambda _mesh, spec: spec,
        "WLadderWedge": SimpleNamespace,
        "load_bse_data_from_restart_sharded": load,
        "_psi_at_rest_2d": lambda data, _mesh: data, "_symmetry_tables": lambda _path: sym,
        "_accumulate_columns": accumulate, "gather_to_host": lambda a: a,
        "_assert_pad_block_is_zero": zero_padding}
    # The rung's series gate runs before the restart read; progress is a log.
    rung_checks = []
    namespace["require_rpa_rung"] = rung_checks.append
    namespace["_resolvent_progress"] = lambda *_a, **_k: SimpleNamespace(
        update=lambda *_a, **_k: None)
    moment_visits = []
    consumed = []

    def prepare_owned(data, include_w, _mesh, *, consume_W_q=False):
        assert include_w and consume_W_q and data['W_q'] is not None
        consumed.append(data)
        data['W_R'],data['W_q']=data['W_q'],None
        return data

    namespace['ensure_W_R'] = prepare_owned

    def fake_dyson_close(t, _v, *, dT_ds=None, v_dT_ds=None, room_bytes=None):
        del room_bytes
        if dT_ds is not None:
            return t, dT_ds
        if v_dT_ds is not None:
            return t, v_dT_ds
        return t

    namespace["dyson_close_tile"] = fake_dyson_close

    def sweep(_data, _mesh, qrows, zrows, **kwargs):
        assert kwargs["route"] == "lift"  # Woodbury ring-lift is now default across all meshes & slopes.
        assert _data is consumed[-1] and _data['W_q'] is None and _data['W_R'] is not None
        if kwargs.get("build_hook") is not None:
            for iq, q in enumerate(qrows):
                kwargs["build_hook"](iq, q, {"V_q0": np.zeros((8, 8))})
        for iz, z in enumerate(zrows):
            for iq, q in enumerate(qrows):
                for start, count, probes in kwargs["probe_blocks_for_q"](iq, q):
                    body = np.zeros((8, 8), complex)
                    body[:7, :7] = (iq + 1) * (iz + 1)
                    value = body @ probes.T
                    fields = {"dWc_ds": 2*value, "Wc_minus_z": value}
                    if iz == 0:
                        fields.update({f"M{j}": (j+1)*value for j in range(4)})
                        moment_visits.append((iq, start))
                    kwargs["on_result"](iq, q, iz, z, start, count, value,
                        np.zeros(len(probes)), np.ones(len(probes), int), fields)
            if kwargs["on_z_done"] is not None:
                kwargs["on_z_done"](iz, z)

    namespace["sweep_q_wedge"] = sweep
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    prior_moments = []
    seen = []

    def consume(iz, _z, value, _res, _iters, fields):
        assert all(reference() is None for reference in input_rows)
        if iz == 0:
            prior_moments.extend(weakref.ref(fields[f"M{j}"]) for j in range(4))
        else:
            assert all(reference() is None for reference in prior_moments)
            assert not any(name.startswith("M") for name in fields)
        seen.append(value.copy())

    kwargs = dict(input_file="unused", gmres_tol=1e-6, gmres_max_iter=300,
                  probe_chunk=2, with_slope=True, with_moments=True)
    mesh = SimpleNamespace(devices=np.empty((2, 2)))
    result = namespace["compute_wc_qwedge"]("unused", [0j, 1j, 2j], mesh,
                                           on_z=consume, **kwargs)
    assert result.wc is None and result.response_fields is None
    assert len(moment_visits) == 2*4
    materialized = namespace["compute_wc_qwedge"]("unused", [0j, 1j, 2j], mesh, **kwargs)
    assert len(consumed)==2 and consumed[0] is not consumed[1]
    assert len(load_policies) == 2
    assert rung_checks == ["unused", "unused"]
    assert all(policy["inject_head"] is False and policy["inject_w_head"] is True
               and policy["q0_head"] == "diagonal" and policy["native_grid_only"] is True
               and policy["need_W"] is True
               for policy in load_policies)
    np.testing.assert_array_equal(materialized.wc, np.stack(seen))
    for name in ("M0", "M1", "M2", "M3"):
        assert materialized.response_fields[name].shape == (2, 8, 8)


# ==========================================================================
# Source: tests/test_ladder_scalar_head_fit_cpu.py
# ==========================================================================
import numpy as np
import pytest


def _recipe():
    points=[.3+.15j,.8+.15j,1.5+.15j,.55+.15j,.4j]
    return dict(eta_ev=.25,bank_rule_tolerance=1e-8,direction_cutoff=1e-3,
        accuracy='production',fit_ids=[0,1,2],held_ids=[3,4],
        z_ry=points,distinct_id=list(range(len(points))))


def _oracle():
    omega=np.array([.07,.23,.9,2.7]);residue=np.array([.03,.17,.8,.3])
    seen=[]
    def evaluate(z):
        seen.extend(map(complex,z))
        s=z[:,None]**2
        return dict(z=z,Wc=np.sum(2*omega*residue/(s-omega**2),axis=1),
            dWc_ds=-np.sum(2*omega*residue/(s-omega**2)**2,axis=1),
            vc0=12.,M1=np.sum(omega*residue),M3=np.sum(omega**3*residue))
    return evaluate,seen,omega,residue


def test_ladder_head_fit_has_physical_measure_and_independent_certificates():
    import jax
    from gw.ladder_head_fit import fit_ladder_head_actions,HEAD_FIT_POLICY
    jax.config.update('jax_enable_x64',True)
    evaluate,seen,omega,residue=_oracle()
    result,state=fit_ladder_head_actions(evaluate,_recipe(),[0j,.4+.2j,1j,2+.2j],gap=.12)
    assert len(seen)==len(set(seen))
    assert result['provenance']['head_fit_policy']==HEAD_FIT_POLICY
    assert not set(result['provenance']['fit_z']) & set(result['provenance']['held_z'])
    assert result['diagnostics']['certificate']['static_relative']<=1e-10
    assert result['diagnostics']['certificate']['inverse_m1_relative']<=1e-8
    assert result['provenance']['moment_convergence']<=1e-8
    assert result['completion'] is True
    points=np.linspace(.005,3.4,71)+.013j
    expected=evaluate(points)['Wc']
    o,b=result['Omega_p'],result['B_p']
    actual=np.sum(2*o*b/(points[:,None]**2-o**2),axis=1)
    np.testing.assert_allclose(actual,expected,rtol=2e-8,atol=2e-8)
    np.testing.assert_allclose(np.sum(b/o**2),np.sum(residue/omega**2),rtol=1e-8)
    assert state['cache'][0j]['Wc'].real<0


def test_ladder_head_fit_refuses_operator_drift_across_observation_batches():
    import jax
    from gw.ladder_head_fit import fit_ladder_head_actions
    jax.config.update('jax_enable_x64',True)
    evaluate,*_= _oracle()
    calls=[]
    def changed(z):
        row=evaluate(z)
        if calls:
            row['M1']*=1.01
        calls.append(len(z))
        return row
    with pytest.raises(ValueError,match='GATE ladder_head_operator: changed M1'):
        fit_ladder_head_actions(changed,_recipe(),[0j,.4+.2j,1j,2+.2j],gap=.12)


def test_head_held_role_survives_coincident_legacy_fit_and_gap_midpoint():
    import jax
    from common.units import RYD_TO_EV
    from gw.ladder_head_fit import fit_ladder_head_actions
    jax.config.update('jax_enable_x64',True)
    recipe=_recipe()
    coincident=.4+.2j
    midpoint=.5*complex(.12,recipe['eta_ev']/RYD_TO_EV)
    recipe['z_ry'][3:]=[coincident,midpoint]
    evaluate,*_=_oracle()
    model,_=fit_ladder_head_actions(evaluate,recipe,[0j,coincident,1j,2+.2j],gap=.12)
    assert coincident not in model['provenance']['fit_z']
    assert coincident in model['provenance']['held_z']
    assert midpoint not in model['provenance']['fit_z']
    assert midpoint in model['provenance']['held_z']


def test_exact_multimode_head_refines_failed_held_sites_and_honors_site_cap(monkeypatch):
    import jax
    from gw.ladder_head_fit import fit_ladder_head_actions
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    jax.config.update('jax_enable_x64',True)
    omega=np.geomspace(.025,2.7,40);residue=np.full_like(omega,.001)
    def evaluate(z):
        s=z[:,None]**2;weight=2*omega*residue
        return dict(z=z,Wc=np.sum(weight/(s-omega**2),axis=1),
            dWc_ds=-np.sum(weight/(s-omega**2)**2,axis=1),vc0=5.,
            M1=np.sum(omega*residue),M3=np.sum(omega**3*residue))
    model,_=fit_ladder_head_actions(evaluate,_recipe(),[0j,.4+.2j,1j,2+.2j],gap=.12)
    assert model['provenance']['promotions']
    assert not set(model['provenance']['fit_z']) & set(model['provenance']['held_z'])
    z=np.linspace(.005,.5,41)+.018j
    o,b=model['Omega_p'],model['B_p']
    actual=np.sum(2*o*b/(z[:,None]**2-o**2),axis=1)
    np.testing.assert_allclose(actual,evaluate(z)['Wc'],rtol=2e-3,atol=2e-6)
    # A smaller inherited site budget must refuse, rather than publishing
    # the first unresolved positive model or fitting its held data silently.
    monkeypatch.setitem(shared_real_pole_v1_r3b,'production',
        dict(shared_real_pole_v1_r3b['production'],sample_cap=2))
    with pytest.raises(ValueError,match='GATE ladder_head_refinement_cap'):
        fit_ladder_head_actions(evaluate,_recipe(),[0j,.4+.2j,1j,2+.2j],gap=.12)


def test_certified_head_wiring_preserves_current_body_identity_without_mpa_refit(monkeypatch):
    import dataclasses
    from types import SimpleNamespace as NS
    from gw.qsgw_head import IterationHeadSamples
    from gw.head_correction import HeadSample,HeadResponseKind
    from gw.gw_config import HeadCorrection
    from gw.ladder_head_fit import HEAD_FIT_POLICY
    from gw.tangential_head import build_tangential_head
    import gw.head_fit as head_fit
    def forbidden(*args,**kwargs):
        raise AssertionError('a certified shared head must not be residue-refitted')
    monkeypatch.setattr(head_fit,'fit_head_samples',forbidden)
    identity=dict(wavefunctions='WFN',screening_diagrams='w_bse',ladder_static_w_sha256='rungA')
    model=dict(Omega_p=np.array([.2+0j]),B_p=np.array([.1+0j]),completion=True,
        provenance=dict(head_fit_policy=HEAD_FIT_POLICY,head_identity=dict(
            head_fit_policy=HEAD_FIT_POLICY,ladder_static_w_sha256='rungA')))
    sample=HeadSample(2+0j,1+0j,'physical',0j,response_kind=HeadResponseKind.MICRO_REDUCIBLE)
    response=IterationHeadSamples((0j,),(sample,),np.empty((0,0)),np.empty((0,0)),0.,model)
    wfns=NS(enk=np.arange(6.).reshape(2,3),occ=np.ones((2,3)),slices=NS(sigma=slice(1,3)))
    cfg=NS(head=NS(uses_bgw_metal_q0shift=False,correction=HeadCorrection.FULL),
           screening=NS(diagrams='w_bse'))
    meta=NS(tangential_recipe=dict(census=dict(mu_ry=.1)))
    kwargs=dict(mesh_xy=None,wfn=None,response=response,head_resolver=None,plan=None,
                material_class='insulator',occupation_state=None)
    head,current=build_tangential_head(dict(identity=identity,digest='body'),None,None,wfns,meta,cfg,**kwargs)
    np.testing.assert_array_equal(head['Omega_p'],model['Omega_p'])
    assert head['provenance']['head_identity']['wavefunctions']=='WFN'
    np.testing.assert_array_equal(current.sigma_energies_ry,wfns.enk[:,1:])
    stale=dict(model,provenance=dict(model['provenance'],head_identity=dict(
        model['provenance']['head_identity'],ladder_static_w_sha256='other')))
    kwargs['response']=dataclasses.replace(response,scalar_model=stale)
    with pytest.raises(ValueError,match='GATE tangential_head_identity'):
        build_tangential_head(dict(identity=identity,digest='body'),None,None,wfns,meta,cfg,**kwargs)


def test_captured_actions_select_inverse_reference_without_ill_conditioned_grid_fit():
    """Measured contribution selection meets all budgets on real captured actions."""
    import json
    from pathlib import Path
    import jax
    from gw.ladder_head_fit import _inverse_reference_site
    from gw.qsgw_head import head_quadrature_rule
    from gw.tangential_head_scalar import scalar_head_ritz,scalar_head_certificate
    jax.config.update('jax_enable_x64',True)
    def decode(v):
        if isinstance(v,dict):
            return complex(v['real'],v['imag']) if set(v)=={'real','imag'} else {k:decode(x) for k,x in v.items()}
        return [decode(x) for x in v] if isinstance(v,list) else v
    raw=decode(json.loads((Path(__file__).parents[1]/'data/ladder_head_conditioning_actions.json').read_text()))
    obs=raw['observations'];z=np.asarray(obs['z']);values=np.asarray(obs['Wc']);slopes=np.asarray(obs['dWc_ds'])
    quadrature=set(map(complex,np.r_[*[1j*head_quadrature_rule(n)[0] for n in (24,48,96)]]))
    fit={complex(p) for p in z[:raw['fit_prefix']] if complex(p) not in quadrature}
    held=set(map(complex,z))-fit
    xi,weights=head_quadrature_rule(raw['reference_order']);points=tuple(map(complex,1j*xi))
    promoted=[]
    for _ in range(6):
        ids=np.array([i for i,p in enumerate(z) if complex(p) in fit])
        model=scalar_head_ritz(z[ids],values[ids],slopes[ids],moment_m1=obs['M1'],moment_m3=obs['M3'],gram_keep=1e-12)
        certificate=scalar_head_certificate(model,obs,eta_ry=raw['eta_ry'],static_value=raw['static_value'],inverse_m1=raw['inverse_m1'])
        errors=np.maximum(certificate['sample_value_relative'],certificate['sample_slope_relative'])
        if certificate['inverse_m1_relative']<=1e-8 and np.max(errors)<=1e-3:
            break
        if certificate['inverse_m1_relative']>1e-8:
            point,contribution=_inverse_reference_site(obs,certificate,(points,xi,weights),held,agree=np.asarray)
            assert point in points and contribution>0
        else:
            # An independently failing held slope still cannot be published.
            # This component check uses other captured held observations;
            # the full-controller oracle above checks newly solved guards.
            i=max((i for i,p in enumerate(z) if complex(p) in held),key=lambda i:errors[i])
            assert errors[i]>1e-3
            point=complex(z[i])
        assert point in held
        # The selected observation was never fitted before this failed
        # inverse certificate. No pole/residue constraint is applied.
        held.remove(point);fit.add(point);promoted.append(point)
    else:
        raise AssertionError('captured inverse reference did not converge')
    assert promoted and held
    assert max(certificate['sample_value_relative'])<=1e-3
    assert max(certificate['sample_slope_relative'])<=1e-3
    assert certificate['static_relative']<=1e-10
    assert certificate['inverse_m1_relative']<=1e-8
    assert all(max(v)<=1e-8 for row in certificate['high_frequency'].values() for v in row.values())
    assert len(fit)<raw['fit_prefix']//2  # Observed but redundant reference grid was not stuffed into FIT.


# ==========================================================================
# Source: tests/test_ladder_tangential_head_cpu.py
# ==========================================================================
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from bse.head_resolvent import HeadOperator, head_prefactor, solve_head_tensor
from bse.bse_ring_comm import make_bse_shardings

jax.config.update("jax_enable_x64", True)


def _system(ladder=True, ring=True):
    rng = np.random.default_rng(142)
    delta = np.array([[.6, .4], [1.1, .9]]).reshape(-1)
    d = .15 * rng.normal(size=(4, 3))
    rho = .15 * rng.normal(size=(4, 2))
    v = rho @ np.diag([2., .7]) @ rho.T if ring else np.zeros((4, 4))
    r = rng.normal(size=(4, 4))
    direct = .012 * r @ r.T if ladder else np.zeros((4, 4))
    a, b = np.diag(delta) + v - direct, v - .5 * direct
    h = np.block([[a, b], [-b, -a]])
    return delta, d, h


def _xi(h, d, z, pref):
    seed = np.concatenate([d, -d])
    x = np.linalg.solve(z * np.eye(len(h)) - h, seed)
    return pref * d.T @ (x[:len(d)] + x[len(d):])


def test_head_engine_matches_dense_free_rpa_and_ladder():
    """The [d;-d] seed, X+Y readout and spin/volume prefactor match dense inverses."""
    from common.chi_from_dipole import compute_S_omega_cv
    mesh = Mesh(np.array(jax.devices('cpu')[:1]).reshape(1, 1), ('x', 'y'))
    sh = make_bse_shardings(mesh)
    z = np.array([0j, .4j, .3 + .6j, -.3 - .6j])
    pref = head_prefactor(60., 1, 1, 2)
    for ladder, ring in ((False, False), (False, True), (True, True)):
        delta, d, h = _system(ladder, ring)

        @jax.jit
        def matvec(x):
            rows = x.transpose(1, 0, 2, 3, 4).reshape(x.shape[1], 8)
            return (rows @ jnp.asarray(h.T)).reshape(x.shape[1], 2, 2, 2, 1).transpose(1, 0, 2, 3, 4)

        op = HeadOperator(matvec, jnp.asarray(np.diag(h).reshape(2, 1, 2, 2, 1)),
                          sh, lambda data: (), ('dense-head', ladder, ring))
        result = solve_head_tensor(op, {}, d.T.reshape(3, 2, 2, 1), z,
                                   pref=pref, max_iter=8, tol=1e-12)
        expected = np.stack([_xi(h, d, point, pref) for point in z])
        np.testing.assert_allclose(result.xi, expected, rtol=2e-11, atol=1e-13)
        assert np.max(result.resids) < 1e-11
        np.testing.assert_allclose(result.xi[3], result.xi[2].T, rtol=2e-11, atol=1e-13)
        if not ring:
            velocity = (d * delta[:, None]).T.reshape(3, 1, 2, 2)
            independent = compute_S_omega_cv(jnp.asarray(velocity),
                jnp.asarray(delta.reshape(1, 2, 2)), 60., 1, 1, 2, jnp.asarray(z))
            np.testing.assert_allclose(result.xi, independent, rtol=2e-11, atol=1e-13)


def _dense_macro_w(h, d, z, pref, q, v):
    """Restore the omitted macroscopic channel by a full matrix inverse, not scalar Dyson."""
    f = np.sqrt(pref) * (q @ d.T)
    seed = np.concatenate([f, -f], axis=1)
    readout = np.concatenate([f, f], axis=1)
    full = h[None] + v[:, None, None] * seed[:, :, None] * readout[:, None, :]
    x = np.linalg.solve(z * np.eye(len(h))[None] - full, seed[:, :, None])[..., 0]
    response = np.einsum('qi,qi->q', readout, x)
    return v + v * v * response


def test_micro_head_restores_macro_v_once_in_bulk_and_slab(monkeypatch):
    """An anisotropic cell average equals dense restoration; a second fold differs."""
    from gw import head_correction as adapter
    from gw.qsgw_head import head_samples_from_s
    from vcoul import CoulombGeometry, get_kernel
    from vcoul.minibz import _sample_q0_minibz_qpoints, slab_minibz_photon_cubature
    original = adapter.compute_q0_averages_screened

    def small_draw(wfn, meta, tensors, **kwargs):
        return original(wfn, meta, tensors, nsamples=256, qmc_reps=1, **kwargs)

    monkeypatch.setattr(adapter, 'compute_q0_averages_screened', small_draw)
    _, d, h = _system()
    z = np.array([0j, .4j, .3 + .6j])
    pref = head_prefactor(60., 1, 1, 2)
    xi = np.stack([_xi(h, d, point, pref) for point in z])
    assert np.linalg.eigvalsh(xi[0]).max() < 0
    config = SimpleNamespace(head=SimpleNamespace(vhead=None, whead_0freq=None,
        whead_imfreq=None, head_minibz_average=False))
    for dim, bvec, grid in ((3, [[.5, .07, .03], [0, .8, .04], [0, 0, .6]], (4, 3, 5)),
                            (2, [[.5, .07, 0], [0, .8, 0], [0, 0, .2]], (6, 6, 1))):
        geometry = CoulombGeometry(np.asarray(bvec), 60.)
        wfn = SimpleNamespace(blat=1., bvec=geometry.bvec, cell_volume=60.)
        meta = SimpleNamespace(sys_dim=dim, nkx=grid[0], nky=grid[1], nkz=grid[2])
        rows = head_samples_from_s(xi, z, wfn=wfn, meta=meta, config=config,
                                   response_kind='micro_reducible', source_prefix='dense_ladder')
        if dim == 3:
            q = np.asarray(_sample_q0_minibz_qpoints(geometry, grid, nsamples=256,
                           method='sobol', qmc_reps=1, analytic_sphere=False, is_2d=False)[0])
            v = 8 * np.pi / np.sum(q*q, axis=1)
            weight = np.ones(len(q))
        else:
            chunk = slab_minibz_photon_cubature(get_kernel(2), geometry, grid).chunks[-1]
            n = int(chunk.physical_count)
            q, v = np.asarray(chunk.q_cart[:n]), np.asarray(chunk.D_raw[:n, 0, 0])
            weight = np.asarray(chunk.sample_weight[:n])
        for point, tensor, sample in zip(z, xi, rows):
            dense = _dense_macro_w(h, d, point, pref, q, v)
            expected = np.sum(weight*dense)/np.sum(weight)
            np.testing.assert_allclose(sample.wcoul0, expected, rtol=2e-11, atol=1e-10)
            assert sample.response_kind.value == 'micro_reducible'
            assert sample.source.startswith('dense_ladder')
            # Reapplying macro-v to an already macro-reducible response is observably wrong.
            scalar = np.einsum('qi,ij,qj->q', q, tensor, q)
            twice = v/(1-v*scalar/(1-v*scalar))
            assert abs(np.sum(weight*twice)/np.sum(weight) - expected) > 1e-4
        assert (rows[0].wcoul0 - rows[0].vc0).real < 0


def test_scalar_head_fit_preserves_static_moment_and_sigma_slope():
    """A known two-pole head checks held-out frequencies and the actual Sigma consumer."""
    from gw.head_correction import HeadSample, compute_complex_pole_head_sigma_diag
    from gw.head_fit import fit_head_samples
    from gw.qsgw_head import head_moment_m1, head_quadrature_rule
    poles, residues = np.array([.7, 1.8]), np.array([.08, .15])
    exact = lambda z: np.sum(2*poles*residues/(z*z-poles*poles))
    z = np.array([0j, .2+.25j, .8+.5j, 2.+.7j])
    xi, _ = head_quadrature_rule()
    all_z = np.r_[z, 1j*xi]
    samples = tuple(HeadSample(vc0=4., wcoul0=4.+exact(point), source='dense',
        omega=point) for point in all_z)
    expected_m1 = np.sum(residues/poles**2)
    moment = head_moment_m1(samples, all_z, metal=False)
    np.testing.assert_allclose(moment, expected_m1, rtol=1e-8)
    head = fit_head_samples(samples[:len(z)], z, 2, model='bse_resolvent_micro_loewner',
                            solve='loewner', moment_m1=moment)
    p, b = head['Omega_p'], head['B_p']
    for point in (0j, .12j, .45+.4j, 1.3+.6j):
        np.testing.assert_allclose(np.sum(2*p*b/(point*point-p*p)), exact(point), rtol=2e-8, atol=1e-10)
    np.testing.assert_allclose(np.sum(b/p**2), expected_m1, rtol=1e-8)
    # The independent high-frequency coefficient is not M1.
    np.testing.assert_allclose(np.sum(2*p*b), np.sum(2*poles*residues), rtol=2e-8)
    energy, occ, step = np.array([[-.1, .2]]), np.array([[1., 0.]]), 1e-4
    grid = np.r_[energy[0, 0] + np.array([-step, 0, step]),
                 energy[0, 1] + np.array([-step, 0, step])]
    sigma = compute_complex_pole_head_sigma_diag(omega_grid_ry=grid, enk_ry=energy,
        efermi_ry=0., occupations=occ, poles_ry=p, residues_ry=b, cell_volume=60., nk_tot=5)
    on_shell = np.array([sigma[1, 0, 0], sigma[4, 0, 1]])
    slope = np.array([(sigma[2, 0, 0]-sigma[0, 0, 0]),
                      (sigma[5, 0, 1]-sigma[3, 0, 1])])/(2*step)
    np.testing.assert_allclose(on_shell, (.5-occ[0])*exact(0j)/(60*5), rtol=2e-8)
    np.testing.assert_allclose(slope, -expected_m1/(60*5), rtol=1e-7)


# ==========================================================================
# Source: tests/test_ladder_tangential_wiring.py
# ==========================================================================
import __future__
import ast
import builtins
from contextlib import nullcontext
import enum
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import time

import numpy as np
import pytest


ROOT = Path(__file__).parents[2]


def _definitions(relative, names, namespace):
    nodes = [node for node in ast.parse((ROOT / relative).read_text()).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
             or isinstance(node, (ast.Assign, ast.AnnAssign))
             and any(isinstance(target, ast.Name) and target.id in names
                     for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def _imports(modules):
    def load(name, *args, **kwargs):
        return modules[name] if name in modules else builtins.__import__(name, *args, **kwargs)
    return dict(vars(builtins), __import__=load)


def _enums():
    return _definitions("src/gw/gw_config.py", {"ComputeMode", "ScreeningDiagrams",
        "QPSolver", "HeadCorrection"}, {"enum": enum})


def test_parent_admission_uses_actual_tangential_mode_and_preserves_refusals():
    ns = _enums()
    _definitions("src/file_io/restart_bundle.py", {"require_parent_screening_consumer"}, ns)
    _definitions("src/gw/gw_config.py", {"_W_BSE_REFUSALS", "_W_RPA_RESOLVENT_REFUSALS",
        "_RESOLVENT_REFUSAL_TABLES", "coerce_screening_diagrams",
        "refuse_unsupported_screening_diagrams"}, ns)
    modes, diagrams = ns["ComputeMode"], ns["ScreeningDiagrams"]

    def config(mode, diagram, *, self_consistent=False, head_correction="off",
               sc_head_update="off"):
        hc = (ns["HeadCorrection"].FULL if head_correction == "full"
              else ns["HeadCorrection"].OFF)
        return NS(compute_mode=mode, screening=NS(diagrams=diagram),
                  sigma=NS(w_model="tangential" if mode is modes.TANGENTIAL else "cd"),
                  qp_solver=ns["QPSolver"].SELF_CONSISTENT if self_consistent
                  else ns["QPSolver"].ONE_SHOT_DFT,
                  head=NS(mc_average_placement="off", correction=hc),
                  sc=NS(head_update=sc_head_update))

    gate = ns["require_parent_screening_consumer"]
    for mode in (modes.COHSEX, modes.GN_PPM, modes.TANGENTIAL):
        gate(config(mode, diagrams.W_BSE))
    for mode, diagram in ((modes.CD, diagrams.W_BSE),
                          (modes.TANGENTIAL, diagrams.W_RPA_RESOLVENT)):
        with pytest.raises(ValueError, match="parent_screening_diagrams"):
            gate(config(mode, diagram))
    # Self-consistent W_BSE is admitted on tangential/cohsex/gn_ppm with head off
    # or an active QP velocity update, while head_correction=full with sc_head_update=off
    # and contour deformation refuse explicitly.
    for mode in (modes.COHSEX, modes.GN_PPM, modes.TANGENTIAL):
        ns["refuse_unsupported_screening_diagrams"](
            config(mode, diagrams.W_BSE, self_consistent=True, head_correction="off"))
        ns["refuse_unsupported_screening_diagrams"](
            config(mode, diagrams.W_BSE, self_consistent=True, head_correction="full",
                   sc_head_update="dft_velocity"))
        with pytest.raises(ValueError, match="w_bse_sc_head_requires_velocity"):
            ns["refuse_unsupported_screening_diagrams"](
                config(mode, diagrams.W_BSE, self_consistent=True, head_correction="full",
                       sc_head_update="off"))
    with pytest.raises(ValueError, match="w_bse_cd_unimplemented"):
        ns["refuse_unsupported_screening_diagrams"](
            config(modes.CD, diagrams.W_BSE, self_consistent=True))


def test_ladder_diagram_and_rung_digest_reach_restart_validation():
    from bse.w_ladder import LADDER_RESPONSE_CONVENTION
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b
    base = {name: "same-state" for name in ("iteration_id", "hamiltonian", "energies",
        "occupations", "wavefunctions", "centroids", "recipe_hash", "gate_hash")}
    captured = {}
    class AtRestart(Exception):
        pass
    def restart(_path, *, expected_identity, **_kwargs):
        captured.update(expected_identity)
        raise AtRestart
    static = np.eye(2)
    modules = {
        "bse.w_ladder": NS(LADDER_RESPONSE_CONVENTION=LADDER_RESPONSE_CONVENTION,
            ladder_static_head_identity=lambda *a, **k: {"policy": "exact", "q0_head_ry": .01}),
        "screening_bse": NS(_GMRES_MAX_ITER=300, _GMRES_TOL=1e-6,
            _assert_wedge_matches_run=None, _finalize_ladder_head=None,
            prepare_ladder_restart=lambda *a, **k: static),
        "response_bank": NS(operator_digest=lambda a, _m, **_kw: hashlib.sha256(a.tobytes()).hexdigest()),
        "gw_config": NS(uses_full_bispinor_tangential=lambda _c: False),
        "ppm_pipeline": NS(observing_window_source=lambda: False, publish_window_source=None),
        "file_io.tangential_store": NS(initialize_tangential_bank=None),
        "file_io.tagged_arrays": NS(register_tangential_restart_member=None),
        "tangential_recipe": NS(tangential_restart_handle=restart,
            shared_real_pole_gates_v1_r3b=shared_real_pole_gates_v1_r3b),
        "tangential_constructor": NS(construct_tangential_poles=None),
        "w_isdf": NS(produce_w_bank=None, compute_response_moments=None),
    }
    ns = {"__builtins__": _imports(modules), "time": time, "np": np,
          "timing": NS(section=lambda *a, **k: nullcontext()),
          "tangential_identity": lambda *a, **k: dict(base)}
    _definitions("src/gw/ladder_tangential.py", {"_solver_accuracy", "make_ladder_tangential_source"}, ns)
    _definitions("src/gw/tangential_screening.py", {"screen_tangential_poles"}, ns)
    config = NS(screening=NS(diagrams="w_bse"), debug=NS(write_w=False), input_file="cohsex.in",
                write_poles=False, restart=True, head=NS(correction="off"))
    meta = NS(tangential_recipe={"bank_rule_tolerance": 1e-8}, tangential_capacity=NS(live_stages=()),
              cell_volume=10., nspinor=1)
    source = ns["make_ladder_tangential_source"](None, None, quad=None, e_ref=0,
        sym=None, centroid_indices=[], config=config, meta=meta, mesh_xy=None,
        tensors_filename="restart.h5", head_resolver=None)
    with pytest.raises(AtRestart):
        ns["screen_tangential_poles"](None, None, meta, config, mesh_xy=None, sym=None,
            centroid_indices=[], run_dir="unused", label="oneshot", wfn=None,
            wfn_fingerprint_binding=None, tensors_filename="restart.h5",
            occupation_state=None, print_fn=lambda *a: None,
            material_class="insulator", bank_source=source)
    assert captured["screening_diagrams"] == "w_bse"
    assert captured["ladder_response_convention"] == LADDER_RESPONSE_CONVENTION
    assert captured["ladder_density_channel"] == "charge"
    assert captured["ladder_exchange_spin_weight"] == 2.
    assert captured["ladder_static_w_sha256"] == hashlib.sha256(static.tobytes()).hexdigest()
    assert captured["ladder_static_head"] == {"policy": "exact", "q0_head_ry": .01}
    assert captured["ladder_head_policy"] == "off"
    assert captured["ladder_gmres_tol"] == pytest.approx(1e-8)
    assert captured["ladder_gmres_max_iter"] == 300
    assert captured["ladder_solve_accuracy_policy"] == "bank-relative-true-residual-v1"

    def refuse(message):
        raise ValueError(message)
    ns.update(_json=lambda value: json.dumps(value, sort_keys=True), _refuse=refuse)
    _definitions("src/file_io/tangential_store.py", {"_IDENTITY_KEYS", "_check_identity"}, ns)
    ns["_check_identity"](captured, captured)
    for stale in (base, dict(captured, screening_diagrams="w_rpa"),
                  dict(captured, ladder_response_convention="folded-hybrid"),
                  dict(captured, ladder_density_channel="triplet"),
                  dict(captured, ladder_exchange_spin_weight=0.),
                  {k: v for k, v in captured.items() if k != "ladder_density_channel"},
                  {k: v for k, v in captured.items() if k != "ladder_exchange_spin_weight"},
                  dict(captured, ladder_static_w_sha256="other-rung"),
                  dict(captured, ladder_static_head={"policy": "exact", "q0_head_ry": .02}),
                  dict(captured, ladder_head_policy="full"),
                  dict(captured, ladder_gmres_tol=1e-6),
                  dict(captured, ladder_gmres_max_iter=200),
                  dict(captured, ladder_solve_accuracy_policy="old")):
        with pytest.raises(ValueError, match="stale input/SC identity"):
            ns["_check_identity"](stale, captured)


def test_tangential_solve_budget_and_delivered_residual_gate():
    from gw.ladder_tangential import _solver_accuracy, _gate_solve
    from gw.screening_bse import _GMRES_TOL, _GMRES_MAX_ITER
    from gw.tangential_recipe import shared_real_pole_v1_r3b
    for tier, tolerance in (("production", 1e-8), ("relaxed", 1e-7)):
        recipe = shared_real_pole_v1_r3b[tier]
        accuracy = _solver_accuracy(recipe)
        assert accuracy["gmres_tol"] == pytest.approx(tolerance)
        assert accuracy["gmres_max_iter"] == _GMRES_MAX_ITER == 300
        tol = accuracy["gmres_tol"]
        _gate_solve(np.array([0., .9*tol, tol]), np.array([0, 5, 299]),
                    accuracy=accuracy, where="value/slope/head control")
        # The legacy GN guard allowed 10x the requested tolerance. The
        # Hermite producer must instead enforce the actual input budget.
        for bad in (np.nextafter(tol, np.inf), 1e-6, np.nan, np.inf):
            with pytest.raises(ValueError, match="GATE ladder_tangential_solve.*requested"):
                _gate_solve(np.array([bad]), np.array([7]), accuracy=accuracy, where=tier)
        with pytest.raises(ValueError, match="iterations 300/300"):
            _gate_solve(np.zeros(1), np.array([300]), accuracy=accuracy, where=tier)
    for bad in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match="GATE ladder_tangential_accuracy"):
            _solver_accuracy({"bank_rule_tolerance": bad})
    assert _GMRES_TOL == 1e-6  # The production GN-PPM numerical contract is unchanged.


def test_head_reuses_micro_samples_and_refuses_off_policy():
    enums = _enums()
    samples = tuple(NS(response_kind="micro_reducible", token=i) for i in range(3))
    points = (1j, 2j, 3j)
    response = NS(omegas=points, samples=samples)
    seen = {}
    def forbidden(*_a, **_k):
        raise AssertionError("A micro-reducible head must not read or Schur-fold the body")
    def fit(values, z, _poles, **kwargs):
        assert all(a is b for a, b in zip(values, samples[:2]))
        np.testing.assert_array_equal(z, points[:2])
        seen.update(kwargs)
        return {}
    def moment(values, nodes, **_kwargs):
        assert all(a is b for a, b in zip(values, samples))
        assert tuple(nodes) == points
        return 0.7
    modules = {
        "file_io.tangential_store": NS(open_tangential_model=forbidden,
                                         read_tangential_matrix=forbidden),
        "gw_config": NS(HeadCorrection=enums["HeadCorrection"]),
        "head_fit": NS(fit_head_samples=fit, head_moment_report=forbidden),
        "qsgw_head": NS(IterationHeadSamples=lambda **kwargs: NS(**kwargs),
            finalize_iteration_head_rows=forbidden,
            head_moment_m1=moment,
            iteration_head_sample_terms=forbidden,
            metal_response_nodes=lambda p, *_a, **_k: p),
        "response_bank": NS(_reserve=forbidden),
        "qgrid_symmetry": NS(tangential_operator_realizer=forbidden),
        "distrib_la": NS(),
    }
    ns = {"__builtins__": _imports(modules), "np": np, "jnp": np, "time": time,
        "jax": NS(process_index=lambda: 1),
        "timing": NS(section=lambda *a, **k: nullcontext())}
    _definitions("src/gw/tangential_head.py", {"build_tangential_head"}, ns)
    config = NS(head=NS(correction=enums["HeadCorrection"].FULL),
                mpa=NS(n_poles=2, pole_solver="pade"))
    meta = NS(tangential_capacity=NS(live_stages=()),
              tangential_recipe={"census": {"mu_ry": 0.}})
    wfns = NS(enk=np.zeros((1, 2)), occ=np.ones((1, 2)), slices=NS(sigma=slice(None)))
    head, iteration = ns["build_tangential_head"]({"identity": {"screening_diagrams": "w_bse"},
        "digest": "ladder-body"}, None, None, wfns, meta, config,
        mesh_xy=None, wfn=None, response=response, head_resolver=None,
        plan=np.array(points[:2]), material_class="insulator", occupation_state=None)
    assert seen["model"] == "bse_resolvent_micro_pade"
    assert seen["moment_m1"] == 0.7 and iteration.samples == samples
    assert head["body_digest"] == "ladder-body"
    config_off = NS(head=NS(correction=enums["HeadCorrection"].OFF),
                    mpa=NS(n_poles=2, pole_solver="pade"))
    with pytest.raises(ValueError, match="GATE tangential_head"):
        ns["build_tangential_head"]({"identity": {"screening_diagrams": "w_bse"},
            "digest": "ladder-body"}, None, None, wfns, meta, config_off,
            mesh_xy=None, wfn=None, response=NS(omegas=points), head_resolver=None,
            plan=np.array(points[:2]), material_class="insulator", occupation_state=None)


def test_temporary_operator_digest_does_not_retain_static_rung():
    import gc
    import weakref
    class _JaxArray:
        pass
    ns = dict(np=np, hashlib=hashlib, jax=NS(Array=_JaxArray), _OPERATOR_DIGESTS={},
              _operator_digest_program=lambda _mesh, _shape: lambda value: np.array([np.sum(value), 0]))
    _definitions("src/gw/response_bank.py", {"operator_digest"}, ns)
    operator = np.eye(2)[None]
    reference = weakref.ref(operator)
    mesh = NS(shape={"x": 1, "y": 1})
    expected = ns["operator_digest"](operator, mesh, cache=False)
    assert not ns["_OPERATOR_DIGESTS"]
    del operator
    gc.collect()
    assert reference() is None
    held = np.eye(2)[None]
    assert ns["operator_digest"](held, mesh) == expected
    assert ns["_OPERATOR_DIGESTS"][id(held)][0] is held


def test_registered_restart_publishes_current_head_through_common_receipt_owner(tmp_path):
    """A reused body must not leave the preceding head certificate on disk."""
    enums = _enums()
    model = tmp_path / 'model.h5'
    model.write_bytes(b'authenticated-body-owned-by-restart-validator')
    before = model.read_bytes()
    receipt = tmp_path / 'head_receipt.json'
    receipt.write_text('{"provenance":{"head_fit_policy":"old"}}\n')
    identity = dict(screening_diagrams='w_bse', ladder_static_head={'shift': .01})
    current = dict(completion=True, body_digest='same-body',
        Omega_p=np.array([.2]), B_p=np.array([.3+0j]),
        provenance=dict(head_fit_policy='current', head_identity=identity))
    iteration = object()
    calls = []
    def transact(path, *, stage, write):
        calls.append((Path(path), stage))
        return write()
    handle = dict(path=str(model), identity=identity, digest='same-body')
    from file_io.tangential_store import atomic_write_text
    modules = {
        'gw_config': NS(uses_full_bispinor_tangential=lambda _c: False,
                        HeadCorrection=enums['HeadCorrection']),
        'ppm_pipeline': NS(observing_window_source=lambda: False,publish_window_source=None),
        'file_io.tangential_store': NS(initialize_tangential_bank=None,
                                       atomic_write_text=atomic_write_text),
        'file_io.tagged_arrays': NS(register_tangential_restart_member=None),
        'tangential_recipe': NS(tangential_restart_handle=lambda *a, **k: handle),
        'tangential_constructor': NS(construct_tangential_poles=None),
        'w_isdf': NS(produce_w_bank=None, compute_response_moments=None),
        'tangential_head': NS(build_tangential_head=lambda *a, **k: (current, iteration)),
        'common.collectives': NS(rank0_transaction=transact),
    }
    ns = dict(__builtins__=_imports(modules), np=np, json=json, Path=Path,
        time=time, timing=NS(section=lambda *a, **k: nullcontext()),
        log=NS(debug=lambda *a: None), tangential_identity=lambda *a, **k: dict(identity))
    _definitions('src/gw/tangential_screening.py',
                 {'_json', '_record_receipt', 'screen_tangential_poles'}, ns)
    config = NS(screening=NS(diagrams='w_bse'), restart=True,
        debug=NS(write_w=False), write_poles=False,
        head=NS(correction=enums['HeadCorrection'].FULL))
    meta = NS(tangential_recipe={}, tangential_capacity=NS(live_stages=()))
    source = dict(identity=lambda: {}, head=lambda: object())
    result = ns['screen_tangential_poles'](None, None, meta, config,
        mesh_xy=None, sym=None, centroid_indices=[], run_dir='not-used',
        label='oneshot', wfn=None, wfn_fingerprint_binding=None,
        tensors_filename='restart.h5', occupation_state=None,
        print_fn=lambda *a: None, bank_source=source, material_class='insulator')
    stored = json.loads(receipt.read_text())
    assert stored['provenance']['head_fit_policy'] == 'current'
    assert stored['provenance']['head_identity'] == identity
    assert stored['B_p'] == [{'real': .3, 'imag': 0.}]
    assert result['mpa_head'] is current and result['iteration_head'] is iteration
    assert calls == [(receipt, 'tangential.receipt.head')]
    assert model.read_bytes() == before
    # Receipt I/O failure reaches the caller rather than returning success
    # with a new live head beside an old on-disk certificate.
    def fail(*a, **k):
        raise OSError('receipt write failed')
    modules['common.collectives'] = NS(rank0_transaction=fail)
    with pytest.raises(OSError, match='receipt write failed'):
        ns['_record_receipt'](tmp_path, 'head', current)


# ==========================================================================
# Source: tests/test_ladder_trial_scan_cpu.py
# ==========================================================================
from runtime import bootstrap
bootstrap()

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from bse.bse_ring_comm import build_bse_ring_matvec_full, make_bse_shardings
from bse.bse_w_exact import build_finite_q_data
from bse.bse_gmres import ladder_matvec_operands
from ffi.fft import xla_reference

jax.config.update('jax_enable_x64', True)


def _fixture(mesh, ns, batch, q, *, mu=8, nk=3):
    rng = np.random.default_rng(241 + ns)
    complex_array = lambda shape: rng.normal(size=shape) + 1j*rng.normal(size=shape)
    nc, nv = 4, 2
    c, v = complex_array((nk, nc, ns, mu)), complex_array((nk, nv, ns, mu))
    w = complex_array((nk, mu, mu)) / (mu*ns)
    wr = np.fft.ifft(w, axis=0, norm='ortho').transpose(1, 2, 0)[..., None, None]
    x = complex_array((2, batch, nc, nv, nk))
    sh = make_bse_shardings(mesh)
    put = lambda a, s: jax.device_put(jnp.asarray(a), s)
    data = dict(nkx=nk, nky=1, nkz=1,
        psi_c_X=put(c, sh.psi_x), psi_c_Y=put(c, sh.psi_y),
        psi_v_X=put(v, sh.psi_x), psi_v_Y=put(v, sh.psi_y),
        eps_c=put(np.zeros((nk, nc)), sh.eps),
        eps_v=put(np.zeros((nk, nv)), sh.eps), W_R=put(wr, sh.W),
        V_q_full=put(np.zeros((mu, mu, nk, 1, 1), complex), sh.W))
    dq = build_finite_q_data(data, (q, 0, 0), mesh, physical_branches=True)
    return (put(x, sh.X_full), *ladder_matvec_operands(dq)), (x, c, v, w, q)


def _dense_rung(x, c, v, w, q):
    nk, nc, _ns, _mu = c.shape
    nv = v.shape[1]
    cq, vq = c[(np.arange(nk)+q) % nk], v[(np.arange(nk)+q) % nk]
    blocks = np.zeros((2, 2, nc, nv, nk, nc, nv, nk), complex)
    for k in range(nk):
        for j in range(nk):
            wk = w[(k-j) % nk]
            blocks[0, 0, :, :, k, :, :, j] = np.einsum('ctm,dtm,mn,vsn,wsn->cvdw',
                cq[k].conj(), cq[j], wk, v[k], v[j].conj())/nk
            blocks[0, 1, :, :, k, :, :, j] = np.einsum('ctm,wtm,mn,vsn,dsn->cvdw',
                cq[k].conj(), vq[j], wk, v[k], c[j].conj())/nk
            blocks[1, 0, :, :, k, :, :, j] = np.einsum('vtm,dtm,mn,csn,wsn->cvdw',
                vq[k].conj(), cq[j], wk, c[k], v[j].conj())/nk
            blocks[1, 1, :, :, k, :, :, j] = np.einsum('vtm,wtm,mn,csn,dsn->cvdw',
                vq[k].conj(), vq[j], wk, c[k], c[j].conj())/nk
    blocks = blocks.reshape(2, 2, nc*nv*nk, nc*nv*nk)
    xx = x.reshape(2, x.shape[1], -1)
    return np.stack([-xx[0] @ blocks[0, 0].T - xx[1] @ blocks[0, 1].T,
                      xx[0] @ blocks[1, 0].T + xx[1] @ blocks[1, 1].T]).reshape(x.shape)


def test_distributed_ladder_trials_match_literal_dense_matrix(monkeypatch):
    import common.contract_bands as cb
    monkeypatch.setattr(cb, 'bands_gemm_ffi_enabled', lambda: False)
    devices = jax.devices('cpu')
    meshes = [Mesh(np.array(devices[:1]).reshape(1, 1), ('x', 'y'))]
    if len(devices) >= 4:
        meshes.append(Mesh(np.array(devices[:4]).reshape(2, 2), ('x', 'y')))
    for mesh in meshes:
        for ns, batch in ((1, 1), (2, 3)):
            with xla_reference():
                apply = build_bse_ring_matvec_full(mesh, 3, 1, 1, physical_branches=True)
                for q in (0, 1):
                    args, source = _fixture(mesh, ns, batch, q)
                    actual = np.asarray(apply(*args))
                    np.testing.assert_allclose(actual, _dense_rung(*source),
                                               rtol=2e-12, atol=2e-12)


# ==========================================================================
# Source: tests/test_resolvent_dense_head_refusal_cpu.py
# ==========================================================================
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gw.gw_config import (ComputeMode, HeadCorrection, LorraxConfig,
                          ScreeningDiagrams, refuse_unsupported_head_dense)


def _config(tmp_path, *, mode="gn_ppm", diagrams="w_rpa", dense=True, extra=""):
    path = tmp_path / "gw.in"
    path.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = {mode}\nscreening_diagrams = {diagrams}\n"
                    "head_correction = full\nnumber_bands = 30\n"
                    "nval = 4\nncond = 4\n"
                    + ("head_dense_file = dense_dipole.h5\n" if dense else "") + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu", print_fn=lambda *_a: None)


def test_dense_head_refuses_actual_resolvent_decks_and_preserves_rpa(tmp_path):
    for mode in ("cohsex", "gn_ppm", "tangential"):
        rpa = _config(tmp_path, mode=mode)
        assert rpa.head.dense_file.endswith("dense_dipole.h5")
        for diagrams in ("w_bse", "w_rpa_resolvent"):
            if mode == "tangential" and diagrams == "w_rpa_resolvent":
                continue  # This combination already refuses independently.
            with pytest.raises(ValueError, match="GATE head_dense_resolvent"):
                _config(tmp_path, mode=mode, diagrams=diagrams)
            assert not _config(tmp_path, mode=mode, diagrams=diagrams, dense=False).head.dense_file

    # The dense-source rule is diagram-owned, independent of the frequency
    # ansatz. Other parse gates may reject some combinations even earlier.
    rpa = _config(tmp_path)
    for mode in ComputeMode:
        for diagram in (ScreeningDiagrams.W_BSE, ScreeningDiagrams.W_RPA_RESOLVENT):
            candidate = SimpleNamespace(head=rpa.head, compute_mode=mode,
                                        screening=replace(rpa.screening, diagrams=diagram),
                                        bispinor=False, qp_solver=rpa.qp_solver, sc=rpa.sc)
            with pytest.raises(ValueError, match="GATE head_dense_resolvent"):
                refuse_unsupported_head_dense(candidate)
    with pytest.raises(ValueError, match="GATE head_dense_operator"):
        refuse_unsupported_head_dense(replace(rpa, head=replace(rpa.head, correction=HeadCorrection.OFF)))
    with pytest.raises(ValueError, match="GATE head_dense_operator"):
        refuse_unsupported_head_dense(replace(rpa, bispinor=True))


def test_tangential_ladder_head_overrides_refuse_before_build(tmp_path):
    for key in ("vhead", "whead_0freq", "whead_imfreq"):
        with pytest.raises(ValueError, match="GATE w_bse_tangential_head_override_unimplemented"):
            _config(tmp_path, mode="tangential", diagrams="w_bse", dense=False,
                    extra=f"{key} = 0.0\n")
        # The two-point comparison policy is a separate, supported consumer.
        _config(tmp_path, mode="gn_ppm", diagrams="w_bse", dense=False,
                extra=f"{key} = 0.0\n")


# ==========================================================================
# Source: tests/test_scalar_head_loewner_rank_cpu.py
# ==========================================================================
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gw import head_fit
from gw.head_fit import double_parallel_grid

jax.config.update("jax_enable_x64", True)


def _measure(z, omega, residue):
    return np.sum(2 * omega * residue / (
        np.asarray(z)[..., None] ** 2 - omega ** 2), axis=-1)


def _samples(values):
    return [SimpleNamespace(vc0=0j, wcoul0=value) for value in values]


def test_exact_lower_order_heads_keep_full_witness_and_predict_held_points():
    """Two/four positive poles need not fill an eight-pole requested pencil."""
    z = np.asarray(double_parallel_grid(8, 4., energy_unit="Ry"))
    held = np.r_[1j * np.geomspace(.001, 30, 31),
                 np.linspace(.01, 3.1, 73) + .03j]
    for count in (2, 4):
        omega = np.array([.07, .23, .9, 2.7])[:count]
        residue = np.array([.03, .17, .8, .3])[:count]
        values = _measure(z, omega, residue)
        fitted = head_fit.fit_scalar_samples(values, z, 8)
        assert fitted["condition"] > 1 / fitted["rcond"]
        assert fitted["rank_retained"] == fitted["n_valid"] == count
        assert 1 <= fitted["condition_retained"] <= 1 / fitted["rcond"]
        assert fitted["backward_error"] < np.sqrt(np.finfo(float).eps)
        head = head_fit.fit_head_samples(_samples(values), z, 8,
            model="qsgw_schur_loewner", solve="loewner",
            moment_m1=np.sum(residue / omega ** 2))
        assert head["provenance"]["condition_full"] == fitted["condition"]
        assert head["provenance"]["rank_retained"] == count
        assert head["diagnostics"]["fit_condition"] == fitted["condition_retained"]
        assert head["diagnostics"]["fit_backward_error"] == fitted["backward_error"]
        actual = _measure(held, head["Omega_p"], head["B_p"])
        relative = np.linalg.norm(actual - _measure(held, omega, residue)) / np.linalg.norm(
            _measure(held, omega, residue))
        assert relative < 1e-9


def test_incompatible_discarded_space_and_rank_zero_still_refuse():
    """A well-conditioned retained block cannot hide a bad full equation."""
    z = np.asarray(double_parallel_grid(8, 4., energy_unit="Ry"))
    # f(x)=x gives rank-one L, but sL has a component outside range(L).
    # A strictly proper pole model cannot solve this original equation.
    fitted = head_fit.fit_scalar_samples(z ** 2, z, 8)
    assert fitted["rank_retained"] == 1
    assert fitted["condition_retained"] == pytest.approx(1.)
    assert fitted["backward_error"] > .1
    with pytest.raises(ValueError, match="condition/backward-error gate"):
        head_fit.fit_head_samples(_samples(z ** 2), z, 8,
            model="qsgw_schur_loewner", solve="loewner")
    with pytest.raises(ValueError, match="rejected every pole"):
        head_fit.fit_head_samples(_samples(np.ones_like(z)), z, 8,
            model="qsgw_schur_loewner", solve="loewner")


def test_exact_null_singular_values_and_raw_infinity_metadata(monkeypatch, tmp_path):
    """An exact null direction is reported honestly and stays JSON/HDF safe."""
    import h5py
    from file_io.tangential_store import _json

    with monkeypatch.context() as patch:
        patch.setattr(head_fit, "_host_loewner_pencil", lambda *args: (
            np.diag(np.array([2., 0.], dtype=complex)),
            np.diag(np.array([.5, 0.], dtype=complex))))
        result = head_fit._loewner_roots(np.ones(4, dtype=complex), np.arange(4, dtype=complex), 2, 1e-13)
        _, full_condition, _, _, backward, retained_condition, rank = result
        assert np.isposinf(full_condition)
        assert int(rank) == 1 and float(retained_condition) == 1.
        assert float(backward) == 0.
        patch.setattr(head_fit, "_host_loewner_pencil", lambda *args: (
            np.zeros((2, 2), dtype=complex), np.eye(2, dtype=complex)))
        result = head_fit._loewner_roots(np.ones(4, dtype=complex), np.arange(4, dtype=complex), 2, 1e-13)
        assert int(result[-1]) == 0 and np.isposinf(result[-2])
        assert float(result[4]) == 1.

    # Inject only the diagnostic's exact-null representation into a real
    # lower-rank fit; poles, residues, retained solve and residual stay real.
    real_fit = head_fit.fit_scalar_samples
    def exact_null_diagnostic(*args, **kwargs):
        return dict(real_fit(*args, **kwargs), condition=float(full_condition))
    monkeypatch.setattr(head_fit, "fit_scalar_samples", exact_null_diagnostic)
    z = np.asarray(double_parallel_grid(8, 4., energy_unit="Ry"))
    values = _measure(z, np.array([.07, .23]), np.array([.03, .17]))
    head = head_fit.fit_head_samples(_samples(values), z, 8,
        model="qsgw_schur_loewner", solve="loewner")
    assert np.isfinite(head["diagnostics"]["fit_condition"])
    assert json.loads(_json(head))["provenance"]["condition_full"] == "inf"
    with h5py.File(tmp_path / "head.h5", "w") as stream:
        for key, value in head["provenance"].items():
            stream.attrs["fit_" + key] = value
    with h5py.File(tmp_path / "head.h5", "r") as stream:
        assert stream.attrs["fit_condition_full"] == "inf"
        assert stream.attrs["fit_rank_retained"] == 2


def test_other_scalar_solvers_keep_their_original_condition_certificate():
    z = np.asarray(double_parallel_grid(2, 4., energy_unit="Ry"))
    values = _measure(z, np.array([.23, .9]), np.array([.17, .8]))
    for solve in ("companion", "thiele"):
        fitted = head_fit.fit_scalar_samples(values, z, 2, solve=solve)
        head = head_fit.fit_head_samples(_samples(values), z, 2,
            model="qsgw_schur_loewner", solve=solve)
        assert "condition_retained" not in fitted
        assert "condition_scope" not in head["provenance"]
        assert head["diagnostics"]["fit_condition"] == fitted["condition"]


# ==========================================================================
# Source: tests/test_scalar_head_ritz_cpu.py
# ==========================================================================
import numpy as np
import pytest


def _measure__scalar_head_ritz(z,omega,residue):
    s=np.asarray(z)**2
    weight=2*omega*residue
    return (np.sum(weight/(s[...,None]-omega**2),axis=-1),
            -np.sum(weight/(s[...,None]-omega**2)**2,axis=-1))


def test_scalar_shared_ritz_preserves_positive_poles_and_both_moment_kinds():
    import jax
    from gw.tangential_head_scalar import scalar_head_ritz
    jax.config.update('jax_enable_x64',True)
    omega=np.array([.07,.23,.9,2.7])
    residue=np.array([.03,.17,.8,.3])
    z=np.r_[0j,1j*np.geomspace(.015,8,8),.13+.04j,.48+.17j]
    values,slopes=_measure__scalar_head_ritz(z,omega,residue)
    result=scalar_head_ritz(z,values,slopes,moment_m1=np.sum(omega*residue),
                           moment_m3=np.sum(omega**3*residue))
    actual_o,actual_b=result['Omega_p'],result['B_p']
    assert np.all(actual_o.real>0) and np.all(actual_o.imag==0)
    assert np.all(actual_b.real>=0) and np.all(actual_b.imag==0)
    held=np.r_[1j*np.geomspace(.001,30,31),np.linspace(.02,3.2,47)+.019j]
    reference,dreference=_measure__scalar_head_ritz(held,omega,residue)
    actual,dactual=_measure__scalar_head_ritz(held,actual_o,actual_b)
    np.testing.assert_allclose(actual,reference,rtol=3e-9,atol=3e-10)
    np.testing.assert_allclose(dactual,dreference,rtol=3e-8,atol=3e-9)
    np.testing.assert_allclose(np.sum(actual_b/actual_o**2),np.sum(residue/omega**2),rtol=3e-10)
    np.testing.assert_allclose(np.sum(2*actual_o*actual_b),np.sum(2*omega*residue),rtol=3e-10)
    # The exact static and inverse-frequency derivative constraints do not
    # arise from a residue modification: the entire held response agrees.
    assert result['provenance']['solve_mode']=='shared-Hermite-Ritz-scalar-v1'
    from gw.tangential_head_scalar import scalar_head_certificate
    observations=dict(z=held,Wc=reference,dWc_ds=dreference,vc0=4*abs(values[0]),
        M1=np.sum(omega*residue),M3=np.sum(omega**3*residue))
    certificate=scalar_head_certificate(result,observations,eta_ry=.02,
        static_value=values[0],inverse_m1=np.sum(residue/omega**2))
    assert np.all(certificate['passivity']['passivity'])
    np.testing.assert_allclose(certificate['predicted_values'],reference,rtol=3e-9,atol=3e-10)
    assert max(certificate['sample_value_relative'])<3e-9
    assert max(certificate['sample_slope_relative'])<3e-8
    assert certificate['static_relative']<3e-10
    assert certificate['inverse_m1_relative']<3e-10
    with pytest.raises(ValueError,match='GATE scalar_head_passivity'):
        scalar_head_certificate(result,dict(observations,vc0=.1*abs(values[0])),eta_ry=.02,
            static_value=values[0],inverse_m1=np.sum(residue/omega**2))


def test_scalar_shared_ritz_refuses_nonphysical_gram_and_invalid_actions():
    import jax
    from gw.tangential_head_scalar import scalar_head_ritz
    jax.config.update('jax_enable_x64',True)
    z=1j*np.array([.05,.2,.5,1.3])
    omega,residue=np.array([.2,.8]),np.array([1.,-.3])
    values,slopes=_measure__scalar_head_ritz(z,omega,residue)
    with pytest.raises(ValueError,match='GATE scalar_head_'):
        scalar_head_ritz(z,values,slopes,moment_m1=np.sum(omega*residue),
                         moment_m3=np.sum(omega**3*residue))
    with pytest.raises(ValueError,match='matching nonempty'):
        scalar_head_ritz(z,values,slopes[:-1],moment_m1=1,moment_m3=1)
    with pytest.raises(ValueError,match='GATE scalar_head_keep'):
        scalar_head_ritz(z,values,slopes,moment_m1=1,moment_m3=1,gram_keep=1e-3)


def test_scalar_shared_ritz_refuses_nonfinite_retained_identity(monkeypatch):
    import jax
    import jax.numpy as jnp
    from gw import tangential_head_scalar as owner
    jax.config.update('jax_enable_x64',True)
    real_factory=owner._scalar_ritz_program
    def factory():
        real=real_factory()
        def inject(*args):
            model,diagnostics,zero,retained=real(*args)
            retained=dict(retained)
            retained[next(iter(retained))]=jnp.array([jnp.nan])
            return model,diagnostics,zero,retained
        return inject
    monkeypatch.setattr(owner,'_scalar_ritz_program',factory)
    z=np.array([0j,.2j,.7j])
    value,slope=_measure__scalar_head_ritz(z,np.array([.3]),np.array([.5]))
    with pytest.raises(ValueError,match='GATE scalar_head_retained_moments'):
        owner.scalar_head_ritz(z,value,slope,moment_m1=.15,moment_m3=.0135)


def test_scalar_pole_agreement_handles_different_rank_counts_without_host_payload(monkeypatch):
    import jax
    import common.collectives as collectives
    from gw.tangential_head_scalar import _shared_poles
    counts=np.array([[2],[3],[1]],np.int64)
    packets=np.array([[[.2,.8,1.],[.1,.2,0.]],
                      [[.3,.7,.9],[.2,.1,.05]],
                      [[.4,1.,1.],[.3,0.,0.]]],complex)
    calls=[]
    def gather(value):
        calls.append(value)
        if len(calls)==1:
            assert not isinstance(value,jax.Array)
            return counts
        assert isinstance(value,jax.Array)  # Physics uses the existing device collective.
        assert value.shape==(2,3)
        return packets
    monkeypatch.setattr(collectives,'all_gather_processes',gather)
    model=dict(Omega_p=np.array([.4+0j]),B_p=np.array([.3+0j]),provenance={})
    actual=_shared_poles(model,object())
    np.testing.assert_array_equal(actual['Omega_p'],packets[0,0,:2])
    np.testing.assert_array_equal(actual['B_p'],packets[0,1,:2])
    assert actual['provenance']['rank_local_counts']==[2,3,1]


def test_scalar_pencil_refuses_other_rank_failure_before_payload_agreement(monkeypatch):
    import jax
    import common.collectives as collectives
    from gw import tangential_head_scalar as owner
    jax.config.update('jax_enable_x64',True)
    real_execute=owner._execute
    monkeypatch.setattr(owner,'_execute',lambda program,args,**kw:
        real_execute(program,args,mesh=None,side=kw['side'],label=kw['label']))
    def gather(flags):
        # This process's physical pencil passes, another process fails.
        assert np.asarray(flags).dtype==bool and np.all(flags)
        return np.array([[True],[False]])
    monkeypatch.setattr(collectives,'all_gather_processes',gather)
    z=np.array([0j,.2j,.7j]);value,slope=_measure__scalar_head_ritz(z,np.array([.3]),np.array([.5]))
    with pytest.raises(ValueError,match='GATE scalar_head_gram_diagonal_positive'):
        owner.scalar_head_ritz(z,value,slope,moment_m1=.15,moment_m3=.0135,mesh=object())


def test_scalar_program_admits_new_buffers_beside_current_prepared_payload(monkeypatch):
    import jax
    import jax.numpy as jnp
    import distrib_la
    import common.gpu_utils as gpu
    import runtime.aot_memory as aot
    from lxkit import memory
    from gw.tangential_head_scalar import _execute
    jax.config.update('jax_enable_x64',True)
    program=jax.jit(lambda x:x*2)
    args=(jnp.arange(3,dtype=jnp.float64),)
    expected_new=aot.compiled_new_bytes(program.lower(*args).compile())+7
    seen=[]
    monkeypatch.setattr(gpu,'device_budget_bytes',lambda:1000)
    monkeypatch.setattr(memory,'room',lambda **kw:64)
    monkeypatch.setattr(memory,'book',lambda *a,**kw:None)
    monkeypatch.setattr(distrib_la,'local_eigh_workspace',lambda *a:7)
    def admit(stage,price,room):
        seen.append((price,room))
    monkeypatch.setattr(memory,'admit',admit)
    output,priced=_execute(program,args,mesh=object(),side=3,label='test')
    np.testing.assert_array_equal(output,args[0]*2)
    assert priced==expected_new
    # The run has 1000 total bytes, but only64 remain beside the current
    # operator/RHS/body and already materialized scalar args. No double charge.
    assert len(seen)==1 and seen[0][1]==64


def test_scalar_pencil_reuses_shared_single_matrix_dispatch_policy(monkeypatch):
    import jax
    import distrib_la
    from gw import tangential_head_scalar as owner
    jax.config.update('jax_enable_x64',True)
    real=distrib_la.eigh_local
    shapes=[]
    def record(a):
        shapes.append(a.shape)
        return real(a)
    monkeypatch.setattr(distrib_la,'eigh_local',record)
    owner._scalar_ritz_program.cache_clear()
    owner._scalar_check_program.cache_clear()
    z=np.array([0j,.2j,.7j]);value,slope=_measure__scalar_head_ritz(z,np.array([.3]),np.array([.5]))
    model=owner.scalar_head_ritz(z,value,slope,moment_m1=.15,moment_m3=.0135)
    owner.scalar_head_certificate(model,dict(z=z,Wc=value,dWc_ds=slope,vc0=4.,M1=.15,M3=.0135),
        eta_ry=.02,static_value=value[0],inverse_m1=.5/.3**2)
    assert len(shapes)>=3 and all(len(shape)==2 for shape in shapes)


def test_scalar_cell_actions_match_independent_rank_one_completed_hamiltonian():
    import jax
    from vcoul import CoulombGeometry,get_kernel,scalar_resolvent_head,slab_minibz_photon_cubature
    jax.config.update('jax_enable_x64',True)
    real=np.array([[6.,0,0],[-3.,3*np.sqrt(3),0],[0,0,23.]])
    geometry=CoulombGeometry(2*np.pi*np.linalg.inv(real).T,np.linalg.det(real))
    kernel,grid=get_kernel(2),(3,3,1)
    omega,residue=np.array([.3,1.2]),np.array([.02,.03])
    weights=2*omega*residue
    z=np.array([0j,.2j,.31+.12j])
    value,slope=_measure__scalar_head_ritz(z,omega,residue)
    xy=np.diag([1.,1.,0])
    response=dict(Xi=value[:,None,None]*xy,dXi_ds=slope[:,None,None]*xy,
                  moments=dict(M1=.5*weights.sum()*xy,M3=.5*np.sum(weights*omega**2)*xy))
    result=scalar_resolvent_head(kernel,geometry,grid,response)
    chunk=slab_minibz_photon_cubature(kernel,geometry,grid).chunks[-1]
    count=chunk.physical_count
    q=chunk.q_cart[:count];v=chunk.D_raw[:count,0,0];w=chunk.sample_weight[:count]
    q2=np.sum(q[:,:2]**2,axis=1)
    # For each q, macro completion is an independent Hermitian rank-one
    # update T_q=diag(omega²)+v(q) q² cc^T, not a clone of its scalar formula.
    c=np.sqrt(weights)
    h=np.diag(omega**2)[None]+(v*q2)[:,None,None]*np.outer(c,c)
    eigenvalues,eigenvectors=np.linalg.eigh(h)
    endpoints=np.einsum('qij,i->qj',eigenvectors,c)
    spectral=(v*v*q2)[:,None]*endpoints**2
    exact=np.array([np.sum(w[:,None]*spectral/(point**2-eigenvalues))/sum(w) for point in z])
    exact_d=np.array([-np.sum(w[:,None]*spectral/(point**2-eigenvalues)**2)/sum(w) for point in z])
    np.testing.assert_allclose(result['Wc'],exact,rtol=2e-13,atol=3e-12)
    np.testing.assert_allclose(result['dWc_ds'],exact_d,rtol=2e-13,atol=3e-12)
    np.testing.assert_allclose(result['M1'],.5*np.sum(w[:,None]*spectral)/sum(w),rtol=2e-13)
    np.testing.assert_allclose(result['M3'],.5*np.sum(w[:,None]*spectral*eigenvalues)/sum(w),rtol=2e-13)
    for index in range(len(z)):
        bare,total=kernel.q0_average(geometry,grid,S_cart=response['Xi'][index])
        np.testing.assert_allclose(result['Wc'][index],complex(total-bare),rtol=2e-13,atol=3e-12)


def test_bulk_draw_identity_and_actions_are_fixed_between_frequency_batches(monkeypatch):
    import jax
    import vcoul.resolvent_head as owner
    from vcoul import CoulombGeometry,get_kernel,scalar_resolvent_head
    jax.config.update('jax_enable_x64',True)
    original=owner.iter_minibz_photon_samples
    def reduced_draw(kernel,geometry,kgrid,**kwargs):
        # The real provider/seed/folding route, with a small test-only count;
        # no production sampler policy or additional environment setting.
        return original(kernel,geometry,kgrid,nsamples=256,qmc_reps=2,**kwargs)
    monkeypatch.setattr(owner,'iter_minibz_photon_samples',reduced_draw)
    geometry=CoulombGeometry(np.eye(3)*2*np.pi/10.,1000.)
    omega,residue=np.array([.3,1.2]),np.array([.002,.003])
    z=np.array([0j,.2j,.31+.12j]);value,slope=_measure__scalar_head_ritz(z,omega,residue)
    response=dict(Xi=value[:,None,None]*np.eye(3),dXi_ds=slope[:,None,None]*np.eye(3),
        moments=dict(M1=np.sum(omega*residue)*np.eye(3),M3=np.sum(omega**3*residue)*np.eye(3)))
    kernel=get_kernel(3);grid=(2,2,2)
    full=scalar_resolvent_head(kernel,geometry,grid,response)
    subset=dict(response,Xi=response['Xi'][1:],dXi_ds=response['dXi_ds'][1:])
    repeated=scalar_resolvent_head(kernel,geometry,grid,subset)
    np.testing.assert_array_equal(full['Wc'][1:],repeated['Wc'])
    np.testing.assert_array_equal(full['dWc_ds'][1:],repeated['dWc_ds'])
    assert full['M1']==repeated['M1'] and full['M3']==repeated['M3']
    assert full['quadrature']==repeated['quadrature']
    for index in range(len(z)):
        bare,total=kernel.q0_average(geometry,grid,S_cart=response['Xi'][index],
                                    method='auto',nsamples=256,qmc_reps=2)
        np.testing.assert_allclose(full['Wc'][index],complex(total-bare),rtol=3e-13,atol=3e-12)
    with pytest.raises(ValueError,match='GATE scalar_resolvent_head_sphere'):
        scalar_resolvent_head(kernel,geometry,grid,response,analytic_sphere=True)


def test_shared_certificate_optional_samples_preserve_body_default_results():
    import jax
    import jax.numpy as jnp
    from gw.tangential_local import _round_check_equations,_mm
    from gw.tangential_head_scalar import _one_parent_eigh
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    jax.config.update('jax_enable_x64',True)
    omega=np.array([.3,.8]);residue=np.array([.5,.7]);z=np.array([0j,.2j,.5+.1j])
    values,slopes=_measure__scalar_head_ritz(z,omega,residue)
    model=(jnp.asarray(np.sqrt(2*omega*residue))[None,None],
           jnp.asarray(omega**2)[None],jnp.ones((1,2),bool))
    args=(model,(),jnp.ones((1,1,1))/2,jnp.asarray(values)[None,:,None,None],
          jnp.asarray(slopes)[None,:,None,None],jnp.asarray(z),jnp.asarray(.02),
          jnp.asarray([[[sum(omega*residue)]]]),jnp.asarray([[[sum(omega**3*residue)]]]),
          jnp.ones((1,1,1),jnp.complex128))
    kwargs=dict(matmul=_mm,eigh=_one_parent_eigh,gates=gates,ordered=False)
    default=_round_check_equations(*args,**kwargs)
    extended=_round_check_equations(*args,**kwargs,return_samples=True)
    assert len(default)==4 and len(extended)==5
    for before,after in zip(jax.tree.leaves(default),jax.tree.leaves(extended[:4])):
        np.testing.assert_allclose(before,after,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(extended[4][:,0,0,0],values,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(extended[4][:,1,0,0],slopes,rtol=1e-14,atol=1e-14)


def test_scalar_retention_trials_share_one_trace_and_still_change_retained_rank(monkeypatch):
    """The three inherited cuts are runtime data, with genuine rank changes."""
    import json
    from pathlib import Path
    import jax
    from gw import tangential_head_scalar as owner
    from gw import tangential_reduction as reduction
    from gw.qsgw_head import head_quadrature_rule
    jax.config.update('jax_enable_x64',True)
    def decode(v):
        if isinstance(v,dict):
            return complex(v['real'],v['imag']) if set(v)=={'real','imag'} else {k:decode(x) for k,x in v.items()}
        return [decode(x) for x in v] if isinstance(v,list) else v
    raw=decode(json.loads((Path(__file__).parents[1]/'data/ladder_head_conditioning_actions.json').read_text()))
    obs=raw['observations'];z=np.asarray(obs['z'])
    quadrature=set(map(complex,np.r_[*[1j*head_quadrature_rule(n)[0] for n in (24,48,96)]]))
    ids=np.array([i for i,p in enumerate(z[:raw['fit_prefix']]) if p not in quadrature])
    calls=[];original=reduction.reduce_tangential_pencil
    def traced(*a,**k):
        calls.append(True)
        return original(*a,**k)
    monkeypatch.setattr(reduction,'reduce_tangential_pencil',traced)
    owner._scalar_ritz_program.cache_clear()
    ranks=[]
    for cut in (1e-8,1e-10,1e-12):
        model=owner.scalar_head_ritz(z[ids],np.asarray(obs['Wc'])[ids],np.asarray(obs['dWc_ds'])[ids],
            moment_m1=obs['M1'],moment_m3=obs['M3'],gram_keep=cut)
        assert model['provenance']['gram_keep']==cut
        ranks.append(len(model['Omega_p']))
    assert len(calls)==1
    assert len(set(ranks))>1
    owner._scalar_ritz_program.cache_clear()


# ==========================================================================
# Source: tests/test_reciprocal_ritz_cpu.py
# ==========================================================================
import numpy as np


def _pencils():
    """X=diag(sqrt(gamma)) F D fixes the normalized Gram eigenspaces independently.

    F is the unitary Fourier matrix, D a positive column scaling. Omitting or
    keeping the edge multiplet selects known coordinate axes in latent space.
    """
    rng = np.random.default_rng(14831)
    physical, side = 8, 12
    fourier = np.fft.fft(np.eye(physical)) / np.sqrt(physical)
    # A budget of five begins at index 3. The first spectrum ties indices
    # 2, 3, 4 transitively. The next misses the edge tolerance of 1e-6.
    spectra = [[.2, 1, 3 * (1 - .8e-6), 3, 3 * (1 + .8e-6), 6, 7, 9],
               [.2, 1, 3 * (1 - 1.8e-6), 3, 3 * (1 + .8e-6), 6, 7, 9]]
    members, masks, references = [], [], []
    for spectrum, start in zip(spectra, (5, 3)):
        columns = np.sort(rng.choice(side, physical, replace=False))
        live = np.zeros(side, dtype=bool)
        live[columns] = True
        latent = np.zeros((physical, side), complex)
        latent[:, columns] = np.sqrt(spectrum)[:, None] * fourier * np.geomspace(.1, 10, physical)
        a = rng.normal(size=(physical, physical)) + 1j * rng.normal(size=(physical, physical))
        h = np.eye(physical) + a.conj().T @ a / physical
        c = rng.normal(size=(6, physical)) + 1j * rng.normal(size=(6, physical))
        members.append((latent.conj().T @ latent, latent.conj().T @ h @ latent, c @ latent))
        masks.append(live)
        references.append((c[:, start:], h[start:, start:]))
    return tuple(map(np.stack, zip(*members))), np.stack(masks), references


def test_budgeted_reciprocal_ritz_preserves_response_and_moments():
    import jax
    import jax.numpy as jnp
    from gw.tangential_local import _mm
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import reduce_tangential_pencil

    jax.config.update('jax_enable_x64', True)
    pencil, live, references = _pencils()
    (factors, poles, active), diagnostics, coefficients = reduce_tangential_pencil(
        tuple(map(jnp.asarray, pencil)), jnp.asarray(live), keep_budget=5, gates=gates,
        eigh=lambda a, **kwargs: jnp.linalg.eigh(a), matmul=_mm)
    assert factors.shape[-1] == coefficients.shape[-1] == poles.shape[-1] == 5
    assert np.all(diagnostics['gram_valid']) and np.all(diagnostics['retained_metric_positive'])
    assert np.all(diagnostics['ritz_eigh_finite'])
    np.testing.assert_array_equal(diagnostics['retained_rank'], [3, 5])
    # The production residual gate is normalized on the original Gram side.
    np.testing.assert_allclose(diagnostics['metric_inverse_root_residual_relative'],
                               diagnostics['metric_inverse_root_residual_fro'] / np.sqrt(live.shape[1]),
                               rtol=2e-15, atol=0)
    gram, _, output = pencil
    for parent, (c, h) in enumerate(references):
        keep = np.asarray(active[parent])
        b = np.asarray(factors[parent])[:, keep]
        w = np.asarray(poles[parent])[keep]
        y = np.asarray(coefficients[parent])[:, keep]
        np.testing.assert_allclose(output[parent] @ y, b, atol=2e-12)
        np.testing.assert_allclose(y.conj().T @ gram[parent] @ y, np.eye(len(w)), atol=2e-12)
        # The transfer and the first two numerator moments are independent of
        # eigenvector phases and bases within a repeated physical pole.
        np.testing.assert_allclose(b @ b.conj().T, c @ c.conj().T, atol=2e-8, rtol=2e-9)
        np.testing.assert_allclose((b * w) @ b.conj().T, c @ h @ c.conj().T,
                                   atol=2e-8, rtol=2e-9)
        z = .9 + .3j
        expected = c @ np.linalg.solve(z * np.eye(len(w)) - h, c.conj().T)
        np.testing.assert_allclose((b / (z - w)) @ b.conj().T, expected,
                                   atol=2e-8, rtol=2e-9)


def test_density_fit_is_invariant_under_rotation_inside_a_singular_multiplet():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from gw.tangential_reduction import _density_gram_scale

    # Equal measured output singular values, unequal latent Gram diagonals.
    # Include a singleton at another finite site, an infinity state and padding.
    x = np.array([[2., .7, .2, 1., 0.], [1., .3, 1., -.4, 0.], [.2, 2., .4, .1, 0.]], complex)
    output = np.diag([1., 1., 3., .6, 0.]).astype(complex)
    live = jnp.array([[True, True, True, True, False]])
    z = jnp.array([[1.+1j, 1.+1j, 1.4+.25j]])
    def covariance(states, outputs):
        diag = np.sum(abs(states)**2, axis=0)
        o = np.linalg.norm(outputs,axis=0)
        # H=G puts every state in one eigenspace, so every phase preserves its charge.
        g = jnp.asarray((states.conj().T @ states)[None])
        scales = np.asarray(_density_gram_scale(g, g, jnp.asarray(diag[None]), jnp.asarray(o[None]),
                                               z, live))[0]
        assert scales[0] == scales[1] and scales[-1] == 0.
        a = states * scales
        covariance = a @ a.conj().T
        # Direct physical-space construction, independent of the Gram identity.
        norm = np.array([np.mean(diag[:2]), np.mean(diag[:2]), diag[2], diag[3]])
        state = states[:,:4] / np.sqrt(norm)
        weighted = state * (o[:4] / np.sqrt(norm))
        desired = weighted @ weighted.conj().T
        np.testing.assert_allclose(covariance, desired * 4 / desired.trace(), atol=2e-13)
        return covariance

    basis = np.eye(5, dtype=complex)
    basis[:2,:2] = np.array([[1.,1j],[1j,1.]])/np.sqrt(2.)
    np.testing.assert_allclose(covariance(x, output), covariance(x@basis, output@basis),
                               rtol=5.e-12, atol=5.e-12)


def test_sampled_charge_scale_for_an_unobservable_block_and_empty_output():
    import jax
    import jax.numpy as jnp
    from gw.tangential_reduction import _density_gram_scale

    jax.config.update("jax_enable_x64", True)
    # Four parents of independent scalar states. Cases cover one dark block,
    # all-dark output, an arbitrarily weak global output scale, and all padding.
    norm2 = jnp.tile(jnp.array([1., 9., 0.]), (4, 1))
    outputs = jnp.array([[0., 3., 0.], [0., 0., 0.], [0., 3.e-130, 0.], [0., 0., 0.]])
    z = jnp.tile(jnp.array([1.+1j, 2.+1j]), (4, 1))
    live = jnp.array([[True, True, False]] * 3 + [[False, False, False]])
    g = jax.vmap(jnp.diag)(norm2).astype(jnp.complex128)
    scales = np.asarray(_density_gram_scale(g, g, norm2, outputs, z, live))
    wanted = np.array([[0., np.sqrt(2.)/3, 0.], [1., 1./3, 0.],
                       [0., np.sqrt(2.)/3, 0.], [0., 0., 0.]])
    np.testing.assert_allclose(scales, wanted, atol=1.e-15, rtol=2.e-15)


def test_reciprocal_fit_of_independent_copies_preserves_each_transfer():
    import jax
    import jax.numpy as jnp
    from gw.tangential_local import _mm
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import reduce_tangential_pencil
    jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(40231)
    energy = np.geomspace(.2, 10., 11)
    charge = rng.normal(size=(5, len(energy))) + 1j*rng.normal(size=(5, len(energy)))
    drives = rng.normal(size=(5, 8))
    drives /= np.linalg.norm(drives, axis=0)
    points = np.linspace(.3, 9., 8) + .35j
    states = (charge.conj().T @ drives) / (points[None, :] - energy[:, None])
    output = charge @ states
    deriv = -(charge @ (states / (points[None, :] - energy[:, None])))
    pencil = (states.conj().T @ states, states.conj().T @ (energy[:, None]*states), output)

    def transfer(copies):
        eye = np.eye(copies)
        repeated = tuple(jnp.asarray(np.kron(a, eye)[None]) for a in pencil)
        z = jnp.asarray(np.repeat(points, copies)[None])
        rounding = dict(points=z, rows=charge.shape[0]*copies,
                        derivative_norm=jnp.asarray(np.repeat(np.linalg.norm(deriv, axis=0), copies)[None]))
        (b, pole, keep), diag, _ = reduce_tangential_pencil(
            repeated, jnp.ones(z.shape, bool), gates=gates, keep_budget=3*copies,
            eigh=lambda a, **kwargs: jnp.linalg.eigh(a), matmul=_mm,
            density_gram=True, rounding=rounding)
        assert np.all(diag['gram_valid']) and np.sum(keep) == 3*copies
        b = np.asarray(b[0])
        return [(b / (s-np.asarray(pole[0]))) @ b.conj().T for s in (.35+.1j, 1.8j, 6+.2j)]

    one = transfer(1)
    for copies in (2, 3):
        for actual, original in zip(transfer(copies), one, strict=True):
            np.testing.assert_allclose(actual, np.kron(original, np.eye(copies)), atol=2e-11, rtol=2e-11)


def test_phase_charge_matches_resolvent_including_dark_states_and_conjugate_ports():
    """The independently evaluated output C U_a(T) X includes both conjugate port norms."""
    import jax
    import jax.numpy as jnp
    from gw.tangential_reduction import _density_gram_scale, _phase_charge_power
    jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(903)
    base = rng.normal(size=(2, 6)) + 1j*rng.normal(size=(2, 6))
    energy = np.repeat([.4, 1., 1.5, 2.1, 3.7, 5.], 2)
    # The near-equal pairs (relative splitting below 1e-6) must have one POD scale.
    charge = np.kron(base, np.diag([1., 1.+1.e-7]))
    states, points, measured = [], [], []
    for a, width in ((1.+.7j, 4), (3.+.5j, 2)):
        w = (charge / (a-energy)) @ charge.conj().T
        left, _, right_h = np.linalg.svd(w)
        right = right_h.conj().T[:, :width]
        for s, port, orth in ((a, right, right), (a.conjugate(), w @ right, left[:, :width])):
            states.append((charge.conj().T @ port)/(s-energy[:, None]))
            points.extend([s] * width)
            measured.append((s, orth))
    # An exactly charge-dark superposition and an ordinary infinite-moment state.
    dark = np.linalg.svd(charge)[2].conj().T[:, -1]
    states.append(np.column_stack((dark, charge.conj().T[:, 0])))
    finite = len(points)
    points = np.array([*points, np.inf, np.inf])
    x = np.column_stack(states)
    o = charge @ x
    g, h = x.conj().T @ x, x.conj().T @ (energy[:, None] * x)
    real_power = 0.
    for a, orth in measured:
        phase = (energy-a)/(energy-a.conjugate())
        y = o + orth @ (orth.conj().T @ ((charge*(phase-1.)) @ x))
        real_power += np.sum(abs(y)**2, axis=0)/len(measured)
    assert np.linalg.norm(o[:, finite]) < 2.e-14 and real_power[finite] > 1.e-4

    def power(gg, hh, values, nodes, live):
        return np.asarray(_phase_charge_power(*map(jnp.asarray, (gg, hh, values, nodes, live))))
    norm = np.linalg.norm(o, axis=0)
    live = np.ones(x.shape[1], bool)
    np.testing.assert_allclose(power(g, h, norm, points, live), real_power, rtol=4e-13, atol=2e-12)
    scales = np.asarray(_density_gram_scale(jnp.asarray(g[None]), jnp.asarray(h[None]),
                        jnp.asarray(g.diagonal().real[None]), jnp.asarray(norm[None]),
                        jnp.asarray(points[None, :finite]), jnp.asarray(live[None])))[0]
    np.testing.assert_allclose(scales[:finite:2], scales[1:finite:2], atol=2e-15)
    # Rescale C, or change energy units with S and a -> k(S,a), C -> sqrt(k) C.
    # WQ on a conjugate port scales with W; the infinity block scales with C.
    # X*scale must give the same normalized latent covariance in either convention.
    for c, k in ((7., 1.), (np.sqrt(13.6), 13.6)):
        incident = np.where(points.imag < 0, c*c/k, 1.)
        col = c*incident / np.where(np.isfinite(points), k, 1.)
        many = col[:, None]*col
        g2, h2, o2 = g*many, k*h*many, c*col*norm
        changed = _density_gram_scale(jnp.asarray(g2[None]), jnp.asarray(h2[None]),
                          jnp.asarray(g2.diagonal().real[None]), jnp.asarray(o2[None]),
                          jnp.asarray(k*points[None, :finite]), jnp.asarray(live[None]))
        np.testing.assert_allclose(np.asarray(changed[0])*col, scales, rtol=2e-12, atol=2e-13)
    # Introduce gaps even inside one physical site's panel. Neither a dummy node
    # nor its matrix rows may change any live state's phase average.
    mask = np.ones(len(points)+3, bool)
    mask[[1, 7, -1]] = False
    gp, hp = (np.full((len(mask), len(mask)), 8.+13j) for _ in range(2))
    gp[np.ix_(mask, mask)], hp[np.ix_(mask, mask)] = g, h
    nodes = np.full(len(mask), 8.+31j); nodes[mask] = points
    norms = np.full(len(mask), 30.); norms[mask] = norm
    padded = power(gp, hp, norms, nodes, mask)
    np.testing.assert_allclose(padded[mask], real_power, rtol=4e-13, atol=2e-12)
    np.testing.assert_array_equal(padded[~mask], 0.)


# ==========================================================================
# Source: tests/test_hessenberg_lstsq_cpu.py
# ==========================================================================
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)


def test_bucketed_prefix_full_svd_parity_breakdown_and_boundaries(monkeypatch):
    from distrib_la import local_svd as owner
    monkeypatch.setattr(owner, '_process_leg_key', lambda: 'ROCM')
    run=jax.jit(owner.lstsq_hessenberg_local)
    rng=np.random.default_rng(9831);cap=300
    for active in (0,1,7,8,9,16,17,30,300):
        h=np.zeros((cap+1,cap),complex);g=np.zeros(cap+1,complex);g[0]=1
        if active:
            block=np.triu(rng.normal(size=(active+1,active))+1j*rng.normal(size=(active+1,active)),-1)
            block *= .03  # Keep this capacity/parity control well-conditioned.
            block[:active]+=3*np.eye(active)
            h[:active+1,:active]=block
        actual=np.asarray(run(h,g,jnp.int32(active)))
        expected=np.linalg.lstsq(h,g,rcond=None)[0]
        np.testing.assert_allclose(actual,expected,rtol=3e-10,atol=3e-10)
        np.testing.assert_array_equal(actual[active:],0)
    h=np.zeros((301,300),complex);g=np.zeros(301,complex);g[0]=1
    h[:6,:5]=rng.normal(size=(6,5))+1j*rng.normal(size=(6,5));h[:,4]=h[:,1]
    np.testing.assert_allclose(run(h,g,jnp.int32(5)),np.linalg.lstsq(h,g,rcond=None)[0],rtol=2e-12,atol=2e-12)
    np.testing.assert_array_equal(run(np.zeros_like(h),g,jnp.int32(5)),0)


def test_bucket_cutoff_is_full_301_epsilon_with_inclusive_equality(monkeypatch):
    from distrib_la import local_svd as owner
    monkeypatch.setattr(owner,'_process_leg_key',lambda:'ROCM')
    h=np.zeros((301,300),complex);g=np.zeros(301,complex);eps=np.finfo(float).eps
    # A bucket-local default would wrongly keep20eps. The301eps tie must stay.
    diagonal=[1.,20*eps,600*eps,301*eps]
    h[np.arange(4),np.arange(4)]=diagonal;g[:4]=diagonal
    actual=owner.lstsq_hessenberg_local(h,g,jnp.int32(4))
    expected=np.zeros(300,complex);expected[:4]=[1,0,1,1]
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(actual,owner.lstsq_local(h,g)[0])


def test_invalid_carriers_are_not_hidden_and_other_legs_remain_bitwise(monkeypatch):
    from distrib_la import local_svd as owner
    h=np.zeros((17,16),complex);h[:3,:2]=[[2,0],[.1,3],[0,.2]]
    g=np.zeros(17,complex);g[0]=1
    for leg in ('CPU','CUDA'):
        monkeypatch.setattr(owner,'_process_leg_key',lambda:leg)
        np.testing.assert_array_equal(owner.lstsq_hessenberg_local(h,g,jnp.int32(2)),jnp.linalg.lstsq(h,g)[0])
    monkeypatch.setattr(owner,'_process_leg_key',lambda:'ROCM')
    bad=h.copy();bad[10,10]=1
    assert np.isnan(owner.lstsq_hessenberg_local(bad,g,jnp.int32(2))).all()
    badg=g.copy();badg[-1]=np.nan
    assert np.isnan(owner.lstsq_hessenberg_local(np.zeros_like(h),badg,jnp.int32(0))).all()
    for active in (-1,17):
        assert np.isnan(owner.lstsq_hessenberg_local(h,g,jnp.int32(active))).all()


def test_invalid_carriers_skip_the_svd_execution_arm(monkeypatch):
    from distrib_la import local_svd as owner
    monkeypatch.setattr(owner,'_process_leg_key',lambda:'ROCM')
    original=owner.svd_local;calls=[]

    def observed(a,*args,**kwargs):
        jax.debug.callback(lambda width:calls.append(int(width)),jnp.int32(a.shape[1]))
        return original(a,*args,**kwargs)

    monkeypatch.setattr(owner,'svd_local',observed)
    run=jax.jit(lambda h,g,k:owner.lstsq_hessenberg_local(h,g,k))
    h=np.zeros((17,16),complex);h[0,0]=2;h[1,1]=3
    g=np.zeros(17,complex);g[0]=1
    np.asarray(run(h,g,jnp.int32(2)));jax.effects_barrier()
    assert calls==[8]
    calls.clear()
    for bad_h,bad_g,active in ((h.copy(),g,2),(h.copy(),g,-1),
                               (h.copy(),g,17),(np.zeros_like(h),g.copy(),0)):
        if active==2:bad_h[10,10]=np.nan
        if active==0:bad_g[-1]=np.nan
        assert np.isnan(run(bad_h,bad_g,jnp.int32(active))).all()
        jax.effects_barrier()
        assert not calls
    np.testing.assert_array_equal(run(np.zeros_like(h),g,jnp.int32(0)),0)
    jax.effects_barrier()
    assert not calls
