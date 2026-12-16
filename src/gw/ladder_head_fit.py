"""Certified scalar head for the tangential physical density ladder.

Exact Gamma actions feed the common positive Hermite/Ritz owner. Independent
held observations may be promoted only after failure; their intervals are
then bisected and measured again. No residue pin or pole repair is applied.
"""
import numpy as np
from common.log import get_logger

HEAD_FIT_POLICY = 'ladder-scalar-Hermite-held-v2'
log=get_logger(__name__)


def _inverse_reference_site(observations,certificate,reference,held,*,agree):
    """Largest measured contribution to a failed inverse-moment integral."""
    points,xi,weights=reference
    available=[i for i,z in enumerate(points) if z in held]
    if not available:
        return None
    lookup={complex(z):i for i,z in enumerate(observations['z'])}
    indices=np.array([lookup[z] for z in points])
    delta=np.asarray(certificate['predicted_values'])-np.asarray(observations['Wc'])
    contribution=agree(abs(weights*(delta[indices]-delta[lookup[0j]])/xi**2)/np.pi)
    if not np.isfinite(contribution).all():
        raise ValueError('GATE ladder_head_reference_selection: finite inverse-moment contributions required')
    selected=max(available,key=lambda i:float(contribution[i]))
    if contribution[selected]<=0:
        return None
    return points[selected],float(contribution[selected])


def fit_ladder_head_actions(evaluate,recipe,legacy_z,*,gap,mesh=None):
    """Fit exact callback observations with bounded, measured refinement.

    ``evaluate(z)`` returns the scalar quadrature fields z/Wc/dWc_ds/vc0/M1/M3
    and optional per-point Xi tensors. The recipe owns body supports, eta,
    accuracy and the extra-site cap; no new deck control is introduced.
    """
    from common.units import RYD_TO_EV
    from .qsgw_head import head_quadrature_rule
    from .tangential_directions import _sample_point
    from .tangential_recipe import shared_real_pole_v1_r3b, shared_real_pole_gates_v1_r3b
    from .tangential_head_scalar import scalar_head_ritz,scalar_head_certificate

    if not np.isfinite(gap) or gap<=0:
        raise ValueError('GATE ladder_head_gap: a positive finite transition gap is required')
    eta=float(recipe['eta_ev'])/RYD_TO_EV
    scalar_tol=float(recipe['bank_rule_tolerance'])
    sample_tol=float(recipe['direction_cutoff'])
    static_tol=shared_real_pole_gates_v1_r3b['retained_subspace_moments']['threshold']
    cap=int(shared_real_pole_v1_r3b.get(recipe['accuracy'],
        shared_real_pole_v1_r3b['production']).get('sample_cap',
        shared_real_pole_v1_r3b['production']['sample_cap']))
    if not np.isfinite([eta,scalar_tol,sample_tol]).all() or min(eta,scalar_tol,sample_tol)<=0:
        raise ValueError('GATE ladder_head_budget: positive finite inherited accuracy budgets required')
    cache,fixed={},{}
    def agreed_max(value):
        if mesh is None:
            return np.asarray(value)
        from common.collectives import all_gather_processes
        return np.max(all_gather_processes(np.asarray(value)),axis=0)
    def observe(points):
        missing=list(dict.fromkeys(complex(z) for z in points if complex(z) not in cache))
        if not missing:
            return
        if any(not np.isfinite(z) or z.imag<0 or z.real<0 for z in missing):
            raise ValueError('GATE ladder_head_points: finite nonnegative upper-half-plane supports required')
        row=evaluate(np.asarray(missing,np.complex128))
        if not np.array_equal(np.asarray(row['z']),missing):
            raise ValueError('GATE ladder_head_points: exact callback coordinate identity required')
        for name in ('vc0','M1','M3'):
            if name in fixed and row[name]!=fixed[name]:
                raise ValueError(f'GATE ladder_head_operator: changed {name} across frequency batches')
            fixed[name]=row[name]
        if 'quadrature' in row:
            if 'quadrature' in fixed and row['quadrature']!=fixed['quadrature']:
                raise ValueError('GATE ladder_head_operator: changed quadrature receipt across batches')
            fixed['quadrature']=row['quadrature']
        for index,z in enumerate(missing):
            entry={name:np.asarray(row[name])[index] for name in ('Wc','dWc_ds')}
            if 'Xi' in row:
                entry['Xi']=np.asarray(row['Xi'])[index]
            if not all(np.isfinite(a).all() for a in entry.values()):
                raise ValueError('GATE ladder_head_observation: finite exact actions required')
            cache[z]=entry
    def fields(points):
        points=tuple(dict.fromkeys(map(complex,points)))
        return dict(fixed,z=np.asarray(points),**{name:np.asarray([cache[z][name] for z in points])
                                                for name in ('Wc','dWc_ds')})
    def moment(order,*,observe_now=True):
        xi,weights=head_quadrature_rule(order)
        points=tuple(map(complex,1j*xi))
        if observe_now:
            observe(points)
        return complex(np.sum(weights*(fields(points)['Wc']-cache[0j]['Wc'])/xi**2)/np.pi),points

    body_fit=[_sample_point(recipe,i) for i in recipe['fit_ids']]
    held=set(_sample_point(recipe,i) for i in recipe['held_ids'])
    # Gap and consumer broadening define the low-energy guard, rather than
    # this material's previously failed frequencies or another global grid.
    path=(0j,complex(gap,eta),complex(2*gap,eta))
    fit=set(map(complex,legacy_z))|set(body_fit)|set(path)
    # Guard the consumer's broadening over the existing physical support
    # geometry within the low-energy optical edge [0, 2*gap]. Above 2*gap,
    # guard midpoints along the existing smooth contour (min Im per real site)
    # rather than collapsing continuum/plasmon supports down to Im(z) = eta,
    # where a finite k-grid exposes discrete continuum spikes.
    low_sites=sorted({float(z.real) for z in fit|held if 0<z.real<=2*gap*(1+1e-12)})
    guard=(0j,*(complex(x,eta) for x in low_sites))
    midpoints={.5*(a+b):(a,b) for a,b in zip(guard[:-1],guard[1:])}
    held.update(midpoints)
    for i,point in enumerate(guard[1:],1):
        if point not in fit:
            held.add(point)
            midpoints[point]=(guard[i-1],guard[min(i+1,len(guard)-1)])
    by_x={}
    for z in fit|held:
        if z.real>2*gap*(1+1e-12) and z.imag>eta:
            x=float(z.real)
            if x not in by_x or z.imag<by_x[x].imag:
                by_x[x]=complex(z)
    contour=tuple(by_x[x] for x in sorted(by_x))
    for a,b in zip(contour[:-1],contour[1:]):
        m=.5*(a+b)
        if m not in fit and m not in held:
            midpoints[m]=(a,b);held.add(m)
    # Body and legacy fitting roles belong to their own constructions. A
    # coincident head-held coordinate stays independent in THIS pencil.
    fit.difference_update(held)
    observe(sorted(fit|held,key=lambda z:(z.real,z.imag)))
    # Batch both baseline Gauss-Legendre orders into one callback evaluation.
    observe(tuple(map(complex,1j*head_quadrature_rule(24)[0]))
            +tuple(map(complex,1j*head_quadrature_rule(48)[0])))
    inverse24,quad24=moment(24,observe_now=False)
    inverse48,quad48=moment(48,observe_now=False)
    if not np.isfinite([inverse24,inverse48]).all():
        raise ValueError('GATE ladder_head_inverse_moment: finite imaginary quadrature required')
    inverse,reference_order=inverse48,48
    quad_error=float(agreed_max(abs(inverse48-inverse24)/max(abs(inverse48),np.finfo(float).tiny)))
    if quad_error>scalar_tol:
        inverse96,quad96=moment(96)
        quad_error=float(agreed_max(abs(inverse96-inverse48)/max(abs(inverse96),np.finfo(float).tiny)))
        inverse,reference_order=inverse96,96
        if quad_error>scalar_tol:
            raise ValueError('GATE ladder_head_inverse_moment: imaginary quadrature did not converge')
    # Quadrature observations are an independent inverse-moment reference,
    # not an automatic fitting grid: near-static and near-infinity columns
    # can make the Hermite pencil ill-conditioned without adding information.
    reference_points=quad48 if reference_order==48 else quad96
    reference_xi,reference_weights=head_quadrature_rule(reference_order)
    quadrature=set(quad24)|set(quad48)|set(reference_points)
    held.update(quadrature);fit.difference_update(held)
    attempts=[];promotions=[];promotion_records=[];extra=0
    for refinement in range(cap+1):
        chosen=None;chosen_key=None
        ordered=tuple(sorted(fit,key=lambda z:(z.real,z.imag)))
        f=fields(ordered)
        observations=fields((*ordered,*sorted(held,key=lambda z:(z.real,z.imag))))
        for cut in (1e-8,1e-10,1e-12):
            model=scalar_head_ritz(f['z'],f['Wc'],f['dWc_ds'],
                moment_m1=fixed['M1'],moment_m3=fixed['M3'],gram_keep=cut,mesh=mesh)
            certificate=scalar_head_certificate(model,observations,eta_ry=eta,
                static_value=cache[0j]['Wc'],inverse_m1=inverse,mesh=mesh)
            err_local=np.asarray([certificate['sample_value_relative'],
                                  certificate['sample_slope_relative']],dtype=np.float64)
            hf_local=[float(max(np.asarray(v).max() for v in row.values()))
                      for row in certificate['high_frequency'].values()]
            packed_max=agreed_max(np.concatenate([
                err_local.ravel(),
                np.asarray([certificate['static_relative'],
                            certificate['inverse_m1_relative'],
                            *hf_local,
                            float(np.max(model['diagnostics']['reduction']['gram_condition']))],
                           dtype=np.float64),
            ]))
            n_err=err_local.size
            errors=packed_max[:n_err].reshape(err_local.shape)
            static_error=float(packed_max[n_err])
            inverse_error=float(packed_max[n_err+1])
            hf=[float(v) for v in packed_max[n_err+2:-1]]
            condition=float(packed_max[-1])
            high=max(hf)
            moment_score=max(static_error/static_tol,inverse_error/scalar_tol,high/scalar_tol)
            moments_ok=moment_score<=1
            attempt=dict(refinement=refinement,gram_keep=cut,rank=len(model['Omega_p']),
                max_sample_error=float(np.max(errors)),static=float(static_error),
                inverse_m1=float(inverse_error),high_frequency=float(high),
                high_frequency_by_moment=dict(zip(certificate['high_frequency'],map(float,hf))),
                gram_condition=condition)
            attempts.append(attempt)
            log.debug(f'ladder head: {len(ordered)} fit supports, {len(held)} held, '
                f'{len(model["Omega_p"])} poles; max value/slope error {np.max(errors):.2e}, '
                f'static {static_error:.2e}, inverse moment {inverse_error:.2e}, '
                f'HF {high:.2e} ({attempt["high_frequency_by_moment"]}), '
                f'Gram condition {condition:.2e}, keep {cut:.1e}')
            # Prefer a constraint-valid subspace when refining held samples;
            # otherwise refine from the smallest normalized moment defect.
            choice=(0,float(np.max(errors))) if moments_ok else (1,float(moment_score),float(np.max(errors)))
            if chosen_key is None or choice<chosen_key:
                chosen_key=choice;chosen=model,certificate,observations,errors,attempt
            if moments_ok and np.max(errors)<=sample_tol and held:
                model.update(sample_z=observations['z'],sample_Wc=observations['Wc'],
                    model='bse_resolvent_micro_shared_hermite_ritz',completion=True)
                model['provenance'].update(head_fit_policy=HEAD_FIT_POLICY,attempts=attempts,
                    fit_z=list(ordered),held_z=sorted(held,key=lambda z:(z.real,z.imag)),
                    moment_m1=inverse,moment_m1_unpinned=complex(np.sum(model['B_p']/model['Omega_p']**2)),
                    moment_rule=f'Gauss-Legendre order{reference_order}',moment_convergence=quad_error,
                    promotions=promotions,promotion_records=promotion_records,
                    extra_sites_used=extra,extra_site_cap=cap,
                    support_selection='failed-inverse-contribution-v1',
                    accuracy=dict(sample=sample_tol,static=static_tol,
                        inverse_m1=scalar_tol,high_frequency=scalar_tol))
                model['diagnostics'].update(certificate=certificate,
                    fit_condition=float(np.max(model['diagnostics']['reduction']['gram_condition'])),
                    fit_backward_error=float(np.max(model['diagnostics']['reduction']['retained_metric_relative'])),
                    fit_max_abs_residual=float(np.max(errors[0]*abs(observations['Wc']))))
                return model,dict(cache=cache,fields=fixed,attempts=attempts)
        model,certificate,observations,errors,attempt=chosen
        detail=(f'fit={len(fit)}, held={len(held)}, rank={attempt["rank"]}, '
            f'keep={attempt["gram_keep"]:.1e}, sample={attempt["max_sample_error"]:.3e}/{sample_tol:.1e}, '
            f'static={attempt["static"]:.3e}/{static_tol:.1e}, '
            f'inverse={attempt["inverse_m1"]:.3e}/{scalar_tol:.1e}, '
            f'HF={attempt["high_frequency_by_moment"]}/{scalar_tol:.1e}, '
            f'condition={attempt["gram_condition"]:.3e}, extra={extra}/{cap}')
        if extra>=cap:
            raise ValueError('GATE ladder_head_refinement_cap: extra-site budget exhausted; '+detail)
        # Select the largest independently MEASURED contribution to the failed
        # inverse-moment integral. This changes the subspace, never residues,
        # and uses the fitted values already returned by the shared checker.
        selected=(_inverse_reference_site(observations,certificate,
            (reference_points,reference_xi,reference_weights),held,agree=agreed_max)
            if attempt['inverse_m1']>scalar_tol else None)
        if selected is not None:
            point,contribution=selected
            held.remove(point);fit.add(point);promotions.append(point);extra+=1
            promotion_records.append(dict(point=point,reason='failed inverse-moment contribution',
                absolute_contribution=contribution))
            continue
        bad=[(float(np.max(e)),complex(z)) for z,e in zip(observations['z'],errors.T)
             if complex(z) in held and np.max(e)>sample_tol]
        if not bad:
            raise ValueError('GATE ladder_head_accuracy: no failed measured site can refine the remaining certificate; '+detail)
        # Greedy held refinement adds one support at a time. Reference nodes
        # retain other independent reference observations; a physical interval
        # gets freshly solved midpoint guards after its held site is promoted.
        point=max(bad,key=lambda pair:pair[0])[1]
        held.remove(point);fit.add(point);promotions.append(point)
        promotion_records.append(dict(point=point,reason='failed held value/slope'))
        new=[]
        if point in quadrature:
            extra+=1
        else:
            pair=midpoints.pop(point,None)
            if pair is None:
                pair=tuple(sorted(fit-{point},key=lambda z:abs(z-point))[:2])
            for a,b in ((pair[0],point),(point,pair[1])):
                midpoint=.5*(a+b)
                if midpoint not in fit and midpoint not in held:
                    midpoints[midpoint]=(a,b);held.add(midpoint);new.append(midpoint)
            extra+=len(new)
        if extra>cap:
            raise ValueError('GATE ladder_head_refinement_cap: extra-site budget exhausted; '+detail)
        observe(new)
    raise ValueError('GATE ladder_head_refinement_cap: no certified scalar head')


def build_ladder_head_fit(restart,config,meta,mesh,head_resolver,*,identity,
                          live_data=None,live_head_dipole=None,wfn=None,
                          install_head_resolver=True):
    """Prepare one physical Gamma operator and certify its tangential head.

    The locally owned prepared payload and dipole survive adaptive batches;
    no large array is captured in a cache or reloaded for each refinement.
    """
    import hashlib
    import json
    from bse.bse_gmres import (RationalKrylovPredictor,
                             harvest_z_independent_deflation)
    from bse.w_ladder import (LADDER_DEFLATION_ARNOLDI, LADDER_DEFLATION_RANK,
                              LADDER_RESPONSE_CONVENTION, _choose_gmres_batch_size,
                              prepare_ladder_head)
    from bse.head_resolvent import (build_head_rhs,head_prefactor,solve_head_tensor)
    import jax.numpy as jnp
    from common.collectives import gather_to_host
    from vcoul import CoulombGeometry,get_kernel,scalar_resolvent_head
    from .head_correction import HeadSample,HeadResponseKind
    from .qsgw_head import IterationHeadSamples
    from .tangential_head import tangential_head_plan
    from .screening_bse import _GMRES_TOL_TIGHT,_GMRES_MAX_ITER

    if str(getattr(config.head.correction,'value',config.head.correction))!='full':
        raise ValueError('GATE ladder_head_policy: the scalar fit requires the full physical head')
    if any(getattr(config.head,name,None) is not None for name in ('vhead','whead_0freq','whead_imfreq')):
        raise ValueError('GATE ladder_head_override: physical response actions cannot fit constant overrides')
    wfn=wfn if wfn is not None else head_resolver.wfn
    from file_io.onebody import resolve_onebody_path
    _paths = getattr(config, "paths", None)
    _explicit_dip = (
        str(getattr(_paths, "dipole_file", "") or "").strip()
        or str(getattr(_paths, "onebody_file", "") or "").strip()
        or None
    )
    _dip_path, _ = resolve_onebody_path(
        config.input_dir, _explicit_dip, component="dipole", legacy_name="dipole.h5", mesh=mesh,
    )
    if live_data is not None:
        head_dipole_kw = (
            dict(live_head_dipole=live_head_dipole)
            if live_head_dipole is not None else
            dict(head_dipole_path=str(_dip_path),
                 head_n_occ=int(meta.nelec))
        )
        operator,data,dipole,delta=prepare_ladder_head(None,mesh,
            input_file=config.input_file,include_w=True,
            data=live_data,**head_dipole_kw)
    else:
        operator,data,dipole,delta=prepare_ladder_head(str(restart),mesh,
            input_file=config.input_file,head_dipole_path=str(_dip_path),
            head_n_occ=int(meta.nelec),include_w=True)
    rhs=build_head_rhs(dipole,operator.sh,physical_branches=True)
    nk=int(meta.nk_tot)
    pref=head_prefactor(float(meta.cell_volume),nk,int(wfn.nspin),int(meta.nspinor_wfnfile))
    grid=tuple(int(data[k]) for k in ('nkx','nky','nkz'))
    eps_c=np.asarray(gather_to_host(data['eps_c']))[:,:int(data['n_cond'])]
    eps_v=np.asarray(gather_to_host(data['eps_v']))[:,:int(data['n_val'])]
    gap=float(np.min(eps_c.min(axis=1)-eps_v.max(axis=1)))
    geometry=CoulombGeometry.from_wfn(wfn)
    kernel=get_kernel(config.sys_dim)
    tensors,solves={},[]
    symmetric=lambda a:.5*(np.asarray(a)+np.swapaxes(np.asarray(a),-1,-2))
    # Harvest one z-independent two-level deflation basis on the Gamma head
    # operator using 6 exact R/A-split dipole seeds [(d_x,0),(d_y,0),(d_z,0),
    # (0,d_x*),(0,d_y*),(0,d_z*)] (breaks C-parity lock-in AND deflates all 3
    # degenerate polarizations in ~22 batched matvecs), and keep one persistent
    # Rational-Krylov predictor + fixed batch_size across all evaluate(z) calls.
    import time as _time
    import jax
    from common import timing as _timing
    from common.production_report import emit_milestone
    _t_lh = _time.perf_counter()
    _t_hd0 = _time.perf_counter()
    with _timing.section("gw_jax.ladder_head_deflation"):
        _z_half = jnp.zeros_like(rhs[0])
        _head_seeds = jax.lax.with_sharding_constraint(
            jnp.concatenate([
                jnp.stack([rhs[0], _z_half], axis=0),
                jnp.stack([_z_half, rhs[1]], axis=0),
            ], axis=1),
            operator.sh.X_full,
        )
        head_defl, _, _head_defl_info = harvest_z_independent_deflation(
            operator.matvec, operator.diag_h, operator.operands_fn(data),
            _head_seeds,
            n_arnoldi=max(LADDER_DEFLATION_ARNOLDI, 2 * LADDER_DEFLATION_RANK),
            rank=LADDER_DEFLATION_RANK, return_info=True)
        del _z_half, _head_seeds
    _t_hdefl = _time.perf_counter() - _t_hd0
    from lxkit import memory as _lx_memory
    _p_tot = max(1, int(mesh.size))
    _rhs_bytes = max(1, int(rhs.size * rhs.dtype.itemsize) // _p_tot)
    if _lx_memory.run():
        from runtime.aot_memory import agreed_chunk
        _room_h = int(agreed_chunk(int(_lx_memory.room(bucketed=False))))
        _budget_h = min(1 << 30, max(0, _room_h // 6))
    else:
        _budget_h = 1 << 30
    _max_head_anc = min(24, _budget_h // _rhs_bytes)
    head_pred = (RationalKrylovPredictor(rhs, max_anchors=_max_head_anc)
                 if _max_head_anc >= 1 else None)
    _b_cap = _choose_gmres_batch_size(data, mesh, 96, cap=96)
    _head_batch_size = 3 * max(1, _b_cap // 3)

    def evaluate(z):
        log.debug(f'ladder head: solving {len(z)} Gamma frequencies with exact response actions')
        result=solve_head_tensor(operator,data,dipole,z,pref=pref,
            max_iter=_GMRES_MAX_ITER,tol=_GMRES_TOL_TIGHT,rhs=rhs,
            arm='micro_reducible_bse',delta_cvk=delta,
            with_slope=True,with_moments=not tensors,
            deflation=head_defl,predictor=head_pred,with_reflection=False,
            batch_size=_head_batch_size)
        if (not np.isfinite(result.resids).all() or np.max(result.resids)>_GMRES_TOL_TIGHT
                or np.max(result.iters)>=_GMRES_MAX_ITER):
            raise ValueError('GATE ladder_head_solve: exact value/slope/reflection tolerance not met')
        xi,reflected=symmetric(result.xi),symmetric(result.xi_minus_z)
        norm=max(float(np.max(abs(xi))),np.finfo(float).tiny)
        even=float(np.max(abs(xi-reflected))/norm)
        if not np.isfinite(even) or even>2e-6:
            raise ValueError('GATE ladder_head_evenness: physical even-s response required')
        if not tensors:
            tensors.update({name:symmetric(a) for name,a in result.moments.items()})
            odd=[np.linalg.norm(tensors[a])/max(np.linalg.norm(tensors[b]),np.finfo(float).tiny)
                 for a,b in (('M0','M1'),('M2','M3'))]
            if not np.isfinite(odd).all() or max(odd)>2e-6:
                raise ValueError('GATE ladder_head_odd_moments: physical even-s response required')
        for point,tensor in zip(z,xi):
            if point.real==0:
                largest=float(np.linalg.eigvalsh(.5*(tensor+tensor.conj().T)).max())
                if not np.isfinite(largest) or largest>2e-6*norm:
                    raise ValueError('GATE ladder_head_sign: imaginary-axis response must be negative semidefinite')
        fields=scalar_resolvent_head(kernel,geometry,grid,
            dict(Xi=xi,dXi_ds=symmetric(result.d_xi_ds),moments=tensors),
            analytic_sphere=bool(getattr(config.head,'analytic_q0_sphere',config.head.head_minibz_average)))
        solves.append(dict(count=len(z),max_residual=float(np.max(result.resids)),
            max_iterations=int(np.max(result.iters)),evenness=even))
        return dict(fields,z=np.asarray(z),Xi=xi)

    with _timing.section("gw_jax.ladder_head_fit"):
        plan=tangential_head_plan(config,meta.tangential_recipe,material_class='insulator')
        try:
            model,state=fit_ladder_head_actions(evaluate,meta.tangential_recipe,plan,gap=gap,mesh=mesh)
        finally:
            if head_pred is not None:
                head_pred.clear()
            head_defl = None
    cache=state['cache'];bare=state['fields']['vc0']
    samples=tuple(HeadSample(vc0=complex(bare),wcoul0=complex(bare+row['Wc']),
        source='bse_resolvent_micro_shared_hermite',omega=z,S_cart=row['Xi'],
        response_kind=HeadResponseKind.MICRO_REDUCIBLE) for z,row in cache.items())
    if install_head_resolver and head_resolver is not None:
        head_resolver.install_samples(samples)
    point_hash=hashlib.sha256(np.asarray([[z.real,z.imag] for z in cache],dtype='<f8').tobytes()).hexdigest()
    head_identity=dict(identity,head_fit_policy=HEAD_FIT_POLICY,head_support_sha256=point_hash,
        head_gmres_tol=_GMRES_TOL_TIGHT,head_gmres_cap=_GMRES_MAX_ITER)
    # Keep all policy/support controls explicit even though the body restart
    # is reusable: every head is rebuilt/certified on the current operator.
    head_identity['head_accuracy_sha256']=hashlib.sha256(json.dumps(
        model['provenance']['accuracy'],sort_keys=True).encode()).hexdigest()
    model['provenance'].update(head_identity=head_identity,solves=solves,
        response_convention=LADDER_RESPONSE_CONVENTION,quadrature=state['fields']['quadrature'])
    _last_att = (state.get('attempts') or [{}])[-1]
    _max_res = max((s['max_residual'] for s in solves), default=0.0)
    _max_it = max((s['max_iterations'] for s in solves), default=0)
    _cert = (model.get('diagnostics') or {}).get('certificate') or {}
    _prov = model.get('provenance') or {}
    _acc = _prov.get('accuracy') or {}
    _val_errs = _cert.get('sample_value_relative') or ()
    _slp_errs = _cert.get('sample_slope_relative') or ()
    _val_max = float(max(_val_errs)) if _val_errs else float(_last_att.get('max_sample_error', 0.0))
    _slp_max = float(max(_slp_errs)) if _slp_errs else float(_last_att.get('max_sample_error', 0.0))
    _hf_by = _last_att.get('high_frequency_by_moment') or {}
    _m1_err = float(_hf_by.get('M1', _last_att.get('high_frequency', 0.0)))
    _m3_err = float(_hf_by.get('M3', _last_att.get('high_frequency', 0.0)))
    _samp_tol = float(_acc.get('sample', 0.0) or 0.0)
    _stat_tol = float(_acc.get('static', 1e-10) or 1e-10)
    _m_tol = float(_acc.get('inverse_m1', 0.0) or 0.0)
    _hf_tol = float(_acc.get('high_frequency', _m_tol) or 0.0)
    _gl_rule = str(_prov.get('moment_rule') or 'GL')
    _gl_conv = float(_prov.get('moment_convergence', 0.0) or 0.0)
    _wc0 = float(complex(cache[0j]['Wc']).real) if 0j in cache else 0.0
    _vc0 = float(complex(bare).real)
    emit_milestone(
        "Certified ladder q->0 scalar head",
        elapsed_s=_time.perf_counter() - _t_lh,
        details=(
            ("poles", f"K = {len(model['Omega_p'])} ({len(_prov.get('fit_z', ()))} fit, "
                      f"{len(_prov.get('held_z', ()))} held, "
                      f"{len(_prov.get('promotions', ()))} promoted); "
                      f"<v> = {_vc0:.1f}, W_h^c(0) = {_wc0:.1f} Ry*bohr^3"),
            ("value / slope", f"held W_c(z) {_val_max:.2e}, dW_c/ds {_slp_max:.2e}"
                              + (f" (tol {_samp_tol:.0e}; exciton dispersion)" if _samp_tol else " (exciton dispersion)")),
            ("static W_h^c(0)", f"rel err {float(_last_att.get('static', 0.0)):.2e} "
                                f"(tol {_stat_tol:.0e}; on-shell head Sigma)"),
            ("inverse M_-1", f"rel err {float(_last_att.get('inverse_m1', 0.0)):.2e} "
                             f"({_gl_rule}, quad {_gl_conv:.1e}; controls dSigma/dw & Z)"),
            ("high-freq M1/M3", f"M_1 {_m1_err:.2e} (f-sum 1/z^2), M_3 {_m3_err:.2e} (1/z^4)"
                                + (f" (tol {_hf_tol:.0e})" if _hf_tol else "")),
            ("Ritz Gram", f"cond {float(_last_att.get('gram_condition', 0.0)):.2e} "
                          f"(keep {float(_last_att.get('gram_keep', 0.0) or 0.0):.0e}), passive, no PSD repair"),
            ("GMRES", f"tol {_GMRES_TOL_TIGHT:.0e}, B={_head_batch_size}, "
                      f"defl {_head_defl_info['r_keep']}/{_head_defl_info['rank']} ({_t_hdefl:.2f} s), "
                      f"{len(solves)} batches, max {_max_it}/{_GMRES_MAX_ITER} iters, "
                      f"max rel res {_max_res:.2e} [PASS]"),
        ),
    )
    return IterationHeadSamples(omegas=tuple(cache),samples=samples,
        sigma_energies_ry=np.empty((0,0)),sigma_occupations=np.empty((0,0)),
        efermi_ry=0.,scalar_model=model)
