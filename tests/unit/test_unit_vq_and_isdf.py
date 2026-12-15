"""Consolidated LORRAX test suite: ``tests/unit/test_unit_vq_and_isdf.py``.

Covers: test_vq_local_mu_fit_cpu, test_vq_sharded_payload_cpu, test_isdf_one_leg_owned_rows_cpu, test_current_fit_basis_tolerance, test_lr_device_producer_cpu, test_lr_owned_rows_cpu, test_parent_psi_capacity_cpu, test_parent_psi_lattice_cpu.
"""

# ==========================================================================
# Source: tests/test_vq_local_mu_fit_cpu.py
# ==========================================================================
import numpy as np
import pytest
from contextlib import nullcontext
import re
import os
import subprocess
import sys

import runtime
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


def _assert_evaluator_hlo(text,mu,ng,stencil_shape):
    # Parameter 2 is the public evaluator's small q-stencil matrix pinvF.
    stencil_parameters={line for line in text.split('ENTRY ',1)[1].splitlines()
        if re.search(r'\bparameter\(2\)',line) and
        f'c128[{",".join(map(str,stencil_shape))}]' in line}
    for line in text.splitlines():
        if line in stencil_parameters:
            continue
        for dimensions in re.findall(r'=\s*c128\[([0-9,]*)\]',line):
            shape=tuple(map(int,dimensions.split(','))) if dimensions else ()
            assert shape not in ((mu,ng),(ng,mu)), 'evaluator materialized a global mu/G factor'


def _assert_local(array, expected, *, rtol=2e-11, atol=2e-11, zero_from=None):
    """Compare only addressable output tiles, also usable by the MPI proof."""
    for shard in array.addressable_shards:
        actual=np.asarray(shard.data)
        np.testing.assert_allclose(actual, expected[shard.index], rtol=rtol, atol=atol)
        assert np.isfinite(actual).all()
        if zero_from is not None:
            for axis in (-2,-1):
                idx=shard.index[axis]
                start=idx.start or 0
                keep=[slice(None)]*actual.ndim
                keep[axis]=slice(max(0,zero_from-start),None)
                np.testing.assert_array_equal(actual[tuple(keep)],0)


def check_device_placement(monkeypatch, mesh):
    """Both existing global arrays and local device seeds stay off the host."""
    from common.collectives import device_put_process_local
    host=(np.arange(8*mesh.devices.size).reshape(8,mesh.devices.size)+.25j).astype(complex)
    face=NamedSharding(mesh,P(None,('x','y')))
    global_array=device_put_process_local(host,face)
    local_array=jax.device_put(host,jax.local_devices()[0])
    original_asarray,original_array=np.asarray,np.array
    def forbid(fn):
        def call(a,*args,**kw):
            if isinstance(a,jax.Array):
                raise AssertionError('device placement attempted a host payload')
            return fn(a,*args,**kw)
        return call
    with monkeypatch.context() as guard:
        guard.setattr(np,'asarray',forbid(original_asarray))
        guard.setattr(np,'array',forbid(original_array))
        results=[device_put_process_local(a,sh) for a in (global_array,local_array)
                 for sh in (face,NamedSharding(mesh,P()))]
    for a in results:
        _assert_local(a,host,rtol=0,atol=0)
    # The host-array contract remains exact, including its scalar shape.
    _assert_local(device_put_process_local(host,face),host,rtol=0,atol=0)
    scalar=device_put_process_local(np.array(.25),NamedSharding(mesh,P()))
    assert scalar.shape==()


def test_device_placement_avoids_host_conversion_for_addressable_mesh(monkeypatch):
    if jax.device_count()<4:
        pytest.skip('requires four virtual CPU devices')
    mesh=Mesh(np.asarray(jax.devices()[:4]).reshape(2,2),('x','y'))
    check_device_placement(monkeypatch,mesh)


@pytest.mark.parametrize('side,face_route,extra_q',
    [(2,False,0),(3,False,0),(2,True,0),(3,True,0),(2,False,1),(3,False,1)])
def test_clean_fit_and_evaluator_keep_only_local_centroid_columns(monkeypatch, side, face_route, extra_q):
    if jax.device_count() < side**2:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side**2]).reshape(side, side), ('x', 'y'))
    check_clean_fit_and_evaluator(monkeypatch, mesh, face_route, reference=True, extra_q=extra_q)


def check_clean_fit_and_evaluator(monkeypatch, mesh, face_route, *, reference=False, extra_q=0):
    """Shared tiny identity; a native MPI proof supplies its actual runtime mesh."""
    from bse import vq_interp as V
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from runtime.padding import padded_mu_extent
    side=int(mesh.shape['x'])
    physical = 13
    mu = int(padded_mu_extent(physical, mesh))
    nq, ng = side**2+extra_q, 7
    rng = np.random.default_rng(516+side)
    gs = np.array([[0,1,-1,0,0,1,-1], [0,0,0,1,-1,1,-1], [0]*ng])
    qfr = np.array([[i/side, j/side, 0.] for i in range(side) for j in range(side)])
    if extra_q:
        qfr=np.vstack((qfr,[[.17*(i+1),.11*(i+1),0.] for i in range(extra_q)]))
    rmu = np.pad(rng.random((physical,3)), ((0,mu-physical),(0,0)))
    z = np.pad(rng.normal(size=(nq,physical,ng))+1j*rng.normal(size=(nq,physical,ng)),
               ((0,0),(0,mu-physical),(0,0)))
    clean_z=z.copy()
    z[:,physical:]=np.nan
    clean_rmu=rmu.copy()
    rmu[physical:]=np.nan
    c = rng.normal(size=(nq,physical,physical))+1j*rng.normal(size=(nq,physical,physical))
    c = c@c.conj().transpose(0,2,1)+np.eye(physical)
    c = np.pad(c,((0,0),(0,mu-physical),(0,mu-physical)))
    vr = 2.+rng.random((nq,ng))
    vl = .3+.2*rng.random((nq,ng))
    bvec = np.diag([.4,.4,.2])
    zx = dict(nq=nq,n_mu=mu,n_mu_logical=physical,ngkmax=ng,qfr=qfr,
              rmu_frac=rmu,bvec=bvec,celvol=100.,zeta_cutoff=50.,
              adot=np.eye(3),kgrid=np.array([side,side,1]))
    layouts=[]
    class Zeta:
        def read_q_slab(self, offset, count, *, sharding):
            layouts.append(sharding.spec)
            return device_put_process_local(z[offset:offset+count], sharding)
    zx['ZG']=Zeta()
    monkeypatch.setattr(V,'lr_gset',lambda *_a,**_k:gs)
    monkeypatch.setattr(V,'_sphere_slot',lambda _z,q,g:np.arange(ng))
    monkeypatch.setattr(V,'v_sphere_padded',lambda _z,kind=None,**_k:vl if kind else vr)
    monkeypatch.setattr(V,'v_slab_on_set',lambda _z,q,g,**_k:vl[np.argmin(np.linalg.norm(qfr-q,axis=1))])
    import distrib_la
    plan=distrib_la.plan
    monkeypatch.setattr(V,'linalg_plan',lambda op,m,**kw:plan(op,m,**dict(kw,backend='off')))
    from lxkit import memory
    admission=memory.admit
    def choose(label,choices,*a,**kw):
        if label.startswith('BSE V(q) coarse chunk'):
            return 'face' if face_route else 'q-batched'
        return admission(label,choices,*a,**kw)
    monkeypatch.setattr(memory,'admit',choose)
    from runtime import aot_memory
    original_price=aot_memory.compiled_price
    fit_hlos=[]
    clean_hlos=[]
    def complex_sizes(text,*,parameters=False):
        if parameters:
            text=text.split('ENTRY ',1)[1]
        return [int(np.prod(tuple(map(int,s.split(','))) if s else (),dtype=np.int64))
                for line in text.splitlines() if not parameters or 'parameter(' in line
                for s in re.findall(r'=\s*c128\[([0-9,]*)\]',line)]
    def record_price(*a,**kw):
        if kw.get('source')=='VQ fit-column reshard and logical mask':
            text=kw['compiled'].as_text()
            largest=max(complex_sizes(text))
            local_argument=max(complex_sizes(text,parameters=True))
            assert largest<=local_argument, 'fit reshard materialized a global form-factor stack'
            fit_hlos.append(dict(largest_complex_elements=int(largest),
                                 largest_argument_elements=local_argument,
                                 all_gather_count=text.count('all-gather('),
                                 all_to_all_count=text.count('all-to-all(')))
        if kw.get('source')=='VQ q-owner cleaning and face output':
            text=kw['compiled'].as_text()
            largest=max(complex_sizes(text))
            local_argument=max(complex_sizes(text,parameters=True))
            assert largest<=local_argument, 'cleaning materialized a global matrix stack'
            clean_hlos.append(dict(largest_complex_elements=int(largest),
                                   largest_argument_elements=local_argument,
                                   all_gather_count=text.count('all-gather('),
                                   all_to_all_count=text.count('all-to-all(')))
        return original_price(*a,**kw)
    monkeypatch.setattr(aot_memory,'compiled_price',record_price)
    face=NamedSharding(mesh,P(None,'x','y'))
    original_asarray=np.asarray
    def local_only(value,*a,**kw):
        if isinstance(value,jax.Array) and value.ndim>=2 and len(value.sharding.device_set)>1:
            raise AssertionError('production interpolation attempted a global device-to-host copy')
        return original_asarray(value,*a,**kw)
    monkeypatch.setattr(np,'asarray',local_only)
    def forbidden(*_a,**_kw):
        raise AssertionError('production interpolation attempted a global host gather')
    monkeypatch.setattr(V,'_to_host',forbidden)
    from common import collectives
    original_get=jax.device_get
    def get_local(a,*args,**kw):
        if any(isinstance(v,jax.Array) and v.ndim>=2 and len(v.sharding.device_set)>1
               for v in jax.tree.leaves(a)):
            forbidden()
        return original_get(a,*args,**kw)
    monkeypatch.setattr(jax,'device_get',get_local)
    monkeypatch.setattr(collectives,'gather_to_host',forbidden)
    with F.xla_reference() if reference else nullcontext():
        prep=V.prepare_coarse(zx,device_put_process_local(c,face),mesh,
                              q_chunk=side**2,keep_host_mirrors=False,degrees={0:1})
    assert prep['S'] is prep['V_SRc_np'] is None
    owned=NamedSharding(mesh,P(None,None,('x','y'))).addressable_devices_indices_map((nq,ng,mu))
    assert set(prep['Fch'])=={(idx[-1].start or 0,idx[-1].stop or mu) for idx in owned.values()}
    assert all(a.shape==(nq,ng,mu//side**2) for a in prep['Fch'].values())
    # Independent Tikhonov cleaning and sphere split before polynomial fitting.
    expected_f=np.zeros((nq,mu,ng),complex)
    expected_sr=np.zeros((nq,mu,mu),complex)
    for q in range(nq):
        lam,u=np.linalg.eigh(c[q])
        g=lam**2/(lam**2+(V.EPS_TIK*lam.max())**2)
        s=(u*g)@u.conj().T
        expected_f[q]=np.exp(2j*np.pi*clean_rmu@(qfr[q,:,None]+gs))*(s@clean_z[q])
        expected_sr[q]=s.conj()@((clean_z[q].conj()*(vr[q]-vl[q]))@clean_z[q].T)@s.conj()
    for (lo,hi),a in prep['Fch'].items():
        np.testing.assert_allclose(a,expected_f[:,lo:hi].transpose(0,2,1),rtol=2e-11,atol=2e-11)
        np.testing.assert_array_equal(a[...,max(physical-lo,0):] if hi>physical else a[...,:0],0)
    _assert_local(prep['V_SRc'],expected_sr,rtol=2e-10,atol=2e-10)

    # The independent polynomial system uses only physical rows, extended by zero.
    des=V.lr_design_blocks(zx,prep,degrees={0:1})
    coeff=V.fit_lr_model(des)
    packed=V.pack_coeffs(des,coeff)
    assert all(a.sharding.spec==P(None,('x','y')) for a in packed)
    ata=np.zeros((3,3));aty=np.zeros((3,mu),complex)
    for q in range(nq):
        xy=(bvec.T@(qfr[q,:,None]+gs))[:2]/(2*V.ALPHA)
        # _poly_spec(1) orders the monomials by total degree, then x power.
        phi=np.array([np.ones(ng),xy[1],xy[0]]).T
        ata+=phi.T@(vl[q,:,None]*phi)
        aty+=phi.T@(vl[q,:,None]*expected_f[q].T)
    expected_coeff=np.linalg.solve(ata+V.RIDGE*np.trace(ata)/3*np.eye(3),aty)
    _assert_local(packed[0],expected_coeff)
    assert all(block.shape[-1]==mu//side**2 for block in des['AtY'][0].values())
    for excluded in (0,nq-1):
        got=V.pack_coeffs(des,V.fit_lr_model(des,exclude=excluded))[0]
        a=np.zeros((3,3));y=np.zeros((3,mu),complex)
        for q in range(nq):
            if q==excluded:
                continue
            xy=(bvec.T@(qfr[q,:,None]+gs))[:2]/(2*V.ALPHA)
            phi=np.array([np.ones(ng),xy[1],xy[0]]).T
            a+=phi.T@(vl[q,:,None]*phi)
            y+=phi.T@(vl[q,:,None]*expected_f[q].T)
        _assert_local(got,np.linalg.solve(
            a+V.RIDGE*np.trace(a)/3*np.eye(3),y),rtol=2e-11,atol=2e-11)

    target=np.array([.117,.083,0.])
    pinv=V.stencil_pinv(qfr,V.stencil_r7(zx))
    evaluator=V.make_eval_vq(zx,prep,des,mesh,mu)
    out=evaluator(target,prep['V_SRc'],pinv,packed)
    text=evaluator.lower(target,prep['V_SRc'],pinv,packed).compile().as_text()
    # pinvF is intentionally small replicated q-stencil geometry. At P64
    # its (nR=7,nq=64) shape can coincide with (G=7,mu=64); identify that
    # input by its actual argument position, not by a shape exemption.
    _assert_evaluator_hlo(text,mu,ng,pinv.shape)
    xy=(bvec.T@(target[:,None]+gs))[:2]/(2*V.ALPHA)
    phi=np.array([np.ones(ng),xy[1],xy[0]]).T
    m=(phi@expected_coeff).T
    k=bvec.T@(target[:,None]+gs);k2=(k*k).sum(0);zc=np.pi/bvec[2,2]
    weights=8*np.pi/k2*(1-np.exp(-zc*np.linalg.norm(k[:2],axis=0))*np.cos(k[2]*zc))
    weights*=np.exp(-k2/(4*V.ALPHA**2))/zx['celvol']
    a=np.exp(-2j*np.pi*clean_rmu@(target[:,None]+gs))*m*np.sqrt(weights)
    w=np.exp(-2j*np.pi*target@V.stencil_r7(zx).T)@pinv
    expected=np.einsum('q,qmn->mn',w,expected_sr)+a.conj()@a.T
    _assert_local(out,expected,rtol=2e-10,atol=2e-10,zero_from=physical)
    assert layouts
    return dict(route='face' if face_route else 'q-batched',n_mu=mu,n_mu_logical=physical,
                n_q=nq,n_G_physical=ng,
                local_form_factor_bytes=sum(a.nbytes for a in prep['Fch'].values()),
                largest_mu_block=max(hi-lo for lo,hi in prep['Fch']),
                fit_hlo=fit_hlos,
                cleaning_hlo=clean_hlos,
                host_global_copies_forbidden=True,
                output_sharding=str(out.sharding),coefficient_sharding=str(packed[0].sharding))


def test_interpolation_diagnostics_refuse_before_large_materialization():
    from bse import vq_interp as V
    huge=dict(nq=100,n_mu=100000,ngkmax=10)
    with pytest.raises(ValueError,match='fixed diagnostic limit'):
        V.prepare_coarse(huge,None,Mesh(np.asarray(jax.devices()[:1]).reshape(1,1),('x','y')))


def test_p64_stencil_metadata_is_distinct_from_a_global_form_factor():
    stencil='ENTRY main {\n %pinv = c128[7,64] parameter(2)\n}'
    _assert_evaluator_hlo(stencil,64,7,(7,64))
    with pytest.raises(AssertionError,match='global mu/G'):
        _assert_evaluator_hlo(stencil+'\n %factor = c128[64,7] transpose(%pinv)',64,7,(7,64))
    code=r'''
import importlib.util,numpy as np,jax,pytest
from jax.sharding import Mesh
s=importlib.util.spec_from_file_location('mu_identity','tests/unit/test_unit_vq_and_isdf.py')
t=importlib.util.module_from_spec(s);s.loader.exec_module(t)
mesh=Mesh(np.asarray(jax.devices()).reshape(8,8),('x','y'))
with pytest.MonkeyPatch.context() as p:
 t.check_clean_fit_and_evaluator(p,mesh,False,reference=True)
'''
    env=dict(os.environ,JAX_PLATFORMS='cpu',XLA_FLAGS='--xla_force_host_platform_device_count=64')
    run=subprocess.run([sys.executable,'-c',code],env=env,text=True,capture_output=True,timeout=180)
    assert run.returncode==0,run.stdout+run.stderr


# ==========================================================================
# Source: tests/test_vq_sharded_payload_cpu.py
# ==========================================================================
import jax
import numpy as np
import pytest
import re
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('side,ns', ((2, 1), (2, 2), (3, 1), (3, 2)))
def test_coarse_payload_never_mirrors_wavefunctions_to_host(monkeypatch, side, ns):
    from file_io import restart_bundle as rb
    from common import collectives
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    nk, logical_bands, disk_bands, logical_mu = 3, 3, 6, 13
    carrier = -(-logical_mu // (side*side)) * (side*side)
    shape = (nk, disk_bands, ns, carrier)
    values = np.arange(np.prod(shape)).reshape(shape) / 100 + .1j
    values[:, logical_bands:] = np.nan
    values[..., logical_mu:] = np.nan
    stored = jax.device_put(values, NamedSharding(mesh, P(None, None, None, 'x')))
    energy = np.arange(nk*disk_bands).reshape(nk, disk_bands) / 10
    monkeypatch.setattr(rb, 'read_metadata', lambda _:
        dict(logical_band_count=logical_bands, centroid_count=logical_mu,
             grid=np.array([3, 1, 1]), energies=energy,
             band_window=np.array([7, 8, 8, 9, 10]), screened_ready=True))
    requested_bands = []

    def read_wavefunctions(filename, input_file, selected_mesh, *, bands=None):
        assert selected_mesh is mesh
        requested_bands.append(None if bands is None else tuple(bands))
        return stored if bands is None else stored[:, :len(bands)]

    reads = []
    bank = jax.device_put(np.zeros((nk, carrier, carrier), complex),
                         NamedSharding(mesh, P(None, 'x', 'y')))

    def interaction(filename, kind, selected_mesh):
        assert selected_mesh is mesh
        reads.append(kind)
        return bank

    monkeypatch.setattr(rb, 'read_wavefunctions', read_wavefunctions)
    monkeypatch.setattr(rb, 'read_interaction', interaction)
    original_asarray, original_get, original_jit = np.asarray, jax.device_get, jax.jit
    programs = []

    def observe_jit(function, **kwargs):
        program = original_jit(function, **kwargs)
        if function.__name__ == 'canonical':
            programs.append(program)
        return program

    monkeypatch.setattr(jax, 'jit', observe_jit)

    def no_array_conversion(value, *a, **kw):
        if isinstance(value, jax.Array) and value.ndim >= 3:
            raise AssertionError('production payload converted a large device array to host')
        return original_asarray(value, *a, **kw)

    def no_device_get(value):
        if any(isinstance(v, jax.Array) and v.ndim >= 3 for v in jax.tree.leaves(value)):
            raise AssertionError('production payload device_get of a large array')
        return original_get(value)

    with monkeypatch.context() as guard:
        guard.setattr(np, 'asarray', no_array_conversion)
        guard.setattr(jax, 'device_get', no_device_get)
        guard.setattr(collectives, 'gather_to_host', lambda *_a, **_kw:
                      (_ for _ in ()).throw(AssertionError('large payload gather')))
        general = rb.read_coarse_interactions('restart', 'deck', mesh)
        general['psi'].block_until_ready()
        prior_reads = tuple(reads)
        pure = rb.read_coarse_interactions('restart', 'deck', mesh,
                                           include_interactions=False)
        pure['psi'].block_until_ready()
        assert tuple(reads) == prior_reads and 'Vqmunu' not in pure and 'W0' not in pure
    assert reads == ['bare', 'screened']
    assert requested_bands == [(0, 1, 2), (0, 1, 2)]
    for payload in (pure, general):
        psi = payload['psi']
        assert isinstance(psi, jax.Array)
        assert psi.shape == (nk, logical_bands, ns, carrier)
        assert psi.sharding.spec == P(None, None, None, ('x', 'y'))
        assert all(s.data.shape[-1] == carrier//(side*side) for s in psi.addressable_shards)
        assert payload['n_mu_logical'] == logical_mu
        got = np.asarray(psi)  # explicit tiny test oracle, outside the production guard
        np.testing.assert_array_equal(got[..., :logical_mu],
                                      values[:, :logical_bands, :, :logical_mu])
        assert np.isfinite(got).all() and not np.any(got[..., logical_mu:])
        np.testing.assert_array_equal(payload['enk'], energy[:, :logical_bands])
    assert general['Vqmunu'] is bank and general['W0'] is bank
    for program in programs:
        hlo = program.lower(stored[:, :logical_bands]).compile().as_text()
        assert 'all-gather(' not in hlo
        assert re.search(r'c128\[[^\]]*,13\]', hlo) is None


# ==========================================================================
# Source: tests/test_isdf_one_leg_owned_rows_cpu.py
# ==========================================================================
from types import SimpleNamespace
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import runtime
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
jax.config.update('jax_enable_x64', True)


def _tables(mesh, single, local):
    physical=65
    nmu=-(-physical//mesh.size)*mesh.size
    eye=np.eye(3,dtype=int)
    spatial=np.array([eye,-eye])
    mats=np.concatenate((spatial,-spatial))
    integers=np.array([[0,0,0]]) if single else np.array([[i,0,0] for i in range(5)])
    parents=np.array([[0,0,0]]) if single else np.array([[0,0,0],[1,0,0],[2,0,0]])
    idx=np.array([0]) if single else np.array([0,1,2,2,1])
    rows=np.array([3]) if single else np.array([3,0,0,1,2])
    grid=(1,1,1) if single else (5,1,1)
    sym=SimpleNamespace(kvecs_asints=integers,q_irr_kgrid_int=parents,irr_idx_q=idx,
        sym_matrices=spatial,sym_mats_k=mats,translations=np.array([[0.,0.,0.],[.5*np.pi,0.,0.]]))
    sym.cartesian_action=lambda selected,**_kw:mats[np.asarray(selected)]
    q=parents/np.array(grid)
    perm=np.tile(np.arange(nmu,dtype=np.int32),(4,1))
    if local:
        width=nmu//int(mesh.shape['x'])
        for lo in range(0,physical,width):
            hi=min(physical,lo+width)
            perm[1,lo:hi]=np.arange(lo,hi)[::-1]
    else:
        perm[1,:physical]=np.arange(physical)[::-1]
    perm[3]=perm[1]
    rng=np.random.default_rng(195+int(mesh.size)+int(single))
    wraps=np.zeros((4,nmu,3),int)
    wraps[1,:physical]=rng.integers(-2,3,(physical,3))
    wraps[3]=wraps[1]
    return sym,rows,q,perm,wraps,grid,physical


def check_one_leg_owned_rows(monkeypatch, mesh, *, single=False, local=False):
    """Independent phase/permutation oracle, shared by the native MPI proof."""
    from symmetry_maps import maps
    from common.collectives import device_put_process_local
    sym,rows,q,perm,wraps,grid,physical=_tables(mesh,single,local)
    nmu=perm.shape[1]
    idx=sym.irr_idx_q
    rng=np.random.default_rng(338+int(mesh.size))
    base=rng.normal(size=(len(q),nmu,3))+1j*rng.normal(size=(len(q),nmu,3))
    base[:,physical:]=0
    source_g=np.tile(np.array([[-1,0,1],[0,0,0],[0,0,0]])[None],(len(q),1,1))
    captures=[]
    traced_metadata=[]
    def concrete_metadata(owner):
        def place(*a,**kw):
            value=owner(*a,**kw)
            traced=isinstance(a[0],jax.core.Tracer)
            traced_metadata.append(traced)
            assert not isinstance(value,jax.core.Tracer) or traced, 'host metadata created traced Python shards'
            return value
        return place
    monkeypatch.setattr(maps,'device_put_process_local',concrete_metadata(maps.device_put_process_local))
    monkeypatch.setattr(maps,'device_put_process_local_cached',concrete_metadata(maps.device_put_process_local_cached))
    original=maps._get_unfold_isdf_one_leg_jit
    def observe(**kw):
        program=original(**kw)
        def execute(*args):
            if any(isinstance(a,jax.core.Tracer) for a in args):
                return program(*args)
            exe=program.lower(*args).compile()
            text=exe.as_text()
            shapes=[tuple(map(int,s.split(','))) if s else () for s in
                    re.findall(r'=\s*c128\[([0-9,]*)\]',text)]
            assert (len(q),nmu) not in shapes and (len(rows),nmu) not in shapes
            maximum=max(int(np.prod(s,dtype=np.int64)) for s in shapes)
            bound=max(len(rows),len(q))*nmu//int(mesh.shape['x'])*3
            assert maximum<=bound, 'one-leg transport materialized a global parent field'
            gathers=len(re.findall(r'\ball-gather(?:-start)?\(',text))
            if kw['preselected']:
                assert gathers==0, 'preselected Fourier leg gathered a full centroid row'
            captures.append(dict(preselected=kw['preselected'],largest_complex_elements=maximum,
                payload_bound=bound,all_gather_count=gathers,
                collective_permute_count=len(re.findall(r'\bcollective-permute(?:-start)?\(',text))))
            return exe(*args)
        return execute
    monkeypatch.setattr(maps,'_get_unfold_isdf_one_leg_jit',observe)
    worst=0.
    for preselected in (True,False):
        host=base[:,:,2] if preselected else base
        spec=P(None,'x') if preselected else P(None,('x','y'),None)
        data=device_put_process_local(host,NamedSharding(mesh,spec))
        for action in ('scalar','polar'):
            for scale in (1,2):
                runtime_wraps=scale*wraps
                kwargs=dict(source_gvec_components=np.tile([1,0,0],(len(q),1))) if preselected else dict(gvec_components=source_g)
                kwargs.update(sym=sym,sym_idx=rows,sym_perm=perm,L_table=runtime_wraps,
                    q_irr_frac=q,kgrid=grid,mesh_xy=mesh,component_action=action)
                if action=='polar':
                    kwargs.update(source_component=1,component_basis=None)
                # First creation under an outer trace, then reuse with other
                # wrap values, must not retain a tracer in the geometry cache.
                result=(jax.jit(lambda z:maps.unfold_isdf_one_leg(z,**kwargs))(data)
                        if scale==1 else maps.unfold_isdf_one_leg(data,**kwargs))
                expected=[]
                for parent,row in zip(idx,rows):
                    g=np.array([1,0,0]) if preselected else np.zeros(3)
                    spatial=row%2
                    tau=np.exp(-1j*(sym.sym_matrices[spatial]@(q[parent]+g))@sym.translations[spatial])
                    phase=tau*np.exp(-2j*np.pi*(runtime_wraps[row]@q[parent]))
                    value=host[parent,perm[row]] if preselected else base[parent,perm[row],1]
                    value=phase*value
                    if row>=2:
                        value=value.conj()
                    expected.append(value)
                expected=np.asarray(expected)
                if action=='polar':
                    expected=np.einsum('qi,qm->iqm',sym.sym_mats_k[rows,:,1],expected)
                for shard in result.addressable_shards:
                    actual=np.asarray(shard.data)
                    wanted=expected[shard.index]
                    np.testing.assert_allclose(actual,wanted,rtol=2e-13,atol=2e-13)
                    worst=max(worst,float(np.max(np.abs(actual-wanted))))
                    assert np.isfinite(actual).all()
    assert any(traced_metadata), 'nested kernel geometry was closed over instead of passed as traced arguments'
    return dict(single_q=single,local_map=local,n_mu=nmu,n_mu_logical=physical,
                largest_absolute_error=worst,hlo=captures)


def check_endpoint_rows(mesh):
    """The shared ring extraction preserves the existing spinor factor action."""
    from symmetry_maps import maps
    from common.collectives import device_put_process_local
    sym,rows,q,perm,wraps,_grid,physical=_tables(mesh,False,False)
    rng=np.random.default_rng(581)
    nmu=perm.shape[1]
    host=rng.normal(size=(len(q),nmu,2,int(mesh.shape['y']))).astype(complex)
    host+=1j*rng.normal(size=host.shape)
    host[:,physical:]=np.nan
    spec=NamedSharding(mesh,P(None,'x',None,'y'))
    data=device_put_process_local(host,spec)
    active=np.arange(nmu)<physical
    spin=np.tile(np.eye(2,dtype=complex),(len(rows),1,1))
    spin[rows>=2]=np.array([[0,1],[-1,0]])
    actual,_=maps.unfold_endpoint_panel(data,irr_idx=sym.irr_idx_q,sym_idx=rows,
        q_irr_frac=q,source_perm=perm,L_table=wraps,spin_action_full=spin,
        n_sym_spatial=2,active_mask=active,mesh=mesh,mesh_axis='x',max_live_bytes=1<<30)
    expected=[]
    for j,(parent,row) in enumerate(zip(sym.irr_idx_q,rows)):
        value=host[parent,perm[row]].copy()
        value*=np.exp(2j*np.pi*(wraps[row]@q[parent]))[:,None,None]
        if row>=2:
            value=value.conj()
        value=np.einsum('ac,mck->mak',spin[j],value)
        value[physical:]=0
        expected.append(value)
    expected=np.asarray(expected)
    for shard in actual.addressable_shards:
        np.testing.assert_allclose(np.asarray(shard.data),expected[shard.index],rtol=2e-13,atol=2e-13)


@pytest.mark.parametrize('side,single,local',[(2,False,False),(3,False,False),(2,True,False),(3,True,True)])
def test_one_leg_keeps_centroid_blocks_through_symmetry_and_antiunitary_phases(monkeypatch,side,single,local):
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh=Mesh(np.asarray(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    check_one_leg_owned_rows(monkeypatch,mesh,single=single,local=local)
    if not single:
        check_endpoint_rows(mesh)


def test_one_leg_p64_partitioned_hlo_and_single_q_identity():
    # A private single-process virtual-CPU structural gate, not qualification
    # of the unsupported stable CPU64 MPI runtime.
    code=r'''
import importlib.util,json,numpy as np,pytest,jax
from jax.sharding import Mesh
s=importlib.util.spec_from_file_location('one_leg_identity','tests/unit/test_unit_vq_and_isdf.py')
t=importlib.util.module_from_spec(s);s.loader.exec_module(t)
m=Mesh(np.asarray(jax.devices()).reshape(8,8),('x','y'))
for single in (False,True):
 with pytest.MonkeyPatch.context() as p:
  print(json.dumps(t.check_one_leg_owned_rows(p,m,single=single)),flush=True)
'''
    env=dict(os.environ,JAX_PLATFORMS='cpu',XLA_FLAGS='--xla_force_host_platform_device_count=64')
    run=subprocess.run([sys.executable,'-c',code],env=env,text=True,capture_output=True,timeout=180)
    assert run.returncode==0,run.stdout+run.stderr


# ==========================================================================
# Source: tests/test_current_fit_basis_tolerance.py
# ==========================================================================
import types

import numpy as np
import pytest

from symmetry_maps import maps as M

CRCL3_AVEC = np.array([[5.614376316263163, -3.241461677975437, 10.91820764000940],
                       [0.000000000000000, 6.482923355950874, 10.91820764000940],
                       [-5.614376316263163, -3.241461677975437, 10.91820764000940]])
_P = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
_E = np.eye(3, dtype=int)
R3BAR = np.array([_E, _P, _P @ _P, -_E, -_P, -(_P @ _P)])


def _sym(avec, ops, rows=None):
    """The members ``select_current_basis`` reads, with SymMaps' own conversions."""
    n = len(ops)
    wfn = types.SimpleNamespace(avec=np.asarray(avec), sym_matrices=np.asarray(ops), ntran=n)
    sym = types.SimpleNamespace(
        sym_matrices=np.asarray(ops), sym_mats_k=np.concatenate([ops, -np.asarray(ops)]),
        translations=np.zeros((n, 3)), R_cart=M.SymMaps.syms_crystal_to_cartesian(wfn),
        sym_idx_k=np.arange(n) if rows is None else np.asarray(rows),
        sym_idx_q=np.array([0]))
    sym.operation_rows = types.MethodType(M.SymMaps.operation_rows, sym)
    sym.cartesian_action = types.MethodType(M.SymMaps.cartesian_action, sym)
    return sym


def _rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_bulk_crcl3_takes_the_circular_basis():
    sym = _sym(CRCL3_AVEC, R3BAR)
    rows = np.arange(6)
    cart = M.current_component_action(sym, rows, None)
    circ = M.current_component_action(sym, rows, M.CIRCULAR_CURRENT_ROWS)
    # The defect this test exists for: not orthogonal at 1e-10, off-pattern entries above it.
    assert 1.5e-10 < M.cartesian_action_noise(cart) < 3.0e-10
    assert 1.0e-10 < M._largest_off_pattern(circ) < 2.0e-10
    assert not M._monomial(circ, 1e-10)
    name, basis = M.select_current_basis(sym)
    assert name == "circular" and basis is M.CIRCULAR_CURRENT_ROWS


@pytest.mark.parametrize("digits", [9, 8, 7, 6])
def test_cells_typed_with_fewer_digits_are_admitted(digits):
    assert M.select_current_basis(_sym(np.round(CRCL3_AVEC, digits), R3BAR))[0] == "circular"


def test_antiunitary_rows_of_a_magnetic_group_are_admitted():
    """Rows >= n carry time reversal: -R, and the conjugated j+ <-> j- pattern."""
    sym = _sym(CRCL3_AVEC, R3BAR, rows=np.arange(12))
    assert M.select_current_basis(sym)[0] == "circular"


def test_exact_cells_keep_their_basis():
    hexagonal = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(0.75), 0.0], [0.0, 0.0, 1.7]]) * 6.5
    c6 = np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]])
    ops = np.array([np.linalg.matrix_power(c6, p) for p in range(6)])
    assert M.select_current_basis(_sym(hexagonal, ops))[0] == "circular"
    fcc = 5.1 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    assert M.select_current_basis(_sym(fcc, np.array([_E, _P, _P @ _P])))[0] == "cartesian"


@pytest.mark.parametrize("frame", [
    np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),   # three-fold axis along x
    _rot_x(1.0e-4), _rot_x(1.0e-6), _rot_x(1.0e-8),                    # axis tilted off z
])
def test_a_group_that_is_not_monomial_still_refuses(frame):
    with pytest.raises(ValueError, match="GATE current_fit_basis: got a group") as info:
        M.select_current_basis(_sym(CRCL3_AVEC @ frame.T, R3BAR))
    assert "largest off-pattern entry" in str(info.value)       # the numbers are in the refusal


def test_operations_that_are_not_isometries_refuse_first():
    """A lattice the operations do not belong to: no basis test is run on it."""
    strained = CRCL3_AVEC * np.array([1.0, 1.0 + 1.0e-4, 1.0])
    with pytest.raises(ValueError, match="GATE current_fit_basis_isometry"):
        M.select_current_basis(_sym(strained, R3BAR))


def test_the_tolerance_is_tied_to_the_rounding_of_r_cart():
    assert M.R_CART_DECIMALS == 10
    exact = np.eye(3)[None]
    assert M.cartesian_action_noise(exact) == 10.0 ** -M.R_CART_DECIMALS
    wfn = types.SimpleNamespace(avec=CRCL3_AVEC, sym_matrices=R3BAR, ntran=6)
    R = M.SymMaps.syms_crystal_to_cartesian(wfn)
    assert np.array_equal(R, np.around(R, decimals=M.R_CART_DECIMALS))


# ==========================================================================
# Source: tests/test_lr_device_producer_cpu.py
# ==========================================================================
from types import SimpleNamespace
import runtime
import jax
import numpy as np
import pytest
import h5py
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
jax.config.update('jax_enable_x64',True)


def mesh_for(side):
    if jax.device_count()<side*side:
        pytest.skip('needs nine virtual CPU devices')
    return Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))


@pytest.mark.parametrize('side,packed',[(2,False),(3,False),(2,True),(3,True)])
def test_device_producer_matches_literal_schur_and_sharded_writer(tmp_path,monkeypatch,side,packed):
    from gw import lr_channels as LC,w_isdf,restart_q_storage
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import LR_CHANNELS_GROUP
    from runtime import aot_memory
    mesh=mesh_for(side)
    nq,nl,logical=3,2,13
    mu=-(-logical//(side*side))*(side*side)
    rng=np.random.default_rng(789+side)
    F=.02*(rng.normal(size=(nq,nl,logical))+1j*rng.normal(size=(nq,nl,logical)))
    X=.02*(rng.normal(size=(nq,logical,logical))+1j*rng.normal(size=(nq,logical,logical)))
    chi=-X@X.conj().transpose(0,2,1)
    v=np.array([[0.,.2],[.1,.3],[.4,.05]])
    V=.5*np.eye(logical)[None]+np.einsum('qam,qa,qan->qmn',F.conj(),v,F)
    W=np.linalg.solve(np.eye(logical)[None]-V@chi,V)
    fchi=F@chi;chif=chi@F.conj().transpose(0,2,1)
    G=F+fchi@W;Q=G@chif
    a=np.eye(nl)[None]+Q*v[:,None,:]
    expected=np.linalg.solve(a,G)
    expectedP=np.linalg.solve(a,Q);expectedP=.5*(expectedP+expectedP.conj().transpose(0,2,1))
    row=NamedSharding(mesh,P(None,None,('x','y')))
    face=NamedSharding(mesh,P(None,'x','y'))
    pad=lambda a:np.pad(a,((0,0),(0,0),(0,mu-logical)))
    fdev=jax.device_put(pad(F),row)
    cdev=jax.device_put(np.pad(chi,((0,0),(0,mu-logical),(0,mu-logical))),face)
    wdev=jax.device_put(np.pad(W,((0,0),(0,mu-logical),(0,mu-logical))),face)
    basis=None
    if packed:
        from common.centroid_basis import PackedCentroidBasis
        from common.grouped_layout import build_square_grouped_shard_layout
        groups=np.repeat(np.arange(7),[3,3,2,2,1,1,1])
        layout=build_square_grouped_shard_layout(groups,(side,side))
        basis=PackedCentroidBasis(mesh,layout,np.zeros((logical,3),np.int32),mu,(1,1,1))
        cdev=basis.pack_operator(cdev)
        wdev=basis.pack_operator(wdev)
    q=np.array([[0.,0.,0.],[.2,0.,0.],[-.2,0.,0.]])
    ch=SimpleNamespace(v=v,gvec=np.zeros((nq,nl,3),np.int32))
    monkeypatch.setattr(LC,'read_channel_rows',lambda *a,**kw:(fdev,ch,0,'point',logical))
    monkeypatch.setattr(w_isdf,'_w_solve_pref_scalar',lambda meta:1.)
    captured={}
    monkeypatch.setattr(restart_q_storage,'deposit_lr_channels',lambda p:captured.update(p))
    from common.collectives import rank0_transaction
    def fixture():
        tmp_path.joinpath('tmp').mkdir(exist_ok=True)
        tmp_path.joinpath('tmp/zeta_q.h5').touch()
        # The GW caller appends channels to an already committed restart.
        from file_io.commit_state import set_commit_state
        with h5py.File(tmp_path/'restart.h5', 'w') as f:
            set_commit_state(f, True)
    rank0_transaction(tmp_path,stage='lr.producer.test.fixture',write=fixture)
    config=SimpleNamespace(input_dir=str(tmp_path),head=SimpleNamespace(mc_average_vcoul_body=False))
    meta=SimpleNamespace(sys_dim=3,mu_basis=basis,kgrid=(3,1,1))
    original_asarray=np.asarray
    def no_global(a,*args,**kw):
        if isinstance(a,jax.Array) and isinstance(a.sharding,NamedSharding) and a.ndim>=2:
            raise AssertionError('global LR producer row field copied to host')
        return original_asarray(a,*args,**kw)
    monkeypatch.setattr(np,'asarray',no_global)
    original_quote=aot_memory.compiled_new_bytes
    quotes=[]
    def quote(exe):
        text=exe.as_text()
        channel_carrier=-(-nl//side)*side
        for width in {mu,mu if basis is None else basis.n_packed}:
            for channels in {nl,channel_carrier}:
                for shape in ((nq,channels,width),(nq,width,channels),(nq*channels,width),(width,nq*channels)):
                    assert 'c128['+','.join(map(str,shape))+']' not in text,text
        quotes.append(text)
        return original_quote(exe)
    monkeypatch.setattr(aot_memory,'compiled_new_bytes',quote)
    state=LC.begin(cdev,config=config,meta=meta,sym=None,centroid_indices=None,
        wedge=({'q_irr_frac':q},),mesh_xy=mesh)
    LC.finish(state,wdev)
    assert len(quotes)==4
    assert captured['Ft'].sharding.is_equivalent_to(row,3)
    for shard in captured['Ft'].addressable_shards:
        np.testing.assert_allclose(original_asarray(shard.data),pad(expected)[shard.index],rtol=3e-14,atol=3e-14)
    np.testing.assert_allclose(captured['P'],expectedP,rtol=3e-14,atol=3e-14)
    assert captured['n_rmu_logical']==logical
    path=tmp_path/'restart.h5'
    with SlabIO(path, mode='a', mesh=captured['mesh']) as io:
        io.create_dataset(f"{LR_CHANNELS_GROUP}/Ft", shape=tuple(captured['Ft'].shape[:-1]) + (int(captured['n_rmu_logical']),), dtype=captured['Ft'].dtype)
        io.write_slab(f"{LR_CHANNELS_GROUP}/Ft", captured['Ft'])
        for k in ('P', 'gvec', 'v', 'q_frac'):
            io.write_attr(f"{LR_CHANNELS_GROUP}/{k}", captured[k])
    with h5py.File(path) as f:
        np.testing.assert_allclose(f['W0_lr/Ft'][()],expected,rtol=3e-14,atol=3e-14)
        np.testing.assert_allclose(f['W0_lr/P'][()],expectedP,rtol=3e-14,atol=3e-14)
        assert f['W0_lr/Ft'].shape==(nq,nl,logical)


@pytest.mark.parametrize('side',[1,2,3])
def test_bare_channel_reader_requests_only_owned_mu_columns(monkeypatch,side):
    from gw import lr_channels as LC
    import zeta_loader
    mesh=mesh_for(side)
    logical,nq,ng=13,3,3
    carrier=-(-logical//(side*side))*(side*side)
    rng=np.random.default_rng(793)
    values=rng.normal(size=(nq,logical,ng))+1j*rng.normal(size=(nq,logical,ng))
    gcomp=np.zeros((nq,3,ng),np.int64);gcomp[:,0]=[-1,0,1]
    reads=[]
    class OwnedReader:
        bvec=np.eye(3);blat=1.;cell_volume=1.;n_rmu=logical
        gvec_components=gcomp;ngk_per_q=np.array([ng]*nq)
        def __init__(self,*a,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read_zeta_G_local(self,key):
            qi,mu,gs=key
            assert mu.stop-mu.start<=carrier//(side*side)
            reads.append(mu)
            return values[qi,mu][:,gs]
    monkeypatch.setattr(zeta_loader,'ZetaLoader',OwnedReader)
    q=np.array([[0.,0.,0.],[.2,0.,0.],[-.2,0.,0.]])
    result,ch,nz,kernel,nmu=LC.read_channel_rows('owned fixture',q,sys_dim=3,
        kgrid=(3,1,1),mc_average_vcoul_body=False,mesh_xy=mesh,centroid_lattice=None)
    wanted=np.pad(values[:,:,1][:,None],((0,0),(0,0),(0,carrier-logical)))
    for shard in result.addressable_shards:
        np.testing.assert_array_equal(np.asarray(shard.data),wanted[shard.index])
    assert result.sharding.is_equivalent_to(NamedSharding(mesh,P(None,None,('x','y'))),3)
    assert nmu==logical and nz==0 and kernel=='point'
    owned=NamedSharding(mesh,P(None,None,('x','y'))).addressable_devices_indices_map(result.shape)
    physical_owner=any((index[-1].start or 0)<logical for index in owned.values())
    assert bool(reads)==physical_owner


# ==========================================================================
# Source: tests/test_lr_owned_rows_cpu.py
# ==========================================================================
from types import SimpleNamespace
import runtime
import jax
import jax.numpy as jnp
import numpy as np
import h5py
import pytest
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
jax.config.update('jax_enable_x64',True)


def mesh_for__lr_owned_rows(side):
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    return Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))


@pytest.mark.parametrize('side,target',[(2,14),(3,15)])
def test_lr_rows_fit_only_owned_columns_and_add_to_legal_face(monkeypatch,side,target):
    from bse import bse_densify as B
    from file_io import restart_bundle as R
    from gw import head_correction as HC,lr_channels as LC
    from vcoul import lr_channels,CoulombGeometry
    mesh=mesh_for__lr_owned_rows(side)
    logical,carrier=13,-(-13//(side*side))*(side*side)
    grid=(3,3,3)
    q=np.stack(np.meshgrid(*[np.arange(3)/3 for _ in range(3)],indexing='ij'),-1).reshape(-1,3)
    q-=np.round(q)
    rng=np.random.default_rng(831+side)
    r=rng.random((logical,3))
    physical=rng.normal(size=(27,1,logical))+1j*rng.normal(size=(27,1,logical))
    source=np.pad(physical,((0,0),(0,0),(0,carrier-logical)))
    ft=jax.device_put(source,NamedSharding(mesh,P(None,None,('x','y'))))
    polar=(-.2*np.sum(q*q,axis=1))[:,None,None].astype(complex)
    ch=lr_channels(q,bvec=np.eye(3),sys_dim=3,n_z=0)
    payload=dict(Ft=ft,P=polar,v=ch.v,q_frac=q,gvec=ch.gvec,n_z=0,
        sys_dim=3,head_kernel='point',n_mu_logical=logical,tables=SimpleNamespace(q_irr_frac=q))
    monkeypatch.setattr(R,'read_lr_channels',lambda *a,**kw:payload)
    monkeypatch.setattr(B,'_unfold_lr_channels',lambda *a,**kw:(ft,polar,ch.v,q[:,None],q))
    monkeypatch.setattr(HC,'resolve_head_S_cart',lambda *a,**kw:(-.2*np.eye(3),'literal fixture'))
    original_fit=LC.fit_model
    widths,empty_blocks=[],[]
    def owned_fit(qc,Ft,*a,**kw):
        widths.append(Ft.shape[-1])
        assert Ft.shape[-1]<=carrier//(side*side)
        result=original_fit(qc,Ft,*a,**kw)
        if not np.any(Ft):
            assert result[1]['relres_F']==0
            empty_blocks.append(True)
        return result
    monkeypatch.setattr(LC,'fit_model',owned_fit)
    original_array=np.asarray
    def no_global(value,*a,**kw):
        if isinstance(value,jax.Array) and isinstance(value.sharding,NamedSharding) and value.ndim>=2:
            raise AssertionError('global LR field copied to host')
        return original_array(value,*a,**kw)
    monkeypatch.setattr(np,'asarray',no_global)
    wfn=SimpleNamespace(blat=1.,bvec=np.eye(3),cell_volume=1.)
    A,D,Af,Df=B._srlr_terms('unused',wfn,None,SimpleNamespace(sys_dim=3),{},
        coarse_grid=grid,fine_grid=grid,n_rmu=logical,n_rmu_pad=target,
        mesh_xy=mesh,input_file='unused',centroid_frac=r)
    assert len(widths)==len(ft.addressable_shards)
    if side>=3:
        assert empty_blocks
    assert A.sharding.is_equivalent_to(NamedSharding(mesh,P(None,None,('x','y'))),3)
    # Literal global model, after the guarded production fit has completed.
    model,_=original_fit(q,physical,polar,r_mu=r*(2*np.pi),S_cart=-.2*np.eye(3),
        c0=0,sys_dim=3,r_fit=LC.WINDOW_OUTER*.5)
    qn=np.linalg.norm(q,axis=1)
    on=(LC.window(qn,LC.WINDOW_INNER*.5,LC.WINDOW_OUTER*.5)>0)&(qn>1e-9)
    wanted=np.zeros_like(source)
    wanted[on,:,:logical]=LC.model_rows(model,q[on])
    wanted[qn<=1e-9]=source[qn<=1e-9]
    np.testing.assert_allclose(original_array(A),wanted,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(original_array(Af),wanted,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(D,Df,rtol=1e-12,atol=1e-12)
    # Actual face conversion executable, including source16/18 -> face14/15.
    from runtime import aot_memory
    original_price=aot_memory.compiled_new_bytes
    seen=[]
    def actual_quote(exe):
        hlo=exe.as_text()
        for n in (carrier,target):
            assert f'c128[27,1,{n}]' not in hlo,hlo
        seen.append(hlo)
        return original_price(exe)
    monkeypatch.setattr(aot_memory,'compiled_new_bytes',actual_quote)
    W=np.zeros((target,target,*grid),complex)
    value=B._add_rank_lr(jax.device_put(W,NamedSharding(mesh,P('x','y',None,None,None))),A,D,mesh,1.)
    term=np.einsum('qam,qab,qbn->mnq',wanted[...,:target].conj(),D,wanted[...,:target]).reshape(W.shape)
    np.testing.assert_allclose(original_array(value),term,rtol=1e-12,atol=1e-12)
    assert len(seen)==2


@pytest.mark.parametrize('side',[2,3])
def test_lr_restart_reads_only_owned_mu_hyperslabs(tmp_path,monkeypatch,side):
    from file_io.restart_bundle import read_lr_channels
    mesh=mesh_for__lr_owned_rows(side)
    path=tmp_path/'lr.h5'
    rng=np.random.default_rng(149)
    Ft=rng.normal(size=(3,2,13))+1j*rng.normal(size=(3,2,13))
    with h5py.File(path,'w') as f:
        f.create_dataset('W0_qmunu',shape=(13,13,1,1,1),dtype=complex)
        g=f.create_group('W0_lr')
        for key,value in dict(Ft=Ft,P=np.zeros((3,2,2),complex),gvec=np.zeros((3,2,3),int),v=np.ones((3,2)),q_frac=np.zeros((3,3))).items():
            g.create_dataset(key,data=value)
        g.attrs.update(n_z=0,sys_dim=3,head_kernel='point')
    original=h5py.Dataset.__getitem__
    def selected(ds,key):
        if ds.name=='/W0_lr/Ft' and key==():
            raise AssertionError('full LR restart form-factor host read')
        return original(ds,key)
    monkeypatch.setattr(h5py.Dataset,'__getitem__',selected)
    value=read_lr_channels(path,mesh=mesh)
    expected=np.pad(Ft,((0,0),(0,0),(0,-(-13//(side*side))*(side*side)-13)))
    np.testing.assert_array_equal(np.asarray(value['Ft']),expected)
    assert value['n_mu_logical']==13
    assert value['Ft'].sharding.is_equivalent_to(NamedSharding(mesh,P(None,None,('x','y'))),3)


@pytest.mark.parametrize('sys_dim',[3,2])
def test_lr_full_zone_rows_unfold_as_identity_tables(sys_dim):
    """A full-zone W0_lr (an unreduced q grid, no unfold tables) unfolds exactly as
    the wedge route does with one identity operation; rows that are not the zone refuse."""
    from bse import bse_densify as B
    from symmetry_maps import QirrTables,bgw_integer_q_to_fractional
    from vcoul import lr_channels
    mesh=mesh_for__lr_owned_rows(2)
    grid=(3,3,3) if sys_dim==3 else (3,3,1)
    n_z=0 if sys_dim==3 else 1
    ints=np.stack(np.meshgrid(*[np.arange(n) for n in grid],indexing='ij'),-1).reshape(-1,3)
    q=bgw_integer_q_to_fractional(ints,np.asarray(grid))
    ch=lr_channels(q,bvec=np.diag([1.,1.1,.4]),sys_dim=sys_dim,n_z=n_z)
    nq,n_L=ch.gvec.shape[:2]
    logical,carrier=13,16
    rng=np.random.default_rng(1114+sys_dim)
    shuffle=rng.permutation(n_L)                     # stored channel order is not G_z order
    Ft=rng.normal(size=(nq,n_L,logical))+1j*rng.normal(size=(nq,n_L,logical))
    Pq=rng.normal(size=(nq,n_L,n_L))+1j*rng.normal(size=(nq,n_L,n_L))
    gvec,v=np.asarray(ch.gvec)[:,shuffle],np.asarray(ch.v)[:,shuffle]
    mu3=NamedSharding(mesh,P(None,None,('x','y')))
    def payload(rows,tables=None):
        src=np.pad(Ft[rows],((0,0),(0,0),(0,carrier-logical)))
        return dict(Ft=jax.device_put(src,mu3),P=Pq[rows],gvec=gvec[rows],v=v[rows],q_frac=q[rows],
            n_z=n_z,sys_dim=sys_dim,tables=tables)
    sym=SimpleNamespace(kvecs_asints=ints,q_irr_kgrid_int=ints,irr_idx_q=np.arange(len(ints)),sym_mats_k=np.stack([np.eye(3,dtype=np.int64),-np.eye(3,dtype=np.int64)]),
        sym_matrices=np.eye(3,dtype=np.int64)[None],translations=np.zeros((1,3)))
    kw=dict(coarse_grid=grid,n_rmu=logical,n_rmu_pad=carrier,mesh_xy=mesh)
    zone=np.arange(nq)
    got=B._unfold_lr_channels(payload(zone),sym,**kw)
    ident=QirrTables(irr_idx_q=zone,sym_idx_q=np.zeros(nq,dtype=np.int32),q_irr_frac=q,
        sym_perm=np.tile(np.arange(logical,dtype=np.int32),(2,1)),L_table=np.zeros((2,logical,3),dtype=np.int32),
        n_sym_spatial=1)
    ref=B._unfold_lr_channels(payload(zone,ident),sym,**kw)
    for a,b in zip(got,ref):
        np.testing.assert_allclose(np.asarray(a),np.asarray(b),rtol=0,atol=1e-14)
    # Literal: rows pass through, channels in G_z order, K = q + G.
    order=np.argsort(gvec[...,2],axis=1,kind='stable') if sys_dim==2 else np.zeros((nq,1),int)
    take=lambda a:np.take_along_axis(a,order[(...,)+(None,)*(a.ndim-2)],axis=1)
    np.testing.assert_array_equal(np.asarray(got[0])[...,:logical],take(Ft))
    np.testing.assert_array_equal(got[1],np.stack([Pq[i][np.ix_(o,o)] for i,o in enumerate(order)]))
    np.testing.assert_array_equal(got[2],take(v))
    np.testing.assert_allclose(got[3],q[:,None]+take(gvec),rtol=0,atol=0)
    assert got[0].sharding.is_equivalent_to(mu3,3)
    # Negative controls: wedge-only rows, and the zone out of fft order, refuse.
    for rows in (zone[:nq//2],zone[::-1]):
        with pytest.raises(ValueError,match='GATE srlr_wedge_tables'):
            B._unfold_lr_channels(payload(rows),sym,**kw)


# ==========================================================================
# Source: tests/test_parent_psi_capacity_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize('ns', (1, 2, 4))
@pytest.mark.parametrize('read_stop', (15, 23))
def test_parent_loader_prices_before_read_and_rechecks_cached_programs(monkeypatch, ns, read_stop):
    import jax
    from jax.sharding import Mesh, NamedSharding
    from common import psi_G_store as G, wfn_transforms as W
    from lxkit import memory
    from runtime import aot_memory

    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('needs four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    monkeypatch.setattr(memory, '_RUN', dict(memory._RUN))
    memory.set_budget(1 << 28)
    events, programs = [], []
    admit, price_compiled = memory.admit, aot_memory.compiled_price

    def observe_admit(stage, price, room, **kwargs):
        if stage.startswith('psi_G_store.gslot.') or stage == 'load_centroids.finish_faces':
            events.append(('admit', stage, room))
        return admit(stage, price, room, **kwargs)

    def observe_compiled_price(*args, **kwargs):
        stage = kwargs.get('source', '')
        if stage.startswith('psi_G_store.gslot.') or stage == 'load_centroids.finish_faces':
            programs.append((stage, kwargs.get('compiled'), kwargs.get('extra', 0)))
        return price_compiled(*args, **kwargs)

    monkeypatch.setattr(memory, 'admit', observe_admit)
    monkeypatch.setattr(aot_memory, 'compiled_price', observe_compiled_price)
    grid, nk, ng = (4, 4, 4), 2, 11
    coords = np.stack(np.unravel_index(np.arange(5) * 3, grid), axis=-1)
    meta = SimpleNamespace(nspinor=ns, nk_tot=nk, fft_grid=grid,
                           b_id_4_user=13, memory_per_device_gb=.1)

    def values(k, b, s, g):
        return np.where((b < 17) & (g < ng),
                        k + 2*b + 3*s + 1j*g, 0).astype(np.complex128)

    class Loader:
        nbands, nkpts, nspinor, ngkmax = 17, nk, ns, ng

        def __init__(self):
            self.reads = []
            self.widths = set()

        def box_index(self, *, k):
            return np.broadcast_to(np.arange(ng, dtype=np.int32), (nk, ng)).copy()

        def kvecs(self, *, k):
            return np.zeros((nk, 3))

        def load(self, *, bands, k, sharding, **kwargs):
            # Zero allocation is admitted before any read; a2a_faces compiles
            # ahead overlapped with the read and admits via _finish_priced
            # before dispatch, so prior distinct widths are already admitted.
            stages = [e[1] for e in events if e[0] == 'admit']
            assert stages[:1] == ['psi_G_store.gslot.zero_faces_and_store']
            assert stages.count('psi_G_store.gslot.a2a_faces') == len(self.widths)
            self.widths.add(min(8, read_stop-bands[0]))
            events.append(('read', bands))
            self.reads.append(bands)
            lo, hi = bands
            shape = (nk, 4 * ((hi-lo+3)//4), ns, ng)

            def owned(index):
                axes = [np.arange(*sl.indices(n)) for sl, n in zip(index, shape)]
                ka, ba, sa, ga = np.ix_(*axes)
                return np.where(ba+lo < hi, values(ka, ba+lo, sa, ga), 0)
            return jax.make_array_from_callback(shape, NamedSharding(mesh, sharding), owned)

    cache_size = 0
    for repeat in range(2):
        events.clear()
        programs.clear()
        loader = Loader()
        if repeat:
            # Real existing residents remain live; admission must reread room
            # despite reusing the same geometry's compiled programs.
            memory.set_budget(memory._in_use() + 64)
        def load():
            return G.load_parent_psi_G(wfn=loader, mesh_xy=mesh, meta=meta,
                band_range=(3, read_stop), band_chunk=8, centroid_indices=coords, centroid_lattice=grid,
                store_band_range=(5, 13), print_fn=lambda *_a: None)
        if repeat:
            with pytest.warns(RuntimeWarning, match='memory'):
                product = load()
            assert len(W._EXECUTABLES) == cache_size
        else:
            product = load()
            cache_size = len(W._EXECUTABLES)
        assert loader.reads == [(3, 11), (11, min(read_stop, 17))]
        admit_stages = [e[1] for e in events if e[0] == 'admit']
        assert admit_stages.count('psi_G_store.gslot.zero_faces_and_store') == 1
        widths = (8, 4) if read_stop == 15 else (8,)
        assert admit_stages.count('psi_G_store.gslot.a2a_faces') == len(widths)
        assert admit_stages.count('psi_G_store.gslot.keep') == 2
        assert admit_stages.count('load_centroids.finish_faces') == 1
        prog_stages = [s for s, _, _ in programs]
        # Below 16 MiB zero_faces_and_store uses zero-compile device_put_process_tiles.
        assert 'psi_G_store.gslot.zero_faces_and_store' not in prog_stages
        assert prog_stages.count('psi_G_store.gslot.a2a_faces') == len(widths)
        assert prog_stages.count('psi_G_store.gslot.keep') == 2
        assert prog_stages.count('load_centroids.finish_faces') == 1
        quoted = [(ex, extra) for s, ex, extra in programs if s.endswith('a2a_faces')]
        assert [extra for _, extra in quoted] == [nk*w*ns*12*16//4 for w in widths]
        nb = read_stop - 3
        assert all(ex.memory_analysis().alias_size_in_bytes == 2*nk*nb*ns*8*16//4
                   for ex, _ in quoted)
        if repeat:
            assert all(e[2] <= 64 for e in events if e[0] == 'admit')
        ka, ba, sa, ga = np.ix_(np.arange(nk), np.arange(5, 13),
                                np.arange(ns), np.arange(12))
        np.testing.assert_array_equal(np.asarray(product.psi_G), values(ka, ba, sa, ga))
        g = np.arange(ng)
        gvec = np.stack(np.unravel_index(g, grid), axis=-1)
        phase = np.exp(2j*np.pi*(gvec @ (coords/np.asarray(grid)).T)) / 8
        ka, ba, sa, ga = np.ix_(np.arange(nk), np.arange(3, read_stop),
                                np.arange(ns), g)
        expected = np.zeros((nk, nb, ns, 8), complex)
        # File bands above the requested logical stop contain nonzero values;
        # the terminal program, rather than the fixture, must remove them.
        expected[..., :5] = np.einsum('kbsg,gm->kbsm',
            np.where(ba < 13, values(ka, ba, sa, ga), 0), phase)
        np.testing.assert_allclose(np.asarray(product.faces[0]), expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(np.asarray(product.faces[1]),
            expected.conj().transpose(0, 3, 1, 2), rtol=2e-12, atol=2e-12)


def test_generic_finish_admits_crop_and_nonzero_band_mask_without_retaining_meta(monkeypatch):
    import gc
    import weakref
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import wfn_transforms as W
    from lxkit import memory
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('needs four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    sy = NamedSharding(mesh, P(None, None, None, 'y'))
    sx = NamedSharding(mesh, P(None, 'x', None, None))
    class Meta:
        b_id_4_user = 2
    meta = Meta()
    reference = weakref.ref(meta)
    _, finish = W._centroid_face_kernels(0, meta, None, 5, 8, 3, sx, sy,
        NamedSharding(mesh, P(None, 'x', None, None)),
        NamedSharding(mesh, P(None, 'y', None, None)))
    del meta
    gc.collect()
    assert reference() is None, 'the geometry cache retained the caller bundle'
    data = np.arange(3*4*2*8).reshape(3, 4, 2, 8).astype(complex) * (1+.25j)
    data[..., 5:] = 0
    y, x = (jax.device_put(a, sh) for a, sh in
            ((data, sy), (data.conj().transpose(0, 3, 1, 2), sx)))
    jax.block_until_ready((y, x))
    monkeypatch.setattr(memory, '_RUN', dict(memory._RUN))
    memory.set_budget(memory._in_use() + 1)
    with pytest.warns(RuntimeWarning, match='memory'):
        actual = W._finish_centroid_faces(finish, (y, x), 2)
    expected = data[:2, :3].copy()
    expected[:, 2:] = 0
    np.testing.assert_array_equal(np.asarray(actual[0]), expected)
    np.testing.assert_array_equal(np.asarray(actual[1]), expected.conj().transpose(0, 3, 1, 2))
    assert not y.is_deleted() and not x.is_deleted(), 'terminal input donation changed'


def test_axis_program_sizing_does_not_extrapolate_a_full_mesh_spread(monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import wfn_transforms as W
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('needs four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    monkeypatch.setattr(memory, '_RUN', dict(memory._RUN))
    memory.set_budget(1 << 28)
    prices = {}
    real_admit = memory.admit
    def observe(stage, price, room, **kwargs):
        prices[stage] = price
        return real_admit(stage, price, room, **kwargs)
    monkeypatch.setattr(memory, 'admit', observe)
    for label, spec in (('axis', P(None, 'y')), ('face', P('x', 'y'))):
        sharding = NamedSharding(mesh, spec)
        kernel = jax.jit(lambda x: x+x, out_shardings=sharding)
        abstract = jax.ShapeDtypeStruct((32, 32), jnp.float64, sharding=sharding)
        ex = W._priced_executable(kernel, (abstract,), label)
        assert prices[label].bytes() == compiled_new_bytes(ex)
    # These are forecasts of the measured current-mesh quote, not recompiled
    # capacities. Only a program on both axes may assume a 1/P reduction.
    assert prices['axis'].bytes(16) == prices['axis'].bytes(4)
    assert prices['face'].bytes(16) < prices['face'].bytes(4)


# ==========================================================================
# Source: tests/test_parent_psi_lattice_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest


def test_faces_at_lattice_rows_match_the_explicit_sum(monkeypatch):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from common import psi_G_store as G
    from common.gvec_fft_box import lattice_phase_tile
    from common.gvec_fft_box import box_cells_to_miller
    from lxkit import memory

    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('needs four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    monkeypatch.setattr(memory, '_RUN', dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid, fine = (8, 6, 10), (483840, 483840, 483840)
    nk, nb, ns, n_mu = 2, 8, 2, 7
    rng = np.random.default_rng(20261203)
    # Signed Miller indices below Nyquist, a ragged count (27 of 105).
    miller = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-2, 3),
                                  np.arange(-1, 2), indexing='ij'), -1)
    miller = miller.reshape(-1, 3)[rng.permutation(105)[:27]]
    ng = miller.shape[0]
    cells = np.ravel_multi_index(np.mod(miller, grid).T, grid).astype(np.int32)
    kvec = np.array([[0., 0., 0.], [.25, .5, -.125]])
    coef = rng.normal(size=(nk, nb, ns, ng)) + 1j * rng.normal(size=(nk, nb, ns, ng))
    meta = SimpleNamespace(nspinor=ns, nk_tot=nk, fft_grid=grid,
                           b_id_4_user=nb, memory_per_device_gb=.1)

    class Loader:
        nbands, nkpts, nspinor, ngkmax = nb, nk, ns, ng

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kvec

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            shape = (nk, hi - lo, ns, ng)
            return jax.make_array_from_callback(
                shape, NamedSharding(mesh, sharding),
                lambda index: coef[:, lo:hi][index])

    def faces(rows, lattice):
        product = G.load_parent_psi_G(
            wfn=Loader(), mesh_xy=mesh, meta=meta, band_range=(0, nb),
            band_chunk=8, centroid_indices=rows, centroid_lattice=lattice,
            placement='none', print_fn=lambda *_a: None)
        y, x = (np.asarray(a) for a in product.faces)
        np.testing.assert_array_equal(x, y.conj().transpose(0, 3, 1, 2))
        return y[..., :rows.shape[0]]

    def explicit(rows, lattice):
        u = rows / np.asarray(lattice, np.float64)
        phase = np.exp(2j * np.pi * np.einsum(
            'kgd,md->kgm', kvec[:, None, :] + miller[None], u))
        return np.einsum('kbsg,kgm->kbsm', coef, phase) / np.sqrt(np.prod(grid))

    # Off the box: no row is a multiple of the box step.
    off = rng.integers(1, 483840, size=(n_mu, 3))
    assert np.all(off % (np.asarray(fine) // np.asarray(grid)) != 0)
    np.testing.assert_allclose(faces(off, fine), explicit(off, fine),
                               rtol=0, atol=1e-12)

    # Box cells, named on the box and on the fine lattice: one set of points.
    box_rows = np.stack(np.unravel_index(np.arange(n_mu) * 53, grid), axis=-1)
    on_box = faces(box_rows, grid)
    np.testing.assert_allclose(on_box, explicit(box_rows, grid), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        faces(box_rows * (np.asarray(fine) // np.asarray(grid)), fine), on_box,
        rtol=0, atol=1e-13)

    # On the box the tile is the box-residue formula it replaces, bit for bit.
    g_signed, live = box_cells_to_miller(jnp.asarray(cells), grid, xp=jnp)
    np.testing.assert_array_equal(np.asarray(g_signed), miller)
    n = jnp.asarray(grid, jnp.int32)
    r = jnp.asarray(box_rows, jnp.int32)
    g_box = jnp.stack(jnp.unravel_index(jnp.asarray(cells), grid), axis=-1)
    frac = jnp.sum(jnp.mod(g_box[:, None, :] * r[None, :, :], n).astype(jnp.float64)
                   / n.astype(jnp.float64), axis=-1)
    np.testing.assert_array_equal(
        np.asarray(lattice_phase_tile(g_signed, live, r, n)),
        np.asarray(jnp.exp(2j * jnp.pi * frac)))

    # Rows need exactly one lattice; a lattice whose residues leave int32 refuses.
    with pytest.raises(ValueError, match='exactly one lattice'):
        G.load_parent_psi_G(wfn=Loader(), mesh_xy=mesh, meta=meta, band_range=(0, nb),
                            band_chunk=8, centroid_indices=off, placement='none')
    with pytest.raises(ValueError, match='GATE centroid_lattice_int32'):
        faces(off, (2**30, 2**30, 2**30))
