"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bsemat_and_w0.py``.

Covers: test_bsemat_device_payload_cpu, test_bsemat_qgrid_cpu, test_bsemat_split_cpu, test_bsemat_w0_series_cpu, test_bse_ladder_w0_cpu, test_w0_reader_census_cpu, test_w0_series_provenance_cpu, test_w0_series_report_cpu, test_eigenvectors_h5_layout_cpu, test_eigenvalues_noeh_cpu.
"""

# ==========================================================================
# Source: tests/test_bsemat_device_payload_cpu.py
# ==========================================================================
import runtime
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import os
import ast
import re
from pathlib import Path
from functools import partial
from unittest.mock import patch
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from bse.bsemat_export import _canonical_psi, _gauge_unitaries, _rotate_psi, _identity_gauge

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('side,ns', [(2,1), (2,2), (3,2)])
def test_device_gauge_and_rotation_match_literal_with_poisoned_padding(side, ns):
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    import distrib_la as dla
    mesh = Mesh(np.array(jax.devices()[:side*side]).reshape(side,side), ('x','y'))
    sh = NamedSharding(mesh, P(None,None,None,('x','y')))
    nk, nb, nbg, w0, logical = 2, 4, 6, 1, 13
    mu, band = -(-logical//(side*side))*(side*side), -(-nbg//(side*side))*(side*side)
    rng = np.random.default_rng(912+side+ns)
    af, us = [], []
    for k in range(nk):
        a = rng.normal(size=(logical*ns,nbg))+1j*rng.normal(size=(logical*ns,nbg))
        mixing=np.diag(np.linspace(.4,2.,nbg))+np.triu(
            .12*(rng.normal(size=(nbg,nbg))+1j*rng.normal(size=(nbg,nbg))),1)
        af.append(np.linalg.qr(a)[0]@mixing)
        blocks = [np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))[0]
                  for _ in range(2)]
        u = np.zeros((nb,nb),complex)
        u[:2,:2], u[2:,2:] = blocks
        us.append(u)
    af, us = np.stack(af), np.stack(us)
    a = af.reshape(nk,logical,ns,nbg).transpose(0,3,2,1)
    b = np.einsum('krn,knm->krm',af[:,:,w0:w0+nb],us).reshape(nk,logical,ns,nb).transpose(0,3,2,1)
    ap = np.pad(a,((0,0),(0,band-nbg),(0,0),(0,mu-logical)),constant_values=np.nan)
    bp = np.pad(b,((0,0),(0,0),(0,0),(0,mu-logical)),constant_values=np.nan)
    ad = _canonical_psi(jax.device_put(ap,sh),mesh,n_mu_logical=logical,n_mu_out=mu)
    bd = _canonical_psi(jax.device_put(bp,sh),mesh,n_mu_logical=logical,n_mu_out=mu)
    original_plan = dla.plan
    def unit_plan(op, mesh, **kw):
        kw['backend'] = 'off'
        return original_plan(op,mesh,**kw)
    original_np = np.asarray
    def no_payload_host(a, *args, **kw):
        if isinstance(a,jax.Array) and a.ndim>=3:
            raise AssertionError('export attempted a global tensor host conversion')
        return original_np(a,*args,**kw)
    with patch.object(dla,'plan',side_effect=unit_plan), patch('lxkit.memory.room',return_value=1<<40), \
         patch.object(np,'asarray',side_effect=no_payload_host):
        u, figures = _gauge_unitaries(ad,bd,nbg=nbg,w0=w0,nv=2,mesh_xy=mesh)
        got = _rotate_psi(bd,u,mesh)
    np.testing.assert_allclose(np.asarray(u)[:,:nb,:nb],us,rtol=2e-12,atol=2e-12)
    assert max(figures.values()) < 2e-12
    wanted = np.einsum('knsr,kmn->kmsr',b,np.conj(us))
    expected = np.pad(wanted,((0,0),(0,0),(0,0),(0,mu-logical)))
    np.testing.assert_allclose(np.asarray(got),expected,rtol=3e-12,atol=3e-12)
    assert not got.sharding.is_fully_replicated
    identity = _identity_gauge(nk,nb,mesh)
    np.testing.assert_allclose(np.asarray(_rotate_psi(bd,identity,mesh)),np.nan_to_num(bp),rtol=2e-13,atol=2e-13)


@pytest.mark.parametrize('side,ns', [(2,1), (2,2), (3,2)])
def test_sharded_export_rows_match_literal_all_four_parts(side,ns):
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    from bse.bsemat_export import _psi_views, _row_programs
    from bse import bsemat_algebra as A
    mesh=Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    nk,nv,nc,mu=2,3,2,side*side*5
    rng=np.random.default_rng(403+side+ns)
    draw=lambda shape:rng.normal(size=shape)+1j*rng.normal(size=shape)
    v,c=draw((nk,nv,ns,mu)),draw((nk,nc,ns,mu))
    vp=np.pad(v,((0,0),(0,-(-nv//side)*side-nv),(0,0),(0,0)))
    cp=np.pad(c,((0,0),(0,-(-nc//side)*side-nc),(0,0),(0,0)))
    sh=NamedSharding(mesh,P(None,None,None,('x','y')))
    vx,vy=_psi_views(jax.device_put(vp,sh),mesh)
    cx,cy=_psi_views(jax.device_put(cp,sh),mesh)
    w=draw((mu,mu,nk)); z,y=draw((nk,mu)),draw((nk,mu))
    head=np.array([.7,1.2]); iq=np.array([[0,1],[1,0]],np.int32)
    lam=np.array([[1.,2.],[2.,1.]])
    face=NamedSharding(mesh,P('x','y',None)); rep=NamedSharding(mesh,P())
    zd=NamedSharding(mesh,P(None,('x','y')))
    wd,zdv,ydv=jax.device_put(w,face),jax.device_put(z,zd),jax.device_put(y,zd)
    args=(vx,vy,cx,cy,wd,jax.device_put(iq,rep),jax.device_put(iq,rep),zdv,ydv,
          jax.device_put(head,rep),jax.device_put(lam,rep))
    direct,exchange=_row_programs(mesh)
    cv=A.pair_amplitudes(c,v)
    vb=draw((mu,mu)); tc=np.einsum('kcvm,mn->kcvn',cv,vb)
    cvp=A.pair_amplitudes(cp,vp)
    tcp=np.einsum('kcvm,mn->kcvn',cvp,vb)
    for kp in range(nk):
        cc=A.pair_amplitudes(c,np.broadcast_to(c[kp],c.shape))
        vv=A.pair_amplitudes(v,np.broadcast_to(v[kp],v.shape))
        exact=A.direct_parts(cc,vv,np.moveaxis(w[:,:,iq[:,kp]],2,0),z[iq[:,kp]],y[iq[:,kp]],
                             head[iq[:,kp]],omega=7.,lam_q=lam[:,kp])
        executable=direct.lower(*args,kp,omega=7.).compile()
        observed=executable(*args,kp)
        full='c128['+','.join(map(str,(nk,cp.shape[1],cp.shape[1],vp.shape[1],vp.shape[1])))+']'
        assert full not in executable.as_text()
        # The old unconstrained Ccc@W contraction gathered the full mu
        # height of W while retaining only its column-axis partition.
        # The actual fixed SUMMA program must keep that mu^2 field tiled.
        for shape in ((nk,mu,mu//side),(nk,mu//side,mu),(nk,mu,mu)):
            large='c128['+','.join(map(str,shape))+']'
            assert large not in executable.as_text()
        for parts,want in zip(observed,exact):
            got=parts[0,...,0]+1j*parts[0,...,1]
            want=want.transpose(0,2,1,4,3)
            np.testing.assert_allclose(np.asarray(got)[:,:nc,:nc,:nv,:nv],want,rtol=3e-13,atol=3e-12)
            assert parts.sharding.is_equivalent_to(NamedSharding(mesh,P(None,None,None,'x',None,'y',None)),7)
            assert not parts.sharding.is_fully_replicated
        got=exchange(jax.device_put(tcp,NamedSharding(mesh,P(None,None,None,'y'))),
                     jax.device_put(cvp,NamedSharding(mesh,P(None,None,None,'y'))),kp,omega=7.)
        want=np.einsum('kcvn,dun->kdcuv',tc,np.conj(cv[kp]))*7./(8*np.pi)
        got=got[0,...,0]+1j*got[0,...,1]
        np.testing.assert_allclose(np.asarray(got)[:,:nc,:nc,:nv,:nv],want,rtol=3e-13,atol=3e-12)


@pytest.mark.parametrize('side', [2,3])
def test_shared_downfold_slice_has_zero_tail_and_literal_selection(side):
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    from gw.downfold import slice_psi_to_centroids
    mesh=Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    mu,nb,ns=side*side*2,5,2
    raw=np.arange(2*nb*ns*mu).reshape(2,nb,ns,mu).astype(complex)*(1+.2j)
    keep=np.array([mu-1,0,side,mu//2,2],np.int32)
    width=-(-len(keep)//(side*side))*(side*side)
    sx=NamedSharding(mesh,P(None,'x',None,None));sy=NamedSharding(mesh,P(None,None,None,'y'))
    px=jax.device_put(np.conj(raw).transpose(0,3,1,2),sx)
    py=jax.device_put(raw,sy)
    x,y=slice_psi_to_centroids(px,py,keep,width,mesh)
    expected=np.pad(raw[...,keep],((0,0),(0,0),(0,0),(0,width-len(keep))))
    np.testing.assert_array_equal(np.asarray(y),expected)
    np.testing.assert_array_equal(np.asarray(x),np.conj(expected).transpose(0,3,1,2))


def test_array_head_equation_matches_report_wrapper():
    from bse import bsemat_algebra as A
    rng=np.random.default_rng(251)
    u=rng.normal(size=(7,7))+1j*rng.normal(size=(7,7))
    v=u@u.conj().T+np.eye(7);w=.6*v;z=rng.normal(size=7)+1j*rng.normal(size=7)
    a=np.linalg.solve(v,np.conj(z))
    actual=jax.jit(lambda v,w,z,a:A.head_row_values(v,w,z,a,.9,xp=jnp))(v,w,z,a)
    reference=A.head_rows(v,w,z,a,.9,rank=7)
    np.testing.assert_allclose(np.asarray(actual[1]),reference.y,rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(np.array([actual[0],actual[2],actual[3],actual[4]],float),
        [reference.W11,reference.figures['solve_residual'],reference.figures['head_row'],reference.figures['s']],
        rtol=1e-13,atol=1e-13)


def test_actual_downfold_export_stage_keeps_tensor_payloads_on_devices():
    if jax.device_count()<4:
        pytest.skip('requires four virtual CPU devices')
    import distrib_la as dla
    from ffi import fft as F
    from bse.bsemat_export import _downfold_stage
    mesh=Mesh(np.array(jax.devices()[:4]).reshape(2,2),('x','y'))
    mu,logical,nb,nq=16,13,4,3
    rng=np.random.default_rng(876)
    psi=rng.normal(size=(nq,nb,1,mu))+1j*rng.normal(size=(nq,nb,1,mu))
    psi[...,logical:]=0
    sh=NamedSharding(mesh,P(None,None,None,('x','y')))
    psid=jax.device_put(psi,sh)
    eye=np.eye(mu,dtype=complex);eye[logical:,logical:]=0
    v=np.repeat(eye[:,:,None],nq,axis=2);w=.7*v
    mat=NamedSharding(mesh,P('x','y',None)); face=NamedSharding(mesh,P('x','y'))
    vd,wd=jax.device_put(v,mat),jax.device_put(w,mat)
    z=np.zeros((nq,mu),complex);z[:,0]=1
    zd=jax.device_put(z,NamedSharding(mesh,P(None,('x','y'))))
    yd=jax.device_put(np.zeros_like(z),zd.sharding)
    original_plan=dla.plan
    def unit_plan(op,mesh,**kw):
        kw['backend']='off'
        return original_plan(op,mesh,**kw)
    original_np=np.asarray
    def no_payload_host(a,*args,**kw):
        if isinstance(a,jax.Array) and (a.ndim>=3 or (a.ndim==2 and a.dtype.kind=='c')):
            raise AssertionError('export downfold attempted a global tensor host conversion')
        return original_np(a,*args,**kw)
    with F.xla_reference(), patch.object(dla,'plan',side_effect=unit_plan), \
         patch('file_io.restart_bundle.read_interaction_orbits',return_value=None), \
         patch.dict(os.environ,{'LORRAX_BANDS_GEMM_FFI':'0'}), \
         patch.object(np,'asarray',side_effect=no_payload_host):
        result=_downfold_stage(mu_small=6,rcond=1e-9,restart='unused',psi_win=psid,
            psi_1=psid,psi_2=psid,n_rmu=logical,W_flat=wd,V_flat=vd,z_keys=zd,y_keys=yd,
            W11=np.full(nq,.7),keys=[(q,(0,0,0)) for q in range(nq)],v_head_q=np.ones(nq),
            Vbar=jax.device_put(eye,face),grid=np.array([nq,1,1]),mesh_xy=mesh)
        jax.block_until_ready(result)
    assert result['fig']['child_solve_residual_max']<2e-12
    for name in ('W_flat','Vbar','psi_1','psi_2','z_keys','y_keys'):
        assert isinstance(result[name],jax.Array)
        assert not result[name].sharding.is_fully_replicated


def test_sharded_row_write_preserves_bgw_shape_and_clips_only_padding(tmp_path):
    if jax.device_count()<9:
        pytest.skip('requires nine virtual CPU devices')
    import h5py
    from file_io.slab_io import SlabIO
    from file_io import bgw_bsemat as F
    mesh=Mesh(np.array(jax.devices()[:9]).reshape(3,3),('x','y'))
    nk,nc,nv=2,2,4
    shape=F.matrix_shape(nk,nv,nc)
    path=tmp_path/'bsemat.h5'
    with h5py.File(path,'w') as f:
        f.create_group('mats')
        for name in F.MATRICES:
            f.create_dataset(name,shape=shape,dtype=np.float64)
    local=np.arange(1*nk*3*3*6*6*2,dtype=float).reshape(1,nk,3,3,6,6,2)
    sh=NamedSharding(mesh,P(None,None,'x',None,'y',None,None))
    data=jax.device_put(local,sh)
    with SlabIO(path,mode='a',mesh=mesh) as io:
        F.register_matrices(io,shape)
        for row in range(nk):
            for name in F.MATRICES:
                io.write_slab(name,data,offset=(row,0,0,0,0,0,0))
        io.sync_writes()
    with h5py.File(path,'r') as f:
        for name in F.MATRICES:
            assert f[name].shape==shape
            expected=np.repeat(local[:,:,:nc,:nc,:nv,:nv],nk,axis=0)
            np.testing.assert_array_equal(f[name][()],expected)


def test_q0_rank_update_keeps_device_rows_and_exact_logical_mask():
    if jax.device_count()<4:
        pytest.skip('requires four virtual CPU devices')
    from bse.bsemat_export import _q0_update_operands
    mesh=Mesh(np.array(jax.devices()[:4]).reshape(2,2),('x','y'))
    sh=NamedSharding(mesh,P(None,('x','y')))
    a=np.arange(2*16).reshape(2,16).astype(complex)
    a[:,13:]=np.nan
    d=np.eye(2,dtype=complex)
    expected=np.nan_to_num(a)
    for source in (a,jax.device_put(a,sh)):
        rows,coeff=_q0_update_operands((source,d),mesh,n_mu=13,n_mu_pad=16)
        np.testing.assert_array_equal(np.asarray(rows),expected)
        np.testing.assert_array_equal(np.asarray(coeff),d)
        assert rows.sharding.is_equivalent_to(sh,2)


@pytest.mark.parametrize('side', [2,3])
def test_actual_placement_programs_never_materialize_global_wavefunction(side):
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh=Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    mu=side*side*2
    raw=(np.arange(5*7*2*mu).reshape(5,7,2,mu)+1j).astype(complex)
    root=ast.parse((Path(__file__).parents[2]/'src/bse/bsemat_export.py').read_text())
    def program(owner,name,namespace):
        outer=next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name==owner)
        node=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name==name)
        env=dict(jax=jax,jnp=jnp,np=np,partial=partial,**namespace)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'actual-export-owner','exec'),env)
        return env[name]
    for input_axis in ('x','y'):
        source=NamedSharding(mesh,P(None,None,None,input_axis))
        target=NamedSharding(mesh,P(None,None,None,('x','y')))
        placed=program('_canonical_psi','place',dict(sh=target,indices=np.array([4,0,2]),physical=mu-1,carrier=mu))
        a=jax.device_put(raw,source)
        exe=placed.lower(a).compile()
        expected=raw[[4,0,2]].copy();expected[...,-1]=0
        np.testing.assert_array_equal(np.asarray(exe(a)),expected)
        for dims in re.findall(r'c128\[([0-9,]+)\]',exe.as_text()):
            assert np.prod([int(n) for n in dims.split(',')])<expected.size
    band=-(-7//(side*side))*(side*side)
    pack=program('_band_face','pack',dict(face=NamedSharding(mesh,P(None,'x','y')),
        band_carrier=band,logical_bands=7))
    exe=pack.lower(jax.device_put(raw,target)).compile()
    expected=np.pad(raw,((0,0),(0,band-7),(0,0),(0,0))).transpose(0,3,2,1).reshape(5,mu*2,band)
    np.testing.assert_array_equal(np.asarray(exe(jax.device_put(raw,target))),expected)
    for dims in re.findall(r'c128\[([0-9,]+)\]',exe.as_text()):
        assert np.prod([int(n) for n in dims.split(',')])<raw.size


# ==========================================================================
# Source: tests/test_bsemat_qgrid_cpu.py
# ==========================================================================
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from bse.bsemat_export import bgw_kernel_q_list, pair_head_momenta
from symmetry_maps import bgw_integer_q_to_fractional


def test_full_restart_grid_covers_trs_wedge_and_preserves_explicit_template():
    """A spatial WFN header cannot expand this TRS wedge; all81 pairs need the full grid."""
    fixture = Path(__file__).parents[1] / 'fixtures/bsemat_mos2_trs_qgrid.json'
    h = json.loads(fixture.read_text())
    grid = np.asarray(h['grid'], dtype=np.int64)
    kpts, mtrx, bdot = (np.asarray(h[key]) for key in ('kpoints', 'mtrx', 'bdot'))
    native_wedge = np.asarray(h['native_eps_q'])
    incomplete = bgw_kernel_q_list(native_wedge, mtrx, bdot)
    assert len(incomplete) == 6
    with pytest.raises(ValueError, match=r'bsemat_q_list: pair \(0,1\)'):
        pair_head_momenta(kpts, bdot, incomplete)

    # The standalone carrier uses the owner's canonical full grid, not an
    # unverified q -> -q action inferred from the spatial WFN header.
    integer_grid = np.asarray(list(itertools.product(*(range(n) for n in grid))))
    full_q = bgw_integer_q_to_fractional(integer_grid, grid)
    complete = bgw_kernel_q_list(full_q, mtrx, bdot)
    assert len(complete) == 9
    heads, lengths = pair_head_momenta(kpts, bdot, complete)
    shifts = np.asarray(list(itertools.product(range(-2, 3), repeat=3)))
    for i, j in itertools.product(range(9), repeat=2):
        delta = kpts[i] - kpts[j]
        residual = heads[i, j] - delta
        assert np.max(np.abs(residual - np.rint(residual))) < 1e-12
        images = delta[None] - shifts
        independent_min = np.min(np.einsum('qi,ij,qj->q', images, bdot, images))
        assert np.isclose(lengths[i, j] ** 2, independent_min, atol=1e-12)

    # An explicit BerkeleyGW template retains its recorded q order and ties.
    template = bgw_kernel_q_list(np.asarray(h['bgw_reference_q']), mtrx, bdot)
    assert np.array_equal(template, np.asarray(h['expected_reference_kernel_q']))
    pair_head_momenta(kpts, bdot, template)


# ==========================================================================
# Source: tests/test_bsemat_split_cpu.py
# ==========================================================================
import numpy as np
import pytest

from bse.bsemat_algebra import direct_parts, exchange_part, head_split, check_split

OMEGA = 270.0


def _system(n_g, n_mu, seed):
    rng = np.random.default_rng(seed)
    Z = (rng.standard_normal((n_g, n_mu)) + 1j * rng.standard_normal((n_g, n_mu))) / np.sqrt(n_mu)
    v = np.concatenate([[60.0], rng.uniform(0.2, 6.0, n_g - 1)])
    A = (rng.standard_normal((n_mu, n_mu)) + 1j * rng.standard_normal((n_mu, n_mu))) / n_mu
    chi = -0.5 * A @ A.conj().T
    V = Z.conj().T @ (v[:, None] * Z)
    W = np.linalg.solve(np.eye(n_mu) - V @ chi, V)
    Wpw = np.linalg.solve(np.eye(n_g) - (v[:, None] * Z) @ chi @ Z.conj().T, np.diag(v))
    return rng, Z, v, V, W, Wpw


def _eigh(M):
    return np.linalg.eigh(0.5 * (M + M.conj().T))


def _dense_parts(Ccc, Cvv, Z, Wpw, lam):
    """E1a–c with M(G) = √Ω Σ_μ conj(Z[G, μ]) C(μ) and W̄ = W_PW/8π."""
    Mc = np.sqrt(OMEGA) * np.einsum("gm,bcdm->bgcd", Z.conj(), Ccc)
    Mv = np.sqrt(OMEGA) * np.einsum("gm,bwum->bgwu", Z.conj(), Cvv)
    Wb = Wpw / (8 * np.pi)
    head = np.einsum("bcd,bwu->bcdwu", Mc[:, 0], Mv[:, 0].conj())
    wing = (np.einsum("bgcd,g,bwu->bcdwu", Mc[:, 1:], Wb[1:, 0], Mv[:, 0].conj())
            + np.einsum("bcd,h,bhwu->bcdwu", Mc[:, 0], Wb[0, 1:], Mv[:, 1:].conj()))
    body = np.einsum("bgcd,gh,bhwu->bcdwu", Mc[:, 1:], Wb[1:, 1:], Mv[:, 1:].conj())
    return head, lam[:, None, None, None, None] * wing, body


def test_split_equals_plane_wave_head_wing_body_with_red_twins():
    """The ISDF split equals the plane-wave head/wing/body (full-rank and rank-deficient V), its red twins fail, exchange matches the BerkeleyGW literal form, and a downfold carries the parent split."""
    # --- split_equals_plane_wave_partition
    for (n_g, n_mu) in [(60, 24), (16, 24)]:
        rng, Z, v, V, W, Wpw = _system(n_g, n_mu, seed=n_g)
        assert np.allclose(Z.conj().T @ Wpw @ Z, W, atol=1e-10)      # E2
        sp = head_split(V, W, Z[0], v[0], eigh=_eigh)
        check_split(sp, where="synthetic")
        assert abs(sp.W11 - Wpw[0, 0].real) < 1e-9 * abs(Wpw[0, 0])  # E4
        y_pw = Wpw[0, 1:] @ Z[1:]
        assert np.linalg.norm(sp.y - y_pw) < 1e-9 * np.linalg.norm(y_pw)   # E5
        H = sp.W11 * np.outer(Z[0].conj(), Z[0])
        Y = np.outer(Z[0].conj(), sp.y) + np.outer(sp.y.conj(), Z[0])
        P1 = np.zeros((n_g, n_g)); P1[0, 0] = 1.0
        Pb = np.eye(n_g) - P1
        assert np.allclose(H, Z.conj().T @ P1 @ Wpw @ P1 @ Z, atol=1e-9)            # E6
        assert np.allclose(Y, Z.conj().T @ (P1 @ Wpw @ Pb + Pb @ Wpw @ P1) @ Z, atol=1e-9)
        assert np.allclose(W - H - Y, Z.conj().T @ Pb @ Wpw @ Pb @ Z, atol=1e-9)

        b, nc, nv = 3, 2, 3
        cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
        Ccc, Cvv = cplx(b, nc, nc, n_mu), cplx(b, nv, nv, n_mu)
        lam = rng.uniform(0.2, 1.0, b)
        got = direct_parts(Ccc, Cvv, np.broadcast_to(W, (b, n_mu, n_mu)),
                           np.broadcast_to(Z[0], (b, n_mu)), np.broadcast_to(sp.y, (b, n_mu)),
                           np.full(b, sp.W11), omega=OMEGA, lam_q=lam)
        want = _dense_parts(Ccc, Cvv, Z, Wpw, lam)
        for g, w, name in zip(got, want, ("head", "wing", "body")):
            assert np.linalg.norm(g - w) < 1e-9 * np.linalg.norm(w), name    # E7 vs E1

    # --- red_twins_fail
    rng, Z, v, V, W, Wpw = _system(60, 24, seed=7)
    y_pw = Wpw[0, 1:] @ Z[1:]
    sp = head_split(V, W, Z[0], v[0], eigh=_eigh)
    # (1) E5 without its head term: y would carry W's head along the G1 row.
    y_bad = sp.y + v[0] ** 2 * sp.figures["s"] * Z[0]
    assert np.linalg.norm(y_bad - y_pw) > 1e-2 * np.linalg.norm(y_pw)
    # (2) the conjugated column is not V's head row: the gate refuses it.
    with pytest.raises(ValueError, match="bsemat_head_row|bsemat_head_screening"):
        check_split(head_split(V, W, Z[0].conj(), v[0], eigh=_eigh), where="red twin")
    # (3) V in place of W − V: the head comes out unscreened-plus, not W11.
    a = np.linalg.solve(V, Z[0].conj())
    s_bad = float((a.conj() @ V @ a).real)
    assert abs(v[0] + v[0] ** 2 * s_bad - Wpw[0, 0].real) > 1e-2 * abs(Wpw[0, 0])

    # --- exchange_matches_bgw_literal_form_for_real_zeta
    # E7 exchange vs BerkeleyGW's Σ_G M*_vc v̄ M_v′c′ when ζ(r) is real (Z(−G) = Z(G)*).
    rng = np.random.default_rng(3)
    n_half, n_mu, nk, nc, nv = 10, 12, 2, 2, 2
    Zh = rng.standard_normal((n_half, n_mu)) + 1j * rng.standard_normal((n_half, n_mu))
    Z = np.concatenate([rng.standard_normal((1, n_mu)), Zh, Zh.conj()])   # G = 0, +G, -G
    v = np.concatenate([[0.0], np.tile(rng.uniform(0.5, 3.0, n_half), 2)])
    Vbar = Z.conj().T @ (v[:, None] * Z)
    assert np.allclose(Vbar.imag, 0, atol=1e-12)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    Ccv = cplx(nk, nc, nv, n_mu)                         # C_cv = Σ conj(ψ_c) ψ_v
    X = exchange_part(Ccv, Ccv, Vbar, omega=OMEGA)
    Mvc = np.sqrt(OMEGA) * np.einsum("gm,kcvm->kgvc", Z.conj(), Ccv.conj())   # M_vc(G), C_vc = conj(C_cv)
    lit = np.einsum("kgvc,g,pgud->pkdcuv", Mvc.conj(), v / (8 * np.pi), Mvc)
    assert np.linalg.norm(X - lit) < 1e-10 * np.linalg.norm(lit)

    # --- downfold_carries_the_parent_split
    # Z_S = Z T†, so W_S = T W T† is the parent's plane-wave W seen through ζ_S: the child
    #     kernel's exact head/wing/body is the parent split carried by T (W₁₁ unchanged, z_S = T̄ z,
    #     y_S = T̄ y). Re-splitting the child keeps a = V_S⁺ z_S* exact but recovers W₁₁ only where
    #     the head plane wave lies in the child's span (head_row_S = 1).
    rng, Z, v, V, W, Wpw = _system(60, 24, seed=3)
    sp = head_split(V, W, Z[0], v[0], eigh=_eigh)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    n_s = 10
    T = cplx(n_s, 24)
    Zs = Z @ T.conj().T                                     # ζ_S = conj(T) ζ_L, index form
    Vs, Ws = T @ V @ T.conj().T, T @ W @ T.conj().T
    assert np.allclose(Vs, Zs.conj().T @ (v[:, None] * Zs), atol=1e-10)
    assert np.allclose(Ws, Zs.conj().T @ Wpw @ Zs, atol=1e-10)
    zS, yS = T.conj() @ Z[0], T.conj() @ sp.y
    assert np.allclose(zS, Zs[0])
    b, nc, nv = 3, 2, 3
    Ccc, Cvv = cplx(b, nc, nc, n_s), cplx(b, nv, nv, n_s)
    lam = rng.uniform(0.2, 1.0, b)
    got = direct_parts(Ccc, Cvv, np.broadcast_to(Ws, (b, n_s, n_s)), np.broadcast_to(zS, (b, n_s)),
                       np.broadcast_to(yS, (b, n_s)), np.full(b, sp.W11), omega=OMEGA, lam_q=lam)
    want = _dense_parts(Ccc, Cvv, Zs, Wpw, lam)
    for g, w, name in zip(got, want, ("head", "wing", "body")):
        assert np.linalg.norm(g - w) < 1e-9 * np.linalg.norm(w), name
    sc = head_split(Vs, Ws, zS, v[0], eigh=_eigh)
    assert sc.figures["solve_residual"] < 1e-9
    assert sc.figures["head_row"] < 1 - 1e-6
    assert abs(sc.W11 - sp.W11) > 1e-6 * abs(sp.W11)


# ==========================================================================
# Source: tests/test_bsemat_w0_series_cpu.py
# ==========================================================================
import inspect

import h5py
import numpy as np
import pytest

from bse import bsemat_export
from bse.bsemat_export import export_w0_provenance
from file_io.restart_bundle import LADDER_S_CART, LADDER_W0, LADDER_WHEAD


def _file(path, *, w0="w_rpa", gw=None, ladder=False):
    with h5py.File(path, "w") as f:
        d = f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2), np.complex128))
        d.attrs["W0_ready"] = True
        if w0:
            d.attrs["screening_diagrams"] = w0
        f.create_dataset("whead", data=np.asarray([1.0 + 0j]))
        if gw:
            f.attrs["gw_screening_diagrams"] = gw
        if ladder:
            d = f.create_dataset(LADDER_W0, data=np.ones((1, 2, 2), np.complex128))
            d.attrs["W0_ready"] = True
            d.attrs["screening_diagrams"] = "w_bse"
            f.create_dataset(LADDER_WHEAD, data=np.asarray([2.0 + 0j]))
            f.create_dataset(LADDER_S_CART, data=np.eye(3, dtype=np.complex128))
    return str(path)


def test_export_prints_its_provenance_line(tmp_path):
    lines = []
    export_w0_provenance(_file(tmp_path / "rpa.h5"), {}, print_fn=lines.append)
    assert len(lines) == 1 and "W0 provenance:" in lines[0]
    assert "bsemat export" in lines[0] and "RPA W(0)" in lines[0]

    lines = []
    prov = export_w0_provenance(_file(tmp_path / "ladder.h5", gw="w_bse", ladder=True),
                                {"bse_screening_diagrams": "w_rpa"}, print_fn=lines.append)
    assert prov["gw"] == "w_bse" and prov["ladder_stored"]
    # After a w_bse GW run the line says that Sigma used the ladder W and that
    # this consumer reads the RPA one.
    assert "screening_diagrams = w_bse" in lines[0] and "this consumer reads the RPA" in lines[0]

    lines = []
    export_w0_provenance(_file(tmp_path / "old.h5", w0=None), {}, print_fn=lines.append)
    assert "unstamped" in lines[0]


def test_export_refuses_the_ladder_key_and_a_non_rpa_w0(tmp_path):
    path = _file(tmp_path / "ladder.h5", gw="w_bse", ladder=True)
    with pytest.raises(ValueError, match="GATE bsemat_ladder_w0"):
        export_w0_provenance(path, {"bse_screening_diagrams": "w_bse"}, print_fn=lambda _l: None)
    with pytest.raises(ValueError, match="GATE w0_series"):
        export_w0_provenance(_file(tmp_path / "bad.h5", w0="w_bse"), {}, print_fn=lambda _l: None)


def test_export_context_names_the_series_before_and_at_the_load():
    source = inspect.getsource(bsemat_export._export_context)
    gate = source.index("export_w0_provenance(restart, params)")
    load = source.index("load_bse_data_from_restart_sharded(\n")
    assert gate < load
    call = source[load:source.index(")", load)]
    assert 'w_series="w_rpa"' in call


# ==========================================================================
# Source: tests/test_bse_ladder_w0_cpu.py
# ==========================================================================
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io import restart_bundle
from file_io.restart_bundle import (LADDER_S_CART, LADDER_W0, LADDER_WHEAD,
                                    describe_w0_provenance, read_w0_provenance,
                                    require_ladder_w0, resolve_bse_w_series)


def _file__bse_ladder_w0(path, *, ladder=True, ready=True, stamp="w_bse", head=True):
    with h5py.File(path, "w") as f:
        d = f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2), np.complex128))
        d.attrs["W0_ready"] = True
        d.attrs["screening_diagrams"] = "w_rpa"
        f.create_dataset("whead", data=np.asarray([1.0 + 0j]))
        f.attrs["gw_screening_diagrams"] = "w_bse"
        if ladder:
            d = f.create_dataset(LADDER_W0, data=np.ones((1, 2, 2), np.complex128))
            d.attrs["W0_ready"] = ready
            if stamp:
                d.attrs["screening_diagrams"] = stamp
            if head:
                f.create_dataset(LADDER_WHEAD, data=np.asarray([2.0 + 0j]))
                f.create_dataset(LADDER_S_CART, data=np.eye(3, dtype=np.complex128))
    return str(path)


def test_key_resolves_and_refuses_unknown_values():
    assert resolve_bse_w_series(None) == "w_rpa"
    assert resolve_bse_w_series({}) == "w_rpa"
    assert resolve_bse_w_series({"bse_screening_diagrams": " W_BSE "}) == "w_bse"
    with pytest.raises(ValueError, match="bse_screening_diagrams"):
        resolve_bse_w_series({"bse_screening_diagrams": "w_rpa_resolvent"})


def test_deck_default_is_rpa(tmp_path):
    from gw.gw_config import read_lorrax_input
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nnumber_bands = 8\n")
    assert resolve_bse_w_series(read_lorrax_input(str(deck))) == "w_rpa"
    deck.write_text("[cohsex]\nsys_dim = 3\nnumber_bands = 8\nbse_screening_diagrams = w_bse\n")
    assert resolve_bse_w_series(read_lorrax_input(str(deck))) == "w_bse"


def test_ladder_w0_is_required_complete_and_stamped(tmp_path):
    require_ladder_w0(_file__bse_ladder_w0(tmp_path / "ok.h5"))
    for name, kwargs in (("absent", dict(ladder=False)), ("placeholder", dict(ready=False)),
                         ("unstamped", dict(stamp=None)), ("rpa_stamp", dict(stamp="w_rpa")),
                         ("headless", dict(head=False))):
        with pytest.raises(ValueError, match="GATE bse_ladder_w0"):
            require_ladder_w0(_file__bse_ladder_w0(tmp_path / f"{name}.h5", **kwargs))


def test_provenance_says_the_ladder_is_stored_beside_the_rung(tmp_path):
    line = describe_w0_provenance(read_w0_provenance(_file__bse_ladder_w0(tmp_path / "ok.h5")), consumer="BSE")
    assert "stored beside it as W0_ladder_qmunu" in line and "NOT stored" not in line
    line = describe_w0_provenance(
        read_w0_provenance(_file__bse_ladder_w0(tmp_path / "no.h5", ladder=False)), consumer="BSE")
    assert "NOT stored" in line


def test_metadata_and_payload_follow_the_series(tmp_path, monkeypatch):
    path = _file__bse_ladder_w0(tmp_path / "ok.h5")
    monkeypatch.setattr(restart_bundle, "_require_current", lambda _f: None)
    monkeypatch.setattr(restart_bundle, "_metadata_band_count", lambda _f: 0)
    with h5py.File(path, "a") as f:
        f.create_dataset("n_rmu_logical", data=2)
    rpa = restart_bundle.read_metadata(path)
    ladder = restart_bundle.read_metadata(path, w_series="w_bse")
    assert rpa["screened_head"][0] == 1.0 and rpa["head_cartesian"] is None
    assert ladder["screened_head"][0] == 2.0 and ladder["head_cartesian"].shape == (3, 3)
    assert rpa["screened_ready"] and ladder["screened_ready"]

    # read_bse_payload reads the dataset of the series it was given, never a rebuilt W.
    kinds = []
    monkeypatch.setattr(restart_bundle, "read_metadata",
                        lambda _p, **k: dict(screened_ready=True, grid=(1, 1, 1)))
    monkeypatch.setattr(restart_bundle, "read_interaction_gamma", lambda *a, **k: "V0")
    monkeypatch.setattr(restart_bundle, "read_interaction_qgrid",
                        lambda _f, kind, *a, **k: kinds.append((kind, k.get("nohead"))) or kind)
    out = restart_bundle.read_bse_payload(path, None, None, [0], [1], read_psi=False,
                                          w_series="w_bse")
    assert out[3] == "screened_ladder" and kinds == [("screened_ladder", False)]
    out = restart_bundle.read_bse_payload(path, None, None, [0], [1], read_psi=False)
    assert out[3] == "screened"
    with pytest.raises(ValueError, match="GATE bse_ladder_w0"):
        restart_bundle.read_bse_payload(path, None, None, [0], [1], read_psi=False,
                                        w_series="w_bse", screened_w=object())
    with pytest.raises(ValueError, match="GATE bse_ladder_w0"):
        restart_bundle.read_bse_payload(_file__bse_ladder_w0(tmp_path / "no.h5", ladder=False), None, None,
                                        [0], [1], read_psi=False, w_series="w_bse")


def test_report_row_names_both_stored_w(tmp_path):
    from gw.gw_config import LorraxConfig
    from gw.production_report import stored_w0_row

    def config(mode):
        path = tmp_path / f"{mode}.in"
        path.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = {mode}\n"
                        "screening_diagrams = w_bse\nhead_correction = off\n"
                        "number_bands = 30\nnval = 4\nncond = 4\n")
        return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                           runtime_platform="cpu", print_fn=lambda *_a: None)
    assert "W0_ladder_qmunu" in stored_w0_row(config("cohsex"))
    assert "not stored on pole route" in stored_w0_row(config("tangential"))


# ==========================================================================
# Source: tests/test_w0_reader_census_cpu.py
# ==========================================================================
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
ANNOUNCERS = ("W0 provenance:", "require_w0_series(", "require_rpa_rung(",
              "export_w0_provenance(")

#: (file under src/, function, the consumer it serves)
READERS = (
    ("file_io/restart_bundle.py", "read_bse_payload",
     "BSE loader: bse_jax, Haydock, exciton bands, TD-aGW, the fine-grid model"),
    ("file_io/restart_bundle.py", "read_downfold_geometry", "downfold (cRPA U)"),
    ("file_io/restart_bundle.py", "require_w0_series", "the shared refusing announcer"),
    ("bse/w_ladder.py", "require_rpa_rung", "the ladder's direct rung"),
    ("bse/w_ladder.py", "prepare_ladder_head", "the ladder head's rung reload"),
    ("bse/w_ladder.py", "compute_wc_qwedge", "the ladder resolvent's rung reload"),
    ("bse/bse_w_exact.py", "main", "the resolvent cross-check"),
    ("bse/bsemat_export.py", "export_w0_provenance", "the bsemat export's announcer"),
    ("bse/bsemat_export.py", "_export_context", "the bsemat export"),
    ("gw/epsmat_export.py", "open_export_source", "the epsmat export"),
    ("gw/screening.py", "read_imported_screening", "Sigma on BerkeleyGW's projected W"),
)


def _function_source(rel, name):
    text = (SRC / rel).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f"{rel}: no function {name}")


@pytest.mark.parametrize("rel,name,consumer", READERS, ids=[f"{r}:{n}" for r, n, _ in READERS])
def test_reader_announces_the_w_it_reads(rel, name, consumer):
    source = _function_source(rel, name)
    assert any(token in source for token in ANNOUNCERS), (
        f"{rel}:{name} ({consumer}) reads a stored W(0) and prints no W0 provenance line")


def test_no_unlisted_function_reads_the_stored_screened_body():
    """The low-level screened reads are reached only from listed readers."""
    listed = {(rel, name) for rel, name, _ in READERS}
    low_level = {"read_interaction", "read_interaction_qgrid", "read_interaction_gamma"}
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        text = path.read_text(encoding="utf-8")
        if "screened" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(node):
                if not (isinstance(call, ast.Call) and len(call.args) >= 2):
                    continue
                func = call.func
                called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                kind = call.args[1]
                if (called in low_level and isinstance(kind, ast.Constant)
                        and str(kind.value).startswith("screened")
                        and (rel, node.name) not in listed):
                    offenders.append(f"{rel}:{node.name}")
    # read_coarse_interactions loads W0 for the V/W interpolation payload, whose
    # only consumer (bse.vq_interp) drops it unread.
    assert sorted(set(offenders)) == ["file_io/restart_bundle.py:read_coarse_interactions"]


# ==========================================================================
# Source: tests/test_w0_series_provenance_cpu.py
# ==========================================================================
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io.restart_bundle import (describe_w0_provenance, read_w0_provenance,
                                    require_w0_series)
from gw.gw_config import ComputeMode, ScreeningDiagrams
from gw.gw_output import _stamp_screening_diagrams, stamp_w0_route


def _bundle(path, *, w0=None, head=None, lr=None, gw=None):
    with h5py.File(path, "w") as f:
        d = f.create_dataset("W0_qmunu", data=np.zeros((1, 2, 2), np.complex128))
        d.attrs["W0_ready"] = True
        if w0 is not None:
            d.attrs["screening_diagrams"] = w0
        h = f.create_dataset("whead", data=np.zeros(1, np.complex128))
        if head is not None:
            h.attrs["screening_diagrams"] = head
        if lr is not None:
            f.create_group("W0_lr").attrs["screening_diagrams"] = lr
        if gw is not None:
            f.attrs["gw_screening_diagrams"] = gw
    return str(path)


def _config(diagrams, mode=ComputeMode.COHSEX):
    return SimpleNamespace(compute_mode=mode,
                           screening=SimpleNamespace(diagrams=diagrams))


def test_writers_stamp_body_head_and_sigma_series(tmp_path):
    """A w_bse run: W0/whead stamped w_rpa (the rung), the file stamped w_bse (Sigma)."""
    path = _bundle(tmp_path / "isdf.h5")
    with h5py.File(path, "a") as f:
        f.create_group("W0_lr")          # a stale group this persist did not write
    _stamp_screening_diagrams(path, _config(ScreeningDiagrams.W_RPA),
                              members=("W0_qmunu", "whead"))
    stamp_w0_route(path, _config(ScreeningDiagrams.W_BSE))
    prov = read_w0_provenance(path)
    assert prov["W0_qmunu"] == "w_rpa" and prov["whead"] == "w_rpa"
    assert prov["W0_lr"] is None          # not written now, so not relabelled
    assert prov["gw"] == "w_bse" and prov["gw_compute_mode"] == "cohsex"
    line = describe_w0_provenance(prov, consumer="BSE")
    assert "RPA W(0)" in line and "screening_diagrams = w_bse" in line and "NOT stored" in line
    # The ladder rung and an RPA consumer accept it and log the line.
    seen = []
    require_w0_series(path, "w_rpa", consumer="rung", print_fn=seen.append)
    assert seen and "NOT stored" in seen[0]
    # x_only builds no W: no Sigma series is claimed.
    bare = _bundle(tmp_path / "bare.h5")
    stamp_w0_route(bare, _config(ScreeningDiagrams.W_RPA, ComputeMode.X_ONLY))
    assert read_w0_provenance(bare)["gw"] is None


def test_rpa_run_states_no_difference(tmp_path):
    path = _bundle(tmp_path / "rpa.h5", w0="w_rpa", head="w_rpa", gw="w_rpa")
    line = describe_w0_provenance(read_w0_provenance(path), consumer="BSE")
    assert "NOT stored" not in line and "screening_diagrams = w_rpa" in line


def test_consumer_refuses_other_series(tmp_path):
    ladder = _bundle(tmp_path / "ladder.h5", w0="w_bse", head="w_bse", gw="w_bse")
    with pytest.raises(ValueError, match="GATE w0_series:"):
        require_w0_series(ladder, "w_rpa", consumer="the ladder's direct rung W_R")
    require_w0_series(ladder, "w_bse", consumer="a ladder-W consumer", print_fn=lambda *_: None)
    rpa = _bundle(tmp_path / "rpa.h5", w0="w_rpa", gw="w_bse")
    with pytest.raises(ValueError, match="GATE w0_series:.*needs the ladder-corrected W"):
        require_w0_series(rpa, "w_bse", consumer="a ladder-W consumer")


def test_torn_and_unstamped_files(tmp_path):
    torn = _bundle(tmp_path / "torn.h5", w0="w_rpa", head="w_bse")
    with pytest.raises(ValueError, match="GATE w0_series_torn"):
        require_w0_series(torn, "w_rpa", consumer="BSE")
    torn_lr = _bundle(tmp_path / "torn_lr.h5", w0="w_rpa", head="w_rpa", lr="w_bse")
    with pytest.raises(ValueError, match="GATE w0_series_torn"):
        require_w0_series(torn_lr, "w_rpa", consumer="BSE")
    # Written before the stamp: read as RPA, and said so.
    old = _bundle(tmp_path / "old.h5")
    seen = []
    prov = require_w0_series(old, "w_rpa", consumer="BSE", print_fn=seen.append)
    assert prov["W0_qmunu"] is None and "unstamped" in seen[0]
    with pytest.raises(ValueError, match="GATE w0_series:"):
        require_w0_series(old, "w_bse", consumer="a ladder-W consumer")


# ==========================================================================
# Source: tests/test_w0_series_report_cpu.py
# ==========================================================================
from gw.gw_config import LorraxConfig
from gw.production_report import method_rows, stored_w0_row


def _config__w0_series_report(tmp_path, diagrams, *, mode="cohsex", extra=""):
    path = tmp_path / f"{diagrams}_{mode}.in"
    path.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = {mode}\n"
                    f"screening_diagrams = {diagrams}\nhead_correction = off\n"
                    "number_bands = 30\nnval = 4\nncond = 4\n" + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu", print_fn=lambda *_a: None)


def test_stored_w0_row_names_the_rpa_rung(tmp_path):
    rows = dict(method_rows(_config__w0_series_report(tmp_path, "w_bse")))
    assert "BSE ladder" in rows["screening"]
    assert "RPA W(0) in W0_qmunu" in rows["stored W(0)"]
    assert "W0_ladder_qmunu" in rows["stored W(0)"]
    resolvent = dict(method_rows(_config__w0_series_report(tmp_path, "w_rpa_resolvent")))
    assert "resolvent" in resolvent["screening"]
    assert "RPA W(0) in W0_qmunu" in resolvent["stored W(0)"]
    # The default route stores Sigma's own W(0): no extra row.
    assert "stored W(0)" not in dict(method_rows(_config__w0_series_report(tmp_path, "w_rpa")))
    assert stored_w0_row(_config__w0_series_report(tmp_path, "w_bse", extra="write_restart_tensors = false\n")) is None


# ==========================================================================
# Source: tests/test_eigenvectors_h5_layout_cpu.py
# ==========================================================================
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("jax")

from bse.bse_window import write_eigenvectors_stream  # noqa: E402

NC, NV, NK, NW = 2, 3, 2, 2
RY = 13.6056980659


def _wfn(path):
    with h5py.File(path, "w") as f:
        f["mf_header/versionnumber"] = np.int32(1)
        f["mf_header/crystal/celvol"] = 270.1
        k = f.create_group("mf_header/kpoints")
        k["nrk"], k["rk"] = np.int32(2), np.array([[0.0, 0, 0], [0.5, 0, 0]])
        k["el"], k["kgrid"] = np.zeros((1, 2, 8)), np.array([2, 1, 1], np.int32)
        f["wfns/coeffs"] = np.zeros(4)                       # not copied


def _amplitudes(rng, n_comp):
    """(NW, n_comp, NC+1, NV+1, NK): the internal layout, valence ascending,
    the pad row/column (top of each band axis) exactly zero."""
    a = np.zeros((NW, n_comp, NC + 1, NV + 1, NK), complex)
    a[:, :, :NC, :NV, :] = (rng.standard_normal((NW, n_comp, NC, NV, NK))
                            + 1j * rng.standard_normal((NW, n_comp, NC, NV, NK)))
    return a


def test_eigenvectors_h5_is_berkeleygw_layout(tmp_path):
    rng = np.random.default_rng(0)
    wfn = str(tmp_path / "WFN.h5")
    _wfn(wfn)
    evals_ry = np.array([0.20, 0.21])

    tda = _amplitudes(rng, 1)
    out = str(tmp_path / "tda.h5")
    write_eigenvectors_stream(out, evals_ry, tda, NV, NC, 2, 1, 1, NW, use_tda=True,
                              spin_kernel=1, wfn_path=wfn, wfn_grid=True)
    with h5py.File(out, "r") as f:
        assert sorted(f) == ["exciton_data", "exciton_header", "mf_header"]
        assert "wfns" not in f and f["mf_header/kpoints/el"].shape == (1, 2, 8)
        ints = ["exciton_header/versionnumber", "exciton_header/flavor",
                "exciton_header/kpoints/nk", "exciton_header/kpoints/nQ"] + [
            f"exciton_header/params/{n}" for n in (
                "bse_hamiltonian_size", "evec_sz", "nevecs", "ns", "nc", "nv",
                "spin_kernel", "use_tda")]
        assert all(f[n].dtype == np.int32 and f[n].shape == () for n in ints)
        assert [int(f[n][()]) for n in ints[4:]] == [NK * NC * NV, NK * NC * NV, NW,
                                                     1, NC, NV, 1, 1]
        assert f["exciton_header/kpoints/kpts"].shape == (NK, 3)
        assert np.allclose(f["exciton_header/kpoints/kpts"][1], [0.5, 0, 0])
        assert f["exciton_header/kpoints/exciton_Q_shifts"].shape == (1, 3)
        assert np.allclose(f["exciton_data/eigenvalues"][()], evals_ry * RY)
        shape = (1, NW, NK, NC, NV, 1, 2)
        names = ("eigenvectors", "eigenvectors_left", "eigenvectors_deexcitation",
                 "eigenvectors_deexcitation_left")
        assert all(f[f"exciton_data/{n}"].shape == shape and
                   f[f"exciton_data/{n}"].dtype == np.float64 for n in names)
        A = f["exciton_data/eigenvectors"][()]
        assert not np.any(f["exciton_data/eigenvectors_left"][()])
    A = A[..., 0] + 1j * A[..., 1]
    # BerkeleyGW's v = 1 is the VBM: internal valence index NV-1.
    want = np.transpose(tda[:, 0, :NC, :NV, :], (0, 3, 1, 2))[:, :, :, ::-1]
    assert np.array_equal(A[0, :, :, :, :, 0], want)

    full = _amplitudes(rng, 2)
    out = str(tmp_path / "full.h5")
    write_eigenvectors_stream(out, evals_ry, full, NV, NC, 2, 1, 1, NW, use_tda=False,
                              spin_kernel=0, wfn_path=wfn, wfn_grid=False,
                              k_shift=(0.5, 0.0, 0.0))
    with h5py.File(out, "r") as f:
        d = {n: f[f"exciton_data/{n}"][()] for n in names}
        assert int(f["exciton_header/params/evec_sz"][()]) == 2 * NK * NC * NV
        assert int(f["exciton_header/params/spin_kernel"][()]) == 0
        kp = f["mf_header/kpoints"]
        assert "el" not in kp and int(kp["nrk"][()]) == NK
        assert np.allclose(kp["rk"][()], f["exciton_header/kpoints/kpts"][()])
        assert np.allclose(kp["rk"][()][:, 0], [0.25, 0.75])
    assert np.array_equal(d["eigenvectors"], d["eigenvectors_left"])
    assert np.array_equal(d["eigenvectors_deexcitation"], -d["eigenvectors_deexcitation_left"])
    Y = d["eigenvectors_deexcitation"][..., 0] + 1j * d["eigenvectors_deexcitation"][..., 1]
    want = np.transpose(full[:, 1, :NC, :NV, :], (0, 3, 1, 2))[:, :, :, ::-1]
    assert np.array_equal(Y[0, :, :, :, :, 0], want)
    _check_eigenvalues_dat(tmp_path)


def test_bse_io_tda_prestripe_hint_is_1x_while_full_bse_is_4x(tmp_path, monkeypatch):
    """TDA eigenvectors only populate 1 of 4 BGW datasets (no 4x over-prestriping); full-BSE keeps 4x."""
    from file_io import commit_state

    rng = np.random.default_rng(7)
    wfn = str(tmp_path / "WFN_ps.h5")
    _wfn(wfn)
    evals_ry = np.array([0.20, 0.21])
    seen: list[int] = []
    orig_ps = commit_state.prestripe_new_file

    def _spy(path, *, expected_bytes, **kw):
        seen.append(int(expected_bytes))
        return orig_ps(path, expected_bytes=expected_bytes, **kw)

    monkeypatch.setattr(commit_state, "prestripe_new_file", _spy)
    one_dset_bytes = int(np.prod((1, NW, NK, NC, NV, 1, 2))) * 8

    out_tda = str(tmp_path / "tda_ps.h5")
    write_eigenvectors_stream(out_tda, evals_ry, _amplitudes(rng, 1), NV, NC, 2, 1, 1, NW,
                              use_tda=True, spin_kernel=1, wfn_path=wfn, wfn_grid=True)
    out_full = str(tmp_path / "full_ps.h5")
    write_eigenvectors_stream(out_full, evals_ry, _amplitudes(rng, 2), NV, NC, 2, 1, 1, NW,
                              use_tda=False, spin_kernel=0, wfn_path=wfn, wfn_grid=True)
    assert seen == [one_dset_bytes, 4 * one_dset_bytes]
    with h5py.File(out_tda, "r") as f:
        assert set(f["exciton_data"].keys()) >= {
            "eigenvalues", "eigenvectors", "eigenvectors_left",
            "eigenvectors_deexcitation", "eigenvectors_deexcitation_left",
        }


def _check_eigenvalues_dat(tmp_path):
    """Three axes -> eigenvalues_b1..b3.dat, one polarization -> eigenvalues.dat;
    the triplet run writes the same files and rows, its header ' mg '."""
    from bse.absorption_common import write_bgw_eigenvalues
    D = np.array([[1 + 1j, 0.5, 0.0], [0.1j, 2.0, 1.0]])
    kw = dict(n_spin=1, n_spinor=1, vol_supercell=1080.4)
    files = {}
    for kind in ("singlet", "triplet"):
        d = tmp_path / kind
        d.mkdir()
        names = write_bgw_eigenvalues(d, [3.1, 3.2], D, triplet=kind == "triplet", **kw)
        files[kind] = {p.split("/")[-1]: open(p).read().splitlines() for p in names}
    assert sorted(files["singlet"]) == ["eigenvalues_b1.dat", "eigenvalues_b2.dat",
                                        "eigenvalues_b3.dat"] == sorted(files["triplet"])
    for name, s in files["singlet"].items():
        t = files["triplet"][name]
        assert s[:3] == t[:3] and s[4:] == t[4:]
        assert s[3] == "#       eig (eV)   abs(dipole)^2      Re(dipole)    Im(dipole)"
        assert t[3] == "#       eig (eV)   abs(dipole)^2 mg   Re(dipole)    Im(dipole)"
    one = write_bgw_eigenvalues(tmp_path, [3.1, 3.2], D, directions=np.array([[0, 0, 1.0]]),
                                labels=("e",), **kw)
    assert [p.split("/")[-1] for p in one] == ["eigenvalues.dat"]
    row = open(one[0]).read().splitlines()[5]
    assert row == "  0.32000000E+01  0.10000000E+01  0.10000000E+01  0.00000000E+00"


# ==========================================================================
# Source: tests/test_eigenvalues_noeh_cpu.py
# ==========================================================================
import numpy as np

from bse.absorption_common import bgw_noeh_lines, write_bgw_eigenvalues_noeh

BGW_HEADER = [
    "# neig  =     1024",
    "# vol   =  0.172868583E+05",
    "# nspin, nspinor, nkpt, ncb, nvb =        1       1      64       4       4",
    "#   ik    ic    iv    is         ec (eV)         ev (eV)        eig (eV)"
    "   abs(dipole)^2      Re(dipole)      Im(dipole)",
]
#: (ik, ic, iv, is, ec, ev, eig, |d|^2, Re d, Im d) of rows 1 and 4.
BGW_ROWS = [
    (1, 1, 1, 1, 8.8203133, 6.2797338, 2.5405794, 8.9128003, 2.4463907, 1.7111320),
    (1, 1, 4, 1, 8.8203133, -5.6985719, 14.518885, 0.063200583, -0.050306884, 0.24631240),
]


def _parse(row):
    assert len(row) == 4 * 6 + 6 * 16
    ints = [int(row[6 * i:6 * i + 6]) for i in range(4)]
    return ints + [float(row[24 + 16 * i:40 + 16 * i]) for i in range(6)]


def test_noeh_header_and_rows_match_berkeleygw(tmp_path):
    nk, nc, nv = 64, 4, 4
    ec = np.zeros((nk, nc))
    ev = np.zeros((nk, nv))
    d = np.zeros((nk, nc, nv), complex)
    ec[0, 0] = 8.8203133
    ev[0, nv - 1], ev[0, 0] = 6.2797338, -5.6985719          # LORRAX: valence ascending
    d[0, 0, nv - 1] = 2.4463907 + 1.7111320j
    d[0, 0, 0] = -0.050306884 + 0.24631240j
    lines = bgw_noeh_lines(ec, ev, d, n_spin=1, n_spinor=1, vol_supercell=17286.8583)
    assert lines[:4] == BGW_HEADER
    assert len(lines) == 4 + nk * nc * nv
    for want, row in zip(BGW_ROWS, (lines[4], lines[7])):
        got = _parse(row)
        assert got[:4] == list(want[:4])
        np.testing.assert_allclose(got[4:], want[4:], rtol=2e-7, atol=0)
    assert _parse(lines[8])[:3] == [1, 2, 1] and _parse(lines[4 + nc * nv])[:3] == [2, 1, 1]

    d3 = np.stack([d, 2 * d, 0 * d])
    names = write_bgw_eigenvalues_noeh(tmp_path, ec, ev, d3, n_spin=1, n_spinor=1,
                                       vol_supercell=17286.8583)
    assert [p.split("/")[-1] for p in names] == [
        "eigenvalues_b1_noeh.dat", "eigenvalues_b2_noeh.dat", "eigenvalues_b3_noeh.dat"]
    b2 = open(names[1]).read().splitlines()
    np.testing.assert_allclose(_parse(b2[4])[8:], [2 * 2.4463907, 2 * 1.7111320], rtol=1e-7)
    one = write_bgw_eigenvalues_noeh(tmp_path, ec, ev, d3, n_spin=1, n_spinor=1,
                                     vol_supercell=1.0, directions=np.array([[1.0, 0, 0]]),
                                     labels=("e",))
    assert [p.split("/")[-1] for p in one] == ["eigenvalues_noeh.dat"]


def test_bsemat_export_imports_read_isdf_header_from_restart_bundle():
    """Wave 30 regression: _export_context must import read_isdf_header from restart_bundle."""
    import ast
    from pathlib import Path
    import file_io.restart_bundle as rb

    assert hasattr(rb, "read_isdf_header")
    src = Path(os.path.join(os.path.dirname(__file__), "..", "..", "src", "bse", "bsemat_export.py")).read_text()
    tree = ast.parse(src)
    imports = [
        (node.module, [a.name for a in node.names])
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and any(a.name == "read_isdf_header" for a in node.names)
    ]
    assert imports == [("file_io.restart_bundle", ["read_isdf_header"])]


def test_bsemat_htransform_window_matches_fh_interp_initialize_wfns_signature(monkeypatch, tmp_path):
    """Qflag=0 regression: htransform_window must only pass valid kwargs to fh_interp.initialize_wfns."""
    import inspect
    from types import SimpleNamespace
    import bandstructure.fh_interp as fh_interp
    import bandstructure.bse_setup as bse_setup
    import bse.bsemat_export as bme
    import gw.gw_config as gw_config

    real_sig = inspect.signature(fh_interp.initialize_wfns)
    captured = {}
    closed = []

    class _FakeWfn:
        def close(self):
            closed.append(True)

    def _stub_setup(path, mesh_xy=None):
        return _FakeWfn(), SimpleNamespace()

    def _stub_init(*args, **kwargs):
        bound = real_sig.bind(*args, **kwargs)
        captured["kwargs"] = dict(kwargs)
        captured["bound_keys"] = sorted(bound.arguments.keys())
        meta = SimpleNamespace(nkx=1, nky=1, nkz=1)
        basis = SimpleNamespace(ctilde=np.zeros((1, 4, 2)), basis_at_nodes=np.zeros((2, 2)))
        enk = np.zeros((1, 4))
        return args[0] if False else _FakeWfn(), SimpleNamespace(), meta, None, basis, enk

    def _stub_cond(enk_sigma, **kwargs):
        return 0, 2, None

    def _stub_fi(**kwargs):
        return SimpleNamespace(
            psi_rmu_Y=jnp.zeros((1, 2, 1, 2), dtype=jnp.complex128),
            enk_full=jnp.zeros((1, 2), dtype=jnp.float64),
            n_mu_logical=2,
        )

    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nwfn_file = WFN.h5\ncentroids_file = centroids.txt\nnval = 1\n")
    monkeypatch.setattr(gw_config, "read_lorrax_input", lambda p: {
        "wfn_file": "WFN.h5", "centroids_file": "centroids.txt", "nval": 1,
    })
    monkeypatch.setattr(gw_config, "linalg_resolution", lambda p: SimpleNamespace(layout="native"))
    monkeypatch.setattr(fh_interp, "setup_wfn_and_sym", _stub_setup)
    monkeypatch.setattr(fh_interp, "initialize_wfns", _stub_init)
    monkeypatch.setattr(bse_setup, "resolve_conduction_window", _stub_cond)
    monkeypatch.setattr(bse_setup, "compute_wfns_fi", _stub_fi)

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    psi, enk, receipts = bme.htransform_window(
        str(deck), np.zeros((1, 3)), n_val=1, n_cond=1, n_rmu=2, n_rmu_pad=2, mesh_xy=mesh,
    )
    assert "distrib_la_batched_route" not in captured["kwargs"]
    assert psi.shape == (1, 2, 1, 2)
    assert enk.shape == (1, 2)
    assert closed == [True]


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("use_scratch", [False, True])
def test_1q_direct_and_exchange_summa_match_literal_in_ram_and_scratch_spill(tmp_path, ns, use_scratch):
    """Strict 1-q streaming direct + 2D-SUMMA exchange matches literal E7 in RAM and RankLocalScratchFile spill."""
    if jax.device_count() < 4:
        pytest.skip("requires four virtual CPU devices")
    from bse import bsemat_algebra as A
    from bse.bsemat_export import (
        _exchange_tcv_summa,
        _row_programs,
        _write_direct_and_exchange_1q,
    )
    from file_io import bgw_bsemat as F

    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    nk, nv, nc, mu = 3, 3, 2, 16
    side = 2
    nv_pad = -(-nv // side) * side
    nc_pad = -(-nc // side) * side
    rng = np.random.default_rng(707 + ns + int(use_scratch))
    draw = lambda shp: rng.normal(size=shp) + 1j * rng.normal(size=shp)
    v_raw, c_raw = draw((nk, nv, ns, mu)), draw((nk, nc, ns, mu))
    v_pad = np.pad(v_raw, ((0, 0), (0, nv_pad - nv), (0, 0), (0, 0)))
    c_pad = np.pad(c_raw, ((0, 0), (0, nc_pad - nc), (0, 0), (0, 0)))

    W_q = [draw((mu, mu)) for _ in range(nk)]
    W_q = [0.5 * (w + w.conj().T) for w in W_q]
    Vbar = draw((mu, mu))
    Vbar = 0.5 * (Vbar + Vbar.conj().T)
    z = draw((nk, mu))
    y = draw((nk, mu))
    w11 = np.array([0.7, 1.1, 0.9], dtype=np.float64)
    iq_pair = np.array([[(i - j) % nk for j in range(nk)] for i in range(nk)], dtype=np.int32)
    key_pair = iq_pair.copy()
    lam_pair = np.array([[1.0 if i == j else 1.5 + 0.2 * ((i - j) % nk) for j in range(nk)] for i in range(nk)])
    omega = 7.5

    class _FakeStreamer:
        is_ibz = {"W0_qmunu": False}

        def __init__(self):
            self._tiles = [jax.device_put(w, NamedSharding(mesh, P("x", "y"))) for w in W_q]

        def parent_groups(self, ds, iqs):
            return [(int(q), [int(q)]) for q in iqs]

        def read_single_q(self, ds, iq):
            return self._tiles[int(iq)]

    p1y = jax.device_put(v_pad, NamedSharding(mesh, P(None, None, None, "y")))
    p2y = jax.device_put(c_pad, NamedSharding(mesh, P(None, None, None, "y")))
    Vbar_d = jax.device_put(Vbar, NamedSharding(mesh, P("x", "y")))
    z_d = jax.device_put(z, NamedSharding(mesh, P(None, ("x", "y"))))
    y_d = jax.device_put(y, NamedSharding(mesh, P(None, ("x", "y"))))

    Ccv, T_cv = _exchange_tcv_summa(p2y, p1y, Vbar_d, mesh)
    _, exch_prog = _row_programs(mesh)
    exch_exe = exch_prog.lower(T_cv, Ccv, jax.device_put(np.asarray(0, np.int32), NamedSharding(mesh, P())), omega=omega).compile()

    out_path = str(tmp_path / f"bsemat_ns{ns}_sp{int(use_scratch)}.h5")
    shape = F.matrix_shape(nk, nv, nc)
    with h5py.File(out_path, "w") as f:
        f.create_group("mats")
        for name in F.MATRICES:
            f.create_dataset(name, shape=shape, dtype=np.float64)

    with patch("lxkit.memory.room", return_value=1 << 40):
        fro = _write_direct_and_exchange_1q(
            out_path=out_path, shape=shape, nk=nk, n1_pad=nv_pad, n2_pad=nc_pad,
            mu_pad=mu, omega=omega, mesh_xy=mesh,
            p1y=p1y, p2y=p2y, iq_pair=iq_pair, key_pair=key_pair, lam_pair=lam_pair,
            z_keys=z_d, y_keys=y_d, W11=w11, streamer=_FakeStreamer(),
            T_cv=T_cv, Ccv=Ccv, exchange_exe=exch_exe,
            chunk_bytes=1,  # force multi-chunk B=1
            host_stage_limit=(1 if use_scratch else (1 << 30)),
        )

    cv_ref = A.pair_amplitudes(c_raw, v_raw)
    exch_ref = A.exchange_part(cv_ref, cv_ref, Vbar, omega=omega)
    W_stack = np.stack(W_q, axis=0)
    with h5py.File(out_path, "r") as f:
        mats = [f[name][..., 0] + 1j * f[name][..., 1] for name in F.MATRICES]
    for kp in range(nk):
        cc = A.pair_amplitudes(c_raw, np.broadcast_to(c_raw[kp], c_raw.shape))
        vv = A.pair_amplitudes(v_raw, np.broadcast_to(v_raw[kp], v_raw.shape))
        iqs = iq_pair[:, kp]
        exact = A.direct_parts(cc, vv, W_stack[iqs], z[iqs], y[iqs], w11[iqs],
                               omega=omega, lam_q=lam_pair[:, kp])
        for m, want in enumerate(exact):
            np.testing.assert_allclose(mats[m][kp], want.transpose(0, 2, 1, 4, 3), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(mats[3], exch_ref, rtol=2e-12, atol=2e-12)
    for m in range(4):
        np.testing.assert_allclose(np.sqrt(fro[m]), np.linalg.norm(mats[m]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ns", [1, 2])
def test_1q_pair_density_gram_and_downfold_match_reference(ns):
    """1-q _pair_density_gram_1q and 1-q streaming _downfold_stage match legacy downfold to < 1e-12."""
    if jax.device_count() < 4:
        pytest.skip("requires four virtual CPU devices")
    import distrib_la as dla
    from ffi import fft as F
    from bse.bsemat_export import _DownfoldWProvider, _downfold_stage, _pair_density_gram_1q
    from gw.downfold import BandWindow, pair_density_gram

    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    mu, logical, nb, nq = 16, 13, 4, 3
    rng = np.random.default_rng(999 + ns)
    psi = rng.normal(size=(nq, nb, ns, mu)) + 1j * rng.normal(size=(nq, nb, ns, mu))
    psi[..., logical:] = 0
    sh = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    psid = jax.device_put(psi, sh)
    psiX = jax.device_put(np.conj(psi).transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, None)))
    psiY = jax.device_put(psi, NamedSharding(mesh, P(None, None, None, "y")))

    with F.xla_reference():
        S_ref = np.asarray(pair_density_gram(psiX, psiY, BandWindow((0, nb), (0, nb)), kgrid=(nq, 1, 1), mesh_xy=mesh))
        for iq in range(nq):
            S_1q = np.asarray(_pair_density_gram_1q(psiX, psiY, iq, kgrid=(nq, 1, 1), mesh_xy=mesh))[0]
            np.testing.assert_allclose(S_1q, S_ref[iq], rtol=1e-12, atol=1e-12)

    eye = np.eye(mu, dtype=complex)
    eye[logical:, logical:] = 0
    v = np.repeat(eye[:, :, None], nq, axis=2)
    w = 0.7 * v
    mat = NamedSharding(mesh, P("x", "y", None))
    face = NamedSharding(mesh, P("x", "y"))
    vd, wd = jax.device_put(v, mat), jax.device_put(w, mat)
    z = np.zeros((nq, mu), complex)
    z[:, 0] = 1
    zd = jax.device_put(z, NamedSharding(mesh, P(None, ("x", "y"))))
    yd = jax.device_put(np.zeros_like(z), zd.sharding)

    class _FakeStreamer:
        is_ibz = {"W0_qmunu": False, "V_qmunu": False}

        def parent_groups(self, ds, iqs):
            return [(int(q), [int(q)]) for q in iqs]

        def read_single_q(self, ds, iq):
            return jax.device_put(0.7 * eye if ds == "W0_qmunu" else eye, face)

    original_plan = dla.plan
    def unit_plan(op, m, **kw):
        kw["backend"] = "off"
        return original_plan(op, m, **kw)

    with F.xla_reference(), patch.object(dla, "plan", side_effect=unit_plan), \
         patch("file_io.restart_bundle.read_interaction_orbits", return_value=None), \
         patch("common.gpu_utils.shared_device_room", return_value=1 << 40), \
         patch.dict(os.environ, {"LORRAX_BANDS_GEMM_FFI": "0"}):
        ref = _downfold_stage(
            mu_small=6, rcond=1e-9, restart="unused", psi_win=psid, psi_1=psid, psi_2=psid,
            n_rmu=logical, W_flat=wd, V_flat=vd, z_keys=zd, y_keys=yd,
            W11=np.full(nq, 0.7), keys=[(q, (0, 0, 0)) for q in range(nq)], v_head_q=np.ones(nq),
            Vbar=jax.device_put(eye, face), grid=np.array([nq, 1, 1]), mesh_xy=mesh)
        got = _downfold_stage(
            mu_small=6, rcond=1e-9, restart="unused", psi_win=psid, psi_1=psid, psi_2=psid,
            n_rmu=logical, W_flat=None, V_flat=None, z_keys=zd, y_keys=yd,
            W11=np.full(nq, 0.7), keys=[(q, (0, 0, 0)) for q in range(nq)], v_head_q=np.ones(nq),
            Vbar=jax.device_put(eye, face), grid=np.array([nq, 1, 1]), mesh_xy=mesh,
            streamer=_FakeStreamer())
        try:
            np.testing.assert_allclose(np.asarray(got["Vbar"]), np.asarray(ref["Vbar"]), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(got["z_keys"]), np.asarray(ref["z_keys"]), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(got["y_keys"]), np.asarray(ref["y_keys"]), rtol=1e-12, atol=1e-12)
            ref_w = np.asarray(ref["W_flat"])
            for iq in range(nq):
                np.testing.assert_allclose(np.asarray(got["W_provider"].get(iq)), ref_w[:, :, iq], rtol=1e-12, atol=1e-12)
            # Also verify RankLocalScratchFile spill roundtrip on _DownfoldWProvider.
            sp = _DownfoldWProvider(nq, int(got["fig"]["mu_S_pad"]), mesh, spill=True)
            try:
                for iq in range(nq):
                    sp.put(iq, got["W_provider"].get(iq))
                for iq in range(nq):
                    np.testing.assert_allclose(np.asarray(sp.get(iq)), ref_w[:, :, iq], rtol=1e-13, atol=1e-13)
            finally:
                sp.close()
        finally:
            got["W_provider"].close()
