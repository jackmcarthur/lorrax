"""Consolidated LORRAX test suite: ``tests/unit/test_unit_dipole_and_psp.py``.

Covers: test_dipole_bispinor_stamp, test_dipole_iq_list_cpu, test_dipole_owned_windows_cpu, test_gaunt_upf_gate, test_upf_bare_ampersand_cpu, test_dft_boundary_cpu, test_trs_qe_decides.
"""

# ==========================================================================
# Source: tests/test_dipole_bispinor_stamp.py
# ==========================================================================
import h5py


def _dipole(path, **attrs):
    from file_io.dipole import DIPOLE_FORMAT_ATTR, DIPOLE_FORMAT_VERSION
    with h5py.File(path, "w") as h5:
        h5.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        h5.attrs["prov_skip_vnl"] = False
        h5.attrs["prov_vnl_mode"] = "analytic"
        for key, value in attrs.items():
            h5.attrs[key] = value
    return path


def test_absent_bispinor_stamp_refuses_only_on_a_bispinor_run(tmp_path):
    from file_io.restart_bundle import dipole_operator_mismatches
    op = dict(skip_vnl=False, vnl_mode="analytic")
    legacy = _dipole(tmp_path / "legacy.h5")
    two = _dipole(tmp_path / "two.h5", prov_bispinor=False)
    four = _dipole(tmp_path / "four.h5", prov_bispinor=True)
    # Two-component run: a legacy file still reads (no stamp to compare).
    assert dipole_operator_mismatches(legacy, bispinor=False, **op) == []
    # Bispinor run (charge head = two-spinor dipole).
    run = dict(bispinor=False, bispinor_run=True, **op)
    assert dipole_operator_mismatches(two, **run) == []
    assert dipole_operator_mismatches(legacy, **run) == [
        ("prov_bispinor", "<absent>", False)]
    assert [k for k, _g, _w in dipole_operator_mismatches(four, **run)] == [
        "prov_bispinor"]


# ==========================================================================
# Source: tests/test_dipole_iq_list_cpu.py
# ==========================================================================
import pytest


def test_default_is_every_stored_q_and_past_them_refuses():
    from tests._wave_fixtures import _lazy_import_driver
    gd = _lazy_import_driver("psp.get_dipole_mtxels")
    assert gd.finite_q_iq_list(None, 9) == list(range(9))
    assert gd.finite_q_iq_list([0, 4, 8], 9) == [0, 4, 8]
    for bad in ([9], [-1], [3, 25]):
        with pytest.raises(ValueError, match="dipole_finite_q_iq_list"):
            gd.finite_q_iq_list(bad, 9)


# ==========================================================================
# Source: tests/test_dipole_owned_windows_cpu.py
# ==========================================================================
from pathlib import Path
from unittest.mock import patch

import runtime
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from file_io.restart_bundle import load_dipole_h5, read_dipole_cv_block
from file_io.slab_io import SlabIO
from file_io.commit_state import set_commit_state

jax.config.update("jax_enable_x64", True)


def write_dipole_fixture(path, *, legacy=False):
    """A valid full file; selected carrier ghosts lie inside other bands."""
    nk, nb = 2, 23
    rng = np.random.default_rng(714)
    a = rng.normal(size=(3,nk,nb,nb)) + 1j*rng.normal(size=(3,nk,nb,nb))
    v = a + a.swapaxes(-1,-2).conj()
    energies = np.stack([np.linspace(-4,5,nb) + .03*k for k in range(nk)])
    with h5py.File(path,"w") as f:
        f.attrs.update(format_version=2, band_min=0, band_max=nb, nbands=nb, nk=nk, basis="dft", prov_wfn_sha256="fixture")
        f["dipole_cart"] = v
        if legacy:
            f["deltaE"] = energies[:,:,None]-energies[:,None,:]
        else:
            f["band_energies"] = energies
        set_commit_state(f, True)
    return v, energies


def mesh_for(side):
    if jax.device_count() < side*side:
        pytest.skip("requires nine virtual CPU devices")
    return Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),("x","y"))


def no_global_host(a,*args,**kwargs):
    if isinstance(a,jax.Array) and isinstance(a.sharding,NamedSharding) and a.ndim>=3:
        raise AssertionError("optical field converted to a global host tensor")
    return _ASARRAY(a,*args,**kwargs)


_ASARRAY = np.asarray


@pytest.mark.parametrize("side,legacy",[(2,False),(3,False),(3,True)])
def test_real_window_reader_padding_and_optical_outputs(tmp_path,side,legacy):
    from bse import absorption_common as AC
    from bse.absorption_common import (build_dipole_vector_bse, _transition_spectrum,
        project_dipoles, write_bgw_eigenvalues_noeh, bgw_noeh_lines)
    from bse.head_resolvent import build_head_dipole, build_head_rhs
    from bse.bse_ring_comm import make_bse_shardings
    from common.chi_from_dipole import compute_S_omega_cv
    mesh = mesh_for(side)
    path = tmp_path/"dipole.h5"
    v,e = write_dipole_fixture(path,legacy=legacy)
    wfn = tmp_path/"WFN.h5"
    with h5py.File(wfn,"w"):
        pass
    rows,cols=(11,16),(4,11)
    rp,cp=-(-5//side)*side,-(-7//side)*side
    rep=NamedSharding(mesh,P())
    data=dict(psi_c_X=jax.device_put(np.zeros((2,rp,1,side*side),complex),
        NamedSharding(mesh,P(None,None,None,("x","y")))),
        n_cond=5,n_val=7,n_cond_pad=rp,n_val_pad=cp,nkx=2,nky=1,nkz=1,
        eps_c=jax.device_put(np.pad(e[:,11:16],((0,0),(0,rp-5)),constant_values=1000),rep),
        eps_v=jax.device_put(np.pad(e[:,4:11],((0,0),(0,cp-7)),constant_values=-1000),rep))
    seen=[]
    real_read=SlabIO.read_slab
    real_open_pf=SlabIO.open_prefetch
    def read(self,name,**kw):
        seen.append((name,kw.copy()))
        return real_read(self,name,**kw)
    def open_pf(self,name,**kw):
        pf=real_open_pf(self,name,**kw)
        if pf is not None and getattr(pf,"is_contig",False):
            real_sub=pf.submit
            def sub(offset,shape,valid_shape=None,**skw):
                seen.append((name,{"partition_spec":kw.get("partition_spec"),
                    "shape":shape,"valid_shape":valid_shape,"offset":offset}))
                return real_sub(offset,shape,valid_shape=valid_shape,**skw)
            pf.submit=sub
        return pf
    with (patch.object(SlabIO,"read_slab",read),
          patch.object(SlabIO,"open_prefetch",open_pf),
          patch.object(np,"asarray",side_effect=no_global_host)):
        velocity,delta,attrs=load_dipole_h5(path,wfn_path=wfn,mesh_xy=mesh,
            band_rows=rows,band_cols=cols)
        with patch.object(AC,"_deck_wfn_fingerprint",return_value="fixture"):
            d,public_delta=AC.window_dipoles(data,path,n_occ=11,wfn_path=wfn)
        operator_delta=AC.window_transition_energies(data)
        ec,ev=AC.window_band_energies(data)
        pair=build_head_dipole(velocity,delta,n_cond_pad=rp,n_val_pad=cp)
        rhs=build_head_rhs(pair,make_bse_shardings(mesh),physical_branches=True)
        directions=np.array([[1.,0.,0.],[0.,.6,.8]])
        pol=project_dipoles(d,directions)
        omega=np.linspace(.1,4.,9)
        spectra={kind:_transition_spectrum(pol,delta,omega,.13,kind)
                 for kind in ("lorentzian","gaussian")}
        text=write_bgw_eigenvalues_noeh(tmp_path,e[:,11:16],e[:,4:11],d,
            n_spin=1,n_spinor=2,vol_supercell=28.,directions=directions,labels=("a","b"))
    assert attrs["band_rows"]==rows and attrs["band_cols"]==cols
    request=next(kw for name,kw in seen if name=="dipole_cart")
    assert request["partition_spec"]==P(None,None,"x","y")
    assert request["shape"]==(3,2,rp,cp) and request["valid_shape"]==(3,2,5,7)
    de=e[:,11:16,None]-e[:,None,4:11]
    dv=v[:,:,11:16,4:11]/de[None]
    vp=np.pad(v[:,:,11:16,4:11],((0,0),(0,0),(0,rp-5),(0,cp-7)))
    np.testing.assert_array_equal(np.asarray(velocity),vp)
    np.testing.assert_allclose(np.asarray(delta)[:,:5,:7],de,rtol=0,atol=0)
    assert np.isinf(np.asarray(delta)[:,5:]).all() and np.isinf(np.asarray(delta)[:,:,7:]).all()
    np.testing.assert_array_equal(np.asarray(public_delta),np.asarray(delta))
    np.testing.assert_array_equal(np.asarray(operator_delta),np.asarray(delta))
    np.testing.assert_array_equal(ec,e[:,11:16])
    np.testing.assert_array_equal(ev,e[:,4:11])
    expected=np.pad(dv.transpose(0,2,3,1),((0,0),(0,rp-5),(0,cp-7),(0,0)))
    np.testing.assert_allclose(np.asarray(pair),expected,rtol=3e-15,atol=3e-15)
    np.testing.assert_allclose(np.asarray(rhs),np.stack([expected,expected.conj()]),rtol=3e-15,atol=3e-15)
    assert not velocity.sharding.is_fully_replicated and not pair.sharding.is_fully_replicated
    assert not pol.sharding.is_fully_replicated
    assert max(x.data.nbytes for x in pol.addressable_shards)==pol.nbytes//(side*side)
    assert max(x.data.nbytes for x in velocity.addressable_shards)==velocity.nbytes//(side*side)
    dp=np.einsum("pa,akcv->pkcv",directions,dv)
    for kind,got in spectra.items():
        distance=omega[:,None,None,None]-de[None]
        kernel=(.13/(np.pi*(distance**2+.13**2)) if kind=="lorentzian" else
                np.exp(-.5*(distance/.13)**2)/(np.sqrt(2*np.pi)*.13))
        want=np.column_stack([np.einsum("wkcv,pkcv->wp",kernel,np.abs(dp)**2),kernel.sum(axis=(1,2,3))])
        np.testing.assert_allclose(got,want,rtol=3e-14,atol=3e-14)
    for file,dpol in zip(text,dp):
        expected_text="\n".join(bgw_noeh_lines(e[:,11:16],e[:,4:11],dpol,
            n_spin=1,n_spinor=2,vol_supercell=28.))+"\n"
        assert Path(file).read_text()==expected_text
    with patch.object(np,"asarray",side_effect=no_global_host):
        all_v,all_de=read_dipole_cv_block(path,nelec=11,mesh=mesh,wfn_path=wfn)
        tensor=compute_S_omega_cv(all_v,all_de,14.,2,1,2,jnp.array([.2+.3j]))
    de_all=e[:,11:,None]-e[:,None,:11]
    weight=4/(14*2*1*2)/(de_all*((.2+.3j)**2-de_all**2))
    reference=np.einsum("akcv,kcv,bkcv->ab",v[:,:,11:,:11].conj(),weight,v[:,:,11:,:11])
    np.testing.assert_allclose(np.asarray(tensor)[0],reference,rtol=3e-14,atol=3e-14)


@pytest.mark.parametrize("side",[2,3])
def test_qp_full_active_square_includes_same_class_commutator(tmp_path,side):
    from bse.bse_qp_rotation import qp_window_dipoles
    mesh=mesh_for(side)
    path=tmp_path/"dipole.h5"
    v,e=write_dipole_fixture(path)
    wfn=tmp_path/"WFN.h5"
    with h5py.File(wfn,"w"):
        pass
    q0,q1,nocc=2,9,4
    n=7
    rng=np.random.default_rng(602+side)
    u=np.stack([np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0] for _ in range(2)])
    eqp=np.tile(np.array([-2.,-1.,.6,1.2,2.,2.7,3.]),(2,1))
    qp=dict(band_range=(q0,q1),n_occ=nocc,n_val=2,n_cond=3,
        U_val=u[:,:,:2],U_cond=u[:,:,2:5],eps_v=eqp[:,:2],eps_c=eqp[:,2:5])
    shape=(-(-3//side)*side,-(-2//side)*side)
    with patch.object(np,"asarray",side_effect=no_global_host):
        velocity,de,_=load_dipole_h5(path,wfn_path=wfn,mesh_xy=mesh,
            band_rows=(q0,q1),band_cols=(q0,q1))
        got,delta=qp_window_dipoles(velocity,de,qp,mesh_xy=mesh,output_shape=shape)
    active=v[:,:,q0:q1,q0:q1]
    energies=e[:,q0:q1]
    cross=(np.arange(n)[:,None]<2)!=(np.arange(n)[None,:]<2)
    denom=energies[:,:,None]-energies[:,None,:]
    w=np.zeros_like(active)
    np.divide(active,denom[None],out=w,where=cross[None,None])
    dh=np.einsum("kij,kj,klj->kil",u,eqp,u.conj())-np.array([np.diag(row) for row in energies])
    corrected=active+dh[None]@w-w@dh[None]
    uc=u[:,:,2:5].conj().swapaxes(-1,-2)[None]
    uv=u[:,:,:2][None]
    gap=eqp[:,2:5,None]-eqp[:,None,:2]
    reference=(uc@corrected@uv)/gap[None]
    bare_rotation=uc@w@uv
    assert np.max(np.abs(reference-bare_rotation))>1e-3
    np.testing.assert_allclose(np.asarray(got)[:,:,:3,:2],reference,rtol=5e-13,atol=5e-13)
    assert np.isfinite(np.asarray(got)).all()
    assert np.count_nonzero(np.asarray(got)[:,:,3:])==0
    assert np.count_nonzero(np.asarray(got)[:,:,:,2:])==0
    np.testing.assert_array_equal(np.asarray(delta)[:,:3,:2],gap)
    assert not got.sharding.is_fully_replicated


def test_window_admission_refuses_before_payload_io(tmp_path):
    mesh=mesh_for(2)
    path=tmp_path/"dipole.h5"
    write_dipole_fixture(path)
    wfn=tmp_path/"WFN.h5"
    with h5py.File(wfn,"w"):
        pass
    def request(**kw):
        return load_dipole_h5(path,wfn_path=wfn,mesh_xy=mesh,
            band_rows=(11,16),band_cols=(4,11),**kw)
    with patch.object(SlabIO,"read_slab",side_effect=AssertionError("invalid window reached I/O")):
        with pytest.raises(ValueError,match="band_shape"):
            request(band_shape=(4,8))
        with pytest.raises(ValueError,match="pairs of integers"):
            request(band_shape=(6.5,8))
        with pytest.raises(ValueError,match="pairs of integers"):
            load_dipole_h5(path,wfn_path=wfn,mesh_xy=mesh,
                band_rows=(11.5,16),band_cols=(4,11))
        for key,value,gate in (("band_min",1,"dipole_band_window"),
                               ("basis","qp","dipole_basis"),
                               ("format_version",1,"dipole_format_version")):
            with h5py.File(path,"a") as f:
                old=f.attrs[key]
                f.attrs[key]=value
            with pytest.raises(ValueError,match=gate):
                request()
            with h5py.File(path,"a") as f:
                f.attrs[key]=old


def test_text_and_spectrum_programs_keep_only_owned_input_tiles():
    """Large abstract CV banks expose implicit all-gathers hidden by value tests."""
    import math
    import re
    from bse.absorption_common import _noeh_block_program, _transition_spectrum_program
    mesh=mesh_for(2)
    shape=(3,2,514,518)
    sh=NamedSharding(mesh,P(None,None,"x","y"))
    de_sh=NamedSharding(mesh,P(None,"x","y"))
    field=jax.ShapeDtypeStruct(shape,np.complex128,sharding=sh)
    delta=jax.ShapeDtypeStruct(shape[1:],np.float64,sharding=de_sh)
    programs=[_noeh_block_program(mesh,513,517).lower(field,np.arange(1024,dtype=np.int32)).compile(),
              _transition_spectrum_program(mesh,"lorentzian").lower(
                  field,delta,np.linspace(.1,2.,7),np.asarray(.1)).compile()]
    local_elements=math.prod(shape)//4
    for executable in programs:
        hlo=executable.as_text()
        complex_shapes=re.findall(r'c128\[([0-9,]+)\]',hlo)
        assert complex_shapes, "expected actual optimized complex HLO"
        assert max(math.prod(map(int,dims.split(','))) for dims in complex_shapes)<=local_elements
    # The local frequency scan contains no communication. Its small completed
    # spectrum is reduced once, independently of the number of frequencies.
    before_entry,entry=programs[-1].as_text().split("\nENTRY ",1)
    collective=r"(?m)^.* = .*(?:all-reduce|all-gather)(?:-start)?\("
    assert not re.findall(collective,before_entry)
    assert len(re.findall(collective,entry))==1


def test_text_writer_agrees_root_io_failure_before_next_block(tmp_path):
    """The collective writer cannot leave peers starting its next gather."""
    import builtins
    from bse.absorption_common import write_bgw_eigenvalues_noeh
    with patch.object(builtins,"open",side_effect=OSError("noeh disk-full fixture")):
        with pytest.raises(RuntimeError,match="bse.noeh.open.*disk-full"):
            write_bgw_eigenvalues_noeh(tmp_path,np.ones((1,1)),np.zeros((1,1)),
                np.ones((3,1,1,1),complex),n_spin=1,n_spinor=1,vol_supercell=1.)


def test_static_head_uses_the_physical_wfn_basis_before_io(tmp_path):
    from file_io.qp_wfn import QP_WFN_ATTR, QP_WFN_SCHEME
    mesh=mesh_for(2)
    path=tmp_path/"dipole.h5"
    write_dipole_fixture(path)
    dft,qp=tmp_path/"DFT.h5",tmp_path/"QP.h5"
    with h5py.File(dft,"w"):
        pass
    with h5py.File(qp,"w") as f:
        f.attrs[QP_WFN_ATTR]=QP_WFN_SCHEME
    with patch.object(SlabIO,"read_slab",side_effect=AssertionError("basis mismatch reached I/O")):
        with pytest.raises(ValueError,match="dipole_basis"):
            read_dipole_cv_block(path,nelec=11,mesh=mesh,wfn_path=qp)
        with pytest.raises(ValueError,match="WFN reference path"):
            load_dipole_h5(path,wfn_path=None,mesh_xy=mesh)
    dft_v,dft_de=read_dipole_cv_block(path,nelec=11,mesh=mesh,wfn_path=dft)
    with h5py.File(path,"a") as f:
        f.attrs['basis']='qp'
    qp_v,qp_de=read_dipole_cv_block(path,nelec=11,mesh=mesh,wfn_path=qp)
    np.testing.assert_array_equal(np.asarray(dft_v),np.asarray(qp_v))
    np.testing.assert_array_equal(np.asarray(dft_de),np.asarray(qp_de))


def test_transition_spectrum_refuses_mixed_host_device_fields():
    from bse.absorption_common import _transition_spectrum
    mesh=mesh_for(2)
    d=np.ones((3,1,2,2),complex)
    de=np.ones((1,2,2))
    dd=jax.device_put(d,NamedSharding(mesh,P(None,None,"x","y")))
    ed=jax.device_put(de,NamedSharding(mesh,P(None,"x","y")))
    for args in ((dd,de),(d,ed)):
        with pytest.raises(ValueError,match="both host arrays or both distributed"):
            _transition_spectrum(*args,np.array([.2]),.1,"lorentzian")


# ==========================================================================
# Source: tests/test_gaunt_upf_gate.py
# ==========================================================================
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from psp import vnl_ops
from psp.pseudos import gaunt_stamp, load_pseudopotentials

FIXTURE = Path(__file__).parents[1] / "hsuite/fixture/H.upf"
STAMP = "Modified by gaunt_pp on 2026-11-10: variant 'gaunt_core_so'.\n"


def _pseudos(tmp_path, stamped):
    d = tmp_path / ("stamped" if stamped else "plain")
    d.mkdir()
    shutil.copy(FIXTURE, d / "H.upf")
    if stamped:
        text = (d / "H.upf").read_text()
        assert text.count("<PP_INFO>\n") == 1
        (d / "H.upf").write_text(text.replace("<PP_INFO>\n", "<PP_INFO>\n" + STAMP))
    return load_pseudopotentials(str(d))


def _wfn(*, spinorbit, nspinor):
    a = 10.0
    return SimpleNamespace(
        spinorbit=spinorbit, nspinor=nspinor, blat=2 * np.pi / a,
        bvec=np.eye(3), cell_volume=a ** 3, ecutwfc=4.0,
        atom_types=np.array([1]), atom_crys=np.zeros((1, 3)))


def test_gaunt_upf_gate(tmp_path):
    stamped = _pseudos(tmp_path, stamped=True)
    plain = _pseudos(tmp_path, stamped=False)

    # Detector: the variant from the retained PP_INFO, and from the file when
    # the parsed object holds no PP_INFO; None for an unstamped file.
    assert gaunt_stamp(stamped["H"]) == "gaunt_core_so"
    assert gaunt_stamp(plain["H"]) is None
    bare = SimpleNamespace(pp_info=None, _source_path=stamped["H"]._source_path)
    assert gaunt_stamp(bare) == "gaunt_core_so"

    # The real predicate fires: a j-averaged verdict from QE <spinorbit>=false
    # and one forced by nspinor=1, both through build_vnl_setup.
    for wfn in (_wfn(spinorbit=False, nspinor=2), _wfn(spinorbit=None, nspinor=1)):
        with pytest.raises(ValueError) as err:
            vnl_ops.build_vnl_setup(wfn, pseudos=stamped, q_max=2.0,
                                    print_fn=lambda s: None)
        text = str(err.value)
        assert text.startswith("GATE gaunt_upf_j_averaged:")
        for field in ("got:", "want:", "why:", "fix:", "gaunt_core_so"):
            assert field in text

    # j-resolved: passes, announces the variant, and stamps the provenance.
    said = []
    setup = vnl_ops.build_vnl_setup(_wfn(spinorbit=True, nspinor=2),
                                    pseudos=stamped, q_max=2.0,
                                    print_fn=said.append)
    assert setup.soc
    assert any("Gaunt" in s and "gaunt_core_so" in s for s in said)
    assert "gaunt_core_so" in setup.soc_provenance

    # An unstamped file passes both verdicts and announces nothing.
    for spinorbit in (True, False):
        said = []
        setup = vnl_ops.build_vnl_setup(_wfn(spinorbit=spinorbit, nspinor=2),
                                        pseudos=plain, q_max=2.0,
                                        print_fn=said.append)
        assert setup.soc is spinorbit
        assert not any("Gaunt" in s for s in said)

    # A species absent from the cell is not checked.
    assert vnl_ops.gaunt_upf_gate(
        stamped, SimpleNamespace(atom_types=np.array([26]), spinorbit=False),
        soc=False, nspinor=2) == {}


# ==========================================================================
# Source: tests/test_upf_bare_ampersand_cpu.py
# ==========================================================================
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("xsdata")

from psp.upf.load_upf import (detect_version, load_upf, load_upf_pswfc,  # noqa: E402
                              parse_upf_xml)

FIXTURE__upf_bare_ampersand = Path(__file__).parents[1] / "hsuite/fixture/H.upf"
LD1_INPUT = (" &INPUT\n   title='H',\n   zed=1.,\n   config='1s1',\n   iswitch=3,\n /\n"
             " &INPUTP\n   pseudotype=2,\n /\n Fe &amp; Co &#38; &lt;r&gt; R&D\n")


def test_ld1_input_namelist_in_pp_info(tmp_path):
    text = FIXTURE__upf_bare_ampersand.read_text()
    upf = tmp_path / "H_ld1.upf"
    upf.write_text(text.replace("<PP_INPUTFILE>\n", "<PP_INPUTFILE>\n" + LD1_INPUT, 1))
    with pytest.raises(ET.ParseError, match="not well-formed"):
        ET.parse(str(upf))
    assert detect_version(upf) == detect_version(FIXTURE__upf_bare_ampersand) == "2.0.1"
    info = parse_upf_xml(upf).find("PP_INFO/PP_INPUTFILE").text
    assert "&INPUT" in info and "&INPUTP" in info and "Fe & Co & <r> R&D" in info
    got, want = load_upf_pswfc(upf), load_upf_pswfc(FIXTURE__upf_bare_ampersand)
    assert np.array_equal(got["r"], want["r"])
    assert [c["label"] for c in got["chi"]] == [c["label"] for c in want["chi"]]
    pseudo = load_upf(upf)
    assert pseudo.pp_header.z_valence == load_upf(FIXTURE__upf_bare_ampersand).pp_header.z_valence


# ==========================================================================
# Source: tests/test_dft_boundary_cpu.py
# ==========================================================================
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from file_io.qe_save_reader import CrystalData, dft_sys_dim
from file_io import validate_kin_ion_against_run
from symmetry_maps import resolve_qe_symmetry_binding


def _xml(folder, boundary):
    folder.mkdir()
    path = folder / 'data-file-schema.xml'
    isolated = '' if boundary is None else f'<assume_isolated>{boundary}</assume_isolated>'
    path.write_text(f'''<root>
      <input><control_variables><calculation>bands</calculation></control_variables>
        <starting_k_points><monkhorst_pack nk1="1" nk2="1" nk3="1"/></starting_k_points>
        {isolated}</input>
      <atomic_structure nat="1" alat="8"><cell>
        <a1>8 0 0</a1><a2>0 8 0</a2><a3>0 0 8</a3></cell>
        <atomic_positions><atom name="H">0 0 0</atom></atomic_positions>
      </atomic_structure>
      <reciprocal_lattice><b1>1 0 0</b1><b2>0 1 0</b2><b3>0 0 1</b3></reciprocal_lattice>
      <symmetries><nsym>1</nsym><symmetry>
        <info time_reversal="false">crystal_symmetry</info>
        <rotation>1 0 0 0 1 0 0 0 1</rotation>
        <fractional_translation>0 0 0</fractional_translation>
      </symmetry></symmetries>
      <band_structure><noncolin>false</noncolin><lsda>false</lsda>
        <spinorbit>false</spinorbit><nelec>1</nelec><nbnd>2</nbnd>
        <ks_energies><k_point>0 0 0</k_point></ks_energies></band_structure>
      <ecutwfc>5</ecutwfc><ecutrho>20</ecutrho><fft_grid nr1="4" nr2="4" nr3="4"/>
    </root>''')
    return path


def _loader(schema):
    wfn = SimpleNamespace(kgrid=np.ones(3, dtype=int), nspinor=1, nkpts=1,
                          kpoints=np.zeros((1, 3)), ntran=1,
                          sym_matrices=np.eye(3, dtype=int)[None],
                          translations=np.zeros((1, 3)), qe_symmetry_binding=None)
    def resolve():
        if wfn.qe_symmetry_binding is None:
            wfn.qe_symmetry_binding, _ = resolve_qe_symmetry_binding(
                wfn, wfn_path=Path(schema).parent / 'WFN.h5', schema=schema)
        return wfn.qe_symmetry_binding
    wfn.resolve_qe_symmetry = resolve
    return wfn


def test_bound_qe_boundary_overrides_screening_and_legacy_absence(tmp_path):
    for index, (value, expected) in enumerate(((None, 3), ('none', 3), ('2D', 2))):
        path = _xml(tmp_path / str(index), value)
        crystal = CrystalData.from_qe_save(path.parent)
        assert (2 if crystal.assume_isolated == '2D' else 3) == expected
        # Explicit custom filenames must use the authenticated file, not a
        # reconstructed *.save/data-file-schema.xml path.
        custom = path.with_name('source-nscf.xml')
        path.rename(custom)
        loader = _loader(custom)
        assert loader.qe_symmetry_binding is None
        assert dft_sys_dim(loader, fallback=5 - expected) == expected
        assert loader.qe_symmetry_binding.schema_path == str(custom)
    assert dft_sys_dim(SimpleNamespace(), fallback=2) == 2
    assert dft_sys_dim(SimpleNamespace(resolve_qe_symmetry=lambda: None), fallback=3) == 3

    unsupported = _xml(tmp_path / 'unsupported', 'mt')
    with pytest.raises(ValueError, match="Unsupported assume_isolated='mt'"):
        dft_sys_dim(_loader(unsupported), fallback=3)
    with pytest.raises(ValueError, match="Unsupported assume_isolated='mt'"):
        CrystalData.from_qe_save(unsupported.parent)
    mismatch = _loader(custom)
    mismatch.kgrid = np.array([2, 1, 1])
    with pytest.raises(ValueError, match='does not authenticate this WFN'):
        dft_sys_dim(mismatch, fallback=3)


def test_old_boundary_binding_recovers_fact_and_rejects_changed_source(tmp_path):
    path = _xml(tmp_path / 'old', '2D')
    loader = _loader(path)
    binding = replace(loader.resolve_qe_symmetry(), assume_isolated=None)
    loader.resolve_qe_symmetry = lambda: binding
    assert dft_sys_dim(loader, fallback=3) == 2
    path.write_text(path.read_text().replace('<assume_isolated>2D', '<assume_isolated>none'))
    with pytest.raises(ValueError, match='changed after WFN authentication'):
        dft_sys_dim(loader, fallback=3)


def test_wrong_ionic_boundary_is_refused_before_operator_read(tmp_path):
    path = _xml(tmp_path / 'periodic', None)
    loader = _loader(path)
    expected = dft_sys_dim(loader, fallback=2)
    operator = tmp_path / 'kin_ion.h5'
    with h5py.File(operator, 'w') as file:
        matrix = file.create_dataset('kin_ion', data=np.zeros((1, 2, 2), complex))
        matrix.attrs.update(bispinor=False, sys_dim=2, nspinor=1)
    options = dict(expected_bispinor=False, sys_dim=expected, nk=1,
                   band_stop=2, nspinor=1, print_fn=lambda *_: None)
    with pytest.raises(ValueError, match='has sys_dim=2.*uses sys_dim=3'):
        validate_kin_ion_against_run(operator, **options)
    with h5py.File(operator, 'r+') as file:
        file['kin_ion'].attrs['sys_dim'] = 3
    validate_kin_ion_against_run(operator, **options)


# ==========================================================================
# Source: tests/test_trs_qe_decides.py
# ==========================================================================
import numpy as np

from ffi import _services

_services.ensure_on_path()

from symmetry_maps import QESymmetryBinding, check_spinor_reference_trs  # noqa: E402
from symmetry_maps.qe_schema import scf_absolute_magnetization  # noqa: E402

_G = np.indices((3, 3, 3)).reshape(3, -1).T - 1      # G and -G both present
_IDX = {tuple(g): i for i, g in enumerate(_G)}
_K = [0.1, 0.2, 0.3]                                 # not a TRIM


def _theta(psi):
    """Theta = i sigma_y K on (band, 2, G) rows: the -k partner on the G list -G."""
    out = np.empty_like(psi)
    for i, g in enumerate(_G):
        j = _IDX[tuple(-g)]
        out[:, 0, j] = np.conj(psi[:, 1, i])
        out[:, 1, j] = -np.conj(psi[:, 0, i])
    return out


def _orthonormal(rng, nb):
    a = rng.standard_normal((2 * len(_G), nb)) + 1j * rng.standard_normal((2 * len(_G), nb))
    q, _ = np.linalg.qr(a)
    return q.T.reshape(nb, 2, len(_G))


def _binding(antiunitary, m):
    return QESymmetryBinding(
        schema_path="toy/data-file-schema.xml", schema_sha256="0" * 64,
        antiunitary=np.asarray(antiunitary, bool),
        qe_permitted_pure_time_reversal=False, scf_absolute_magnetization=m)


class _ToyLoader:
    """The loader surface ``check_spinor_reference_trs`` reads."""

    nspin, nspinor = 1, 2
    avec = np.eye(3)
    kgrid = np.array([4, 4, 4])
    shift = np.zeros(3)
    fft_grid = (6, 6, 6)
    path = "toy/WFN.h5"

    def __init__(self, kpoints, psi_by_k, sym_matrices, binding):
        self.kpoints = np.asarray(kpoints, float)
        self.nkpts = len(self.kpoints)
        self.kweights = np.full(self.nkpts, 1.0 / self.nkpts)
        self.nbands = psi_by_k[0].shape[0]
        self.physical_density_band_stop = self.nbands
        self.num_electrons = float(self.nbands)
        self.sym_matrices = np.asarray(sym_matrices, np.int64)
        self.ntran = len(self.sym_matrices)
        self.translations = np.zeros((self.ntran, 3))
        self.ngk = np.full(self.nkpts, len(_G))
        self.kpt_starts = np.arange(self.nkpts) * len(_G)
        self._gvecs_raw = np.concatenate([_G] * self.nkpts)
        coeffs = np.concatenate(psi_by_k, axis=-1)
        self._file = {"wfns/coeffs": np.stack([coeffs.real, coeffs.imag], -1)}
        self._binding = binding

    def physical_density_occupations(self, *, k, unit_as_none):
        return np.ones((self.nkpts, self.nbands))

    def resolve_qe_symmetry(self):
        return self._binding


def _pt_magnet(binding):
    """Occupied space at k closed under Theta*I (row -I); -k not stored."""
    psi1 = _orthonormal(np.random.default_rng(0), 1)
    psi2 = np.stack([np.conj(psi1[:, 1]), -np.conj(psi1[:, 0])], axis=1)
    return _ToyLoader([_K], [np.concatenate([psi1, psi2])],
                      [np.eye(3), -np.eye(3)], binding)


def test_qe_data_decides_the_trs_verdict():
    """TRS verdict from QE data: no schema, a t_rev row, or a magnetization without t_rev rows is off; a nonmagnetic SOC cell without inversion is on."""
    # --- no_schema_is_off
    report = check_spinor_reference_trs(_pt_magnet(None))
    assert report.trs_basis == "qe-magnetic" and not report.trs_holds

    # --- t_rev_row_is_off
    # Theta*I typed t_rev = 1; the WFN would pass a test through -I as unitary.
    report = check_spinor_reference_trs(_pt_magnet(_binding([False, True], 0.0)))
    assert report.trs_basis == "qe-magnetic" and not report.trs_holds

    # --- magnetization_without_t_rev_rows_is_off
    # A type-I magnetic group: every row unitary, m != 0.
    report = check_spinor_reference_trs(_pt_magnet(_binding([False, False], 6.66)))
    assert report.trs_basis == "qe-magnetic" and not report.trs_holds
    report = check_spinor_reference_trs(_pt_magnet(_binding([False, False], None)))
    assert not report.trs_holds                       # no SCF magnetization found

    # --- nonmagnetic_soc_without_inversion_is_on
    # P1 with SOC, m = 0: no unitary k -> -k, -k not stored. The guard has
    #     only the Gamma Kramers pair, and QE's data turns TRS on.
    rng = np.random.default_rng(1)
    gamma = _orthonormal(rng, 1)
    gamma = np.concatenate([gamma, _theta(gamma)])
    loader = _ToyLoader([[0, 0, 0], _K], [gamma, _orthonormal(rng, 2)],
                        [np.eye(3)], _binding([False], 0.0))
    report = check_spinor_reference_trs(loader)
    assert dict(report.evidence_counts) == {"raw-pair": 0, "spatial-pair": 0, "trim": 1}
    assert report.trs_holds and report.subspace_residual < report.tol_trs


def test_dipole_slab_writer_exception_does_not_commit(tmp_path):
    """An exception inside ``with DipoleSlabWriter(...)`` must NOT stamp COMMIT_STATE=1."""
    import h5py
    import jax
    from jax.sharding import Mesh
    from file_io.commit_state import assert_committed, read_commit_state
    from file_io.dipole import DipoleSlabWriter

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    bad_path = tmp_path / "dipole_aborted.h5"
    with pytest.raises(RuntimeError, match="mid-write abort"):
        with DipoleSlabWriter(bad_path, nk=2, nb=4, mesh=mesh) as writer:
            assert writer.nb == 4
            raise RuntimeError("mid-write abort")
    assert read_commit_state(bad_path) == 0
    with h5py.File(bad_path, "r") as f:
        with pytest.raises(ValueError, match="io_global_commit"):
            assert_committed(f, path=str(bad_path))

    ok_path = tmp_path / "dipole_committed.h5"
    vel = np.zeros((2, 3, 4, 4), dtype=np.complex128)
    with DipoleSlabWriter(ok_path, nk=2, nb=4, mesh=mesh) as writer:
        writer.write_k_slab(vel, k_offset=0)
        writer.finalize(np.zeros((2, 4), dtype=np.float64), attrs={"source": "unit-test"})
    assert read_commit_state(ok_path) == 1
    with h5py.File(ok_path, "r") as f:
        assert_committed(f, path=str(ok_path))


def test_ionic_gspace_separable_eigts_xc_batching_and_no_blat_recompile(monkeypatch):
    """Verify separable 1D eigts structure factors, 8-corner max|G|, GPU build_G_cart,
    batched GGA/noncollinear XC parity (< 1e-13), rho_core=None parity, and zero blat recompile."""
    import psp.dft_operators as dft_ops
    import psp.ionic_gspace as ig
    import psp.xc as psp_xc

    rng = np.random.default_rng(404)
    # 1. Exact 8-corner max |G| and build_G_cart on skew cell + even/odd grids.
    B_skew = np.array([[0.8, 0.25, -0.1], [-0.15, 0.9, 0.2], [0.05, -0.2, 0.75]], dtype=np.float64)
    for grid in ((8, 6, 7), (10, 8, 12)):
        g_crys, g_norm = ig.build_fft_G_data(grid, B_skew, 1.0)
        np.testing.assert_allclose(ig._fft_box_max_q(grid, B_skew), float(np.max(g_norm)), rtol=1e-14, atol=1e-14)
        got_cart = np.asarray(dft_ops.build_G_cart(*grid, B_skew))
        np.testing.assert_allclose(got_cart.reshape(-1, 3), g_crys @ B_skew, rtol=1e-14, atol=1e-14)

    # 2. Separable 1D eigts structure factors match direct species_structure_factors for both
    #    single-chunk (<= 64) and multi-chunk (> 64) atom counts.
    from vcoul import fft_box_axes
    grid = (6, 8, 7)
    g_crys, _ = ig.build_fft_G_data(grid, B_skew, 1.0)
    fx, fy, fz = fft_box_axes(grid, xp=jnp)
    for max_at in (12, 75):
        tau = rng.uniform(-2.0, 3.0, size=(2, max_at, 3))
        nat = np.array([max_at, max(1, max_at - 7)], dtype=np.int32)
        s_ref = np.asarray(ig.species_structure_factors(
            jnp.asarray(tau), jnp.asarray(nat), jnp.asarray(g_crys), max_at))
        s_got = np.asarray(ig._species_structure_factors_grid(
            jnp.asarray(tau), jnp.asarray(nat), fx, fy, fz, max_at))
        np.testing.assert_allclose(s_got, s_ref, rtol=1e-13, atol=1e-13)

    # 3. Synthetic smooth GGA & polarized GGA functionals: verify batched FFTs + combined grad
    #    match direct unbatched FFT formula (< 1e-13) and compute_V_H_and_V_xc never recompiles on blat!
    grid_xc = (8, 8, 8)
    bvec = np.eye(3, dtype=np.float64)
    bdot = bvec @ bvec.T
    G_cart = dft_ops.build_G_cart(*grid_xc, bvec)
    # Smooth positive periodic density.
    x = np.linspace(0, 2 * np.pi, grid_xc[0], endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rho_np = 0.5 + 0.15 * np.cos(X) + 0.1 * np.sin(Y + Z) + 0.05 * np.cos(2 * Z)
    rho_j = jnp.asarray(rho_np, dtype=jnp.float64)
    rho_G = jnp.fft.fftn(rho_j)

    def synth_gga(r, s):
        return -0.75 * (r ** (1.0 / 3.0)) - 0.05 * s / (r ** (4.0 / 3.0) + 0.1)

    # Reference unbatched GGA potential.
    def _ref_vxc_gga(r_raw, r_g, gc):
        r = jnp.maximum(r_raw, 1e-10)
        grads = [jnp.real(jnp.fft.ifftn(1j * gc[..., i] * r_g)) for i in range(3)]
        sig = jnp.maximum(sum(g ** 2 for g in grads), 0.0)
        df_lda = jax.grad(lambda rr: jnp.sum(rr * synth_gga(rr, jnp.zeros_like(rr))))(r)
        df_r = jax.grad(lambda rr, ss: jnp.sum(rr * synth_gga(rr, ss)), argnums=0)(r, sig)
        df_s = jax.grad(lambda rr, ss: jnp.sum(rr * synth_gga(rr, ss)), argnums=1)(r, sig)
        m = (r_raw > 1e-6) & (sig > 1e-10)
        df_r = df_lda + jnp.where(m, df_r - df_lda, 0.0)
        df_s = jnp.where(m, df_s, 0.0)
        div = sum(jnp.real(jnp.fft.ifftn(1j * gc[..., i] * jnp.fft.fftn(df_s * grads[i]))) for i in range(3))
        return df_r - 2.0 * div

    vxc_got = psp_xc.compute_V_xc(rho_j, rho_G, G_cart, synth_gga, psp_xc.XCLevel.GGA)
    vxc_ref = _ref_vxc_gga(rho_j, rho_G, G_cart)
    np.testing.assert_allclose(np.asarray(vxc_got), np.asarray(vxc_ref), rtol=1e-13, atol=1e-13)

    # Polarized noncollinear GGA batched parity.
    def synth_pol(ru, rd, suu, sud, sdd):
        r = ru + rd
        return -0.6 * (ru ** (4.0 / 3.0) + rd ** (4.0 / 3.0)) / r - 0.02 * (suu + 0.5 * sud + sdd) / (r ** (4.0 / 3.0) + 0.2)

    mag_j = jnp.asarray(np.stack([0.08 * np.sin(X), 0.06 * np.cos(Y), 0.1 * np.cos(Z)]))
    v_nc, b_nc = psp_xc.compute_V_xc_noncollinear(rho_j, rho_G, mag_j, G_cart, synth_pol, ecutrho=20.0)
    assert np.isfinite(np.asarray(v_nc)).all() and np.isfinite(np.asarray(b_nc)).all()

    # compute_V_H_and_V_xc: rho_core=None matches explicit zero core (< 1e-13) & NO blat recompile!
    with monkeypatch.context() as mp:
        mp.setattr(psp_xc, "pbe_functional", lambda: (synth_gga, psp_xc.XCLevel.GGA))
        dft_ops.compute_V_H_and_V_xc.clear_cache()
        zero_r = jnp.zeros_like(rho_j)
        zero_g = jnp.zeros(grid_xc, dtype=jnp.complex128)
        vh_none, vxc_none = dft_ops.compute_V_H_and_V_xc(
            rho_j, None, None, G_cart, jnp.asarray(bdot), jnp.asarray(bvec),
            jnp.asarray(1.2), truncation_2d=False)
        cache_after_first = dft_ops.compute_V_H_and_V_xc._cache_size()
        # Changing blat must NOT trigger a second XLA compilation!
        vh_blat2, _ = dft_ops.compute_V_H_and_V_xc(
            rho_j, None, None, G_cart, jnp.asarray(bdot), jnp.asarray(bvec),
            jnp.asarray(2.7), truncation_2d=False)
        assert dft_ops.compute_V_H_and_V_xc._cache_size() == cache_after_first
        assert np.isfinite(np.asarray(vh_blat2)).all()
        vh_zero, vxc_zero = dft_ops.compute_V_H_and_V_xc(
            rho_j, zero_r, zero_g, G_cart, jnp.asarray(bdot), jnp.asarray(bvec),
            jnp.asarray(1.2), truncation_2d=False)
        np.testing.assert_allclose(np.asarray(vh_none), np.asarray(vh_zero), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(vxc_none), np.asarray(vxc_zero), rtol=1e-13, atol=1e-13)
    dft_ops.compute_V_H_and_V_xc.clear_cache()


def test_vcoul_fft_box_slab2d_and_psp_consolidation():
    """Verify canonical vcoul FFT-box/slab_2d APIs, lazy jax import, ngkmax, cubic interp & eigts."""
    import os
    import subprocess
    import sys
    import psp.dft_operators as dft_ops
    import psp.gvec_utils as gvec_utils
    import psp.ionic_gspace as ig
    from psp.radial.radial_jax import (
        cubic_stencil_uniform_jax,
        eigts_1d_tables,
        interp_uniform_cubic_jax,
        interp_uniform_cubic_pair_jax,
    )
    from vcoul import (
        fft_box_axes,
        fft_box_g2,
        fft_box_g_cart,
        fft_box_miller,
        slab_2d_truncation_factor,
    )

    # 1. Lazy import isolation: bare vcoul + host fft_box_* must NOT import jax.
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([
        str(repo_root / "services" / "vcoul" / "src"),
    ])
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np, vcoul; "
                "assert 'jax' not in sys.modules; "
                "from vcoul import fft_box_axes, fft_box_g2, fft_box_g_cart; "
                "B = np.diag([0.7, 0.8, 0.9]); "
                "ax = fft_box_axes((4, 5, 6)); "
                "g2 = fft_box_g2((4, 5, 6), bvec=B, device=False); "
                "gc = fft_box_g_cart((4, 5, 6), B, device=False, layout='flat_3n'); "
                "assert g2.shape == (4, 5, 6) and gc.shape == (3, 120); "
                "assert 'jax' not in sys.modules, 'jax leaked into host vcoul path'"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"vcoul import isolation failed:\n{proc.stderr}"

    # 2. fft_box_axes exact parity (even & odd) for np and jnp.
    for grid in ((4, 5, 6), (7, 8, 9), (1, 2, 3)):
        ax_np = fft_box_axes(grid, xp=np)
        ax_j = fft_box_axes(grid, xp=jnp)
        for n, a_np, a_j in zip(grid, ax_np, ax_j):
            ref = np.rint(np.fft.fftfreq(n) * n).astype(np.float64)
            np.testing.assert_array_equal(a_np, ref)
            np.testing.assert_array_equal(np.asarray(a_j), ref)

    # 3. fft_box_g2 and fft_box_g_cart (host, device, inside @jax.jit, all 3 layouts).
    B_skew = np.array([[0.8, 0.25, -0.1], [-0.15, 0.9, 0.2], [0.05, -0.2, 0.75]], dtype=np.float64)
    bdot_skew = B_skew @ B_skew.T
    grid = (6, 7, 8)
    g_frac, _ = fft_box_miller(grid)
    ref_cart = (g_frac @ B_skew).reshape(*grid, 3)
    ref_g2 = np.sum(ref_cart * ref_cart, axis=-1)

    for dev in (False, True):
        np.testing.assert_allclose(np.asarray(fft_box_g2(grid, bdot=bdot_skew, device=dev)), ref_g2, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(fft_box_g2(grid, bvec=B_skew, device=dev)), ref_g2, rtol=1e-14, atol=1e-14)
        g_cl = np.asarray(fft_box_g_cart(grid, B_skew, device=dev, layout="channels_last"))
        g_cf = np.asarray(fft_box_g_cart(grid, B_skew, device=dev, layout="channels_first"))
        g_f3 = np.asarray(fft_box_g_cart(grid, B_skew, device=dev, layout="flat_3n"))
        assert g_cl.shape == (*grid, 3) and g_cf.shape == (3, *grid) and g_f3.shape == (3, int(np.prod(grid)))
        np.testing.assert_allclose(g_cl, ref_cart, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(g_cf, np.moveaxis(ref_cart, -1, 0), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(g_f3, ref_cart.reshape(-1, 3).T, rtol=1e-14, atol=1e-14)

    # Inside @jax.jit with traced B & bdot (auto-detects Tracer, zero nested jit).
    @jax.jit
    def _traced_geom(B_in, M_in):
        return (
            fft_box_g2(grid, bdot=M_in, device=True),
            fft_box_g2(grid, bvec=B_in, device=True),
            fft_box_g_cart(grid, B_in, device=True, layout="channels_first"),
            fft_box_g_cart(grid, B_in, device=True, layout="flat_3n"),
        )

    g2_t1, g2_t2, gcf_t, gf3_t = _traced_geom(jnp.asarray(B_skew), jnp.asarray(bdot_skew))
    np.testing.assert_allclose(np.asarray(g2_t1), ref_g2, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(g2_t2), ref_g2, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(gcf_t), np.moveaxis(ref_cart, -1, 0), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(gf3_t), ref_cart.reshape(-1, 3).T, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="unknown layout"):
        fft_box_g_cart(grid, B_skew, layout="bad")
    with pytest.raises(ValueError, match="bdot or bvec"):
        fft_box_g2(grid)

    # 4. slab_2d_truncation_factor (NumPy, JAX, and inside @jax.jit) + 2D Poisson.
    rng = np.random.default_rng(77)
    gxy_np = rng.uniform(0.0, 4.0, size=(5, 6))
    gz_np = rng.uniform(-3.0, 3.0, size=(5, 6))
    zc = 7.5
    f2d_ref = 1.0 - np.exp(-zc * gxy_np) * np.cos(gz_np * zc)
    f2d_np = slab_2d_truncation_factor(gxy_np, gz_np, zc)
    assert isinstance(f2d_np, np.ndarray)
    np.testing.assert_allclose(f2d_np, f2d_ref, rtol=1e-15, atol=1e-15)
    f2d_j = jax.jit(lambda a, b, c: slab_2d_truncation_factor(a, b, c))(
        jnp.asarray(gxy_np), jnp.asarray(gz_np), jnp.asarray(zc)
    )
    np.testing.assert_allclose(np.asarray(f2d_j), f2d_ref, rtol=1e-15, atol=1e-15)
    rho_g = jnp.asarray(rng.standard_normal((6, 6, 8)) + 1j * rng.standard_normal((6, 6, 8)))
    B_slab = np.diag([0.6, 0.7, 0.25])
    v2d = dft_ops.poisson_potential_from_rhoG(
        rho_g, jnp.asarray(B_slab @ B_slab.T), jnp.asarray(B_slab), 1.0, truncation_2d=True)
    assert np.isfinite(np.asarray(v2d)).all()

    # 5. compute_ngkmax deduplication & 1D separable bdot parity vs brute-force meshgrid.
    assert dft_ops.compute_ngkmax is gvec_utils.compute_ngkmax
    kpts = rng.uniform(-0.5, 0.5, size=(7, 3))
    got_ngkmax = gvec_utils.compute_ngkmax(kpts, bdot_skew, 4.5, grid)
    ref_ngkmax = max(
        int(np.sum(np.einsum("gi,ij,gj->g", g_frac + k[None, :], bdot_skew, g_frac + k[None, :]) <= 4.5))
        for k in kpts
    )
    assert got_ngkmax == ref_ngkmax
    assert gvec_utils.compute_ngkmax(np.empty((0, 3)), bdot_skew, 4.5, grid) == 0

    # 6. Unified cubic interpolation & eigts_1d_tables parity (np vs jnp).
    dq = 0.125
    q_grid = 0.5 + np.arange(41, dtype=np.float64) * dq  # exact [0.5, 5.5]
    # Exact cubic polynomial -> 4-point Lagrange interpolation is exact to machine precision!
    poly = lambda x: 0.3 * x**3 - 1.2 * x**2 + 2.5 * x - 0.7
    tab1 = jnp.asarray(poly(q_grid))
    tab2 = jnp.asarray(np.stack([poly(q_grid), -2.0 * poly(q_grid) + 1.0], axis=0))
    q_test = jnp.asarray([0.5, 0.73, 2.34, 5.42, 5.5, 6.2])
    assert cubic_stencil_uniform_jax(q_test, 0.5, dq, 3) is None
    v_ext = np.asarray(interp_uniform_cubic_jax(q_test, 0.5, dq, tab1, zero_exterior=True))
    np.testing.assert_allclose(v_ext[:5], poly(np.asarray(q_test[:5])), rtol=1e-13, atol=1e-13)
    assert v_ext[5] == 0.0
    assert ig._interp_uniform_cubic_1d is interp_uniform_cubic_jax
    p_a, p_b = interp_uniform_cubic_pair_jax(q_test[:5], 0.5, dq, tab2, tab2 * 0.5, zero_exterior=False)
    np.testing.assert_allclose(np.asarray(p_a[0]), poly(np.asarray(q_test[:5])), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(p_b), 0.5 * np.asarray(p_a), rtol=1e-14, atol=1e-14)
    # Degenerate n_q < 4 linear fallback
    lin_tab = jnp.asarray([1.0, 3.0, 5.0])
    np.testing.assert_allclose(
        np.asarray(interp_uniform_cubic_jax(jnp.asarray([0.5, 1.5]), 0.0, 1.0, lin_tab)),
        np.array([2.0, 4.0]),
        rtol=1e-14,
    )

    tau_shifted = rng.uniform(-100.0, 100.0, size=(5, 3))
    axes_np = fft_box_axes((5, 6, 7), xp=np)
    axes_j = fft_box_axes((5, 6, 7), xp=jnp)
    e_np = eigts_1d_tables(tau_shifted, axes_np, xp=np)
    e_j = eigts_1d_tables(jnp.asarray(tau_shifted), axes_j, xp=jnp)
    for d in range(3):
        np.testing.assert_allclose(np.asarray(e_j[d]), e_np[d], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            e_np[d],
            np.exp(-2j * np.pi * np.outer(tau_shifted[:, d] - np.floor(tau_shifted[:, d]), axes_np[d])),
            rtol=1e-14,
            atol=1e-14,
        )


def test_native_analytic_pbe_and_psp_round2_optimizations(tmp_path, monkeypatch):
    """Verify native analytic PBE96 (zero jax_xc, <1e-13 vs jax.grad & reference points),
    device-resident radial/ionic/V_scf builds, in-memory UPF parse + cache, and fast VNL."""
    import importlib
    import math
    import shutil
    import sys
    import tempfile
    from types import SimpleNamespace
    import psp.dft_operators as dft_ops
    import psp.ionic_gspace as ig
    import psp.pseudos as psp_pseudos
    import psp.radial_tables as rtab
    import psp.scf_potential as scf_pot
    import psp.species as psp_species
    upf_loader = importlib.import_module("psp.upf.load_upf")
    import psp.vnl_ops as vnl_ops
    import psp.xc as psp_xc

    # ── 1. Native PBE96: zero jax_xc import, exact analytic derivatives & references ──
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "jax_xc", None)
        eps_fn, level = psp_xc.pbe_functional()
    assert level == psp_xc.XCLevel.GGA
    assert getattr(eps_fn, "_analytic_gga_derivs", None) is psp_xc._pbe_unpol_derivs

    # Exact known PBE96 reference points (Hartree = Ry / 2, verified to 60 digits):
    #   - UEG r_s = 1 (Slater + PW92): eps_Ha = -0.517938979090
    #   - UEG r_s = 2 (Slater + PW92): eps_Ha = -0.273842143986
    #   - (rho=0.1, sigma=0.01):       eps_Ha = -0.396918281638, df_dr_Ha = -0.514908531647, df_ds_Ha = -0.015691775511
    #   - (rho=1.0, sigma=2.5):        eps_Ha = -0.811060242239, df_dr_Ha = -1.060069575412, df_ds_Ha = -0.000940805079
    ref_points = [
        (3.0 / (4.0 * math.pi), 0.0, -0.517938979090, -0.678345556836, 0.0),
        (3.0 / (4.0 * math.pi * 8.0), 0.0, -0.273842143986, -0.356936343928, 0.0),
        (0.1, 0.01, -0.396918281638, -0.514908531647, -0.015691775511),
        (1.0, 2.5, -0.811060242239, -1.060069575412, -0.000940805079),
    ]
    for r_val, s_val, e_ha, dr_ha, ds_ha in ref_points:
        e_ry, lda_ry, dr_ry, ds_ry = psp_xc._pbe_unpol_eps_and_derivs(r_val, s_val)
        np.testing.assert_allclose(float(e_ry) / 2.0, e_ha, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(float(eps_fn(r_val, s_val)) / 2.0, e_ha, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(float(dr_ry) / 2.0, dr_ha, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(float(ds_ry) / 2.0, ds_ha, rtol=1e-10, atol=1e-12)
        if s_val == 0.0:
            np.testing.assert_allclose(float(lda_ry), float(dr_ry), rtol=1e-15, atol=1e-15)

    # Analytic derivatives vs jax.grad across 7+ orders of magnitude of rho and 20+ of sigma.
    rhos = np.geomspace(1e-4, 1e3, 29)
    s_red = np.geomspace(0.15, 10.0, 17)
    R, S_red = np.meshgrid(rhos, s_red, indexing="ij")
    Sig = (S_red ** 2) * psp_xc._PBE_CS * (R ** (8.0 / 3.0))
    Rj, Sj = jnp.asarray(R), jnp.asarray(Sig)
    eps_a, lda_a, dr_a, ds_a = psp_xc._pbe_unpol_eps_and_derivs(Rj, Sj)
    lda_ad = jax.grad(lambda r: jnp.sum(r * eps_fn(r, jnp.zeros_like(r))))(Rj)
    dr_ad, ds_ad = jax.grad(lambda r, s: jnp.sum(r * eps_fn(r, s)), argnums=(0, 1))(Rj, Sj)
    np.testing.assert_allclose(np.asarray(eps_a), np.asarray(eps_fn(Rj, Sj)), rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(np.asarray(lda_a), np.asarray(lda_ad), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(dr_a), np.asarray(dr_ad), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ds_a), np.asarray(ds_ad), rtol=1e-13, atol=1e-13)

    # Small-s cancellation regime (s in [0, 0.1]): verify ULP-level agreement relative to
    # exchange/correlation linear-gradient scale and < 1e-15 error in flux df/dsigma * |grad rho|.
    s_small = np.array([0.0, 1e-3, 0.01, 0.05, 0.1])
    R_sm, S_sm = np.meshgrid(rhos, s_small, indexing="ij")
    Sig_sm = (S_sm ** 2) * psp_xc._PBE_CS * (R_sm ** (8.0 / 3.0))
    _, _, dr_sm_a, ds_sm_a = psp_xc._pbe_unpol_eps_and_derivs(jnp.asarray(R_sm), jnp.asarray(Sig_sm))
    dr_sm_ad, ds_sm_ad = jax.grad(
        lambda r, s: jnp.sum(r * eps_fn(r, s)), argnums=(0, 1))(jnp.asarray(R_sm), jnp.asarray(Sig_sm))
    np.testing.assert_allclose(np.asarray(dr_sm_a), np.asarray(dr_sm_ad), rtol=1e-14, atol=1e-14)
    lin_scale = 2.0 * (psp_xc._PBE_BETA / psp_xc._PBE_CT) * (R_sm ** (-4.0 / 3.0)) + 1.0
    assert float(np.max(np.abs(np.asarray(ds_sm_a) - np.asarray(ds_sm_ad)) / lin_scale)) < 1e-14
    assert float(np.max(np.abs(np.asarray(ds_sm_a) - np.asarray(ds_sm_ad)) * np.sqrt(Sig_sm))) < 1e-15

    # Extreme regime finiteness & zero-density mask (rho in [0, 1e3], sigma in [0, 1e6]).
    r_ext = jnp.asarray([0.0, 1e-16, 1e-10, 1e-10, 1e3, 1e3], dtype=jnp.float64)
    s_ext = jnp.asarray([0.0, 1.0, 0.0, 1e6, 0.0, 1e6], dtype=jnp.float64)
    out_ext = psp_xc._pbe_unpol_eps_and_derivs(r_ext, s_ext)
    for arr in out_ext:
        arr_np = np.asarray(arr)
        assert np.isfinite(arr_np).all()
        assert arr_np[0] == 0.0 and arr_np[1] == 0.0

    # End-to-end compute_V_xc: analytic fast path vs jax.grad fallback on a 3D grid.
    grid = (8, 8, 8)
    bvec = np.eye(3, dtype=np.float64)
    blat = 0.65
    B = blat * bvec
    bdot = B @ B.T
    G_cart = dft_ops.build_G_cart(*grid, B)
    ax = np.linspace(0.0, 2.0 * np.pi, grid[0], endpoint=False)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    rho_j = jnp.asarray(0.4 + 0.12 * np.cos(X) + 0.08 * np.sin(Y + Z) + 0.04 * np.cos(2 * Z))
    rho_G = jnp.fft.fftn(rho_j)
    vxc_analytic = psp_xc.compute_V_xc(rho_j, rho_G, G_cart, eps_fn, psp_xc.XCLevel.GGA)
    vxc_autodiff = psp_xc.compute_V_xc(
        rho_j, rho_G, G_cart, lambda r, s: eps_fn(r, s), psp_xc.XCLevel.GGA)
    np.testing.assert_allclose(
        np.asarray(vxc_analytic), np.asarray(vxc_autodiff), rtol=1e-14, atol=1e-14)

    # ── 2. In-memory UPF load (zero NamedTemporaryFile) + process-local cache ──
    upf_dir = tmp_path / "upf_cache_test"
    upf_dir.mkdir()
    upf_copy = upf_dir / "H.upf"
    shutil.copy(FIXTURE, upf_copy)
    psp_pseudos.clear_upf_cache()

    def _forbid_tmp(*_a, **_kw):
        raise AssertionError("load_upf must parse in memory without NamedTemporaryFile")

    with monkeypatch.context() as mp:
        mp.setattr(tempfile, "NamedTemporaryFile", _forbid_tmp)
        p1 = psp_pseudos.load_pseudopotentials(str(upf_dir))
    assert "H" in p1

    # Second call hits process-local cache (load_upf is not invoked).
    with monkeypatch.context() as mp:
        mp.setattr(upf_loader, "load_upf", lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("expected UPF cache hit")))
        p2 = psp_pseudos.load_pseudopotentials(str(upf_dir))
    assert p2["H"] is p1["H"]

    # Modifying the file invalidates cache entry cleanly.
    txt = upf_copy.read_text()
    upf_copy.write_text(txt + "\n")
    p3 = psp_pseudos.load_pseudopotentials(str(upf_dir))
    assert p3["H"] is not p1["H"]

    # ── 3. Device-resident radial tables, ionic_gspace, build_V_scf & build_dft_potentials ──
    sp_list = psp_species.extract_species(p3)
    x_erf = np.array([0.0, 1e-6, 0.5, 2.0, 10.0], dtype=np.float64)
    np.testing.assert_allclose(rtab.erf_np(x_erf), np.asarray(jax.lax.erf(jnp.asarray(x_erf))), rtol=1e-15, atol=1e-15)

    t_host = rtab.build_all_tables(sp_list, q_max=6.0, n_q=201, projectors=True, include_vloc=True, return_device=False)
    t_dev = rtab.build_all_tables(sp_list, q_max=6.0, n_q=201, projectors=True, include_vloc=True, return_device=True)
    assert isinstance(t_dev["vloc"], jax.Array) and isinstance(t_dev["nlcc"], jax.Array)
    np.testing.assert_allclose(np.asarray(t_dev["vloc"]), t_host["vloc"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(t_dev["nlcc"]), t_host["nlcc"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(t_dev["proj_tables"][0]), t_host["proj_tables"][0], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(t_dev["deriv_tables"][0]), t_host["deriv_tables"][0], rtol=1e-14, atol=1e-14)

    a_cell = 2.0 * np.pi / blat
    mf = SimpleNamespace(
        fft_grid=grid, nspinor=1, spinorbit=False, bvec=bvec, bdot=bdot, blat=blat,
        ecutwfc=4.0, ecutrho=16.0, cell_volume=a_cell ** 3,
        atom_types=np.array([1]), atom_crys=np.array([[0.1, 0.2, 0.3]]),
    )
    for trunc in (False, True):
        v_loc, rc, rcg = ig.build_ionic_and_core(mf, p3, grid, truncation_2d=trunc, need_core=False, species_list=sp_list)
        v_h, v_xc = dft_ops.compute_V_H_and_V_xc(
            rho_j, rc, rcg, G_cart, jnp.asarray(bdot), jnp.asarray(bvec), jnp.asarray(blat), truncation_2d=trunc)
        v_scf_ref = dft_ops.build_V_scf(v_loc, v_h, v_xc)
        v_scf_auto, v_loc2, setup_none = scf_pot.build_dft_potentials(
            mf, p3, rho_j, truncation_2d=trunc, build_vnl=False, verbose=False)
        v_scf_hint, _, _ = scf_pot.build_dft_potentials(
            mf, p3, rho_j, truncation_2d=trunc, build_vnl=False, verbose=False,
            species_list=sp_list, G_cart=G_cart)
        assert setup_none is None
        np.testing.assert_allclose(np.asarray(v_loc2), np.asarray(v_loc), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(v_scf_auto), np.asarray(v_scf_ref), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(v_scf_hint), np.asarray(v_scf_ref), rtol=1e-14, atol=1e-14)

    # ── 4. build_vnl_setup(build_compact=False, species_list=...) & pure-NumPy compact_vnl_coupling ──
    s_full = vnl_ops.build_vnl_setup(mf, pseudos=p3, nspinor=1, q_max=3.0, build_compact=True, species_list=sp_list)
    s_nocomp = vnl_ops.build_vnl_setup(mf, pseudos=p3, nspinor=1, q_max=3.0, build_compact=False, species_list=sp_list)
    assert s_full.E_compact is not None
    assert s_nocomp.E_compact is None
    np.testing.assert_allclose(np.asarray(s_nocomp.G_table), np.asarray(s_full.G_table), rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(np.asarray(s_nocomp.Gp_table), np.asarray(s_full.Gp_table), rtol=1e-15, atol=1e-15)
    lazy_compact = vnl_ops.preferred_coupling(s_nocomp)
    assert isinstance(lazy_compact, vnl_ops.CompactVNLCoupling)
    assert lazy_compact.kinds == s_full.E_compact.kinds
    for g1, g2 in zip(lazy_compact.groups, s_full.E_compact.groups):
        np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), rtol=1e-15, atol=1e-15)
    if s_full.E_compact.diag_real_all is not None:
        np.testing.assert_allclose(
            np.asarray(lazy_compact.diag_real_all),
            np.asarray(s_full.E_compact.diag_real_all),
            rtol=1e-15, atol=1e-15,
        )

    # Verify _classify_channel_coupling pure-NumPy outputs for all 4 coupling kinds.
    e_diag = np.zeros((2, 2, 3, 3), dtype=np.complex128)
    e_diag[0, 0] = np.diag([1.0, 2.0, 3.0])
    e_diag[1, 1] = np.diag([1.0, 2.0, 3.0])
    k_d, m_d = vnl_ops._classify_channel_coupling(e_diag, 1, 3)
    assert k_d == "diag_real" and isinstance(m_d, np.ndarray) and m_d.shape == (3, 2)

    d_beta = np.array([[1.0, 0.2], [0.2, 3.0]], dtype=np.float64)
    e_md = np.zeros((2, 2, 6, 6), dtype=np.complex128)
    e_md[0, 0] = np.kron(d_beta, np.eye(3))
    e_md[1, 1] = e_md[0, 0]
    k_md, m_md = vnl_ops._classify_channel_coupling(e_md, 2, 3)
    assert k_md == "real_spin_diag_m_diag" and isinstance(m_md, np.ndarray)
    np.testing.assert_allclose(m_md, d_beta, rtol=1e-15, atol=1e-15)

    e_soc = np.zeros((2, 2, 6, 6), dtype=np.complex128)
    e_soc[0, 1, :3, :3] = 0.1j * np.eye(3)
    e_soc[1, 0, :3, :3] = -0.1j * np.eye(3)
    e_soc[0, 0, 3:, 3:] = 2.0 * np.eye(3)
    k_soc, m_soc = vnl_ops._classify_channel_coupling(e_soc, 2, 3)
    assert k_soc == "beta_diag_soc" and isinstance(m_soc, np.ndarray) and m_soc.shape == (2, 6, 6)

    e_full = e_soc.copy()
    e_full[0, 1, 0, 3] = 0.05 + 0.02j
    e_full[1, 0, 3, 0] = 0.05 - 0.02j
    k_f, m_f = vnl_ops._classify_channel_coupling(e_full, 2, 3)
    assert k_f == "full" and isinstance(m_f, np.ndarray) and m_f.shape == (12, 12)


# ==========================================================================
# Lane I1 consolidation: unified V_loc/V_scf, per-atom V_NL API,
# SpeciesData.projector_reach, validate_pbe_hamiltonian_inputs,
# peek_retained_occupied_psi_G, and vnl_derivatives=False
# ==========================================================================


def test_i1_atom_projectors_layout_reach_and_vnl_derivatives(tmp_path):
    """Verify atom_projector_layout, assemble_atom_projectors_g (with/without taper & partner,
    use_eigts True/False, None padding), VNLSetup.atom_z, SpeciesData.projector_reach, and
    build_dft_potentials(vnl_derivatives=False/True)."""
    import dataclasses
    import shutil
    from pathlib import Path
    from types import SimpleNamespace
    import jax.numpy as jnp
    import numpy as np
    from psp import (
        pseudos as psp_pseudos,
        scf_potential as scf_pot,
        species as psp_species,
        vnl_ops,
    )

    fixtures = Path(__file__).resolve().parents[1] / "hsuite"
    for name in ("fixture/H.upf", "fixture_na/Na.upf"):
        shutil.copy(fixtures / name, tmp_path)
    pseudos = psp_pseudos.load_pseudopotentials(str(tmp_path))
    sp_list = psp_species.extract_species(pseudos)

    # 1. SpeciesData.projector_reach (kkbeta branch, tail fallback, local-only 0.0).
    for sp in sp_list:
        assert sp.projector_reach == psp_species.projector_reach(sp)
        if sp.n_proj > 0:
            assert sp.projector_reach > 0.0
    r_grid = np.linspace(0.05, 5.0, 50)
    beta_tail = np.where(r_grid <= 2.0, np.exp(-r_grid), 0.0)[None, :]
    sp_kb = psp_species.SpeciesData(
        element="X", z_valence=1.0, z_atomic=1, r=r_grid, rab=np.full_like(r_grid, 0.1),
        vloc_r=-2.0 / r_grid, rho_core_r=np.zeros_like(r_grid), has_nlcc=False,
        n_proj=1, beta_r=beta_tail, proj_l=np.array([0], dtype=np.int32),
        dij=np.array([[1.0]]), kkbeta=15,
    )
    assert sp_kb.projector_reach == pytest.approx(float(r_grid[14]))
    sp_full = dataclasses.replace(sp_kb, kkbeta=len(r_grid))
    assert sp_full.projector_reach == pytest.approx(float(r_grid[r_grid <= 2.0][-1]))
    sp_loc = dataclasses.replace(sp_kb, n_proj=0, beta_r=np.zeros((0, len(r_grid))))
    assert sp_loc.projector_reach == 0.0

    # 2. VNLSetup.atom_z, atom_projector_layout, and assemble_atom_projectors_g.
    a_cell = 7.0
    grid = (8, 8, 8)
    blat = 2.0 * np.pi / a_cell
    bvec = np.eye(3, dtype=np.float64)
    bdot = (blat ** 2) * np.eye(3, dtype=np.float64)
    mf = SimpleNamespace(
        fft_grid=grid, nspinor=1, spinorbit=False, bvec=bvec, bdot=bdot, blat=blat,
        ecutwfc=6.0, ecutrho=24.0, cell_volume=a_cell ** 3,
        atom_types=np.array([1, 11, 1], dtype=np.int32),
        atom_crys=np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.3, 0.8, 0.7]]),
    )
    setup = vnl_ops.build_vnl_setup(
        mf, pseudos=pseudos, nspinor=1, q_max=1.02 * np.sqrt(24.0),
        derivatives=False, build_compact=False, species_list=sp_list,
        print_fn=lambda _: None,
    )
    assert setup.atom_z is not None
    assert setup.atom_z.shape == (int(setup.atom_tau.shape[0]),)
    assert sorted(int(z) for z in setup.atom_z) == [1, 1, 11]

    owner, block, n_beta, couplings_all = vnl_ops.atom_projector_layout(setup)
    n_atoms = int(setup.atom_tau.shape[0])
    assert owner.shape == (int(setup.total_R),)
    assert block.shape == (int(setup.total_R), 2)
    assert couplings_all.shape == (n_atoms, 1, 1, n_beta, n_beta)

    # Symmetric inversion-closed G-sphere (exclude unpaired Nyquist planes).
    gx = np.arange(-2, 3, dtype=np.int32)
    G_all = np.stack(np.meshgrid(gx, gx, gx, indexing="ij"), axis=-1).reshape(-1, 3)
    # Build exact inversion partner G -> -G.
    g_map = {tuple(int(v) for v in row): idx for idx, row in enumerate(G_all)}
    partner = np.array([g_map[(-int(r[0]), -int(r[1]), -int(r[2]))] for r in G_all], dtype=np.int32)
    taper = np.cos(0.1 * np.linalg.norm(G_all, axis=1)) ** 2

    # Without taper, without partner: matches build_vnl_kdata_from_kvec at k = 0.
    z_plain = vnl_ops.assemble_atom_projectors_g(
        setup, G_all, list(range(n_atoms)), layout=(owner, block, n_beta, couplings_all),
    )
    assert z_plain.shape == (n_atoms, n_beta, len(G_all))
    z_ref = np.asarray(vnl_ops.build_vnl_kdata_from_kvec(np.zeros(3), G_all, setup).Z)
    e_dense = np.asarray(vnl_ops.build_dense_E_super(setup))
    op_ref = np.einsum("rg,stry,yh->sgth", np.conj(z_ref), e_dense, z_ref)
    op_got = sum(
        np.einsum("rg,stry,yh->sgth", np.conj(np.asarray(z_plain[a])), couplings_all[a],
                  np.asarray(z_plain[a]))
        for a in range(n_atoms)
    )
    np.testing.assert_allclose(op_got, op_ref, rtol=1e-13, atol=1e-13)

    # With radial_taper AND partner (and None padded atom slot):
    z_tap, inv_err = vnl_ops.assemble_atom_projectors_g(
        setup, G_all, [0, 1, 2, None], radial_taper=taper, partner=partner,
    )
    assert z_tap.shape == (4, n_beta, len(G_all))
    np.testing.assert_allclose(np.asarray(z_tap[:3]), np.asarray(z_plain) * taper[None, None, :],
                               rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(z_tap[3]), 0.0)
    assert float(inv_err) < 1e-13

    # Force direct-exp path (use_eigts=False) via tiny eigts_half -> exact match.
    setup_small = dataclasses.replace(setup, eigts_half=(0, 0, 0))
    z_direct, inv_err_d = vnl_ops.assemble_atom_projectors_g(
        setup_small, G_all, [0, 1, 2, None], radial_taper=taper, partner=partner,
    )
    np.testing.assert_allclose(np.asarray(z_direct), np.asarray(z_tap), rtol=1e-13, atol=1e-13)
    assert float(inv_err_d) < 1e-13

    # Empty atom_indices edge case.
    z_empty, err_empty = vnl_ops.assemble_atom_projectors_g(setup, G_all, [], partner=partner)
    assert z_empty.shape == (0, n_beta, len(G_all)) and float(err_empty) == 0.0

    # 3. build_dft_potentials vnl_derivatives=False (default) vs True.
    rho = jnp.full(grid, 0.05, dtype=jnp.float64)
    _, _, s_noderiv = scf_pot.build_dft_potentials(
        mf, pseudos, rho, truncation_2d=False, verbose=False, species_list=sp_list,
    )
    assert s_noderiv is not None and s_noderiv.Gp_table is None
    _, _, s_deriv = scf_pot.build_dft_potentials(
        mf, pseudos, rho, truncation_2d=False, vnl_derivatives=True,
        verbose=False, species_list=sp_list,
    )
    assert s_deriv is not None and s_deriv.Gp_table is not None
    assert s_deriv.Gp_table.shape == s_deriv.G_table.shape


def test_i1_ionic_1jit_fusion_has_vloc_guard_and_magnetic_v_scf(tmp_path, monkeypatch):
    """Verify build_ionic_and_core 1-JIT fusion, has_vloc=False guard parity across
    ionic_gspace and scf_potential, and unified scalar + magnetic fused build_dft_potentials."""
    import dataclasses
    import shutil
    from pathlib import Path
    from types import SimpleNamespace
    import jax.numpy as jnp
    import numpy as np
    from psp import (
        dft_operators as dft_ops,
        ionic_gspace as ig,
        pseudos as psp_pseudos,
        scf_potential as scf_pot,
        species as psp_species,
        xc as psp_xc,
    )

    fixtures = Path(__file__).resolve().parents[1] / "hsuite"
    for name in ("fixture/H.upf", "fixture_na/Na.upf"):
        shutil.copy(fixtures / name, tmp_path)
    pseudos = psp_pseudos.load_pseudopotentials(str(tmp_path))
    sp_list = psp_species.extract_species(pseudos)

    a_cell = 6.5
    grid = (8, 8, 8)
    blat = 2.0 * np.pi / a_cell
    bvec = np.eye(3, dtype=np.float64)
    bdot = (blat ** 2) * np.eye(3, dtype=np.float64)
    mf = SimpleNamespace(
        fft_grid=grid, nspinor=1, spinorbit=False, bvec=bvec, bdot=bdot, blat=blat,
        ecutwfc=6.0, ecutrho=24.0, cell_volume=a_cell ** 3,
        atom_types=np.array([1, 11], dtype=np.int32),
        atom_crys=np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4]]),
    )
    rng = np.random.default_rng(1101)
    rho = jnp.asarray(0.03 + 0.01 * np.abs(rng.standard_normal(grid)), dtype=jnp.float64)

    # 1. has_vloc=False guard: species with has_vloc=False contributes zero SR V_loc
    #    in BOTH build_ionic_and_core AND fused build_dft_potentials.
    sp_no_vloc = []
    for sp in sp_list:
        if sp.z_atomic == 11:
            sp_mod = dataclasses.replace(sp, vloc_r=np.zeros((0,), dtype=np.float64))
            sp_no_vloc.append(sp_mod)
        else:
            sp_no_vloc.append(sp)

    ig._ionic_gspace_jit.clear_cache()
    v_loc_ig, rc_ig, rcg_ig = ig.build_ionic_and_core(
        mf, pseudos, grid, truncation_2d=False, need_core=True, species_list=sp_no_vloc,
    )
    assert ig._ionic_gspace_jit._cache_size() == 1
    v_scf_ref = dft_ops.compute_V_scf_from_V_loc(
        v_loc_ig, rho, rc_ig, rcg_ig, None,
        jnp.asarray(bdot), jnp.asarray(bvec), jnp.asarray(blat), truncation_2d=False,
    )
    v_scf_got, v_loc_got, _ = scf_pot.build_dft_potentials(
        mf, pseudos, rho, truncation_2d=False, build_vnl=False,
        verbose=False, species_list=sp_no_vloc,
    )
    np.testing.assert_allclose(np.asarray(v_loc_got), np.asarray(v_loc_ig), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v_scf_got), np.asarray(v_scf_ref), rtol=1e-14, atol=1e-14)

    # Contrast: with full vloc_r on Na, V_loc must genuinely differ (guard actually fired).
    v_loc_full, _, _ = ig.build_ionic_and_core(
        mf, pseudos, grid, truncation_2d=False, need_core=False, species_list=sp_list,
    )
    assert float(np.max(np.abs(np.asarray(v_loc_full) - np.asarray(v_loc_ig)))) > 1e-2

    # 2. Unified magnetic fused build_dft_potentials matches unfused noncollinear reference.
    def _synth_pol(ru, rd, suu, sud, sdd):
        r = ru + rd
        return (-0.6 * (ru ** (4.0 / 3.0) + rd ** (4.0 / 3.0)) / r
                - 0.02 * (suu + 0.5 * sud + sdd) / (r ** (4.0 / 3.0) + 0.2))

    mag = jnp.asarray(0.005 * rng.standard_normal((3, *grid)), dtype=jnp.float64)
    with monkeypatch.context() as mp:
        mp.setattr(psp_xc, "pbe_functional_polarized", lambda: _synth_pol)
        for trunc in (False, True):
            vl_ref, rc_ref, rcg_ref = ig.build_ionic_and_core(
                mf, pseudos, grid, truncation_2d=trunc, need_core=True, species_list=sp_list,
            )
            vs_ref = dft_ops.compute_V_scf_from_V_loc_noncollinear(
                vl_ref, rho, rc_ref, rcg_ref, mag, None,
                jnp.asarray(bdot), jnp.asarray(bvec), jnp.asarray(blat),
                ecutrho=jnp.asarray(float(mf.ecutrho), dtype=jnp.float64),
                truncation_2d=trunc,
            )
            vs_got, vl_got, _ = scf_pot.build_dft_potentials(
                mf, pseudos, rho, truncation_2d=trunc, magnetization=mag,
                build_vnl=False, verbose=False, species_list=sp_list,
            )
            assert vs_got.shape == (2, 2, *grid)
            np.testing.assert_allclose(np.asarray(vl_got), np.asarray(vl_ref), rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(np.asarray(vs_got), np.asarray(vs_ref), rtol=1e-13, atol=1e-13)


def test_i1_validate_pbe_hamiltonian_inputs(tmp_path, monkeypatch):
    """Verify canonical validate_pbe_hamiltonian_inputs across UPF tokens, XML tags,
    NC/USPP/PAW, require_nonmagnetic, require_scalar, and rank0_read_payload collective safety."""
    from types import SimpleNamespace
    import file_io.commit_state as commit_state
    from psp import operator_checks as oc

    ok_wfn = SimpleNamespace(
        nspin=1, nspinor=1, domag=False,
        hybrid_metadata=SimpleNamespace(is_hybrid=False, dft_functional="", xml_path=None),
        resolve_qe_symmetry=lambda: None,
    )
    # Both "PBE" and normalized QE token "SLA  PW   PBX  PBC" pass.
    for tok in ("PBE", "SLA  PW   PBX  PBC", "sla pw pbx pbc", ""):
        pp = {"Si": SimpleNamespace(pp_header=SimpleNamespace(
            pseudo_type="NC", is_ultrasoft=False, is_paw=False, functional=tok))}
        oc.validate_pbe_hamiltonian_inputs(
            ok_wfn, pp, require_nonmagnetic=True, require_scalar=True, dft_dim=3,
        )

    # Non-PBE UPF functional refused.
    lda_pp = {"Si": SimpleNamespace(pp_header=SimpleNamespace(
        pseudo_type="NC", is_ultrasoft=False, is_paw=False, functional="PZ"))}
    with pytest.raises(ValueError, match="GATE pbe_hamiltonian: got: Si UPF functional"):
        oc.validate_pbe_hamiltonian_inputs(ok_wfn, lda_pp)

    # USPP & PAW refused.
    for hdr in (
        SimpleNamespace(pseudo_type="US", is_ultrasoft=True, is_paw=False, functional="PBE"),
        SimpleNamespace(pseudo_type="PAW", is_ultrasoft=False, is_paw=True, functional="PBE"),
    ):
        with pytest.raises(ValueError, match="GATE pbe_hamiltonian: got: Si UPF pseudo_type="):
            oc.validate_pbe_hamiltonian_inputs(ok_wfn, {"Si": SimpleNamespace(pp_header=hdr)})

    # QE XML ("hybrid", "vdW", "dftU") tag scanning.
    ok_pp = {"Si": SimpleNamespace(pp_header=SimpleNamespace(
        pseudo_type="NC", is_ultrasoft=False, is_paw=False, functional="PBE"))}
    for tag in ("hybrid", "vdW", "dftU"):
        xml_p = tmp_path / f"schema_{tag}.xml"
        xml_p.write_text(f"<qes><output><dft><functional>PBE</functional><{tag}/></dft></output></qes>")
        with pytest.raises(ValueError, match=f"GATE pbe_hamiltonian: got: QE run with {tag}"):
            oc.validate_pbe_hamiltonian_inputs(ok_wfn, ok_pp, qe_xml_path=str(xml_p))

    # require_nonmagnetic and require_scalar checks (WFN + XML).
    mag_wfn = SimpleNamespace(nspin=2, nspinor=1, domag=False, resolve_qe_symmetry=lambda: None)
    with pytest.raises(ValueError, match="GATE pbe_hamiltonian: got: magnetic calculation"):
        oc.validate_pbe_hamiltonian_inputs(mag_wfn, ok_pp, require_nonmagnetic=True)
    soc_wfn = SimpleNamespace(nspin=1, nspinor=2, domag=False, resolve_qe_symmetry=lambda: None)
    with pytest.raises(ValueError, match="GATE pbe_hamiltonian: got: nspin=1, nspinor=2"):
        oc.validate_pbe_hamiltonian_inputs(soc_wfn, ok_pp, require_scalar=True)
    xml_mag = tmp_path / "schema_mag.xml"
    xml_mag.write_text("<qes><output><magnetization><do_magnetization>true</do_magnetization></magnetization></output></qes>")
    with pytest.raises(ValueError, match="GATE pbe_hamiltonian: got: magnetic QE run in XML"):
        oc.validate_pbe_hamiltonian_inputs(ok_wfn, ok_pp, qe_xml_path=str(xml_mag), require_nonmagnetic=True)

    # Collective rank0_read_payload safety when mesh is provided (non-rank-0 never calls resolve_qe_symmetry).
    calls = {"collective": 0}
    monkeypatch.setattr(
        commit_state, "rank0_read_payload",
        lambda *_a, **_kw: (calls.__setitem__("collective", calls["collective"] + 1) or ((), False)),
    )
    wfn_no_fs = SimpleNamespace(
        nspin=1, nspinor=1, domag=False,
        resolve_qe_symmetry=lambda: (_ for _ in ()).throw(AssertionError("must run on rank 0 only")),
    )
    oc.validate_pbe_hamiltonian_inputs(wfn_no_fs, ok_pp, mesh=object())
    assert calls["collective"] == 1


def test_i1_peek_retained_occupied_psi_g_nondestructive():
    """Verify peek_retained_occupied_psi_G restores without clearing _RETAINED_OCCUPIED_PSI_G,
    honors wfn_path filtering, and leaves the spill intact for _consume_retained_psi_G."""
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw import hartree

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    hartree.clear_retained_psi_G()
    assert hartree.peek_retained_occupied_psi_G() is None

    wfn = SimpleNamespace(path="/tmp/test_peek_WFN.h5", nbands=8, ngkmax=6, nspinor=1)
    rng = np.random.default_rng(77)
    arr_np = rng.standard_normal((2, 4, 1, 6)) + 1j * rng.standard_normal((2, 4, 1, 6))
    psi_dev = jax.device_put(
        jnp.asarray(arr_np, dtype=jnp.complex128),
        NamedSharding(mesh, P(None, ("x", "y"), None, None)),
    )
    hartree.retain_occupied_psi_G(
        wfn=wfn, k_domain="ibz", nb_logical=4, bispinor=False, bispinor_lift=None,
        mesh=mesh, psi_G=psi_dev,
    )
    try:
        # Mismatched path returns None WITHOUT clearing cache.
        assert hartree.peek_retained_occupied_psi_G("/tmp/other_WFN.h5") is None
        assert "entry" in hartree._RETAINED_OCCUPIED_PSI_G

        # Peek with matching path & with wfn_path=None both succeed and keep entry intact.
        peek1 = hartree.peek_retained_occupied_psi_G("/tmp/test_peek_WFN.h5")
        assert peek1 is not None
        p1, nb1, kspec1 = peek1
        assert nb1 == 4 and kspec1 == "ibz"
        np.testing.assert_allclose(np.asarray(p1), arr_np, rtol=1e-15, atol=1e-15)
        # Deleting peeked array must NOT corrupt the retained spill!
        p1.delete()
        assert "entry" in hartree._RETAINED_OCCUPIED_PSI_G

        peek2 = hartree.peek_retained_occupied_psi_G()
        assert peek2 is not None
        p2, nb2, kspec2 = peek2
        assert nb2 == 4 and kspec2 == "ibz"
        np.testing.assert_allclose(np.asarray(p2), arr_np, rtol=1e-15, atol=1e-15)
        p2.delete()

        # Stage 3 _consume_retained_psi_G STILL succeeds and clears the cache.
        consumed = hartree._consume_retained_psi_G(
            wfn=wfn, k_spec="ibz", nb_load=4, bispinor=False, bispinor_lift=None, mesh=mesh,
        )
        assert consumed is not None
        np.testing.assert_allclose(np.asarray(consumed), arr_np, rtol=1e-15, atol=1e-15)
        assert "entry" not in hartree._RETAINED_OCCUPIED_PSI_G
        assert hartree.peek_retained_occupied_psi_G() is None
    finally:
        hartree.clear_retained_psi_G()


@pytest.mark.parametrize("nspinor", [1, 2])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_vnl_projector_gradient_matches_moved_atoms_fd(nspinor, asymmetric):
    """Pair test for ``vnl_projector_gradient_k``: central FD of moving ``atom_tau``
    (``z(G) -> z(G) exp(-i (k+G).dR)``) for scalar, SOC spinors, and asymmetric ``z_left != z_right``."""
    import jax.numpy as jnp
    from psp.vnl_ops import apply_projector_coupling_rns, vnl_projector_gradient_k

    rng = np.random.default_rng(401 + 10 * nspinor + int(asymmetric))
    n_atoms, r_per_at, n_b, n_g = 3, 4, 5, 19
    R = n_atoms * r_per_at
    atom = jnp.asarray(np.repeat(np.arange(n_atoms, dtype=np.int32), r_per_at))
    momentum = jnp.asarray(rng.standard_normal((n_g, 3)))
    left = jnp.asarray(rng.standard_normal((n_b, nspinor * n_g)) + 1j * rng.standard_normal((n_b, nspinor * n_g)))
    right = jnp.asarray(rng.standard_normal((n_b, nspinor * n_g)) + 1j * rng.standard_normal((n_b, nspinor * n_g)))
    z_left = jnp.asarray(rng.standard_normal((R, n_g)) + 1j * rng.standard_normal((R, n_g)))
    z_right = (jnp.asarray(rng.standard_normal((R, n_g)) + 1j * rng.standard_normal((R, n_g)))
               if asymmetric else z_left)
    # Build Hermitian block-diagonal coupling (nspinor, nspinor, R, R).
    e_raw = rng.standard_normal((nspinor, nspinor, R, R)) + 1j * rng.standard_normal((nspinor, nspinor, R, R))
    if nspinor == 1:
        e_raw = e_raw.real
    e_mat = np.zeros_like(e_raw)
    for a in range(n_atoms):
        sl = slice(a * r_per_at, (a + 1) * r_per_at)
        blk = e_raw[:, :, sl, sl].transpose(0, 2, 1, 3).reshape(nspinor * r_per_at, nspinor * r_per_at)
        blk = 0.5 * (blk + blk.conj().T)
        e_mat[:, :, sl, sl] = blk.reshape(nspinor, r_per_at, nspinor, r_per_at).transpose(0, 2, 1, 3)
    coupling = jnp.asarray(e_mat)

    got = np.asarray(vnl_projector_gradient_k(left, right, z_left, z_right, momentum, coupling, atom, n_atoms))
    assert got.shape == (n_atoms, 3)

    def energy_at(dr):
        shift = jnp.exp(-1.0j * jnp.einsum("ad,gd->ag", dr, momentum))[atom]
        zl = z_left * shift
        zr = z_right * shift
        c_l = jnp.einsum("rg,nsg->rns", jnp.conj(zl), left.reshape(n_b, nspinor, n_g))
        c_r = jnp.einsum("rg,nsg->rns", jnp.conj(zr), right.reshape(n_b, nspinor, n_g))
        d_r = apply_projector_coupling_rns(c_r, coupling)
        return float(2.0 * jnp.sum(jnp.conj(c_l) * d_r).real)

    eps = 1e-6
    fd = np.zeros((n_atoms, 3))
    for a in range(n_atoms):
        for d in range(3):
            step = np.zeros((n_atoms, 3))
            step[a, d] = eps
            fd[a, d] = (energy_at(jnp.asarray(step)) - energy_at(jnp.asarray(-step))) / (2.0 * eps)
    np.testing.assert_allclose(got, fd, rtol=1e-8, atol=1e-8)

    # Also exercise the sharded multi-k program wrapper on a 2x2 mesh.
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from psp.vnl_ops import vnl_projector_gradient_program
    devs = jax.devices()
    mesh = Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))
    rows_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep_sh = NamedSharding(mesh, P())
    prog = vnl_projector_gradient_program(mesh, n_atoms)
    got_prog = np.asarray(prog(
        jax.device_put(left[None], rows_sh),
        jax.device_put(right[None], rows_sh),
        jax.device_put(z_left[None], rep_sh),
        jax.device_put(z_right[None], rep_sh),
        jax.device_put(momentum[None], rep_sh),
        jax.device_put(coupling, rep_sh),
        jax.device_put(atom, rep_sh),
    ))
    np.testing.assert_allclose(got_prog, got, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("truncation_2d", [False, True])
@pytest.mark.parametrize("with_core", [False, True])
def test_compute_v_h_and_v_xc_jvp_fd_symmetry_and_no_blat_recompile(monkeypatch, truncation_2d, with_core):
    """Pair test for ``compute_V_H_and_V_xc_jvp``: central FD, self-adjointness, and zero recompile on ``blat``."""
    import jax.numpy as jnp
    import psp.dft_operators as dft_ops
    import psp.xc as psp_xc
    from vcoul import fft_box_g_cart

    def synth_gga(r, s):
        return -0.75 * (r ** (1.0 / 3.0)) - 0.03 * s / (r ** (4.0 / 3.0) + 0.25)

    grid = (6, 6, 8)
    bvec = np.diag([0.8, 0.9, 0.5])
    bdot = bvec @ bvec.T
    blat = jnp.asarray(1.0)
    G_cart = jnp.asarray(fft_box_g_cart(grid, bvec, device=False, layout="channels_last"))
    rng = np.random.default_rng(501 + 2 * int(truncation_2d) + int(with_core))
    rho = jnp.asarray(0.25 + 0.05 * rng.random(grid))
    drho1 = jnp.asarray(rng.standard_normal(grid) * 0.05)
    drho2 = jnp.asarray(rng.standard_normal(grid) * 0.05)
    if with_core:
        rho_core = jnp.asarray(0.08 + 0.02 * rng.random(grid))
        rhog_core = jnp.fft.fftn(rho_core) / float(np.prod(grid))
    else:
        rho_core, rhog_core = None, None

    with monkeypatch.context() as mp:
        mp.setattr(psp_xc, "pbe_functional", lambda: (synth_gga, psp_xc.XCLevel.GGA))
        dft_ops.compute_V_H_and_V_xc.clear_cache()
        dft_ops.compute_V_H_and_V_xc_jvp.clear_cache()
        dvh1, dvxc1 = dft_ops.compute_V_H_and_V_xc_jvp(
            drho1, rho, rho_core, rhog_core, G_cart, jnp.asarray(bdot), jnp.asarray(bvec), blat,
            truncation_2d=truncation_2d)
        cache_sz = dft_ops.compute_V_H_and_V_xc_jvp._cache_size()
        # Changing blat must NOT trigger a second compilation.
        dvh_b2, _ = dft_ops.compute_V_H_and_V_xc_jvp(
            drho1, rho, rho_core, rhog_core, G_cart, jnp.asarray(bdot), jnp.asarray(bvec),
            jnp.asarray(1.7), truncation_2d=truncation_2d)
        assert dft_ops.compute_V_H_and_V_xc_jvp._cache_size() == cache_sz
        assert np.isfinite(np.asarray(dvh_b2)).all()

        # Central finite difference vs compute_V_H_and_V_xc.
        eps = 1e-6
        vh_p, vxc_p = dft_ops.compute_V_H_and_V_xc(
            rho + eps * drho1, rho_core, rhog_core, G_cart, jnp.asarray(bdot), jnp.asarray(bvec), blat,
            truncation_2d=truncation_2d)
        vh_m, vxc_m = dft_ops.compute_V_H_and_V_xc(
            rho - eps * drho1, rho_core, rhog_core, G_cart, jnp.asarray(bdot), jnp.asarray(bvec), blat,
            truncation_2d=truncation_2d)
        np.testing.assert_allclose(np.asarray(dvh1), np.asarray((vh_p - vh_m) / (2.0 * eps)), rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(np.asarray(dvxc1), np.asarray((vxc_p - vxc_m) / (2.0 * eps)), rtol=1e-7, atol=1e-8)

        # Kernel symmetry: sum_r drho2 * K[drho1] == sum_r drho1 * K[drho2].
        dvh2, dvxc2 = dft_ops.compute_V_H_and_V_xc_jvp(
            drho2, rho, rho_core, rhog_core, G_cart, jnp.asarray(bdot), jnp.asarray(bvec), blat,
            truncation_2d=truncation_2d)
        np.testing.assert_allclose(float(jnp.sum(drho2 * dvh1)), float(jnp.sum(drho1 * dvh2)), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(jnp.sum(drho2 * dvxc1)), float(jnp.sum(drho1 * dvxc2)), rtol=1e-12, atol=1e-12)
    dft_ops.compute_V_H_and_V_xc.clear_cache()
    dft_ops.compute_V_H_and_V_xc_jvp.clear_cache()
