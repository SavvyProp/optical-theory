"""Single-precision site-parallel replay of a restricted stationary tour.

The independent Gaussian generator and roundoff differ from the archived
double-precision engine. No weak-conversion approximation is made.
"""
from ctypes import CDLL, Structure, c_double, c_float, c_int, c_uint64
from pathlib import Path
from tempfile import gettempdir
import hashlib
import subprocess
import numpy as np
from numpy.ctypeslib import ndpointer
from wrappers import rotation

class Params(Structure):
    _fields_=[(k,c_int) for k in ('sites','samples','tours','walk','threads','cold','quiet')]+[
        (k,c_float) for k in ('diag','facet_offset','facet_jitter','ret_phase','lap_phase',
        'ramp','vac','lapvac','ds','di','last_ds','last_di','return_scale')]+[('seed',c_uint64)]

def procedure():
    source=Path(__file__).with_name('stationary_flow.cc')
    library=Path(gettempdir())/('optical-tour-'+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+'.so')
    if not library.is_file():
        # Separate output avoids two concurrent calibrations observing a partial shared object.
        import os
        tmp=library.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['c++','-std=c++17','-O3','-march=native','-ffast-math','-fopenmp','-fPIC','-shared',str(source),'-l:libfftw3f.so.3','-o',str(tmp)],check=True)
        os.replace(tmp,library)
    fn=CDLL(str(library)).advance
    cp=ndpointer(dtype=np.complex64,flags='C_CONTIGUOUS')
    fn.argtypes=[Params]+[cp]*7+[ndpointer(dtype=np.float32,flags='C_CONTIGUOUS'),ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]
    fn.restype=None
    return fn

def flow(sim,x,ret,mean,rng,training=False):
    c=sim.c
    if not (len(x)==1 and c['slices']==3 and c['distributed'] and c['idler_walk_ps']==0 and
            c.get('rk_substeps',1)==1 and not c.get('adaptive_rk') and sim.stationary and sim.final_return and
            not sim.static_dispersive and not sim.contra and not np.any(sim.out_align) and
            sim.FS%sim.walk_den==0 and c.get('pump_tap',1.)==1 and
            not sim.fiber_GDD and not c.get('pump_return_jitter_fs') and not c.get('external_gdd_drift_ps2')
            and not c.get('lock_return_phase') and not c.get('check_pump_window') and not training):
        raise ValueError('Single-site accelerator does not support this configuration.')
    if not hasattr(sim,'cflow'):
        sim.cflow=procedure()
        sim.fp_mask=np.ascontiguousarray(sim.pumps,dtype=np.complex64)
        sim.pump_norm=sum(np.sum(np.abs(slot)**2,dtype=np.float64) for slot in sim.fp_mask)
        sim.pumps=sim.fp_mask
        sim.fp_return=np.empty_like(sim.fp_mask)
        pp=np.exp(-1j*np.pi*(sim.freq-(sim.f-1))*.001*c['pitch']*c['walk_ps']/3)
        sim.outer=np.ascontiguousarray(pp**-2/sim.ns,dtype=np.complex64)
        sim.middle=np.ascontiguousarray(pp**2/sim.ns,dtype=np.complex64)
        sim.omega=np.ascontiguousarray(-2*np.pi*(sim.freq-(sim.f-1)/2),dtype=np.float32)
    s=np.ascontiguousarray(sim.ingress(x),dtype=np.complex64);i=np.zeros_like(s)
    if getattr(sim,'carry',None) is not None:
        eps=10**(-c['reset_db']/10);s+=eps*sim.carry[0];i+=eps*sim.carry[1]
    fac=10**(-c['isolation_db']/20);facet=np.ascontiguousarray(fac*sim.static_facet,dtype=np.complex64)
    sigma=sim.norm*np.sqrt(sim.FS/(2*sim.bright)) if c['source_vacuum'] else 0.
    p=Params(sim.sites,sim.ns,sim.passes,sim.FS//sim.walk_den,c['flow_threads'],ret is None,0,
        np.sqrt(1-fac**2),c['facet_offset'],c['facet_jitter'],c['ret_phase'],c['lap_phase'],sim.ramp,
        sigma,np.sqrt(1-sim.ds**2)*sigma,sim.ds,sim.di,sim.last_ds,sim.last_di,c['return_jitter_fs']*c['pitch']*1e-6,
        int(rng.integers(1,2**63-1)))
    totals=np.empty(2)
    sim.cflow(p,sim.fp_mask,sim.fp_return,s,i,facet,sim.outer,sim.middle,sim.omega,totals)
    sim.carry=(s,i)
    read=np.sqrt(1-sim.terminal_eps**2)*i+sim.terminal_eps*sim.terminal_phase[None,:,None]*s
    out=np.einsum('hq,vhqt->vht',sim.star_phase,sim.bankview(read))*sim.port/(sim.norm*np.sqrt(sim.m))
    edge=c['edge_ps']*c['pitch']/1000;extra=.5*edge
    opening=np.sin(rotation(sim.u+extra,edge))*np.cos(rotation(sim.u-1-sim.span_delay-1/sim.walk_den-extra,edge))
    floor=10**(-c['reset_db']/10);out*=np.sqrt(floor+(1-floor)*opening**2)
    energy=sim.pump_norm*(1 if ret is None else (1-sim.ramp)**2)/sim.FS
    gain=1 if c['reads']==1 else sim.ret_in**2
    return out,True,dict(pump=energy/(gain*.25*sim.slope),direct_launch=energy/(.25*sim.slope),depletion=(totals[0]-totals[1])/totals[0])
