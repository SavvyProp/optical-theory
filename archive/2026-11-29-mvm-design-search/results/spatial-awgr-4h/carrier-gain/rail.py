"""Pulsed or CW carrier injection in a spatial-WDM output-amplifier bank."""
from dataclasses import dataclass,asdict
from pathlib import Path
from functools import partial
import math
import sys
import numpy as np
from scipy.optimize import brentq
HERE=Path(__file__).resolve().parent
for t in ['modes','gain-sharing']:sys.path.insert(0,str(HERE.parent/t))
from ring import Ring,Config,replay
from dual import jones
from weak import HPJ,site_prices
from electrical import gate_schedule

@dataclass(frozen=True)
class Carrier:
    group:int=1
    lifetime_ns:float=1.143
    rise_ns:float=.18
    cw:bool=False
    eta:float=.60
    transparency_mw:float=12.       # continuous electrical rail at transparency
    ase_equiv_thz:float=3.5         # per optical polarization and direction
    directions:int=2
    gain_polarizations:int=1
    henry:float=1.5
    psr_db:float=.55
    pdg_db:float=.5
    max_voltage_V:float=1.4
    # Physical junction voltage only sets the displayed current sensitivity.
    lifetime_gain_exponent:float=0.
    integration_steps:int=8

def interval(h,dt,drive,*,tau,htr,ase_k,substeps,exponent=0.):
    if dt<=0:return h
    u=dt/substeps
    # Exact linear recombination/injection and exact positive-gain spontaneous
    # depletion, Strang-split over each substep. Negative h models absorption.
    for _ in range(substeps):
        t=tau*np.exp(-exponent*np.maximum(0.,h))
        half=np.exp(-u/(2*t));eq=drive*t-htr
        h=eq+(h-eq)*half
        if ase_k:
            h=np.where(h>0.,-np.log1p(-(-np.expm1(-np.maximum(0.,h)))*math.exp(-ase_k*u)),h)
        h=eq+(h-eq)*half
    return h

class CarrierRing(Ring):
    def __init__(self,c,seed,*,carrier):
        super().__init__(c,seed)
        self.configure_carrier(c,seed,carrier,self.issue_ns)

    def configure_carrier(self,c,seed,carrier,interval_ns):
        q=self.car=carrier;g=q.group
        if g not in (1,2) or self.m%g:raise ValueError('Invalid native polarization grouping')
        if c.soa_group!=1 or c.mid_gain_db:raise ValueError('Use either separate/paired carriers or the separate time-sharing model')
        self.num=self.m//g;self.shaped=g==2
        if self.shaped:
            rr=np.random.default_rng(seed+44571)
            self.te_in=np.stack([jones(10**(-30/20),rr.uniform(0,2*np.pi)) for _ in range(self.num)])
            self.te_out=np.stack([jones(10**(-30/20),rr.uniform(0,2*np.pi)) for _ in range(self.num)])
            self.psr=10**(-q.psr_db/20);self.pdg=10**(q.pdg_db/20*np.array([.5,-.5]))
        self.Hset=np.log(10)/10*min(c.cap_db,c.gain_db+c.trim_db)
        self.htr=q.transparency_mw*q.eta*q.lifetime_ns/c.sat_pj
        self.dt=interval_ns
        self.window=self.dt if q.cw else min(q.rise_ns,self.dt)
        self.pk=HPJ*1000*q.ase_equiv_thz*q.directions*max(g,q.gain_polarizations)*c.nsp/c.sat_pj
        self.kw=dict(tau=q.lifetime_ns,htr=self.htr,ase_k=self.pk,substeps=q.integration_steps,exponent=q.lifetime_gain_exponent)
        if self.window<=0:raise ValueError('Current pulse must have nonzero duration')
        def balance(drive):return float(self.between(self.Hset,drive)-self.Hset)
        upper=2*(self.Hset+self.htr+3)/self.window + self.pk*math.exp(self.Hset)
        while balance(upper)<0:upper*=2
        self.drive=brentq(balance,0.,upper,xtol=1e-10)
        self.rail_pj=self.num*self.drive*c.sat_pj*self.window/q.eta
        self.peak_current_mA=self.drive*c.sat_pj/q.eta/q.max_voltage_V
        # A static phase calibration removes the average deterministic pulse phase.
        # This first-order estimate is computed from the declared optical loading.
        optical_load=self.k*c.bright*HPJ*g / (self.psr**2 if self.shaped else 1.)
        self.phase_reference=self.Hset-.5*optical_load/c.sat_pj
        self.spent=[]
    def between(self,h,drive):
        h=interval(h,self.dt-self.window,0.,**self.kw)
        return interval(h,self.window,drive,**self.kw)
    def program(self,w):
        if self.shaped:
            J=self.psr**2*(self.te_out@np.diag(self.pdg)@self.te_in)
            block=w.reshape(self.num,2,self.k,self.n)
            w=np.einsum('gij,gjkl->gikl',np.linalg.inv(J),block).reshape(self.n,self.n)
        super().program(w)
    def amplify(self,pre,state,rng):
        q=self.car;c=self.c;g=q.group;streams=pre.shape[0]
        z=pre.reshape(streams,self.num,g,-1)
        if self.shaped:
            z=self.psr*np.einsum('gij,agjt->agit',self.te_in,z)
            z=z*self.pdg[None,None,:,None]
        en=np.sum(abs(z)**2,axis=2)*c.bright*HPJ/self.fs
        acc=np.cumsum(en,axis=-1);h=state[:,::g]
        if np.max(acc)>50*c.sat_pj:return None,None,None,None,None
        tot=c.sat_pj*np.log1p(np.exp(h)[...,None]*np.expm1(acc/c.sat_pj))
        bins=np.diff(tot,axis=-1,prepend=0.)
        gain=np.divide(bins,en,out=np.broadcast_to(np.exp(h)[...,None],en.shape).copy(),where=en>1e-18)
        gain=np.maximum(gain,1e-12);extract=tot[...,-1]-acc[...,-1]
        next_h=self.between(h-extract/c.sat_pj,self.drive)
        phase=np.exp(-.5j*q.henry*(np.log(gain)-self.phase_reference))
        amplified=z*(np.sqrt(gain)*phase)[:,:,None,:]
        def emit(w):
            if self.shaped:w=self.psr*np.einsum('gij,agjt->agit',self.te_out,w)
            return self.advance(w.reshape(pre.shape),self.out_filter)
        clean=emit(amplified);noisy=clean
        if c.noise:
            pol_gain=gain[:,:,None,:]*(self.pdg[None,None,:,None]**2 if self.shaped else 1.)
            sigma=np.sqrt(self.fs*(c.nsp-(.5 if c.vacuum else 0.))*np.maximum(0.,pol_gain-1)/(2*c.bright))
            noise=sigma*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
            noisy=clean+emit(noise)
        self.spent.append(dict(signal_optical_pj=float(np.mean(extract.sum(axis=1))),pre_gain_db=float(np.mean(h)*10/math.log(10)),
                               after_pulse_gain_db=float(np.mean(h-extract/c.sat_pj)*10/math.log(10))))
        # The complete modeled bias supply replaces both incremental rail entries.
        return noisy,clean,np.repeat(next_h,g,axis=1),self.rail_pj,0.

def run(c,q,seed,calls,streams=1,kind='dense'):
    sims=[]
    def make(c,s):
        k=CarrierRing(c,s,carrier=q);sims.append(k);return k
    r=replay(c,seed,calls,streams,kind,engine=make)
    if 'stages' not in r:return r
    e=gate_schedule(asdict(c));n=c.modes*c.teeth;gate=e['equivalent_device_ps_linear_ramps']/50.
    for stage,sim in zip(r['stages'],sims):
        stage['inversion_rail_pj']=stage.pop('soa_pj')
        stage.update(peak_junction_current_mA=sim.peak_current_mA,rail_mw_per_amp=sim.rail_pj*r['rate_gvec_s']/sim.num,
                     gate_pj_at_1V_50ohm=gate,with_gates_fj=(stage['pj_vector']+gate)*1000/n**2,
                     electrical_headroom_mw=(.01*n*n-stage['pj_vector']-gate)*r['rate_gvec_s'],
                     average_signal_extraction_pj=np.mean([z['signal_optical_pj'] for z in sim.spent]),
                     actual_initial_gain_db=np.mean([z['pre_gain_db'] for z in sim.spent]),
                     actual_final_gain_db=np.mean([z['after_pulse_gain_db'] for z in sim.spent]))
    r.update(carrier=asdict(q),gain_dice=c.modes//q.group,gate_pulses=e['device_pulses'])
    if q.group==2:r['site_delay_facet_mm2']+=c.modes//2*(.04-site_prices()['gain_die'])
    return r
