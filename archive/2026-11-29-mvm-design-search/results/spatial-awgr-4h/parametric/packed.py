"""Restore two independent real coordinates per tooth using a separate nondegenerate OPA."""
from dataclasses import asdict,replace
import math
import numpy as np
from physical import HERE,Config,OPA,Chain,UnfilteredPump,SerialPump,legalize
from gated import Shutter,transfer
from quadrature import QuadStage,Front,replay_quad,cell

class PackedRestorer(QuadStage):
    def __init__(self,c,front,seed,*,opa,chain=None,shutter=None,hybrid=None,calibration_warmup=0,equalizer=None):
        super().__init__(c,front,seed)
        if opa.scheme!='phase-preserving':raise ValueError('A full complex input requires an independent mirror idler.')
        self.o,self.chain,self.sh,self.hy=opa,chain,shutter,hybrid
        self.base_config=c;self.training_seed=seed+31019
        self.calibration_warmup=calibration_warmup
        self.restoring=self.build(c,seed+54277)
        self.trans=transfer(shutter,self.r.T,self.r.fs) if shutter else 1.
        self.cube=[];self.target=None
        self.egress_map=None
        if equalizer:
            from gain_equalizer import calibrate
            self.egress_map,self.eq_report=calibrate(self,equalizer)
    def build(self,c,seed):
        if self.hy:
            from hybrid_gain import HybridGain
            return HybridGain(c,seed,self.o,self.chain,self.hy,self.r.fs)
        # Mean incoming native energy is two independently normalized real
        # coordinates per tooth. Account for both in expected pump depletion.
        o=replace(self.o,fit_depletion=2*self.o.fit_depletion)
        return SerialPump(c,seed,opa=o,chain=self.chain) if self.chain else UnfilteredPump(c,seed,opa=o)
    def program(self,w):
        k=10**((self.sh.insert_db+self.sh.scale_extra_db)/20) if self.sh else 1.
        if self.egress_map is not None:
            # Measured egress includes the shutter insertion itself.
            super().program(self.egress_map@w)
        else:super().program(w*k)
    def encode(self,x):
        self.target=super().encode(x);return self.target
    def amplifier_state(self,streams,calibration=False):
        return None if calibration else np.zeros((streams,self.m))
    def amplify(self,raw,state,rng):
        training=state is None
        if training:
            sim=self.build(replace(self.base_config,noise=False,vacuum=False),self.training_seed)
            for k in range(self.calibration_warmup):
                sim.amplify(np.roll(raw,k+1,axis=0),state,rng)
        else:sim=self.restoring
        y,cc,state,cost,ase=sim.amplify(raw,state,rng)
        y=y*self.trans;cc=cc*self.trans
        if self.sh and not training and self.c.vacuum and self.c.noise:
            v=np.sqrt(self.r.fs/(4*self.c.bright))*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
            y+=sim.advance(v*np.sqrt(1-self.trans**2),sim.out_filter)
        if not training:
            if self.target is None or self.target.shape!=y.shape:raise ValueError('Missing native paired reference.')
            diff=y-self.target;den=np.vdot(self.target,self.target).real
            self.cube.append((den,np.vdot(diff,diff).real,np.sum(abs(diff[...,self.r.sl])**2)))
        return y,cc,state,cost,ase

def measure(c,f,o,ch,sh,seed,calls,kind='dense',fresh=False,hybrid=None,calibration_warmup=0,equalizer=None):
    if fresh:c=replace(c,reads=1,u_ret=0.,fresh_matrices=True)
    c,geom=legalize(c,o,None if hybrid else ch);cover=cell(c,f)
    if not cover['return_geometry_ok']:raise ValueError('Packed front and matrix clock do not close.')
    objs=[]
    def factory(c,f,s):
        k=PackedRestorer(c,f,s,opa=o,chain=ch,shutter=sh,hybrid=hybrid,calibration_warmup=calibration_warmup,equalizer=equalizer);objs.append(k);return k
    r=replay_quad(c,f,seed,calls,1,kind,stage_engine=factory)
    n=r['real_n'];rate=r['rate_gvec_s'];gate=cover['gate_pj_1V'];area=cover['nominal_occupied_optical_mm2']+sum(geom['extra_occupied_mm2'].values())
    if hybrid:
        from hybrid_gain import supplementary_area
        extra=supplementary_area(c,o,ch,hybrid,geom);area+=extra['additional_mm2']
        if extra['pump_onchip_flight_ps']>1000/rate:raise ValueError('Hybrid restoration pump cannot return by its next service slot.')
        r.update(hybrid=asdict(hybrid),hybrid_layout=extra)
    if sh:
        area+=.25*sh.length_mm*c.modes;gate+=c.modes*(1000/c.spacing_ghz+2*sh.pad_ps-4*sh.edge_ps/3)/50
    for stat,sim in zip(r['stages'],objs):
        den,cube,inside=np.sum(sim.cube,axis=0)
        if abs(np.sqrt(inside/den)-stat['full_rms'])>1e-9:raise ValueError('Packed native-port measurement mismatch.')
        stat['exit_pump_wall_pj']=stat.pop('soa_pj')
        stat.update(entire_3T_rms=float(np.sqrt(cube/den)),with_1V_gates_fj=(stat['pj_vector']+gate)*1000/n**2,
                    total_pj_with_gates=stat['pj_vector']+gate,gate_pj=gate,
                    remaining_all_rails_mw=(.01*n*n-stat['pj_vector']-gate)*rate)
    r.update(opa=asdict(o),chain=asdict(ch) if ch else None,shutter=asdict(sh) if sh else None,
             occupied_optical_mm2=area,physical_egress=geom,physical_SOAs=0,restorer_guide_count=c.modes*(2 if hybrid else 1),
             nonlinear_guides_with_front_and_egress=cover['physical_dfg_guides']+c.modes*(2 if hybrid else 1),
             distinct_dense_matrices_per_stage=calls if fresh else 1,
             calibration_warmup_cycles=calibration_warmup,
             digital_twin_calibration_inputs_per_W=(c.fit_samples*c.fit_rounds if c.model_fit!='none' else 0))
    if equalizer:r['once_per_chip_egress_equalizer']=[s.eq_report for s in objs]
    return r
