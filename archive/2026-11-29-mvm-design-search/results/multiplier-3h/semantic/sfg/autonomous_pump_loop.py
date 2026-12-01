"""Self-amplified matrix pump memory without per-column coherent mask reinjection."""
import json
from functools import partial
from math import sqrt
import numpy as np
from packed_reservoir import Bank
from integrated_native import Stage,case
from inverse_program import COUPLING,PUMP_PHOTON_FJ
from grouped_circular_stress import depleted
class ActiveBank(Bank):
    histories=[]
    def __init__(self,*args,learn=False,period=0,saturation=3.,eff=.2,control='metered',ase_nf=3.01,max_gain=2.,comp_delay=0.,injection_lock=0.):
        super().__init__(*args)
        self.learn=learn;self.period=period;self.sat=saturation;self.eff=eff;self.nsp=max(1.,10**(ase_nf/10)/2)
        self.lock=injection_lock;self.control=control;self.maxg=10**(max_gain/10);self.tau=comp_delay;self.calls=0;self.mean={};self.numreads=0
        self.error=[];self.paid_active=0.;self.paid_seed=0.;self.paid_lock=0.;self.noise_photons=0.;self.wall_meter=0.
        self.histories.append(self)
    def reset(self):
        super().reset();self.calls+=1
        if self.period and (self.calls-1)%self.period==0:self.store.clear()
    def __call__(self,d,target,c,sl,mode):
        slot=self.slot;self.slot+=1;self.numreads+=1;ns=self.ns;ppj=PUMP_PHOTON_FJ/1000
        norm=np.vdot(target,target).real/ns;en0=norm*ppj
        if slot not in self.store or self.learn:
            inc=np.broadcast_to(target,d.shape);equiv=en0;self.paid_seed+=en0/.25
        else:
            old=self.r*self.phase_path(self.store[slot]);tap=.01 if self.control=='metered' else 0.
            photon=np.sum(abs(old)**2,axis=-1)/ns
            if tap:
                seen=self.rng.poisson(.75*tap*photon);estimate=(seen+.5)/(.75*tap)*ppj*(1-tap);self.wall_meter+=1
            elif self.control=='template':
                templ=self.mean.get(slot,target)*self.r
                estimate=np.full(len(d),np.vdot(templ,templ).real/ns*ppj)
            else:estimate=np.full(len(d),en0*self.r*self.r)
            old*=sqrt(1-tap);e=abs(old)**2*ppj/ns
            targetgain=np.expm1(en0/self.sat)/np.maximum(np.expm1(estimate/self.sat),1e-20)
            maxg=np.clip(targetgain,1.,self.maxg)
            cum=np.cumsum(e,axis=1);fy=self.sat*np.log1p(maxg[:,None]*np.expm1(cum/self.sat));delta=np.diff(fy,axis=1,prepend=0)
            gi=np.divide(delta,e,out=np.broadcast_to(maxg[:,None],e.shape).copy(),where=e>1e-25)
            gi=np.maximum(1.,gi);amplified=old*np.sqrt(gi)
            # Filter the small phase-insensitive ASE field and the amplified
            # finite waveform onto the physical stored weight-tooth subspace.
            noise=(self.rng.normal(size=d.shape)+1j*self.rng.normal(size=d.shape))*np.sqrt(ns*self.nsp*(gi-1)/2)
            ase=self.project(noise);inc=self.project(amplified)+ase
            self.noise_photons+=np.mean(np.sum(abs(ase)**2,axis=1)/ns)
            added=np.mean(fy[:,-1]-cum[:,-1])
            extra=added/self.eff;self.paid_active+=extra;equiv=.25*extra
            if self.lock:
                u=self.lock;tmpl=self.r*self.phase_path(self.mean[slot][None,:])*sqrt(1-tap)
                e0=np.abs(tmpl[0])**2*ppj/ns;cc=np.cumsum(e0);cmd=min(self.maxg,max(1.,np.expm1(en0/self.sat)/np.expm1(cc[-1]/self.sat)))
                out=self.sat*np.log1p(cmd*np.expm1(cc/self.sat));de=np.diff(out,prepend=0)
                local=np.sqrt(np.maximum(1.,np.divide(de,e0,out=np.full_like(e0,cmd),where=e0>1e-25)))
                expected=self.project(tmpl*local)[0]
                drive=(target-u*expected)/sqrt(1-u*u)
                inj=np.vdot(drive,drive).real*ppj/ns
                inc=u*inc+sqrt(1-u*u)*drive
                equiv+=inj;self.paid_lock+=inj/.25
        dat,new=depleted(d,inc,c,sl,12);p,_=depleted(np.broadcast_to(inc,d.shape),d,c,sl,12);ex=self.project(p);self.store[slot]=ex
        if self.learn:self.mean[slot]=np.mean(ex,axis=0)
        er=np.mean(np.sum(abs(inc-target)**2,axis=1)/(ns*norm));self.error.append(er)
        self.total+=np.array([en0,equiv,0.,er*en0,0.,0.,0.]);return dat,new
class PumpStage(Stage):
    def __init__(self,*args,period=0,eff=.2,saturation=3.,control='metered',tau=0.,injection_lock=0.,**kw):
        self.active_options=dict(period=period,eff=eff,saturation=saturation,control=control,comp_delay=tau,injection_lock=injection_lock);super().__init__(*args,**kw)
    def bank(self,learn=False):
        b=ActiveBank(self.n,self.l,self.up,.8,'matched',0.,0.,0.,np.random.default_rng(self.seed),learn=learn,**self.active_options)
        b.indices=self.indices;return b
if __name__=='__main__':
    for n,k,l,tm,db,br in [(48,2,2,4,25,100000),(72,6,1,2,27,150000)]:
        for seed in [101,159]:
            for mode,period,eff,sat,tau in [('fixed',0,.20,10.,0.),('template',0,.20,10.,0.),('metered',0,.20,10.,0.),
                                            ('metered',4,.20,3.,0.),('metered',8,.20,3.,.003),('metered',4,.35,10.,.001)]:
                ActiveBank.histories.clear()
                r=case(n,k,l,tm,db,br,4.,.65,.03,40.,.03,seed,'dense',10.,db+3,3.01,True,streams=3,gain_margin_db=.16,
                        stage_factory=partial(PumpStage,period=period,eff=eff,saturation=sat,control=mode,tau=tau))
                actual=[s for s in ActiveBank.histories if not s.learn and s.calls>=17]
                r.update(pump_loop_control=mode,cold_reset_period=period,active_pump_efficiency=eff,weight_amp_saturation_pj=sat,residual_group_delay_ps=tau,
                    pump_rail_history=[dict(cold_seed_wall_pj=b.paid_seed,memory_amplifier_wall_pj=b.paid_active,mean_pump_field_error=np.sqrt(np.mean(b.error)),
                       max_pump_field_error=np.sqrt(np.max(b.error)),estimated_amplifier_ase_photons_per_read=b.noise_photons/b.numreads,scalar_meter_reads=b.wall_meter) for b in actual],
                    meter_electrical_cost_fj_per_mac_if_100fJ_per_read=(sum(b.wall_meter for b in actual)*100/(2*17*n*n)))
                print(json.dumps(r,allow_nan=False),flush=True)
