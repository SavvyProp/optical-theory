"""Compare an occupied 40 ps aperture with a complete 120 ps optical output record."""
from dataclasses import dataclass,replace,asdict
from functools import partial
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'modes'))
from ring import Ring,Config,replay
from electrical import gate_schedule

@dataclass(frozen=True)
class Shutter:
    edge_ps:float=1.5
    pad_ps:float=0.
    insert_db:float=.35
    extinction_db:float=36.
    scale_extra_db:float=0.
    length_mm:float=1.9
    active:bool=True

def transfer(settings,period_ps,samples):
    t=(np.arange(3*samples)+.5)*period_ps/samples-period_ps
    z=np.clip(np.minimum(t+settings.pad_ps,period_ps+settings.pad_ps-t)/settings.edge_ps,0,1)
    floor=10**(-settings.extinction_db/10)
    if not settings.active:return np.ones_like(t)
    return 10**(-settings.insert_db/20)*np.sqrt(floor+(1-floor)*np.sin(.5*np.pi*z)**2)

class OutputPort(Ring):
    def __init__(self,c,seed,*,shutter):
        super().__init__(c,seed);self.sh=shutter
        self.trans=transfer(shutter,self.T,self.fs)
        self.measure=[];self.target=None
    def encode(self,x):
        y=super().encode(x);self.target=y;return y
    def program(self,w):
        sh=self.sh
        super().program(w*(10**((sh.insert_db+sh.scale_extra_db)/20) if sh.active else 1.))
    def amplify(self,field,state,rng):
        obs,clean,state,work,ase=super().amplify(field,state,rng)
        if obs is None:return obs,clean,state,work,ase
        clean=clean*self.trans;obs=obs*self.trans
        if self.sh.active and self.c.vacuum and self.c.noise:
            # Independent loss vacuum projected onto the declared optical band.
            v=math.sqrt(self.fs/(4*self.c.bright))*(rng.normal(size=obs.shape)+1j*rng.normal(size=obs.shape))
            obs+=self.advance(v*np.sqrt(1-self.trans**2),self.out_filter)
        ref=self.target
        if ref is not None and obs.shape==ref.shape:
            signal=np.vdot(ref,ref).real
            diff=obs-ref
            self.measure.append([signal,np.vdot(diff,diff).real,np.vdot(diff[...,self.sl],diff[...,self.sl]).real,
                                 np.sum(abs(clean[...,:self.fs])**2)+np.sum(abs(clean[...,2*self.fs:])**2)])
        return obs,clean,state,work,ase

def scenario(c,sh,seed):
    engines=[]
    def build(c,seed):
        s=OutputPort(c,seed,shutter=sh);engines.append(s);return s
    r=replay(c,seed,96,1,engine=build);gate=gate_schedule(asdict(c));n=c.modes*c.teeth
    for st,s in zip(r['stages'],engines):
        records=np.array(s.measure[-96:]);assert records.shape==(96,4)
        den,allerr,inerr,cleanout=records.sum(axis=0)
        assert abs(math.sqrt(inerr/den)-st['full_rms'])<1e-9
        st.update(all_3T_record_rms=math.sqrt(allerr/den),clean_outside_word_rms=math.sqrt(cleanout/den),
                  extra_shutter_electrodes=c.modes if sh.active else 0)
        # The optical sine shutter is driven by linear voltage ramps.
        ps=gate['equivalent_device_ps_linear_ramps']
        if sh.active:ps+=c.modes*(s.T+2*sh.pad_ps-2*sh.edge_ps+2*sh.edge_ps/3)
        st['including_1V50ohm_gates_fj']=st['fj_mac']+ps/50*1000/n**2
    r.update(shutter=asdict(sh),area_increment_mm2=.25*sh.length_mm*c.modes if sh.active else 0.,
             time_support_ps=3*(1000/c.spacing_ghz))
    return r

def main():
    src=HERE.parent/'modes';profiles={}
    for nm,fn,pattern in [('serp','decision-a-96.jsonl','serp128-nsp1.6-96R-180000'),('travel','bus-independent-96.jsonl','2x64p4-travel-both-0.01-sp1.6')]:
        r=next(x for x in map(json.loads,(src/fn).open()) if x['name']==pattern)
        profiles[nm]=Config(**r['config'])
    choices={'direct':Shutter(active=False),'fast-same-window':Shutter(),
             'fast-wide':Shutter(pad_ps=1.5,scale_extra_db=.05),'moderate':Shutter(edge_ps=6.,pad_ps=3.,insert_db=.7,length_mm=4.,scale_extra_db=.1),
             'slow-guard':Shutter(edge_ps=17.,pad_ps=14.,insert_db=1.4,length_mm=11.,scale_extra_db=.12)}
    out=HERE/'three-apertures.jsonl';done={tuple(r['id']) for r in map(json.loads,out.open())} if out.exists() else set()
    with out.open('a',buffering=1) as fp:
        for seed in [447199,582853,176593]:
            for nm,c in profiles.items():
                for name,sh in choices.items():
                    key=(nm,name,seed)
                    if key in done:continue
                    t=time.time();r=scenario(c,sh,seed)
                    fp.write(json.dumps(dict(id=key,result=r,utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-t),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
