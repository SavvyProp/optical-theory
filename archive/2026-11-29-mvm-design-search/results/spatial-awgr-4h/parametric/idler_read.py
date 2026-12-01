"""Take a clocked, frequency-reflected idler as the native read field in a paired-real spectral code."""
from dataclasses import dataclass,replace,asdict
from datetime import datetime,timezone
import argparse
import json
import math
from itertools import product
import time
import numpy as np
from stationary_edge import HERE, OPA, setup, measure, RestoredBank
from physical import UnfilteredPump,Config
from restorer import propagate,HPJ

@dataclass(frozen=True)
class Device:
    idler_walk_ps_mm: float=.06
    idler_gdd_ps2_mm: float=.00045
    mode_isolation_db: float=35.
    taper_loss_db: float=.25
    late_capture: bool=False

class GeneratedIdler(UnfilteredPump):
    def __init__(self,c,seed,*,opa,device):
        super().__init__(c,seed,opa=opa)
        o=opa;self.device=device
        target=10**(min(c.cap_db,c.gain_db+c.trim_db)/20)/(self.at_in*self.at_out*self.zloss**(2*o.slices))
        ah=-math.log(self.ploss)*2*o.slices;meanp=-math.expm1(-ah)/ah if ah>1e-10 else 1.
        self.r=math.asinh(target)*10**(o.pump_excess_db/20)/meanp
        # At high gain the forward signal and conjugate idler are each populated.
        e0=self.r**2*self.winenergy/self.slope_opa;draw=2*self.k*c.bright*HPJ/self.at_out**2
        returned=self.coldhigh*math.sqrt(max(.02,1-o.fit_depletion*draw/max(1e-12,e0)))
        self.feed=self.r*(1-self.loop*returned)
        freq=2*np.pi*self.f/self.T;di=device.idler_walk_ps_mm*o.length_mm
        self.imove=np.exp(1j*(.5*device.idler_gdd_ps2_mm*o.length_mm*freq**2-di*freq)/(2*o.slices))
        self.idler_center=np.exp(.5j*di*freq)
    def amplify(self,pre,state,rng):
        self.quantum_pass=False
        return super().amplify(pre,state,rng)
    def launch_low(self,pre,rng,quantum):
        self.quantum_pass=quantum
        return super().launch_low(pre,rng,quantum)
    def in_guide(self,low,incident,rng,quantum,full_pump=False):
        o=self.o;cfg=self.c;other=np.zeros_like(low);high=self.advance(incident,self.pcenter)
        sigma=math.sqrt(self.fs/(4*cfg.bright))*self.snorm
        def vacuum():return sigma*(rng.normal(size=low.shape)+1j*rng.normal(size=low.shape))
        if quantum:other+=vacuum()
        for _ in range(o.slices):
            low=self.advance(low,self.displ)*self.zloss;other=self.advance(other,self.imove)*self.zloss
            high=self.advance(high,self.dispp)*self.ploss
            a=np.ascontiguousarray(low/o.slices);b=np.ascontiguousarray(other/o.slices);h=np.ascontiguousarray(high/o.slices)
            propagate(a.size,a,b,h,o.steps_per_slice)
            low=self.advance(a*o.slices,self.displ)*self.zloss;other=self.advance(b*o.slices,self.imove)*self.zloss
            high=self.advance(h*o.slices,self.dispp)*self.ploss
            if quantum and cfg.vacuum:
                amp=math.sqrt(1-self.zloss**4);low+=amp*vacuum();other+=amp*vacuum()
        # Passive two-mode demultiplexer, with the data exit in the original
        # external bus mode. Delay compensation uses a common reference plane.
        a=10**(-self.device.mode_isolation_db/20)
        y=np.sqrt(1-a*a)*self.advance(other,self.idler_center)+1j*a*low
        ret=self.advance(high,self.pcenter)
        return y,ret,np.mean(np.sum(abs(ret)**2,axis=-1)/self.fs)
class OpticalRead(RestoredBank):
    def __init__(self,c,W,seed,*,o,ch):
        super().__init__(c,W,seed,o=o,ch=ch)
        old=self.gain_cell;self.gain_cell=GeneratedIdler(old.c,seed,opa=o,device=Device(**c['read_device']))
        self.gain_cell.out_filter=self.out_h
    def amplifier(self,raw,state,rng):
        y,clean,s,p,ase=self.gain_cell.amplify(raw,state,rng)
        spill=np.sum(abs(clean[...,~self.pumpwin])**2)/max(np.sum(abs(clean)**2),1e-28)
        return y,clean,s,p,ase,spill

def evaluate(q,F,d,seed,calls,dev,guard,eta,trim,fresh=False):
    h,L,_,g,pitch=q['site']
    cfg=dict(q['opts'],restorer_read_margin_ps=0.,read_device=asdict(dev))
    c,geo=setup(h,L,F,g,pitch,'locked',opts=cfg);geo=geo.copy();geo['sites']=geo['sites'].copy()
    remove=geo['sites'].pop('native_release_apertures');add=h*.32
    geo['sites']['passive_idler_demultiplexer_and_native_mode_converter']=add;geo['area_mm2']+=add-remove
    geo['sum_gate_on_ps_per_vector']-=h*1000/pitch;geo['fast_control_loads']-=h;geo['complete_control_windows_per_vector']-=h;geo['edges_per_vector']-=2*h
    o=replace(OPA(**q['o']),guard_ps=guard,edge_ps=2.,eta_shg_Wcm2=eta,pump_excess_db=trim,
              output_db=q['o']['output_db']+dev.taper_loss_db)
    r=measure(c,geo,o,None,d,q['edge'],seed,calls,fit=8,engine=OpticalRead,fresh=fresh)
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='idler-read');p.add_argument('--seed',default=335693,type=int)
    p.add_argument('--calls',default=12,type=int);p.add_argument('--width',default=68,type=int);p.add_argument('--guard',nargs='+',type=float,default=[1.5,3.,.1])
    p.add_argument('--walk',nargs='+',type=float,default=[.03,.20,.48]);p.add_argument('--eta',nargs='+',type=float,default=[20.44,8.]);p.add_argument('--trim',nargs='+',type=float,default=[.12,.35])
    a=p.parse_args();q=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0'];out=HERE/(a.name+'.jsonl')
    done={tuple(j['id']) for j in map(json.loads,out.open())} if out.exists() else set()
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    for eta,walk,guard,trim in product(a.eta,a.walk,a.guard,a.trim):
        if time.time()>=end:break
        key=(a.seed,a.width,walk,guard,eta,trim);row=dict(id=key)
        if key in done:continue
        try:
            with np.errstate(over='raise',invalid='raise'):r=evaluate(q,a.width,64,a.seed,a.calls,Device(idler_walk_ps_mm=walk),guard,eta,trim)
            row['result']=r;json.dumps(row,allow_nan=False)
        except (ArithmeticError,ValueError) as exc:row['failure']=str(exc)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
