"""Test finite signed pump coefficients on every programmed packet of the compact native code."""
from dataclasses import dataclass,asdict
from datetime import datetime,timezone
import json
import numpy as np
from stationary_edge import HERE,OPA,RestoredBank,setup,measure

@dataclass(frozen=True)
class Precision:
    real_bits:int=0
    phase_bits:int=0
    tooth_phase_rms:float=0.
    tooth_gain_rms:float=0.

def apply(sim,p,seed):
    k=sim.pump_u%sim.FS
    sp=np.stack([np.fft.fft(a[...,sim.sl],axis=-1)[...,k]/sim.FS for a in sim.pumps])
    y=sp.copy();rng=np.random.default_rng(seed+27991)
    if p.real_bits:
        field=np.maximum(abs(y.real),abs(y.imag)).max(axis=(0,2),keepdims=True)
        step=np.maximum(1e-24,field/(2**(p.real_bits-1)-1))
        y=step*(np.rint(y.real/step)+1j*np.rint(y.imag/step))
    if p.phase_bits:
        step=2*np.pi/2**p.phase_bits
        y=abs(y)*np.exp(1j*step*np.rint(np.angle(y)/step))
    shape=(1,sim.sites,len(k))
    y*=np.exp(1j*rng.normal(0,p.tooth_phase_rms,shape))*(1+rng.normal(0,p.tooth_gain_rms,shape))
    for v,a in enumerate(sim.pumps):
        u=np.zeros((sim.sites,sim.FS),complex);u[...,k]=y[v]
        a[...,sim.sl]=np.fft.ifft(u,axis=-1)*sim.FS
    return np.linalg.norm(y-sp)/np.linalg.norm(sp)

def main():
    plan=json.loads((HERE/'direct-stationary-edge-settings.json').read_text())['cases']['3'];h,L,F,g,pitch=plan['site']
    out=HERE/'compact-source-precision.jsonl';done={tuple(d['id']) for d in map(json.loads,out.open())} if out.exists() else set()
    cases={'unquantized':Precision(),'8-bit':Precision(8),'6-bit':Precision(6),'5-bit':Precision(5),
           '6-bit-plus-errors':Precision(6,6,.025,.02),'4-bit':Precision(4,5,.035,.03)}
    for seed in (917033,753983):
        for k,p in cases.items():
            if (seed,k) in done:continue
            c,geo=setup(h,L,F,g,pitch,'locked',opts=plan['opts']);applied=[]
            class SourceBank(RestoredBank):
                def __init__(self,config,w,device,**kw):
                    super().__init__(config,w,device,**kw)
                    applied.append(apply(self,p,device))
            rec=dict(id=[seed,k],source=asdict(p))
            try:
                with np.errstate(over='raise',invalid='raise'):r=measure(c,geo,OPA(**plan['o']),None,plan['d'],plan['edge'],seed,48,fit=0,engine=SourceBank)
                rec.update(result=r,delivered_relative_complex_coefficient_error=applied)
            except (ArithmeticError,ValueError) as ex:rec['failed']=str(ex)
            rec['utc']=datetime.now(timezone.utc).isoformat()
            with out.open('a') as fp:fp.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
