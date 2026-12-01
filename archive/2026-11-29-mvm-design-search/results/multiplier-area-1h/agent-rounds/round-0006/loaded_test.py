"""Paired comparisons with a capped saturated amplifier, ASE and depleted SFG/DFG."""
import importlib.util
from pathlib import Path
import json
import sys
import numpy as np
spec=importlib.util.spec_from_file_location('revision',Path(__file__).with_name('probe.py'))
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
l,fb=r.l,r.fb
from loaded_amplifier import Amplifier

def device(bias):
    amp=Amplifier(r.N,10**(r.DB/10),l.BRIGHT,30,30,.35,3.01,1.,1)
    limit=3*np.log(10)
    inc=bias*np.log(10)/10
    amp.state=np.minimum(limit,amp.state+inc)
    amp.available=min(limit,amp.available+inc)
    return amp

def proj(y,t):
    return np.sum(fb.native(y)*t.conj(),axis=1)/np.sum(abs(t)**2,axis=1)
def fit_bias(pre,goal):
    lo,hi=-2.,3.
    for _ in range(14):
        mid=(hi+lo)/2
        y,_,_=fb.receiver(pre,device(mid),np.random.default_rng(1),r.BW,False)
        if np.min(abs(proj(y,goal)))<1:lo=mid
        else:hi=mid
    return hi+.04
def loaded(B,seed,steps,refiner=None):
    rng=np.random.default_rng(seed)
    ws,x=l.inputs(rng,B)
    if B==1:x=x.real*np.sqrt(2)
    plans=r.fields(ws,x,'rotation',steps)
    cal=[(rng.normal(size=(8,r.N))+1j*rng.normal(size=(8,r.N)))/np.sqrt(2) for _ in ws]
    truth=l.to_time(x.T@ws[0].T@ws[1].T,l.NS)
    rows=[]
    variants=[(0,'native-only'),(1,'extended-idler')]
    if refiner is not None:
        plans=[(refiner(w,pair[1],99061+j),) for j,(w,pair) in enumerate(zip(ws,plans))]
        variants=[(0,'full-wave-energy-constrained')]
    for i,mode in variants:
        y=l.to_time(x.T,l.NS)
        stages=[]
        noise=np.random.default_rng(seed+71)
        for pair,w,c in zip(plans,ws,cal):
            p=pair[i]
            cpre=fb.preamp(p,l.to_time(c,l.NS),'depleted',r.BW)
            bias=fit_bias(cpre,c@w.T)
            goal=fb.native(y)@w.T
            pre=fb.preamp(p,y,'depleted',r.BW)
            clean,y,draw=fb.receiver(pre,device(bias),noise,r.BW,True)
            g=proj(clean,goal)
            wp=r.energy(p)
            rp=(np.arcsin(np.sqrt(l.ETA))/(l.COUPLING*np.sqrt(l.SLOPE)))**2*l.PUMP_PHOTON_FJ/1000
            wall=(wp+rp)/.25+np.mean(draw)
            stages.append(dict(weight_optical_pJ_vector=wp,reference_optical_pJ_vector=rp,
                amplifier_wall_pJ_vector=np.mean(draw),partial_electrical_fJ_MAC=1000*wall/r.N**2,
                preamp_gain_dB=(20*np.log10(abs(proj(pre,goal)))).tolist(),loaded_gain_dB=(20*np.log10(abs(g))).tolist(),
                phase_deg=np.angle(g,deg=True).tolist(),gain_bias_db=bias,
                output_mean_native_photons=l.BRIGHT*np.mean(abs(fb.native(y))**2),
                output_mean_native_pJ_vector=l.BRIGHT*fb.PHOTON_PJ*np.sum(abs(fb.native(y))**2)/B,
                sideband_fraction_clean=1-np.linalg.norm(fb.native(clean))**2*l.NS/np.linalg.norm(clean)**2))
        rows.append(dict(**r.common(B,seed,mode),model='isolated depleted SFG/DFG, saturated amplifier and 16 THz sampled ASE, aligned causal filters, whole field handed off',steps=steps,
            corner_THz=r.BW,amp_nominal_db=r.DB,port_photons_per_tooth=l.BRIGHT,return_loss_db=l.DB.copy(),two_stage_full_rms=l.rel(y,truth),two_stage_native_rms=l.rel(fb.native(y),fb.native(truth)),stages=stages,
            rms_target=.1,meets_full_precision_and_gain=bool(l.rel(y,truth)<=.1 and min(min(s['loaded_gain_dB']) for s in stages)>=0),
            two_stage_abs_error_squared=float(np.linalg.norm(y-truth)**2/l.NS),two_stage_target_norm_squared=float(np.linalg.norm(truth)**2/l.NS)))
    r.save(rows)
    for row in rows:print(seed,B,row['compiler'],row['two_stage_full_rms'],min(min(s['loaded_gain_dB']) for s in row['stages']),[round(s['partial_electrical_fJ_MAC'],3) for s in row['stages']],flush=True)
if __name__=='__main__':
    for offset,B in [(1,1),(4,4),(11,1),(14,4),(21,1),(24,4)]:
        loaded(B,r.SEED+offset,9)
