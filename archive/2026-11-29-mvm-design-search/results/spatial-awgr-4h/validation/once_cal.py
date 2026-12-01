"""Train one pump scale on reference matrices, then freeze it for unseen optical weights."""
from dataclasses import replace
from datetime import datetime,timezone
from functools import partial
import json
import math
import time
import numpy as np
from cascade import Config,Ring,HERE
from ring import replay,native_weights
from weak import HPJ

class Scaled(Ring):
    def __init__(self,c,seed,*,scale):
        super().__init__(c,seed);self.scale=scale
    def program(self,w):
        super().program(w*self.scale)

def fit(c,seed=874319,probes=8,target_db=.25):
    quiet=replace(c,noise=False,vacuum=False)
    rng=np.random.default_rng(seed);ws=[];src=[];ref=[];stages=[]
    for h in range(2):
        stage=Ring(quiet,seed+1201*h);n=stage.n
        w=native_weights(rng,n,'dense');x=rng.uniform(-math.sqrt(3),math.sqrt(3),(probes,n))
        ws.append(w);src.append(stage.encode(x));ref.append(stage.encode(x@w.T)[...,stage.sl]);stages.append(stage)
    base=math.log(10)/10*min(c.cap_db,c.gain_db+c.trim_db)
    recovery=.35**(stages[0].issue_ns/1.2)
    logg=base-recovery/(1-recovery)*(c.teeth*c.bright*HPJ/c.sat_pj)
    def response(a):
        num=den=0.
        for r,w,X,Y in zip(stages,ws,src,ref):
            r.program(a*w)
            pre,_,_=r.flow(X,rng,training=True)
            _,cl,_,_,_=r.amplify(pre,np.full((probes,c.modes),logg),rng)
            if cl is None or not np.isfinite(cl).all():return 100.
            num+=np.vdot(Y,cl[...,r.sl]).real;den+=np.vdot(Y,Y).real
        return 20*np.log10(max(1e-12,num/den))
    lo=.20;hi=1.35;nom=response(1.)
    for _ in range(8):
        mid=(lo+hi)/2
        if response(mid)<target_db:lo=mid
        else:hi=mid
    alpha=(lo+hi)/2
    return dict(scale=alpha,unaligned_db=nom,trained_db=response(alpha),target_db=target_db,
                reference_matrices=2,probes_per_matrix_per_step=probes,scale_iterations=8,
                physical_weight_changes_per_calibration=2*10,calibrate_once_per_device_and_workload=True)

def main():
    trials=HERE/'switch-envelope.jsonl';out=HERE/'single-calibration-results.jsonl'
    records=list(map(json.loads,trials.read_text().splitlines()))
    unique={r['key']:r for r in records if r.get('result',{}).get('stages')}
    scales=HERE/'single-calibration-settings.json'
    fixed=json.loads(scales.read_text()) if scales.exists() else {}
    seen={(r['key'],r['seed'],r['kind']) for r in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
    with out.open('a',buffering=1) as fp:
        for seed in (390177,521195,435217):
            for kind in ('dense','orthogonal'):
                for key in sorted(unique,key=lambda key:(not key.startswith('128'),key)):
                    if (key,seed,kind) in seen:continue
                    c=Config(**unique[key]['result']['config']);start=time.time()
                    if key not in fixed:
                        fixed[key]=fit(c)
                        scales.write_text(json.dumps(fixed,indent=2)+'\n')
                    a=fixed[key]['scale']
                    row=replay(c,seed,96,1,kind,engine=partial(Scaled,scale=a))
                    row.update(key=key,scale=a,utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.time()-start)
                    fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
