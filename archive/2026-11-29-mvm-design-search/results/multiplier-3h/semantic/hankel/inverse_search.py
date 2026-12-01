"""Continuously improve coherent two-band Hankel controls through the campaign deadline.

Initial random matrices and held-out targets are supplied dense weight matrices.
Every proposal compiles from the dense values; saved controls are used only by
the identical target, while learned architecture choices can seed other targets.
"""
from datetime import datetime, timezone
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

from coherent_bands import OUT, dense, metrics, native, objective, prepare_target, relative

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def main():
    deadline=datetime.fromisoformat(json.loads((OUT.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
    rng=np.random.default_rng(26112607)
    file=OUT/'inverse-trials.jsonl'; front_file=OUT/'inverse-fronts.json'
    state=json.loads(front_file.read_text()) if front_file.exists() else {}
    trials=(sum(1 for _ in file.open()) if file.exists() else 0)
    optimizer=time.monotonic()
    with file.open('a',buffering=1) as stream:
        while time.time()<deadline:
            task=time.monotonic()
            config=json.loads((OUT/'inverse-policy.json').read_text())
            n=int(rng.choice(config['widths']))
            seed=int(rng.choice(config['seeds']))
            w,_=dense(n,seed)
            depth=max(2,int(round(n*rng.choice(config['depths']))))
            reg=float(rng.choice(config['penalties']))
            training=str(rng.choice(config['training']))
            head=float(rng.choice(config['headroom']))
            target,s=prepare_target(w,head)
            if training=='signed':
                u,d,vt=np.linalg.svd(w)
                target=(u*(d/s+1j*rng.choice([-1.,1.],n)*np.sqrt(np.maximum(1-(d/s)**2,0))))@vt
            key=f"{n}-{seed}-{depth}"
            saved=OUT/f'controls-{key}.npz'
            warmed=saved.exists() and rng.random()<.82
            if warmed:
                prev=np.load(saved);h=prev['h'].copy()
                noise=float(rng.choice([0,.005,.02,.09,.25]))
                h += rng.normal(size=h.shape)*noise/np.sqrt(n)
            else:
                noise=None;h=rng.normal(size=(depth,2*n-1))*rng.uniform(.08,1.3)/np.sqrt(n)
            last=[h.ravel()]
            def callback(x):
                last[0]=x.copy()
                if time.monotonic()-task>=config['seconds_per_fit'] or time.time()>=deadline: raise TimeoutError()
            limit=0
            try:
                res=minimize(objective,h.ravel(),args=(w,s,None if training=='block' else target,reg),jac=True,
                             method="L-BFGS-B",options=dict(maxiter=config['maxiter'],ftol=1e-14,gtol=1e-9,maxls=30),callback=callback)
                h=res.x.reshape(depth,-1);limit=int(res.nit)
            except TimeoutError:
                h=last[0].reshape(depth,-1)
                limit=None
            m=metrics(h,s,w)
            lo=relative(native(h,s,offband=.1),w)
            q8=relative(native(h,s,pump_bits=8,aux_phase_rad=.01),w)
            q6=relative(native(h,s,pump_bits=6,aux_phase_rad=.01),w)
            rm=max(lo,q8,m['ideal_relative_error'])
            # Prioritize passing both stress tests, then partial energy; otherwise error.
            score=[int(rm>.10), rm if rm>.10 else m['restored_partial_fj_mac'], m['restored_partial_fj_mac']]
            trials+=1
            stamp=datetime.now(timezone.utc).isoformat()
            row=dict(trial=trials,timestamp_utc=stamp,width=n,seed=seed,depth=depth,training=training,
                     regularization=reg,headroom=head,warm=warmed,perturbation=noise,iterations=limit,
                     seconds=time.monotonic()-task,ideal=m['ideal_relative_error'],outer=lo,
                     eight_bit_phase=q8,six_bit_phase=q6,pump_fj_mac=m['fresh_pump_only_fj_mac'],
                     partial_fj_mac=m['restored_partial_fj_mac'],resident_17=m['restored_partial_shared_17_columns_fj_mac'],
                     nominal_noise=m['signed_quadrature_noise_upper_proxy'],score=score)
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
            if key not in state or score<state[key]['score']:
                state[key]=row
                np.savez(saved,h=h,s=s);atomic(front_file,state)
            atomic(OUT/'inverse-status.json',dict(count=trials,last=stamp,group_count=len(state),last_key=key,
                                                   active_seconds=time.monotonic()-optimizer,complete=False))
    atomic(OUT/'inverse-status.json',dict(count=trials,last=datetime.now(timezone.utc).isoformat(),
                                           group_count=len(state),active_seconds=time.monotonic()-optimizer,
                                           complete=True))
if __name__=="__main__":main()
