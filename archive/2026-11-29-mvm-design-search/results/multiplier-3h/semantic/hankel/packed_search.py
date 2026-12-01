"""Adaptive clock-bounded search using physically loaded useful-column compensation."""
import json
import time
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,fit,relative
from subvisits import cheap_counts
from packed_columns import route

def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

def prepare(n,seed,dep):
    loc=OUT/'packed-cache';loc.mkdir(exist_ok=True);cache=loc/f'{n}-{seed}-{dep}.npz'
    w=dense(n,seed)
    if not cache.exists():
        data={}
        for j,mat in enumerate(w):
            h,s,_=fit(mat,dep,19017+n*97+j+seed%113,training='unitary',maxiter=450)
            data['h'+str(j)]=h;data['s'+str(j)]=s;data['k'+str(j)]=cheap_counts(h,n,s,'even',True)
        np.savez(cache,**data)
    with np.load(cache) as data:
        return w,[(data['h'+str(j)],float(data['s'+str(j)]),data['k'+str(j)]) for j in (0,1)]

def near(grid,v,rng):
    d=grid.index(min(grid,key=lambda a:abs(a-v)))
    return float(grid[max(0,min(len(grid)-1,d+rng.choice([-2,-1,0,1,2],p=[.06,.24,.35,.28,.07])))])

def main():
    deadline=datetime.fromisoformat(json.loads((OUT.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
    cfgpath=OUT/'packed-policy.json';front=OUT/'packed-fronts.json'
    best=json.loads(front.read_text()) if front.exists() else {}
    log=OUT/'packed-trials.jsonl';count=sum(1 for _ in log.open()) if log.exists() else 0
    rng=np.random.default_rng(772190+count);start=time.monotonic()
    with log.open('a',buffering=1) as stream:
        while time.time()<deadline:
            startone=time.monotonic();c=json.loads(cfgpath.read_text());n=int(rng.choice(c['widths']));seed=int(rng.choice(c['seeds']))
            key=f'{n}-{seed}';prior=best.get(key);mode='exploration'
            if prior is None or rng.random()<c['explore_probability']:
                depth=float(rng.choice(c['depth_ratios']));rho=float(rng.choice(c['multipliers']));f=float(rng.choice(c['power']))
            else:
                depth=near(c['depth_ratios'],prior['depth_ratio'],rng);rho=near(c['multipliers'],prior['microvisit_ratio'],rng)
                f=near(c['power'],prior['internal_power'],rng);mode='measured_neighbor'
            dep=max(2,int(np.ceil(n*depth)));mats,pg=prepare(n,seed,dep)
            if time.time()>=deadline:break
            rg=np.random.default_rng(np.random.SeedSequence([seed,n,5412]));K=c['input_pairs']
            xx=rg.uniform(-np.sqrt(3),np.sqrt(3),(K,n));yy=rg.uniform(-np.sqrt(3),np.sqrt(3),(K,n))
            tar=np.concatenate((xx,yy))@mats[0].T@mats[1].T
            led=[];x=xx;y=yy
            for h,s,k0 in pg:
                kv=np.maximum(2,(2*np.rint(k0*rho/2)).astype(int))
                x,y,r=route((h,s,kv),x,y,'pipeline',bits=c['pump_bits'],err=c['guide_mismatch_rms'],hyphase=c['hypothetical_hybrid_phase_rad'],
                       internal_power=f,peer_amp=1+c['peer_amplitude_offset'])
                led.append(r)
            det=relative(np.concatenate((x,y)),tar);v=led[1]['complex_variance']+np.sum(mats[1]**2)/n*led[0]['complex_variance']
            noise=np.sqrt(v/np.mean(abs(tar)**2));err=np.hypot(noise,det)
            energy=np.mean([r['partial_fj_mac'] for r in led]);score=[int(err>.1),err if err>.1 else energy,energy]
            count+=1
            row=dict(trial=count,timestamp_utc=datetime.now(timezone.utc).isoformat(),width=n,seed=seed,depth=dep,depth_ratio=depth,
                 microvisit_ratio=rho,internal_power=f,policy=mode,prior=prior['trial'] if prior else None,
                 actual_columns=2*K,pump_teeth=2*n-1,source_span_thz=(2*n-2)*.025,guide_mismatch=c['guide_mismatch_rms'],
                 hybrid_phase=c['hypothetical_hybrid_phase_rad'],peer_amp_error=c['peer_amplitude_offset'],bits=c['pump_bits'],
                 energy_fj_mac=energy,loaded_pair=det,noise=noise,rss_pair=err,score=score,ledger=led,
                 seconds=time.monotonic()-startone)
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
            if prior is None or score<prior['score']:best[key]=row;atomic(front,best)
            atomic(OUT/'packed-status.json',dict(trials=count,target_groups=len(best),last=row['timestamp_utc'],active_seconds=time.monotonic()-start,complete=False))
    atomic(OUT/'packed-status.json',dict(trials=count,target_groups=len(best),last=datetime.now(timezone.utc).isoformat(),active_seconds=time.monotonic()-start,complete=True))
if __name__=='__main__':main()
