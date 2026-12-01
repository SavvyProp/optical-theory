"""Adaptive sparse-comb program search and scheduled independent 96-read physical replays."""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import random
import time
import warnings
import numpy as np
from loaded import defaults, replay
from codes import program_map, chart, selector

HERE=Path(__file__).resolve().parent
def utc():return datetime.now(timezone.utc).isoformat(timespec="seconds")
def rank(stages):
    a,b=stages
    return max(a['core_fj_mac'],b['core_fj_mac'])+170*max(0,a['full_rms']-.105)+100*max(0,b['full_rms']-.16)+6*max(0,-.12-min(a['min_local_gain_db'],b['min_local_gain_db']))
def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    nominal={'low':{},'intermediate':dict(port_db=2.5,lap_db=.3,router_db=1.2,xt_db=20),
             'device-proxy':dict(port_db=2.5,lap_db=.35,router_db=1.8,xt_db=13), 'fresh':dict(reads=1),
             'native-slope':dict(slope=.008), 'high-return-loss':dict(return_db=6,u_ret=.55)}
    # Compare at the same requested N. Broader widths are evaluated with the
    # same native code and the same guide count as the 64-wide control where possible.
    geometries=[(4,8),(4,16),(8,8),(4,32),(8,16),(8,32),(2,32),(2,16)]
    anchors={4:[[0,1,3,7],[0,1,4,6]],
             8:[[0,1,3,4,8,9,11,12],[0,1,2,3,8,9,10,11],[0,1,4,9,15,22,32,34]],
             16:[[i for i in range(32) if i%4<2],[3*(i//2)+i%2 for i in range(16)]]}
    rng=random.Random(1970729)
    logpath=HERE/'loaded-trials.jsonl';elites={};i=0;failures=0
    groups=[(m,k,mode,scope) for m,k in geometries for mode in ('sparse','uniform') for scope in nominal]
    def save(row):
        g=tuple(row['group']);p=elites.setdefault(g,[]);p.append((row['score'],row['trial'],row['config']))
        p.sort(key=lambda a:a[0]);del p[3:]
    if logpath.exists():
        with logpath.open() as inp:
            for line in inp:
                r=json.loads(line);i=r['trial']+1
                if r['phase']=='search':save(r)
                elif r['phase']=='invalid':failures+=1
    with logpath.open('a',buffering=1) as log:
        while time.time()<end:
            g=groups[i%len(groups)];m,k,mode,scope=g
            rng.seed(i+1970729);pool=elites.get(g,[])
            hold=pool and i//len(groups)%6==5
            if hold: c=dict(pool[0][2]);seed=893057+i;kind='dense';calls=96 if c['reads']>1 else 20
            else:
                parent=bool(pool and rng.random()<.74)
                c=dict(rng.choice(pool)[2]) if parent else defaults()
                c.update(m=m)
                if not parent or rng.random()<.25:
                    if mode=='uniform':
                        bins=list(range(k))
                    elif rng.random()<.45 and k in anchors:
                        bins=rng.choice(anchors[k])
                    else:
                        # Structured groups and punctures keep the terminal's number of AWGR arms small.
                        stride=rng.choice((3,4,5,6,7,8)); used=rng.sample(range(stride),rng.randint(1,stride-1))
                        bins=[t for t in range(stride*k) if t%stride in used][:k]
                        bins=[t-bins[0] for t in bins]
                        if bins[-1]>115:bins=[(t//2)*3+t%2 for t in range(k)]
                    c['bins']=bins
                    deg=max(len(t[1]) for t in chart(tuple(bins)))
                    v=rng.choice(sorted(set((deg,min(k,deg+2),k))))
                    # Select the least pump-intensive constant-increment program in a small codebook.
                    ds=[]
                    for d in ([1/k,.5/k] if mode=='uniform' else [1/q for q in (7,13,17,23,31,41)]+[rng.random() for _ in range(6)]):
                        a=program_map(tuple(bins),v,d)
                        if a and a[1] < 8*k*k:ds.append((a[1],d))
                    if not ds:v=k;ds=[(1,1/(max(bins)+1))]
                    c.update(visits=v,step=min(ds)[1])
                bits=dict(gain_db=[27.5,28.,28.5,29.,29.3],trim_db=[.22,.35,.5,.65],terminal_pad=[.3,.7,1.2,2.],
                          out_copies=[1,3],u_ret=[.68,.75,.81,.85,.9])
                for name,values in bits.items():
                    if not parent or rng.random()<.36:c[name]=rng.choice(values)
                c.update(nominal[scope])
                c.update(samples=max(128,1<<int(np.ceil(np.log2(6*c['bins'][-1]+24)))),steps=4,
                         minimum_fsr=2*c['bins'][-1]+1 if mode=='sparse' else None)
                c['in_copies']=2 if c['visits']>1 else 1
                seed=51039+(i//len(groups))%3;kind='dense';calls=6
            record=dict(trial=i,group=list(g),config=c,utc=utc())
            try:
                with np.errstate(over='raise',invalid='raise',divide='raise'):
                    result=replay(c,seed,calls=calls,streams=2,kind=kind)
                score=rank(result['stages'])
                if not np.isfinite(score):raise ArithmeticError('nonfinite propagated field')
                json.dumps(result['stages'],allow_nan=False)
                record.update(phase='holdout' if hold else 'search',seed=seed,calls=calls,score=score,stages=result['stages'])
                if not hold:save(record)
            except (ArithmeticError,ValueError,np.linalg.LinAlgError) as error:
                record.update(phase='invalid',failure=str(error));failures+=1
            log.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n');i+=1
            if i%10==0:
                tmp=HERE/'loaded-status.tmp';tmp.write_text(json.dumps(dict(trials=i,failures=failures,complete=False,utc=utc()))+'\n');tmp.replace(HERE/'loaded-status.json')
    (HERE/'loaded-status.json').write_text(json.dumps(dict(trials=i,failures=failures,complete=True,utc=utc()))+'\n')
if __name__=='__main__':main()
