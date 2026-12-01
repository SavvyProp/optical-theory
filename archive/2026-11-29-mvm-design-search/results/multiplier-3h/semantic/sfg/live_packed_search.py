"""Bounded, feedback-driven numerical follow-up to the spectral-lane proposal."""
import json,sys,time,warnings
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from packed_lanes import example
HERE=Path(__file__).resolve().parent
DEADLINE=datetime.fromisoformat(json.loads((HERE.parents[1]/'campaign.json').read_text())['deadline_utc'])
RNG=np.random.default_rng(261126471)
OUT=HERE/'packed-adaptive.jsonl'
SUMMARY=HERE/'packed-adaptive-summary.json'

def score(r,mode):
    # Soft error and launch cost, per-width. Each component can still be inspected.
    cost=r['fresh'] if mode=='fresh' else r['resident']
    if mode=='device':cost+=r['switch_pulses']*80/.25/r['width']**2
    if mode=='visits':cost=cost*.3+30*r['visits']/r['width']+3*r['branches']
    return cost*(1+12*max(0,r['pair']-.09))**2

def choices(w,max_teeth):
    return [(b,l,g,guard) for b in range(1,5) for l in [1,2,3,4,5,6]
            for g in [20,21,22,23,24] for guard in ['wrap','guard']
            if l*w<=max_teeth and b*l<=w and ((l-1)*2+1)*w <=516]

def main():
    records=[json.loads(t) for t in OUT.read_text().splitlines()] if OUT.exists() else []
    RNG.random(len(records))
    with OUT.open('a',buffering=1) as fp:
        while datetime.now(timezone.utc)<DEADLINE:
            rowid=len(records);w=int(RNG.choice([24,32,48,64],p=[.15,.2,.4,.25]))
            cap=int(RNG.choice([64,128,256,516]));mode=str(RNG.choice(['fresh','resident','device','visits']))
            space=choices(w,cap);pool=[r for r in records if r['width']==w and r['lanes']*w<=cap and r['profile']=='dense']
            # Exploit top-performing settings, visit adjacent branch/lane/gain
            # choices, and explore unseen settings with a random fallback.
            if pool and (rowid%3 or RNG.random()<.35):
                candidate=sorted(pool,key=lambda r:score(r,mode))[int(RNG.integers(min(5,len(pool))))]
                parent=candidate['id']
                z=(candidate['branches'],candidate['lanes'],candidate['db'],candidate['architecture'])
                axis=int(RNG.integers(4));delta=int(RNG.choice([-1,0,1]))
                near=[t for t in space if sum(x!=y for x,y in zip(z,t))<=1 and (t==z or t[axis]!=z[axis])]
                trial=near[int(RNG.integers(len(near)))] if near and rowid%5 else z
            else:
                parent=None;trial=space[int(RNG.integers(len(space)))]
            k,l,g,kind=trial
            if rowid%13==10:profile='correlated'
            elif rowid%13==11:profile='complex'
            else:profile='dense'
            seed=int(RNG.integers(10**7));up=max(12,4*l,8 if kind=='guard' else 12)
            edge=1.5 if kind=='guard' else .3
            jitter=0. if rowid%7 else (.15 if kind=='guard' else .04)
            try:
                res=example(w,k,l,g,seed,up=up,cols=12,edge=edge,steps=10,
                            loss=0. if kind=='guard' else .2,profile=profile,jitter=jitter,
                            guard=1. if kind=='guard' else None,taploss=.3 if kind=='guard' else 0.)
            except (AssertionError,FloatingPointError,OverflowError) as exc:
                rejection=dict(when_utc=datetime.now(timezone.utc).isoformat(),width=w,branches=k,lanes=l,db=g,seed=seed,
                               architecture=kind,profile=profile,error=type(exc).__name__,
                               reason='Full three-wave integration could not certify photon-balance tolerance for this strong program.')
                with (HERE/'packed-rejections.jsonl').open('a') as rf:rf.write(json.dumps(rejection)+'\n')
                continue
            t=datetime.now(timezone.utc).isoformat()
            row=dict(id=rowid,when_utc=t,parent=parent,objective=mode,teeth_cap=cap,width=w,
                     branches=k,lanes=l,db=g,architecture=kind,profile=profile,seed=seed,
                     fresh=res['fresh_fj'],resident=res['same17_fj'],pair=res['pair_noisy'],
                     single=res['single_expected'],pair_deterministic=res['pair_deterministic'],
                     visits=res['total_visits'],macs_per_visit=res['useful_macs_per_visit'],
                     pump_teeth=res['active_pump_teeth'],pump_span_bins=res['pump_span_bins'],
                     idler_span_bins=res['idler_span_bins'],switch_pulses=res['switch_transitions']//2,
                     edge_ps=edge,jitter_ps=jitter,leaked_data=max(res['data_out_of_band_fraction']))
            if not np.all(np.isfinite([row[x] for x in ['fresh','resident','single','pair']])):
                raise RuntimeError('Nonfinite optical transfer')
            fp.write(json.dumps(row,allow_nan=False)+'\n');records.append(row)
            if len(records)%20==1:
                out={}
                for width in [24,32,48,64]:
                    rs=[a for a in records if a['width']==width and a['profile']=='dense' and a['pair']<.1]
                    out[str(width)]={m:min(rs,key=lambda x:score(x,m)) if rs else None for m in ['fresh','resident','device','visits']}
                tmp=SUMMARY.with_suffix('.tmp');tmp.write_text(json.dumps(dict(updated=t,total=len(records),best=out),allow_nan=False));tmp.replace(SUMMARY)
    return 0
if __name__=='__main__':sys.exit(main())
