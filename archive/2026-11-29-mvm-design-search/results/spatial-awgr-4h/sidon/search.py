"""Adaptive search of sparse identical WDM ports and pump collision codes until the study deadline."""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import random
import time
from codes import chart, estimate, selector, weak_basis

HERE = Path(__file__).resolve().parent
def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    base=dict(port_db=1.4,lap_db=.15,router_db=.55,router_site=.65,guide_site=5.0,reads=96,
              bright=180000,slope=.032,nsp=1.,gain_db=29.,return_db=1.08,slot_ps=200.,pitch_ghz=25.)
    variants=[('target-returned',{}),('target-fresh',{'reads':1}),('intermediate',dict(lap_db=.3,router_db=1.,port_db=2.5)),
              ('router-demonstration-loss',dict(lap_db=.3,router_db=1.8,router_site=1.17,port_db=2.5)),
              ('archived-slope',dict(slope=.008)),('larger-matrix',dict(lap_db=.1))]
    curve=HERE/'weak-trials.jsonl'
    j=0
    elite={}
    def retain(row):
        key=(row['panel'], row['result']['modes'],row['result']['teeth'],row['ports_kind'])
        pool=elite.setdefault(key,[])
        pool.append(row);pool.sort(key=lambda x:x['score']);del pool[4:]
    if curve.exists():
        with curve.open() as f:
            for line in f:
                row=json.loads(line);retain(row);j=row['trial']+1
    with curve.open('a',buffering=1) as log:
        while time.time()<end:
            start=j;rng=random.Random(903791+j)
            nm,extra=variants[j%len(variants)]
            c=dict(base,**extra)
            k=rng.choice((4,5,6,8,12,16))
            m=rng.choice((2,4,8,12,16)) if nm=='larger-matrix' else rng.choice((2,4,8))
            kind=rng.choice(('contiguous','sparse','sparse'))
            pool=elite.get((nm,m,k,kind),[])
            parent= rng.choice(pool) if pool and rng.random()<.60 else None
            if kind=='contiguous':
                b=tuple(range(k))
            elif parent and rng.random()<.66:
                b=list(parent['addresses'])
                z=rng.randrange(1,k);limit=min(126,max(k+2,b[-1]+rng.randrange(0,5)))
                unused=sorted(set(range(1,limit+1))-set(b))
                if unused:b[z]=rng.choice(unused)
                b=tuple(sorted(b))
            else:
                lim=rng.randrange(k,min(126,max(k+1,3*k*k//4))+1)
                b=tuple(sorted([0]+rng.sample(range(1,lim+1),k-1)))
            degree=max(len(x[1]) for x in chart(b))
            v=rng.choice(sorted(set((degree,min(k,degree+1),k)))) if not parent or rng.random()<.55 else max(degree,parent['visits'])
            q=rng.choice([v,max(2,2*v+1),17,23,31,37,53,71,97,131])
            delay=rng.randrange(1,q)/q if q>1 else 0.
            if kind=='contiguous' and rng.random()<.75:delay=1/k
            if parent and rng.random()<.6: delay=parent['delay_step']
            r=estimate(m,b,v,delay,c)
            trials=1
            if r is None or r['pump_span_thz']>6.5:
                v=k; delay=1/(b[-1]+1)
                r=estimate(m,b,v,delay,c)
                if r is None:
                    # Hierarchy never exceeds 64 in primary scope; use a full uniform fallback.
                    b=tuple(range(k));kind='contiguous';delay=1/k;r=estimate(m,b,k,delay,c)
            score=math.log1p(r['core_fj_mac'])-.35*math.log(max(1e-12,r['upper_tops_mm2']))
            row=dict(trial=j,utc=utc(),panel=nm,ports_kind=kind,addresses=b,visits=v,delay_step=delay,
                     assumptions=c,result=r,score=score)
            if j%97==0:
                row['basis']=weak_basis(b,v,delay,seed=47293+j)
                if max(row['basis']['single'],row['basis']['cascade'])>1e-5:raise ValueError('Compiler basis did not close')
            log.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            retain(row);j+=1
            if j%100==0:
                tmp=HERE/'status.tmp'
                tmp.write_text(json.dumps(dict(trials=j,utc=utc(),complete=False))+'\n');tmp.replace(HERE/'status.json')
            # The weak model is fast. Spend the CPU budget predominantly on loaded simulations.
            time.sleep(.18)
    (HERE/'status.json').write_text(json.dumps(dict(trials=j,utc=utc(),complete=True))+'\n')
if __name__=='__main__': main()
