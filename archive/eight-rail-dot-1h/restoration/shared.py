"""Search registered, reusable pump chains across two or four restoration rails."""
import argparse
import csv
from concurrent.futures import FIRST_COMPLETED,ProcessPoolExecutor,wait
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
from pathlib import Path

from cascade import Candidate
from importlib.util import module_from_spec, spec_from_file_location

HERE=Path(__file__).resolve().parent
spec=spec_from_file_location("dot_physical_restoration_search",HERE/"search.py")
search=module_from_spec(spec)
import sys
sys.modules[spec.name]=search
spec.loader.exec_module(search)
assess,FIELDS=search.assess,search.FIELDS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--deadline-epoch',type=float,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--prefix',default='shared')
    a=p.parse_args()
    rows=list(csv.DictReader((HERE/'adaptive.csv').open()))
    seed_rows=sorted((r for r in rows if r['challenge']=='dense' and not r['error']),
                     key=lambda r:float(r['constrained_score']))[:16]
    rng=random.Random(184725)
    pool_candidates=[Candidate(**json.loads(r['settings'])) for r in seed_rows]
    elites=[];cold=[]; robustness=[]; initial=[]
    for c in pool_candidates[:3]:
        for ga,gb in [(1,1),(1,2),(1,4),(2,2),(2,4),(4,2),(4,4),(1,8),(2,8)]:
            for mix in [False,True]:
                initial.append(replace(c,output_pump_group=gb,input_pump_group=ga,rail_mixers=mix))
    counter=0;trials=0;seen=set();clock=time.time();pending={}
    dest=HERE/(a.prefix+'.csv')
    with dest.open('w',newline='') as stream,ProcessPoolExecutor(max_workers=a.workers) as ex:
        w=csv.DictWriter(stream,FIELDS);w.writeheader();stream.flush()
        while time.time()<a.deadline_epoch or pending:
            while time.time()<a.deadline_epoch and len(pending)<a.workers:
                if initial:
                    c=initial.pop(0);source='shared-control'
                else:
                    parents=rng.choice([elites or [],robustness or elites,cold or elites])
                    if not parents or rng.random()<.15:
                        c=rng.choice(pool_candidates);source='shared-explore'
                    else:
                        c=rng.choice(parents[:max(3,min(16,len(parents)))])[1];source='shared-mutate'
                    if rng.random()<.40:
                        c=replace(c,output_pump_group=rng.choice([1,2,4,8]),input_pump_group=rng.choice([1,2,4]))
                    if rng.random()<.4:
                        c=replace(c,rail_mixers=rng.choice([True,False]))
                    edits={
                        'input_gain_db':(0.,13.,1.2),'loss_db':(30.,45.,1.8),
                        'input_length_mm':(.5,3.,.25),'output_length_mm':(2.5,11.,1.),
                        'input_coupler':(.25,.85,.085),'output_coupler':(.25,.85,.085),
                        'output_nominal_extra_db':(-.5,2.2,.4),'input_extra_db':(-.4,1.8,.4),
                        'input_length_ratio':(.99,1.40,.04),'output_length_ratio':(.99,1.32,.028),
                        'mask_boost_db':(-.3,3.,.35),'output_feed_loading':(.7,3.,.3),
                        'input_feed_scale':(.7,2.,.25)}
                    for key in rng.sample(list(edits),rng.randint(2,5)):
                        lo,hi,sigma=edits[key]
                        value=round(np_clip(getattr(c,key)+rng.gauss(0.,sigma),lo,hi),3)
                        c=replace(c,**{key:value})
                challenge = 'dense' if rng.random()<.76 else ('focus' if rng.random()<.65 else 'hidden_focus')
                seed=rng.choice([47123,98751,118731,348989]);calls=5
                identity=(json.dumps(asdict(c),sort_keys=True),challenge)
                if identity in seen: continue
                seen.add(identity)
                f=ex.submit(assess,c,seed,calls,challenge)
                pending[f]=(counter,source,c,seed,calls,challenge);counter+=1
            if not pending:break
            ready,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for f in ready:
                idx,source,c,seed,calls,challenge=pending.pop(f)
                r=f.result();trials+=1
                w.writerow(dict(index=idx,source=source,elapsed_s=round(time.time()-clock,2),seed=seed,calls=calls,
                         challenge=challenge,matrix_noise_factor=c.matrix_noise_factor,
                         settings=json.dumps(asdict(c),separators=(',',':')),**r))
                stream.flush()
                if r['error']:continue
                def update(arr,score):
                    arr.append((score,c));arr.sort(key=lambda p:p[0]);del arr[32:]
                if challenge=='dense':
                    update(elites,r['constrained_score'])
                    update(cold,r['constrained_score']+2.5*max(0.,r['peak_w']-5.))
                else:update(robustness,r['constrained_score'])
    (HERE/(a.prefix+'-status.json')).write_text(json.dumps(dict(trials=trials,elapsed_seconds=time.time()-clock,
                      finished_utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')


def np_clip(x,low,high):
    return min(high,max(low,x))


if __name__=='__main__':
    main()
