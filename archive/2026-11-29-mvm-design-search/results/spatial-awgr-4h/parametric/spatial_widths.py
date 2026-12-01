"""Search more spatial input and output rails at a matched native matrix width and count all physical banks."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from itertools import product
import argparse
import json
import math
import random
import time
import numpy as np
from stationary_edge import HERE, OPA, setup, measure
from joint_edge import fixture, MaterialBanks, ModalCoupon, RestoredBank

def candidates(h,d,pitch=25.):
    ref=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0']
    seedop=OPA(**ref['o'])
    cells=[(2,4,1),(2,8,2),(1,4,1),(4,8,2),(2,4,2),(4,4,4),(2,8,1),(1,8,1)]
    for i in range(160):
        L,red,g=cells[i%len(cells)];F=d+red
        if F%L:continue
        opt=ref['opts'].copy();rng=random.Random(1279337+h*119+d+i);k=i//len(cells)
        # F/L traversals set the passive loss train. More spatial fanout also
        # increases passive combining loss. Re-optimize required output gain.
        opt.update(gain_db=float(np.clip(25.5+3*np.log2(h/2)+.07*(F/L-34)+rng.uniform(-.85,.85),22.,30.)),
                 bright=[64000,86000,105000,52000][k%4],trim_db=rng.choice([.28,.36,.47]),fit_guard=[2,4,0][k%3],
                 fit_steps=4)
        o=replace(seedop,length_mm=max(9.,13.+1.2*np.log2(h/2)+rng.uniform(-1.,1.)),pump_excess_db=rng.choice([.06,.13,.23]))
        yield dict(i=i,site=[h,L,F,g,pitch],d=d,opts=opt,o=asdict(o),edge=rng.choice([1.2,1.45,1.7]),fit=rng.choice([0,8,8]))

def test(s,seed,calls,fresh):
    h,L,F,g,pitch=s['site'];c,geo=setup(h,L,F,g,pitch,'locked',clock=4000/pitch,opts=s['opts'])
    teeth=2*F-1+2*c['fit_guard']
    if teeth>516 or (teeth-1)*pitch>6500+1e-8:raise ValueError('Exceeds the archived weight source envelope.')
    with np.errstate(over='raise',invalid='raise'):r=measure(c,geo,OPA(**s['o']),None,s['d'],s['edge'],seed,calls,fit=s['fit'],fresh=fresh)
    a,b=r['layers'];e=max(t['with_1V_gates_fj'] for t in (a,b));g=min(t['min_local_gain_db'] for t in (a,b))
    score=e+180*max(0,a['whole_record_rms']-.10)+130*max(0,b['whole_record_rms']-.15)+5*max(0,-.1-g)+.02*max(0,r['occupied_optical_mm2']-100)
    return r,score

def main():
    p=argparse.ArgumentParser();p.add_argument('--h',type=int,required=True);p.add_argument('--d',type=int,required=True)
    p.add_argument('--pitch',type=float,default=25.);p.add_argument('--name',default='training');p.add_argument('--seeds',nargs='+',type=int,default=[500603]);p.add_argument('--limit',type=int,default=160)
    p.add_argument('--calls',default=8,type=int);p.add_argument('--freeze',action='store_true');p.add_argument('--fresh',action='store_true');p.add_argument('--only-fresh',action='store_true')
    a=p.parse_args();stem=f'spatial-{a.h}x{a.d}'+(f'-{a.pitch:g}GHz' if a.pitch!=25. else '');out=HERE/(stem+'-'+a.name+'.jsonl')
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    if a.freeze:
        setfile=HERE/(stem+'-fixed.json')
        if not setfile.exists():
            train=[r for r in map(json.loads,(HERE/(stem+'-training.jsonl')).open()) if 'score' in r]
            pick=min(train,key=lambda x:x['score']);setfile.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),setting=pick['setting']),indent=1)+'\n')
        cases=[json.loads(setfile.read_text())['setting']]
    else:cases=list(candidates(a.h,a.d,a.pitch))
    for seed,s,mode in product(a.seeds,cases,['fresh'] if a.only_fresh else (['resident','fresh'] if a.fresh else ['resident'])):
        if s['i']>=a.limit or time.time()>=end:break
        key=(seed,s['i'],mode)
        if key in done:continue
        row=dict(id=key,setting=s)
        try:
            r,score=test(s,seed,a.calls if mode=='resident' else min(16,a.calls),mode=='fresh');row.update(result=r,score=score);json.dumps(row,allow_nan=False)
        except (ValueError,ArithmeticError) as ex:row['failure']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
