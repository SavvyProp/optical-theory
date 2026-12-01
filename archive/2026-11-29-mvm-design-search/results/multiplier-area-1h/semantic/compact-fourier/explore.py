"""Sequential adaptive compact-layout trials followed by independent and fresh-W challenges."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
import traceback

import numpy as np
from probe import HERE, run


def at(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='seconds')


def setup(n,k,g,brightness,u,eta=.70):
    depth=n//k
    min_frame=(depth+1)*(40+(depth-1)*40/n+12)
    frame=math.ceil(1.055*min_frame/25)*25
    return dict(width=n,branches=k,period=frame,gain=g,brightness=brightness,
                eta=eta,slope=4.,seed=101,weight_loss=.3,tone_loss=.8,coupler=u,
                margins=[.14,.22],calls=17,streams=3,profile='dense',inputs='signed_real',fresh=False)


START=[
    setup(32,2,26,180000,0), setup(32,2,26,180000,.65),
    setup(48,3,26,180000,0), setup(48,3,26,180000,.72),
    setup(64,4,26,180000,.72), setup(64,2,29.5,200000,0),
    setup(48,2,28.5,180000,0), setup(32,1,29.5,200000,.65),
    setup(24,2,25,130000,0),setup(48,4,26,150000,.72),
]
def score(r):
    # The first entry distinguishes constraint-meeting rows, before choosing among them.
    failed=(max(r['rms']/.10-1,0) + max(-r['gain_db'],0)/.45 + max(r['area']/100-1,0))
    return failed, (r['energy']*r['area'])**.5


def main():
    cfg=json.loads((HERE.parents[1]/'campaign.json').read_text())
    start=datetime.fromisoformat(cfg['started_utc']).timestamp()
    end=datetime.fromisoformat(cfg['deadline_utc']).timestamp()
    randomizer=random.Random(20261127)
    path=HERE/'exploration.jsonl'
    history=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done={json.dumps(r['params'],sort_keys=True) for r in history}
    generation=0
    while time.time()<end-25:
        t=time.time()
        if len(history)<len(START):
            p=dict(START[len(history)])
            reason='initial coverage of widths/branches, direct versus reused pumps'
        else:
            good=[r for r in history if 'rms' in r]
            if not good: raise RuntimeError('No valid physical trial in initial coverage')
            generation+=1
            if generation % 5 == 1 or t>end-550:
                selected=randomizer.choice(sorted(good,key=score)[:max(2,len(good)//4)])
                p=dict(selected['params'])
                if t>end-500 or generation%3==0:
                    p.update(seed=randomizer.choice([159,211,163,922]),calls=31,inputs='complex_iq')
                    reason='new dense pair and complex input validation'
                elif generation%3==1:
                    p.update(seed=159,fresh=True,calls=2,streams=3)
                    reason='change arbitrary matrix at each vector, paying full pump reload'
                else:
                    p.update(seed=159,calls=23,slope=1.)
                    reason='test archived conversion efficiency on an independent matrix'
            else:
                candidates=[r for r in good if r['params']['slope']==4 and not r['params']['fresh']]
                target=[r for r in candidates if r['area']<50] if generation%3==0 else candidates
                parent=randomizer.choice(sorted(target or candidates,key=score)[:max(2,len(candidates)//4)])
                p=dict(parent['params'])
                key=randomizer.choice(['gain','brightness','margins','eta','coupler','tone_loss','weight_loss'])
                if key=='gain': p[key]=round(min(30,max(23,p[key]+randomizer.choice([-1,-.5,.5,1]))),2)
                elif key=='brightness': p[key]=randomizer.choice([100000,140000,180000,220000,280000])
                elif key=='margins':
                    deficit=max(0,-parent['gain_db'])
                    p[key]=[round(min(.6,max(.02,v+min(.22,deficit+.015) if deficit else v-.04)),3) for v in p[key]]
                elif key=='eta': p[key]=randomizer.choice([.55,.65,.756,.85,.92])
                elif key=='coupler': p[key]=randomizer.choice([0,.5,.65,.78,.87])
                elif key=='tone_loss': p[key]=randomizer.choice([.3,.8,1.2])
                else: p[key]=randomizer.choice([.1,.3,.65,.8])
                reason='mutate '+key+' on nondominated or near-feasible parent '+str(parent['trial'])
        signature=json.dumps(p,sort_keys=True)
        if signature in done: continue
        done.add(signature)
        trial=len(history)+1
        record=dict(trial=trial,params=p,reason=reason,started=at(time.time()))
        try:
            v=run(argparse.Namespace(**p))
            filename=f'trial-{trial:04d}.json'
            (HERE/filename).write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
            record.update(file=filename,area=v['area_mm2'],rms=v['pair_rms'],
                          gain_db=v['worst_gain_db'],energy=max(v['core_fj_mac']),
                          basis_max=v['basis_max_error'])
        except Exception as exc:
            record.update(error=repr(exc),traceback=traceback.format_exc())
        record['finished']=at(time.time())
        with path.open('a') as stream: print(json.dumps(record,allow_nan=False),file=stream,flush=True)
        history.append(record)

if __name__=='__main__':
    main()
