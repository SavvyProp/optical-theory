"""Test the 2-tone simultaneous readout with charged cold-fill electrode and long-sequence refill."""
from argparse import Namespace
from datetime import datetime
from pathlib import Path
import time
import json
import random
from simultaneous import HERE,run

def initial(n,k,t,u,g,brightness,loss=.3):
    return dict(width=n,branches=k,period=t,coupler=u,gain=g,brightness=brightness,tone_loss=loss,
                weight_loss=.3,switch_fill=True,store=True,angle=.7,seed=101,margins=[.14,.21],
                calls=32,fresh=False,inputs=None,slope=4.)
def burden(v):
    return (max(0,v['rms']/.1-1)+max(0,-v['gain_db'])/1.5, max(v['core_fj_mac']))
p=HERE.parents[1]/'campaign.json'; end=datetime.fromisoformat(json.loads(p.read_text())['deadline_utc']).timestamp()
agenda=[initial(48,2,900,0,25,140000),initial(48,1,1950,.7,28,140000),initial(48,2,900,.7,25,140000),
        initial(40,1,1700,.65,27,140000),initial(48,1,1950,.7,29,200000),initial(52,2,950,0,26,140000),
        initial(40,2,850,.75,25,140000),initial(32,1,1300,.7,26,140000)]
hist=[];rng=random.Random(713);count=0;seen=set()
while time.time()<end-60:
    if agenda:
        s=agenda.pop(0)
    elif hist:
        prefer=[r for r in hist if r['area_mm2']<50] if count%3 else hist
        pool=sorted(prefer or hist,key=burden)[:3];best=rng.choice(pool)
        s={k:v for k,v in best['params'].items() if k!='out'}
        if count%4==0:
            s.update(seed=rng.choice([159,211,117]),inputs=rng.choice(['one_hot','complex_iq','cancel_one_output',None]),calls=32)
        elif count%6==1:
            s.update(seed=911,fresh=True,calls=3)
        else:
            s['fresh']=False;s['calls']=48;s['inputs']=None
            key=rng.choice(['tone_loss','angle','brightness','gain','margins','coupler'])
            values={'tone_loss':[.1,.3,.8],'angle':[.5,.62,.78,.88],'brightness':[120000,180000,220000],
                    'gain':[25,26,27,28,29],'coupler':[0,.60,.78,.85],'margins':[[.11,.16],[.18,.25],[.24,.34]]}
            s[key]=rng.choice(values[key])
    else:break
    sig=json.dumps(s,sort_keys=True)
    if sig in seen:continue
    seen.add(sig);count+=1
    fn=HERE/f'two-tone-{count:03}.json'
    try:
        v=run(Namespace(**s,out=fn))
        fn.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
        record={k:v[k] for k in ['params','area_mm2','rms','gain_db','core_fj_mac','basis_error']}
        record['file']=fn.name;record['completed_utc']=datetime.now().astimezone().isoformat()
        hist.append(record)
    except Exception as exc: record=dict(settings=s,error=repr(exc))
    with (HERE/'two-tone-trials.jsonl').open('a') as f:print(json.dumps(record),file=f)
