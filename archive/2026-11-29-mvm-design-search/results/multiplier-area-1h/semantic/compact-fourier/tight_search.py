"""Search 64-tooth dense MVMs by packing the discarded SFG sidebands over each other."""
from argparse import Namespace
from datetime import datetime
import json, time, random
from simultaneous import HERE, run
end=datetime.fromisoformat(json.loads((HERE.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
rows=[]; seen=set();rng=random.Random(8527)
base=dict(width=64,branches=2,period=1200.,coupler=.72,gain=26.5,brightness=180000,tone_loss=.3,
          weight_loss=.3,switch_fill=True,store=True,angle=.7,seed=101,margins=[.14,.21],calls=24,
          fresh=False,inputs=None,slope=4.,tight=True)
configs=[{},dict(coupler=0),dict(gain=27.5),dict(gain=26),dict(branches=1,period=2500.,coupler=.65,gain=29.,brightness=200000),
         dict(branches=1,period=2500.,coupler=0,gain=29),dict(gain=27,margins=[.18,.26],tone_loss=.1,weight_loss=.1)]
idx=0
log=HERE/'tight-trials.jsonl'
if log.exists():
    for line in log.read_text().splitlines():
        previous=json.loads(line)
        if 'rms' in previous:
            rows.append(previous)
        seen.add(json.dumps({k:v for k,v in previous['params'].items() if k!='out'},sort_keys=True))
        idx+=1
while time.time()<end-55:
    if configs:c=base|configs.pop(0)
    else:
        group=[r for r in rows if r['area_mm2']<50] if idx%5==0 else rows
        best=min(group or rows,key=lambda r:(max(0,r['rms']-.1)+max(0,-r['gain_db'])/9,max(r['core_fj_mac'])))
        c={k:v for k,v in best['params'].items() if k!='out'}
        if idx%4==0:
            c.update(seed=rng.choice([159,36117]),calls=32,inputs=rng.choice(['one_hot','complex_iq','cancel_one_output',None]),fresh=False)
        elif idx%5==1:
            c.update(seed=9149,calls=3,inputs=None,fresh=True)
        else:
            c.update(seed=101,fresh=False,inputs=None)
            k=rng.choice(['angle','gain','tone_loss','weight_loss','margins','brightness','coupler'])
            c[k]=rng.choice({'angle':[.58,.68,.81],'gain':[25.5,26.5,27.,28.,29.],
                       'tone_loss':[.1,.3,.8],'weight_loss':[.1,.4,.8], 'margins':[[.08,.13],[.16,.20],[.21,.30]],
                       'brightness':[140000,180000,220000,260000],'coupler':[0,.6,.72,.84]}[k])
    sig=json.dumps(c,sort_keys=True)
    if sig in seen:continue
    seen.add(sig);idx+=1;f=HERE/f'tight-{idx:03}.json'
    try:
        v=run(Namespace(**c,out=f)); f.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
        row={k:v[k] for k in ['params','area_mm2','rms','gain_db','core_fj_mac','basis_error']};row['file']=f.name
        rows.append(row)
    except Exception as exc:
        row=dict(error=repr(exc),params=c)
    row['finished_unix']=time.time()
    with log.open('a') as stream:print(json.dumps(row),file=stream)
