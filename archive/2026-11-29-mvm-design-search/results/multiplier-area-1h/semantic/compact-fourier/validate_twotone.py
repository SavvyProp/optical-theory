"""Freeze candidate settings, change matrices/inputs, and log every completed holdout."""
from argparse import Namespace
from collections import defaultdict
from datetime import datetime
import json
import time
from simultaneous import HERE,run
from loaded_tradeoffs import nondominated
end=datetime.fromisoformat(json.loads((HERE.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
seen=set();idx=0;log=HERE/'two-tone-holdouts.jsonl'
profiles=[(36117,None,False,32),(36117,'complex_iq',False,32),(36117,None,True,3),
          (36117,'one_hot',False,32),(36117,'cancel_one_output',False,32),
          (25113,None,False,32),(25113,None,True,3)]


def holdout_candidates(paths):
    groups=defaultdict(list)
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if 'rms' not in row or row['area_mm2']>=100:
                continue
            p=row['params']
            if p['fresh'] or p['inputs'] is not None:
                continue
            key=(p['width'],p['coupler']>0,p['store'],p['calls'],p['slope'])
            groups[key].append(row)
    shortlist=[]
    for group in groups.values():
        def objectives(r):
            return (max(r['core_fj_mac']), r['area_mm2'], r['rms'],
                    max(0.,-r['gain_db']),r['params']['period'])
        shortlist.extend(sorted(nondominated(group,objectives),key=objectives))
    return shortlist


if log.exists():
    for line in log.read_text().splitlines():
        entry=json.loads(line)
        if 'params' in entry:
            p=entry['params']
            seen.add((entry['parent'],(p['seed'],p['inputs'],p['fresh'],p['calls'])))
    idx=max((int(f.stem.split('-')[-1]) for f in HERE.glob('two-tone-check-*.json')),default=0)
while time.time()<end-45:
    shortlist=holdout_candidates([HERE/'two-tone-trials.jsonl', HERE/'tight-trials.jsonl'])
    jobs=[(r,t) for t in profiles for r in shortlist if (r['file'],t) not in seen]
    if not jobs:
        time.sleep(5);continue
    r,t=jobs[0];seen.add((r['file'],t));idx+=1;seed,probe,fresh,calls=t
    p=dict(r['params']);fn=HERE/f'two-tone-check-{idx:03}.json'
    p.update(seed=seed,inputs=probe,fresh=fresh,calls=calls,out=fn)
    try:
        v=run(Namespace(**p));fn.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
        record=dict(parent=r['file'],file=fn.name,**{k:v[k] for k in ['params','rms','core_fj_mac','gain_db','area_mm2']})
    except Exception as e:record=dict(parent=r['file'],error=repr(e))
    record['finished_unix']=time.time()
    with log.open('a') as fp:print(json.dumps(record,allow_nan=False),file=fp)
