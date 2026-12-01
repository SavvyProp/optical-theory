"""Retune the physical 48-tooth two-stage port, then test the same settings on independent matrices."""
from datetime import datetime
import json
import time
from physical_port import HERE,evaluate

end=datetime.fromisoformat(json.loads((HERE.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
log=HERE/'physical-port-tuning.jsonl'
select='two-tone-check-001.json'
jobs=[(False,2,.4,2),(False,6,.36,5),(False,4,.42,8),(False,8,.35,16),
      (False,14,.32,20),(True,8,.55,10),(False,4,.55,6),(True,4,.67,6)]
best={};seen=set()
while time.time()<end-25:
    if jobs:
        extra,pad,db,roll=jobs.pop(0);fn=select
    elif best:
        options=sorted(best,key=best.get)
        candidates=[(p,s) for s in ('two-tone-check-006.json','two-tone-001.json') for p in options[:3] if (p,s) not in seen]
        if not candidates:break
        settings,fn=candidates[0]
        extra,pad,db,roll=settings;seen.add((settings,fn))
    else:break
    row=evaluate(fn,extra,pad,12,db,roll)
    if fn==select:
        best[(extra,pad,db,roll)]=row['full_field_rms']+max(0.,-min(row['min_local_projected_gain_db']))/3
    row['finished_unix']=time.time()
    with log.open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
