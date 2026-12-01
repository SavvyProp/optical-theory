"""A synchronized exchange switch per data/idler loop and one shared idler-output shutter per branch."""
from argparse import Namespace
from datetime import datetime
import json
import time
from physical_port import evaluate
from simultaneous import HERE,run

end=datetime.fromisoformat(json.loads((HERE.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
log=HERE/'shared-ring.jsonl'
base=json.loads((HERE/'two-tone-001.json').read_text())['params']
for seed,loss,brightness,gain,period in [(36117,.3,140000,25,900),(25113,.3,140000,25,900),(101,.3,140000,25,900),
                                         (36117,.3,200000,24,900),(25113,.3,200000,24,900),
                                         (36117,.3,140000,24,855),(25113,.3,140000,24,855)]:
    if time.time()>=end-30:break
    data=dict(base,shared_ring_switch=True,seed=seed,calls=16,period=period,tone_loss=loss,brightness=brightness,gain=gain)
    fn=f'ring-{seed}-{brightness}-{gain}-{period}.json';data['out']=str(HERE/fn)
    try:
        row=run(Namespace(**data))
        (HERE/fn).write_text(json.dumps(row,indent=1,allow_nan=False)+'\n')
        for extra,bias,pad,roll in [(False,.4,4,6),(True,.55,6,10),(True,.55,12,16),(False,.3,12,16)]:
            if time.time()>=end-15:break
            result=evaluate(fn,extra,pad,12,bias,roll)
            result['finished_unix']=time.time()
            with log.open('a') as f:print(json.dumps(result,allow_nan=False),file=f)
    except ValueError as exc:
        with log.open('a') as f:print(json.dumps(dict(source=fn,error=str(exc))),file=f)
