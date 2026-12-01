"""Adapt amplifier, pump, and packet settings against two fully propagated MVM stages."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict, replace

import numpy as np

from system import HERE, System, evaluate, save

OUT = HERE / 'qualification'
BASE = json.loads((HERE/'versus/103-low-folded.json').read_text())['system']
FIRST = [
    dict(response_fit=False, input_cold=1.02, front=8., gain=40., mask_db=.62, input_amp_length=.82),
    dict(response_fit=False, input_cold=1.04, front=9.5, gain=40., mask_db=.68, input_amp_length=.84),
    dict(response_fit=False, input_cold=1.025, brightness=750000., front=8.68,gain=42.,mask_db=.65,
         input_amp_length=.86,output_amp_length=4.52, input_feed=1.15,output_feed=1.26),
    dict(response_fit=False, front=9.5,gain=40.,mask_db=.58,input_cold=1.025,
         input_amp_length=.84, gate_length=3.,amp_guard=1.0),
    dict(response_fit=False, input_cold=1.03, front=9.,gain=39.,mask_db=.60,input_amp_length=.82,
         gate_length=3., amp_guard=1.,persistent_matrix=True),
    dict(response_fit=False,front=10.3,gain=40.,input_cold=1.03,input_amp_length=.80,mask_db=.85,
         input_coupling=.50, input_feed=1.12),
    dict(response_fit=False, front=8.,gain=40.,input_cold=1.03,input_amp_length=1.0,mask_db=.52,
         output_extra_db=.50, gate_width=39.5, amp_guard=1., noise_factor=1.15),
]
RULES = {'front':(.38,6.5,11.5),'gain':(.5,37.5,43.),'mask_db':(.10,0.,1.2),
         'input_amp_length':(.07,.68,1.16),'input_feed':(.035,1.,1.23),
         'output_feed':(.03,1.15,1.42),'input_cold':(.022,.97,1.13),
         'output_extra_db':(.12,-.1,.90),'amp_guard':(.30,.5,3.5)}
def score(m):
    # Match the published Hankel RMS as the search aspiration, with a soft
    # gain guard. The objective keeps the actual measured errors for ranking.
    return (m['mean_total_fj']+80*max(0,m['one_stage_rms']-.15)
        +85*max(0,m['two_stage_rms']-.22)+9*max(0,-.085-m['worst_local_gain_db'])
        +.2*max(0,max(x['amp_peak_w'] for x in m['stages'])-10.))
def tune(count,workers):
    rng=np.random.default_rng(132848)
    records=[]
    for ix in range(count):
        label=f"tune-{ix+1:02}"
        dest=OUT/(label+'.json')
        if dest.exists():
            records.append(json.loads(dest.read_text()))
            continue
        if ix<len(FIRST):
            s=System(**(BASE | FIRST[ix] | dict(name=label)))
        else:
            top=sorted(records,key=score)[:4]
            parent=top[0 if ix%3 else int(rng.integers(len(top)))]
            s=System(**parent['settings'])
            changes={}
            for field in rng.choice(list(RULES),size=int(rng.integers(2,5)),replace=False):
                width,lo,hi=RULES[field]
                changes[field]=round(np.clip(getattr(s,field)+rng.normal()*width,lo,hi),3)
            gain=parent['worst_local_gain_db']
            if gain < -.09:
                changes['mask_db']=round(min(1.45,s.mask_db-.62*gain),3)
            elif gain>.15:
                changes['mask_db']=round(max(-.20,s.mask_db-.55*gain),3)
            s=replace(s,**changes,name=label)
        case= dict(system=asdict(s),seed=409631,calls=3,challenge='dense')
        save(HERE/'tuning'/f'{label}.json',case)
        hold=OUT/(label+'.handoff.npz')
        m=evaluate(s,case['seed'],case['calls'],case['challenge'],workers,
                   progress=lambda r:save(OUT/(label+'.partial.json'),r),checkpoint=hold)
        m['optimization_score']=score(m)
        save(dest,m);records.append(m)
        if hold.exists(): hold.unlink()
        print(label,*[round(m[k],4) for k in ('mean_total_fj','one_stage_rms','two_stage_rms','worst_local_gain_db')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=15);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();(HERE/'tuning').mkdir(exist_ok=True);tune(a.count,a.workers)
