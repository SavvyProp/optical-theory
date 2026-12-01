"""Rate-limited by actual finite-wave calculations, with semantic candidate input."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from bus import Config,HERE
from finite import Window,simulate_finite
from spontaneous import evaluate as spontaneous


def curated():
    base=Config(groups=4,calls=3,nodes=40)
    w=Window(calibration_iterations=2)
    for gin,gout in ((0,40),(6,38),(8,40),(10,40),(12,40),(6,43),(9,43),(12,43)):
        for rows in (1,2):
            yield dict(length=10,gain=gin+gout,gin=gin,rows=rows,source="baseline",cal=2)
    for l in (6,8,11,13):
        for rows in (1,2,4):
            yield dict(length=l,gain=51.,gin=10.,rows=rows,source="period-matched grating",cal=2)
    for er,gin,gout in ((0,6,42),(0,10,40),(0,9,43),(0,12,43)):
        for ext in (-.05, 0., .15,.30):
            yield dict(length=10,gain=gin+gout,gin=gin,rows=1,source="pump temporal registration",cal=2,ext=ext)
    for gain in (44.,48.,50.,52.,54.):
        for width,start in ((1.5,.72),(1.75,.89),(1.95,1.0),(2.07,1.025),(2.15,1.07),(2.30,1.15)):
            yield dict(length=9.,gain=gain,gin=10.,rows=1,source="shorter FIR aperture",cal=2,win=width,start=start)


def observe(spec,derandom=0):
    gin=spec["gin"]
    c=Config(length_mm=spec['length'],rows=spec['rows'],depth=spec.get('depth',8),
             brightness=500000*10**(gin/10),gain_db=spec['gain'],seed=spec.get('seed',1002881),
             input_excess_db=spec.get('input_db',0),output_excess_db=spec.get('output_db',0),
             material=spec.get('material',"reference_low_loss_fig2_gvd"),
             mid_loss_db=spec.get('mid_db',.15),jitter_rad=spec.get('jitter',0.),calls=spec.get('calls',3),nodes=spec.get('nodes',40),
             groups=spec.get('groups',4),challenge=spec.get("challenge","dense"))
    w=Window(average_words=spec.get('win',2.25),release_start_words=spec.get('start',1.10),
             pump_extension_words=spec.get('ext',0),data_edge_samples=spec.get('edge',0),
             middle_band_ghz=spec.get('mid_filter'),calibration_iterations=spec['cal'],
             residual_qpm_rad_per_mm=spec.get('drift',0.),preserve_idler_gvd=spec.get('static_only',False))
    source=spec["source"]
    if source=="spontaneous":
        result=spontaneous(c,w,halo=spec.get("halo",2))
    else:
        result=simulate_finite(c,w)
    result['spec']=spec
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--until',required=True)
    args=ap.parse_args()
    deadline=datetime.fromisoformat(args.until).timestamp()
    path=HERE/"finite-trials.jsonl"
    records=[json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []
    seen={json.dumps(row['spec'],sort_keys=True) for row in records}
    planned=list(curated())
    count=len(records)
    while time.time()<deadline:
        # JSONL lines are explicit semantic proposals; never execute code from them.
        extra=HERE/"finite-proposals.jsonl"
        proposals=[json.loads(t) for t in extra.read_text().splitlines() if t.strip()] if extra.exists() else []
        offered=next((s for s in proposals+planned if json.dumps(s,sort_keys=True) not in seen),None)
        if offered is None:
            rng=random.Random(661204+count)
            good=sorted([r for r in records if "relative_finite_word_field_rms" in r and r['relative_finite_word_field_rms']<.10
                         and r['spec']['source']!='evidence holdout'],key=lambda r: r['supplied_weight_fj_mac']+
                        18*max(0.,r['spec']['gain']-r['spec']['gin']-43)+10*max(0.,r['spec']['gin']-11))
            best=good[:min(35,len(good))]
            offered=dict(rng.choice(best)['spec'] if best else rng.choice(planned))
            if count%7 in (0,1):
                offered.update(seed=rng.randrange(1,2**29),source="evidence holdout",
                               challenge=rng.choice(["dense","cancel","focus","aligned"]),groups=rng.choice([3,5,7]))
            elif count%7==2:
                offered.update(source='spontaneous',seed=rng.randrange(2**22),groups=3,cal=1)
            else:
                offered.update(source="adaptive finite pulse",seed=1002881)
                changes=dict(length=(6,7,8,9,10,11,12,14), depth=(2,4,8), rows=(1,2,4),gin=(6,8,10,12,14),
                             gain=(45,47,49,50,51,52,53,54,55), mid_db=(.1,.15,.3,.5), input_db=(0,.4,.8),
                             output_db=(0,.4,.8,1.),cal=(1,2,3),ext=(0,.06,.16),
                             win=(1.75,1.9,2.0,2.1,2.2,2.3),start=(.92,1.,1.07,1.12,1.18),
                             mid_filter=(None,315.,750.,1500.),edge=(0,8,16))
                for k in rng.sample(list(changes),rng.randrange(2,6)):
                    offered[k]=rng.choice(changes[k])
                if count%11==0:offered["material"]="reference_moderate_loss_fig2_gvd"
            if json.dumps(offered,sort_keys=True) in seen:
                offered.update(seed=rng.randrange(2**25))
        tic=datetime.now(timezone.utc).isoformat()
        try:
            with np.errstate(over="raise",invalid="raise",divide="raise"):
                x=observe(offered)
                json.dumps(x,allow_nan=False)
        except (ArithmeticError,ValueError,OverflowError) as exc:
            x=dict(spec=offered,rejected=str(exc))
        x.update(id=count,start_utc=tic,end_utc=datetime.now(timezone.utc).isoformat())
        with path.open('a') as stream:stream.write(json.dumps(x,allow_nan=False)+'\n')
        count+=1; seen.add(json.dumps(offered,sort_keys=True));records.append(x)
        if count%20==1:print(count,offered,x.get('relative_finite_word_field_rms'),x.get('supplied_weight_fj_mac'),flush=True)


if __name__=="__main__":main()
