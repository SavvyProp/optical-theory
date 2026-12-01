"""Deadline-driven adaptive restoration search, with persistent sampled optical metrics."""
import argparse
import csv
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import random
import time

from cascade import Candidate, evaluate

HERE=Path(__file__).resolve().parent
REF_WEIGHT=5.03736
FIELDS=("index","source","elapsed_s","seed","calls","challenge","matrix_noise_factor",
        "rms_1","rms_2","min_local_gain_db","peak_w","restorer_fj_mac","matrix_est_fj_mac","sum_est_fj_mac",
        "constrained_score","settings","error")
OPTS=dict(loss_db=(31.,33.,35.,37.,38.5,40.,41.5,43.,45.,46.),
          output_length_mm=(2.8,3.3,3.8,4.3,4.8,5.4,6.2,7.2,8.4,10.,12.,15.),
          output_nominal_extra_db=(-.45,0.,.25,.55,.85,1.2,1.8,2.5),
          mask_boost_db=(-.5,0.,.25,.5,.75,1.,1.25,1.5,2.,2.5),
          terminal_pad=(4.,8.,12.,16.,24.),
          output_coupler=(.40,.48,.56629,.64,.70,.76,.80,.85,.90),
          output_feed_loading=(.8,1.,1.26,1.5,1.9,2.4,3.0),
          input_gain_db=(0.,3.,6.,9.,12.,15.),
          input_extra_db=(-.4,0.,.3,.65,1.,1.5,2.),
          input_length_mm=(.55,.7,.9,1.1,1.35,1.65,2.,2.5,3.2),
          input_coupler=(.4,.48,.56629,.64,.70,.76,.82),
          input_feed_scale=(.75,1.,1.25,1.50,2.))
RANGES={k:(min(v),max(v)) for k,v in OPTS.items()}


def assess(candidate,seed,calls,challenge):
    try:
        r=evaluate(candidate,seed,calls,challenge)
        wp=REF_WEIGHT*r['matrix_field_scale_vs_40db']**2*r['mean_preemphasis_power']
        s=wp+r['mean_amplifier_fj_mac']
        # Scores are proposals; no physical hard rejection at slightly negative gain.
        soft=60*max(0.,r['rms_1']-.15)+45*max(0.,r['rms_2']-.225)+3*max(0.,-.09-r['min_local_gain_db'])
        soft+=1.2*max(0.,r['amplifier_peak_w']-10.)
        return dict(rms_1=r['rms_1'],rms_2=r['rms_2'],min_local_gain_db=r['min_local_gain_db'],
                    peak_w=r['amplifier_peak_w'],restorer_fj_mac=r['mean_amplifier_fj_mac'],
                    matrix_est_fj_mac=wp,sum_est_fj_mac=s,constrained_score=s+soft,error="")
    except (ArithmeticError,ValueError,FloatingPointError) as e:
        return dict(error=str(e),constrained_score=1e9)


def initial():
    # Independent controls include absolute transfer, average bright pre-amplifiers and extra-selected idlers.
    for l in (35.,37.,40.,43.,46.):
        for pre in (False, True):
            for inten in (0.,6.,9.,12.):
                yield "control", Candidate(loss_db=l,input_gain_db=inten,preemphasis=pre,mask_boost_db=.5)
    for length in (3.,4.,5.,7.,10.,15.):
        for c in (.45,.65,.8):
            yield "length-return", Candidate(output_length_mm=length,output_coupler=c,preemphasis=True,mask_boost_db=.5)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=float,default=3600.)
    parser.add_argument('--deadline-epoch',type=float)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--prefix',default='adaptive')
    parser.add_argument('--seed',type=int,default=65127)
    args=parser.parse_args()
    path=HERE/(args.prefix+'.csv')
    status=HERE/(args.prefix+'-status.json')
    clock=time.time()
    deadline=args.deadline_epoch or clock+args.seconds
    rng=random.Random(args.seed); batch=initial(); good=[]; balanced=[]; peaklimited=[]; focus_good=[]; idx=0; pending={}
    seen=set(); done=0
    with path.open('w',newline='') as file, ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer=csv.DictWriter(file,FIELDS);writer.writeheader(); file.flush()
        def submit():
            nonlocal idx
            try: source,cand=next(batch)
            except StopIteration:
                walk=rng.random()
                if good and walk<.65:
                    family=rng.choice([good,balanced or good,peaklimited or good,focus_good or good])
                    parent=rng.choice(family[:max(4, min(24,len(family)))])[1]
                    cand=Candidate(**parent); source='mutate'
                    scale=rng.uniform(.45,1.4)
                    for k in rng.sample(list(OPTS),rng.randint(2,5)):
                        vals=OPTS[k]; base=getattr(cand,k)
                        if rng.random()<.32:
                            value=rng.choice(vals)
                        else:
                            lo,hi=RANGES[k]
                            value=round(min(hi,max(lo,base+rng.gauss(0.,scale*(hi-lo)*.135))),3)
                        cand=replace(cand,**{k:value})
                elif good and walk<.75:
                    a,b=(rng.choice(good[:18])[1] for _ in range(2))
                    cand=Candidate(**{k:(a[k] if rng.random()<.5 else b[k]) for k in a});source='cross'
                else:
                    cand=Candidate(**{k:rng.choice(vals) for k,vals in OPTS.items()},
                                   preemphasis=rng.random()<.88)
                    source='explore'
                # Keep some controls at the actual ripple and noise corners.
                if rng.random()<.12:
                    cand=replace(cand,matrix_noise_factor=rng.choice([1.15,1.5,2.,3.]))
            uniqueness=json.dumps(asdict(cand),sort_keys=True)
            if uniqueness in seen:return
            seen.add(uniqueness)
            challenge='focus' if source not in ('control','length-return') and rng.random()<.12 else 'dense'
            seed=rng.choice([1002881,1874401,843273,498815,83177,519919])
            calls=5 if challenge=='dense' else 4
            future=pool.submit(assess,cand,seed,calls,challenge)
            pending[future]=(idx,source,cand,seed,calls,challenge);idx+=1
        def addfamily(arr,score,c):
            arr.append((score,asdict(c)));arr.sort(key=lambda p:p[0]);del arr[48:]
        while time.time()<deadline or pending:
            while time.time()<deadline and len(pending)<args.workers:
                submit()
            if not pending:break
            completed,_=wait(pending,return_when=FIRST_COMPLETED,timeout=2)
            for f in completed:
                j,source,c,seed,calls,challenge=pending.pop(f)
                res=f.result();done+=1
                row=dict(index=j,source=source,elapsed_s=round(time.time()-clock,2),seed=seed,calls=calls,challenge=challenge,
                        matrix_noise_factor=c.matrix_noise_factor,settings=json.dumps(asdict(c),separators=(',',':')),**res)
                writer.writerow(row);file.flush()
                if not res['error']:
                    if challenge=='focus':
                        addfamily(focus_good,res['constrained_score'],c)
                    else:
                        addfamily(good,res['constrained_score'],c)
                        addfamily(balanced,res['sum_est_fj_mac']+
                            170*max(0.,res['rms_2']-.18)+8*max(0.,-.04-res['min_local_gain_db']),c)
                        addfamily(peaklimited,res['constrained_score']+3*max(0.,res['peak_w']-6.),c)
                if done%10==0 or done<4 or time.time()>deadline:
                    tmp=status.with_suffix('.tmp')
                    tmp.write_text(json.dumps(dict(start_utc=datetime.fromtimestamp(clock,timezone.utc).isoformat(),
                        deadline_utc=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),
                        sampled_at_utc=datetime.now(timezone.utc).isoformat(),trials=done,seconds=time.time()-clock,
                        best_dense=(good[0] if good else None),status='finished' if time.time()>deadline and not pending else 'running'),
                        indent=2)+'\n');os.replace(tmp,status)


if __name__=='__main__':
    main()
