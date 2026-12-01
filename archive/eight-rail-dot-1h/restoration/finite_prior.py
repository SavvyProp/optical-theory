"""Adapt the restoration proposal distribution to the measured 9-mm DFG pulse budget.

This remains a fast proposal operator. Every full-system result must run the
nonlinear, gated DFG solver and both loaded PSAs directly.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,FIRST_COMPLETED,wait
import csv
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import time
import numpy as np

from cascade import Candidate,evaluate

HERE=Path(__file__).resolve().parent


def reference():
    pilots=['001-front6-43','002-front10-41','003-front12-40']
    refs={}
    for name in pilots:
        r=json.loads((HERE.parent/'qualification'/(name+'.json')).read_text())
        p=r['settings']
        observed=np.mean([s['matrix_fj'] for s in r['stages']])
        refs[name]=float(observed*10**((p['gain']+p['front']-p['mask_db']-40)/10))
    return refs


def metric(job):
    c,seed,calls,stress,ref=job
    r=evaluate(c,seed,calls,stress)
    # The anchor already contains nominal optical gate preconditioning and
    # finite FIR, chip routes, and row-specific phase-matching calibration.
    # Account for proposed extra output-side compensation relative to pad=16.
    matrix=ref*r['matrix_field_scale_vs_40db']**2*r['mean_preemphasis_power']/1.019
    amps=r['mean_amplifier_fj_mac'];fj=matrix+amps+.13706
    return dict(sum_fj_mac=fj,matrix_fj_mac=matrix,amps_fj_mac=amps,
                rms1=r['rms_1'],rms2=r['rms_2'],gain=r['min_local_gain_db'],
                peak=r['amplifier_peak_w'])


def score(m):
    return (m['sum_fj_mac']+56*max(0.,m['rms1']-.138)+70*max(0.,m['rms2']-.20)+
            6*max(0.,-.02-m['gain'])+1.5*max(0.,m['peak']-10.))


def initial():
    for length in [.72,.85,1.,1.2,1.5]:
        for gain,out,olen in [(8.,42.,4.),(9.,42.,5.),(10.,41.,5.),(11.,40.5,5.),(12.,40.,5.)]:
            for cold in [1.,1.13]:
                yield Candidate(input_gain_db=gain,loss_db=out,input_length_mm=length,output_length_mm=olen,
                        output_nominal_extra_db=.65,mask_boost_db=.65,preemphasis=True,terminal_pad=16.,
                        input_feed_scale=1.15,input_cold_scale=cold,guard_ps=2.)


def mutate(c,rng):
    intervals={'input_gain_db':(0.,17.,1.35),'loss_db':(33.,46.,1.15),
               'input_length_mm':(.45,2.3,.15),'output_length_mm':(2.8,11.,.8),
               'input_extra_db':(-.6,2.4,.35),'output_nominal_extra_db':(-.6,2.,.28),
               'mask_boost_db':(.1,2.3,.23),'guard_ps':(1.1,4.,.45),
               'input_feed_scale':(.5,1.8,.155),'output_feed_loading':(.7,2.1,.16),
               'input_cold_scale':(.92,1.33,.055),'output_cold_scale':(.96,1.09,.023),
               'input_coupler':(.40,.83,.064),'output_coupler':(.40,.85,.055),
               'output_length_ratio':(1.01,1.23,.025),'input_length_ratio':(1.01,1.28,.04),
               'terminal_pad':(7.,25.,2.5)}
    for name in rng.sample(list(intervals),rng.randint(2,6)):
        lo,hi,dev=intervals[name]
        c=replace(c,**{name:round(float(np.clip(getattr(c,name)+rng.gauss(0.,dev),lo,hi)),4)})
    if rng.random()<.20:c=replace(c,input_pump_group=rng.choice([1,1,1,2,4]),output_pump_group=rng.choice([1,1,2,4]))
    return c


def main():
    a=argparse.ArgumentParser();a.add_argument('--deadline-epoch',type=float,required=True)
    a.add_argument('--workers',type=int,default=2);args=a.parse_args()
    ref=reference()
    (HERE/'finite-reference.json').write_text(json.dumps(ref,indent=2)+'\n')
    mean=float(np.median(list(ref.values())))
    rng=random.Random(459817); base=list(initial());elite=[];strict=[];cool=[]; ids=set()
    fields=['trial','seed','calls','stress','elapsed','sum_fj_mac','matrix_fj_mac','amps_fj_mac','rms1','rms2','gain','peak','score','settings','error']
    start=time.time();q={};idx=0;done=0
    with (HERE/'finite-prior.csv').open('w') as f,ProcessPoolExecutor(args.workers) as p:
        writer=csv.DictWriter(f,fields);writer.writeheader()
        while time.time()<args.deadline_epoch or q:
            while len(q)<args.workers and time.time()<args.deadline_epoch:
                if base:c=base.pop(0)
                elif not elite or rng.random()<.12:c=mutate(rng.choice(list(initial())),rng)
                else:
                    family=rng.choice([elite,strict or elite,cool or elite])
                    c=mutate(rng.choice(family[:min(16,len(family))])[1],rng)
                if json.dumps(asdict(c),sort_keys=True) in ids:continue
                ids.add(json.dumps(asdict(c),sort_keys=True))
                c=replace(c,matrix_noise_factor=1+.2186*10**((40-c.loss_db-c.input_gain_db+c.mask_boost_db)/10))
                seed=rng.choice([619873,279173,747801,389721,928189]);calls=7
                task=p.submit(metric,(c,seed,calls,'dense',mean))
                q[task]=(idx,c,seed,calls);idx+=1
            if not q:break
            done_set,_=wait(q,timeout=1,return_when=FIRST_COMPLETED)
            for ff in done_set:
                i,c,seed,calls=q.pop(ff)
                try:m=ff.result();cost=score(m);error=''
                except (ValueError,ArithmeticError,FloatingPointError) as e:m={};cost=1e6;error=str(e)
                row=dict(trial=i,seed=seed,calls=calls,stress='dense',elapsed=round(time.time()-start,1),
                         **m,score=cost,settings=json.dumps(asdict(c),separators=(',',':')),error=error)
                writer.writerow(row);f.flush();done+=1
                if not error:
                    for fam,merit in [(elite,cost),(strict,cost+80*max(0.,m['rms2']-.168)),(cool,cost+2.8*max(0.,m['peak']-5.))]:
                        fam.append((merit,c));fam.sort(key=lambda item:item[0]);del fam[36:]
                if done%10==0 or not q:
                    (HERE/'finite-prior-status.json').write_text(json.dumps(dict(trials=done,
                      start_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),
                      deadline_epoch=args.deadline_epoch,sampled_utc=datetime.now(timezone.utc).isoformat(),
                      best=elite[0][0] if elite else None),indent=2)+'\n')

if __name__=='__main__':main()
