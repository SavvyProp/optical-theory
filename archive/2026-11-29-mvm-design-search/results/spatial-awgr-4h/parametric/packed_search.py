"""Optimize output gain of arbitrary-real MVMs that carry independent I and Q on every native tooth."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from packed import HERE,Config,OPA,Chain,Shutter,Front,measure

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    path=HERE/'packed-trials.jsonl';i=0;pools={}
    if path.exists():
        for ln in path.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    anchor=next(a for a in map(json.loads,(HERE.parent/'modes/adaptive-validation.jsonl').open()) if a.get('name')=='real-quadrature-256-2x64p4-twin-bank')
    sources=HERE.parent/'modes/quadrature-guided.jsonl'
    while time.time()<end:
        rng=random.Random(3599177+i);n=[256,128,192,256,320,256][i%6]
        front_kind=['parallel','parallel','weave'][(i//6)%3];gain_kind=['separate','serial'][(i//18)%2]
        key=f'{n}-{front_kind}-{gain_kind}';pool=sorted(pools.get(key,[]),key=lambda z:z['score'])[:4]
        hold=bool(pool) and i//36%5==4
        if pool and (hold or rng.random()<.72):
            a=pool[0] if hold else rng.choice(pool)
            c=Config(**a['c']);f=Front(**a['f']);o=OPA(**a['o']);ch=Chain(**a['ch']) if a['ch'] else None;sh=Shutter(**a['sh']) if a['sh'] else None
        else:
            rows=[a for a in map(json.loads,sources.open()) if a.get('real_n')==n and a['front']['temporal_weave']==(front_kind=='weave') and 'stages' in a]
            rows.sort(key=lambda a:a['core_with_1V_gate_fj']+65*a['stages'][0]['full_rms']+40*a['stages'][1]['full_rms'])
            a=rng.choice(rows[:3]) if rows else anchor
            c=Config(**a['config']);f=Front(**a['front'])
            c=replace(c,teeth=n//(2*c.modes),samples_per_tooth=6,min_samples=96,slices=2,steps=3)
            f=replace(f,temporal_weave=front_kind=='weave',front_nslices=3,front_walk_ps=.15)
            if f.temporal_weave:c=replace(c,slot_ps=max(200.,c.slot_ps))
            o=OPA(length_mm=rng.choice([12.,16.,18.]),prefilter_kind='native',signal_gap_bins=8,pump_excess_db=.12,
                 reference_phase_rad=.035,return_gdd_ps2=.025)
            ch=Chain(group=2,length_ratio=1.1) if gain_kind=='serial' else None;sh=Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.5,length_mm=2.8)
        if not hold:
            c=replace(c,gain_db=np.clip(c.gain_db+rng.gauss(0,.55),19.,29.5),bright=np.clip(c.bright*np.exp(rng.gauss(0,.17)),24000,190000),
                     model_fit='scalar' if rng.random()<.68 else 'none',fit_rounds=1,fit_samples=8,fit_target_db=np.clip(c.fit_target_db+rng.gauss(0,.11),.05,.6))
            f=replace(f,front_signal_tap=rng.choice([1.,.8,.65,.5]),front_relative_slope=rng.choice([.8,1.,1.3]),
                      amplitude=np.clip(f.amplitude+rng.gauss(0,.09),.55,1.4))
            o=replace(o,length_mm=np.clip(o.length_mm+rng.gauss(0,1.1),8.,23.),pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.09),-.55,.95),
                      coupling=np.clip(o.coupling+rng.gauss(0,.05),.4,.9),guard_ps=np.clip(o.guard_ps+rng.gauss(0,.35),1.,5.),
                      fit_depletion=np.clip(o.fit_depletion+rng.gauss(0,.07),.6,1.6),slices=5,steps_per_slice=4)
            if rng.random()<.22:sh=None if sh else Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.5,length_mm=2.8)
        seed=733993+199*i;calls=96 if hold else 7
        row=dict(i=i,group=key,c=asdict(c),f=asdict(f),o=asdict(o),ch=asdict(ch) if ch else None,sh=asdict(sh) if sh else None,
                 seed=seed,calls=calls,phase='holdout' if hold else 'fit')
        try:
            with np.errstate(over='raise',invalid='raise'):r=measure(c,f,o,ch,sh,seed,calls)
            a,b=r['stages'];area=r['occupied_optical_mm2']
            score=max(z['with_1V_gates_fj'] for z in (a,b))+190*max(0,a['entire_3T_rms']-.10)+130*max(0,b['entire_3T_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in (a,b)))+.035*max(0,area-50)+.10*max(0,area-100)
            row.update(result=r,score=score);json.dumps(row,allow_nan=False)
            if not hold:pools.setdefault(key,[]).append(row)
        except (ValueError,ArithmeticError,KeyError) as exc:row['failed']=str(exc)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with path.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
