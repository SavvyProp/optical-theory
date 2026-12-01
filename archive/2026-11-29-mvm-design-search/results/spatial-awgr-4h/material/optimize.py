"""Adaptive material-informed waveguide length, spatial partition and reset count."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import json
import random
import time
import warnings
from sectored import Coupon, Config, HERE, run

def main():
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    state=HERE/'status.json';log=HERE/'trials.jsonl'
    d=json.loads(state.read_text()) if state.exists() else {}
    i=d.get('trials',0);best=d.get('best',{});failed=d.get('failures',0)
    with log.open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(41571987+i)
            n=rng.choice([48,64,64,96,128,128,192])
            m=rng.choice([1,2,4,8]);k=n//m
            p=rng.choice([z for z in (2,4,8,12,16) if k%z==0])
            label=['projected-low','projected-mid','near-lossless','reported-loss'][i%4]
            loss={'projected-low':(.5,1.,.12,.2),'projected-mid':(1.,2.,.35,.55),
                  'near-lossless':(.15,.3,.04,.08),'reported-loss':(20.,20.,.35,.55)}[label]
            pitch=rng.choice([12.5,20.,25.,25.,40.])
            c=Config(**(base['pilot-64']|dict(modes=m,teeth=k,parallel=p,edge_ps=1.5,
                gain_db=rng.uniform(25.8,29.5),trim_db=rng.uniform(.25,.8),
                idler_lap_db=.08,lap_db=.08,pump_lap_db=1.08,route='travel',
                slot_ps=max(rng.choice([120.,150.,200.]),2000/pitch+15),spacing_ghz=pitch,
                gate_mm=1.9,pitch_mm=.035,terminal_fit=0.,guard_fit=1.,
                samples_per_tooth=5,min_samples=80,slices=3,steps=3)))
            device=Coupon(rng.choice([1.,1.5,2.,3.,4.,5.,6.,8.,10.,12.]),rng.choice([1,1,2,3,4]),*loss)
            group=str(n)+'-'+label
            phase='search'
            if group in best and rng.random()<.55:
                old=best[group]; oldc=Config(**old['config']);dev=Coupon(**old['coupon'])
                if i%10==0:
                    c,device=oldc,dev;phase='holdout'
                else:
                    c=replace(oldc,trim_db=rng.uniform(.18,.9),gain_db=rng.uniform(25.,29.8),
                              terminal_fit=rng.choice([0.,.5,1.]))
                    device=replace(dev,length_mm=min(16.,max(.75,dev.length_mm*rng.uniform(.7,1.3))))
            if i>80 and i%13==0:
                device=replace(device,reset_phase_rad=.03,reset_fraction_error=.035)
            calls=96 if phase=='holdout' else 4
            begin=time.time();row=dict(index=i,group=group,phase=phase,calls=calls,coupon=asdict(device))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    rr=run(c,device,713819+i*17,calls)
                a,b=rr['stages']
                json.dumps(rr,allow_nan=False)
                score=max(a['fj_mac'],b['fj_mac'])+160*max(0,a['full_rms']-.11)+100*max(0,b['full_rms']-.17)+3*max(0,-.12-min(a['min_local_gain_db'],b['min_local_gain_db']))
                row.update(rr,score=score)
                if phase=='search' and (group not in best or score<best[group]['score']):
                    best[group]=dict(index=i,score=score,config=asdict(c),coupon=asdict(device))
            except (ValueError,KeyError,ArithmeticError) as err:
                row.update(failed=str(err),config=asdict(c));failed+=1
            row['elapsed_s']=time.time()-begin;row['utc']=datetime.now(timezone.utc).isoformat()
            fp.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');i+=1
            if i%5==0 or time.time()>=end:
                tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=failed,utc=row['utc'],complete=time.time()>=end,best=best)));tmp.replace(state)
if __name__=='__main__':main()
