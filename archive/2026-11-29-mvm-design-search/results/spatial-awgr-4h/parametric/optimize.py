"""Adaptive nonlinear output-restoration search, with explicit prepared/sustained pumps."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import warnings
import numpy as np
from restorer import HERE,Config,OPA,run

def main():
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    sf=HERE/'status.json';old=json.loads(sf.read_text()) if sf.exists() else {}
    i=old.get('trials',0);best=old.get('best',{});fail=old.get('failures',0)
    with (HERE/'trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(53817+i)
            width=([64,128,64,128][i] if i<4 else rng.choice([64,96,128,128,192,256]))
            g=['low','lossy-return','fresh-matrix','lower-chi','short-pump-life'][i%5]
            key=f'{width}-{g}'
            cfg=base['pilot-128' if width>64 else 'pilot-64']
            m=rng.choice([2,2,4]); k=width//m
            p=rng.choice([x for x in (2,4,8) if k%x==0])
            c=Config(**(cfg|dict(modes=m,teeth=k,parallel=p,route='travel',guard_fit=1.,terminal_fit=1.,
                         code='quadratic',samples_per_tooth=6,min_samples=96,slices=2,steps=4,
                         gate_mm=1.9,pitch_mm=.035,slot_ps=rng.choice([110.,140.,160.]),
                         gain_db=rng.uniform(23.,29.),trim_db=rng.uniform(.15,.75),bright=180000,
                         reads=1 if g=='fresh-matrix' else 96,slope=.008 if g=='lower-chi' else .032)))
            o=OPA(length_mm=rng.choice([7.,10.,12.,15.,18.,21.,24.]),signal_gap_bins=rng.choice([5,8,12]),
                  guard_ps=rng.choice([2.,4.,6.]),pump_excess_db=rng.uniform(-.15,.8),
                  coupling=rng.uniform(.59,.90),return_db=6. if g=='lossy-return' else 1.08,
                  reservoir_reads=16 if g=='short-pump-life' else 2048,slices=5,steps_per_slice=4)
            phase='search'
            if key in best and rng.random()<.68:
                e=best[key];c=Config(**e['c']);o=OPA(**e['opa'])
                if i%8==0:phase='holdout'
                else:
                    c=replace(c,gain_db=min(29.7,max(21.,c.gain_db+rng.gauss(0,.55))),
                              trim_db=min(1.0,max(0.,c.trim_db+rng.gauss(0,.18))))
                    o=replace(o,pump_excess_db=min(1.5,max(-.8,o.pump_excess_db+rng.gauss(0,.18))),
                              length_mm=min(26.,max(5.,o.length_mm+rng.uniform(-1.8,1.8))),
                              coupling=min(.94,max(.25,o.coupling+rng.gauss(0,.06))))
            seed=5617003+i*73;calls=(96 if phase=='holdout' else 6);start=time.time()
            row=dict(index=i,phase=phase,regime=g,width=width)
            try:
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=run(c,o,seed,calls,1)
                json.dumps(r,allow_nan=False)
                a,b=r['stages']
                score=max(a['fj_mac'],b['fj_mac'])+150*max(0,a['full_rms']-.10)+95*max(0,b['full_rms']-.15)+4*max(0,-.1-min(a['min_local_gain_db'],b['min_local_gain_db']))
                row.update(r,score=score)
                if phase=='search' and (key not in best or score<best[key]['score']):
                    best[key]=dict(score=score,index=i,c=asdict(c),opa=asdict(o))
            except (ArithmeticError,ValueError,KeyError) as e:
                row.update(failed=str(e),config=asdict(c),opa=asdict(o));fail+=1
            row['elapsed_s']=time.time()-start;row['utc']=datetime.now(timezone.utc).isoformat()
            fp.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');i+=1
            tmp=sf.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=fail,utc=row['utc'],complete=time.time()>=end,best=best)));tmp.replace(sf)
if __name__=='__main__':main()
