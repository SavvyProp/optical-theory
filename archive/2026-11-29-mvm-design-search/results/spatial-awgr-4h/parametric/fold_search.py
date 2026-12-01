"""Tune completed-vector gain visits, energy, mode encoding and sustainable issue period."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import warnings
import numpy as np
from restorer import HERE,Config
from folded import Fold,evaluate

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())['pilot-128']
    state=HERE/'fold-status.json';old=json.loads(state.read_text()) if state.exists() else {}
    i=old.get('trials',0);bad=old.get('failures',0);best=old.get('best',{})
    with (HERE/'fold-trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(11051991+i);n=rng.choice([64,96,128,128,192,256])
            scheme=['real-quadrature','phase-preserving'][i%2]
            reg=['matched','lower-brightness','fresh','reference-slope','lossy-return'][(i//2)%5]
            group=f'{n}-{scheme}-{reg}'
            m=rng.choice([2,2,4]);k=n//m
            c=Config(**(base|dict(modes=m,teeth=k,parallel=rng.choice([x for x in (2,4,8) if k%x==0]),
                 route='travel',common_bus='both',tree_layer_db=.04,guard_fit=1.,terminal_fit=1.,
                 code='flat' if scheme=='real-quadrature' else 'quadratic',
                 reads=1 if reg=='fresh' else 96,slope=.008 if reg=='reference-slope' else .032,
                 bright=rng.choice([45000,70000,110000]) if reg=='lower-brightness' else 180000,
                 gain_db=rng.uniform(21.,28.),trim_db=rng.uniform(.1,.7),nsp=1.6,
                 slot_ps=rng.choice([140.,170.,200.]),gate_mm=1.9,samples_per_tooth=5,min_samples=96,
                 walk_ps=.15,idler_walk_ps=0.,slices=2)))
            J=rng.choice([2,3,4,6,8,10,12]);length=rng.choice([2.,3.5,5.,7.,10.])
            o=Fold(scheme=scheme,visits=J,length_mm=length,native_return_db=rng.choice([.12,.18,.3]),
                 return_db=5. if reg=='lossy-return' else 1.08,coupling=rng.uniform(.55,.85),
                 reference_phase_rad=.025,native_lap_phase_rad=.006,guard_ps=rng.choice([2.5,4.,6.]),
                 envelope_tilt=rng.choice([0.,.4,.8,1.2]),pump_excess_db=rng.uniform(-.1,.65),
                 output_lap_ps=rng.choice([120.,150.,200.]),slices=3,steps_per_slice=3,
                 store=rng.choice(['frames','frames','local']))
            phase='search'
            if group in best and rng.random()<.7:
                v=best[group];c=Config(**v['c']);o=Fold(**v['o'])
                if i%7==0:phase='holdout'
                else:
                    c=replace(c,trim_db=min(.95,max(0.,c.trim_db+rng.gauss(0,.14))),
                              gain_db=min(29.,max(19.,c.gain_db+rng.gauss(0,.65))))
                    o=replace(o,length_mm=min(14.,max(1.,o.length_mm+rng.gauss(0,1.1))),
                              pump_excess_db=min(1.15,max(-.7,o.pump_excess_db+rng.gauss(0,.16))),
                              envelope_tilt=min(1.7,max(-.8,o.envelope_tilt+rng.gauss(0,.28))),
                              coupling=min(.92,max(.3,o.coupling+rng.gauss(0,.05))))
            calls=96 if phase=='holdout' else 5;start=time.time();row=dict(i=i,phase=phase,group=group)
            try:
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=evaluate(c,o,560391+i*47,calls,1)
                json.dumps(r,allow_nan=False);a,b=r['stages']
                score=max(a['fj_mac'],b['fj_mac'])+200*max(0,a['full_rms']-.1)+120*max(0,b['full_rms']-.15)+4*max(0,-.1-min(a['min_local_gain_db'],b['min_local_gain_db']))
                row.update(r,score=score)
                if phase=='search' and (group not in best or score<best[group]['score']):
                    best[group]=dict(score=score,i=i,c=asdict(c),o=asdict(o))
            except (ArithmeticError,ValueError,KeyError) as e:
                row.update(failed=str(e),config=asdict(c),opa=asdict(o));bad+=1
            row.update(utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.time()-start)
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=bad,utc=row['utc'],best=best,complete=time.time()>=end)));tmp.replace(state)
if __name__=='__main__':main()
