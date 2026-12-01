"""Optimize matrix guides and carrier reservoir together for a completely charged gain supply."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
import json
import math
import random
import time
import warnings
import numpy as np
from rail import HERE,Config,Carrier,run

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    f=HERE/'status.json';last=json.loads(f.read_text()) if f.exists() else {}
    groups=last.get('elite',{});i=last.get('trials',0);bad=last.get('failures',0)
    ref=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())['pilot-128']
    presets={'absolute-ideal':Carrier(eta=1.,transparency_mw=0.,ase_equiv_thz=0.,henry=0.),
             'optimistic-device':Carrier(eta=.70,transparency_mw=6.,ase_equiv_thz=2.,henry=.8),
             'practical-pulse':Carrier(eta=.55,transparency_mw=18.,ase_equiv_thz=4.,henry=2.5),
             'cw-device':Carrier(eta=.55,transparency_mw=18.,ase_equiv_thz=4.,henry=2.5,cw=True)}
    with (HERE/'trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(3401131+i);n=(64,128,192,256)[i%4]
            name=list(presets)[(i//4)%4];brightness=('180k','variable')[(i//16)%2]
            key=f'{n}-{name}-{brightness}';pool=groups.get(key,[])
            hold=bool(pool) and (i//32)%7==6
            if pool and (hold or rng.random()<.76):
                j=pool[0] if hold else rng.choice(pool[:4]);c=Config(**j['c']);q=Carrier(**j['q'])
            else:
                m=rng.choice([2,2,4]);p=rng.choice([2,4,8])
                c=Config(**(ref|dict(modes=m,teeth=n//m,parallel=p,route=rng.choice(['travel','serpentine']),
                         common_bus=rng.choice(['signal','both']),tree_layer_db=.025,samples_per_tooth=4,min_samples=96,
                         gain_db=rng.uniform(19.,28.),sat_pj=rng.choice([2.,3.,5.,8.,12.,20.]),
                         bright=rng.choice([24000,45000,65000,90000,140000]),terminal_fit=1.,guard_fit=1.,
                         slot_ps=rng.choice([140.,160.,180.]),model_fit='none',slices=2,steps=3,nsp=1.6)))
                q=replace(presets[name],group=rng.choice([1,2]),rise_ns=rng.choice([.15,.25,.5]),lifetime_ns=rng.choice([.5,1.143,2.]))
            if not hold:
                c=replace(c,bright=180000 if brightness=='180k' else np.clip(c.bright*math.exp(rng.gauss(0,.23)),18000,175000),
                    sat_pj=np.clip(c.sat_pj*math.exp(rng.gauss(0,.23)),.8,40.),
                    gain_db=np.clip(c.gain_db+rng.gauss(0,.7),16.,29.5),
                    trim_db=np.clip(c.trim_db+rng.gauss(0,.12),.02,1.),
                    terminal_pad=np.clip(c.terminal_pad+rng.gauss(0,.4),1.,8.),
                    slot_ps=rng.choice([c.slot_ps,c.slot_ps,140.,160.,200.]))
                if rng.random()<.12:q=replace(q,group=rng.choice([1,2]))
            seed=483199+i*127;calls=96 if hold else 7;t=time.time()
            row=dict(i=i,key=key,phase='held-out' if hold else 'search',seed=seed)
            try:
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=run(c,q,seed,calls)
                json.dumps(r,allow_nan=False);a,b=r['stages'];nrig=r['site_delay_facet_mm2']
                score=max(a['with_gates_fj'],b['with_gates_fj'])+170*max(0,a['full_rms']-.1)+110*max(0,b['full_rms']-.15)+4*max(0,-.1-min(a['min_local_gain_db'],b['min_local_gain_db']))+.07*max(0,nrig-100)+.01*max(0,a['peak_junction_current_mA']-250)
                row.update(r,score=score)
                if not hold:
                    pool=groups.setdefault(key,[]);pool.append(dict(i=i,score=score,c=asdict(c),q=asdict(q)))
                    pool.sort(key=lambda a:a['score']);del pool[5:]
            except (ValueError,ArithmeticError,KeyError) as exc:row.update(failed=str(exc),c=asdict(c),q=asdict(q));bad+=1
            row.update(utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-t)
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=bad,elite=groups,utc=row['utc'],complete=time.time()>=end)));tmp.replace(f)
if __name__=='__main__':main()
