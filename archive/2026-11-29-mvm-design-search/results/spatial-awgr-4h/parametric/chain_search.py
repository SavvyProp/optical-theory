"""Optimize a serial restoration pump, always charging each spatial mode and data delay."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import warnings
import numpy as np
from serial_pump import HERE,Config,OPA,Chain,run_chain

def main():
    deadline=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    status=HERE/'serial-status.json';saved=json.loads(status.read_text()) if status.exists() else {}
    i=saved.get('trials',0);elites=saved.get('elite',{});fails=saved.get('failed',0)
    while time.time()<deadline:
        seeds=json.loads((HERE/'refined-status.json').read_text())['elite']
        rng=random.Random(211617+i)
        n=[128,128,256,256][i%4];scheme=['real-quadrature','phase-preserving'][(i//4)%2]
        bright=['standard','variable'][i%2];key=f'{n}-{scheme}-{bright}'
        pool=elites.get(key,[])
        hold=bool(pool) and i//8%8==7
        if pool and (hold or rng.random()<.72):
            ref=pool[0] if hold else rng.choice(pool[:4])
            c,o,ch=Config(**ref['c']),OPA(**ref['o']),Chain(**ref['chain'])
        else:
            ref=rng.choice(seeds[key][:3])
            c,o=Config(**ref['c']),OPA(**ref['o'])
            ch=Chain(group=2 if c.modes==2 else rng.choice([2,4]))
        if not hold:
            c=replace(c,bright=180000 if bright=='standard' else rng.choice([50000,70000,90000,120000,150000]),
                      gain_db=np.clip(c.gain_db+rng.gauss(0,.45),23.,29.5),
                      trim_db=np.clip(c.trim_db+rng.gauss(0,.15),0.,1.),
                      guard_fit=1.,terminal_fit=1.,slices=2,steps=3,samples_per_tooth=4)
            o=replace(o,length_mm=np.clip(o.length_mm+rng.gauss(0,1.),6.,21.),
                 pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.14),-.7,1.),
                 fit_depletion=np.clip(o.fit_depletion+rng.gauss(0,.25),.5,2.),
                 coupling=np.clip(o.coupling+rng.gauss(0,.055),.3,.88),slices=4,steps_per_slice=4)
            ratio=np.clip(ch.length_ratio+rng.gauss(0,.065),.97,1.45)
            ch=replace(ch,length_ratio=ratio,fixed_row_compensation=np.clip(ch.fixed_row_compensation+rng.gauss(0,.08),.5,1.2),
                       high_link_db=rng.choice([.2,.35,.6]),low_delay_db_cm=rng.choice([.1,.25,.5]))
        seed=283599+i*127;calls=96 if hold else 8;start=time.time()
        row={'i':i,'group':key,'phase':'holdout' if hold else 'fit','seed':seed}
        try:
            with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                warnings.simplefilter('ignore',RuntimeWarning);r=run_chain(c,o,ch,seed,calls)
            json.dumps(r,allow_nan=False);a,b=r['stages'];row.update(r)
            score=max(a['fj_mac'],b['fj_mac'])+180*max(0,a['full_rms']-.10)+120*max(0,b['full_rms']-.15)+5*max(0,-.10-min(a['min_local_gain_db'],b['min_local_gain_db']))
            row['score']=score
            if not hold:
                pool=elites.setdefault(key,[]);pool.append(dict(c=asdict(c),o=asdict(o),chain=asdict(ch),score=score,i=i))
                pool.sort(key=lambda x:x['score']);del pool[6:]
        except (ValueError,ArithmeticError,KeyError) as err:
            row.update(failed=str(err),config=asdict(c),opa=asdict(o),chain=asdict(ch));fails+=1
        row.update(utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-start)
        with (HERE/'serial-trials.jsonl').open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1;tmp=status.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(trials=i,failed=fails,utc=row['utc'],complete=time.time()>=deadline,elite=elites)))
        tmp.replace(status)
if __name__=='__main__':main()
