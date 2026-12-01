"""Feedback search with optical flight, actual voltage pulses and whole-record output error."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import math
import random
import time
import warnings
import numpy as np
from physical import HERE,Config,OPA,Chain,physical_replay
def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    f=HERE/'physical-status.json';old=json.loads(f.read_text()) if f.exists() else {}
    i=old.get('trials',0);pools=old.get('elite',{});bad=old.get('failures',0)
    with (HERE/'physical-trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            start=time.time();rng=random.Random(7537313+i)
            n=[128,128,256,128,256,128,256,128][i%8];serial=(i//8)%2==1
            scheme=('real-quadrature','phase-preserving')[(i//2)%2]
            bright=('variable','standard')[i%2]
            group=f'{n}-{scheme}-{bright}';key=('serial-' if serial else 'separate-')+group
            source=json.loads((HERE/('serial-status.json' if serial else 'refined-status.json')).read_text())['elite']
            if group not in source:i+=1;continue
            pool=pools.get(key,[]);hold=bool(pool) and i//16%8==7
            pick=(pool[0] if hold else rng.choice(pool[:3])) if pool and (hold or rng.random()<.74) else rng.choice(source[group][:3])
            c=Config(**pick['c']);o=OPA(**pick['o']);ch=Chain(**pick['chain']) if serial else None
            if not hold:
                if rng.random()<.30:
                    m,p=rng.choice([(2,2),(2,4),(2,8),(4,2),(4,4),(4,8)])
                    c=replace(c,modes=m,teeth=n//m,parallel=p,common_bus=rng.choice(['signal','both','both']),route='travel')
                    if ch and ch.group>m:ch=replace(ch,group=m)
                correction=min(.55,max(-.55,-.22*pick.get('mean_local_level_db',0.)))
                b=180000 if bright=='standard' else np.clip(c.bright*math.exp(rng.gauss(0,.12)),35000,155000)
                c=replace(c,bright=b,gain_db=np.clip(c.gain_db+rng.gauss(0,.45),22.,29.8),
                    trim_db=np.clip(c.trim_db+rng.gauss(0,.1),.02,1.1),slices=2,steps=3,samples_per_tooth=5,
                    slot_ps=rng.choice([c.slot_ps,c.slot_ps,140.,155.,175.]),terminal_fit=1.,guard_fit=1.,model_fit='none')
                o=replace(o,pump_excess_db=np.clip(o.pump_excess_db+correction+rng.gauss(0,.08),-.85,1.5),
                       length_mm=np.clip(o.length_mm+rng.gauss(0,.65),7.,23.),slices=5,steps_per_slice=4,
                       coupling=np.clip(o.coupling+rng.gauss(0,.045),.35,.92),fit_depletion=np.clip(o.fit_depletion+rng.gauss(0,.12),.45,2.),
                       return_gdd_ps2=.025,reference_phase_rad=.035)
                if ch:ch=replace(ch,length_ratio=np.clip(ch.length_ratio+rng.gauss(0,.045),.98,1.35))
            seed=872197+i*421;calls=96 if hold else 8
            row=dict(i=i,key=key,phase='holdout' if hold else 'fit',seed=seed)
            try:
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=physical_replay(c,o,ch,seed,calls)
                json.dumps(r,allow_nan=False);a,b=r['stages'];area=r['physical_layout']['combined_occupied_optical_mm2']
                score=max(a['core_and_1V_gates_fj'],b['core_and_1V_gates_fj'])+175*max(0,a['entire_3T_rms']-.10)+120*max(0,b['entire_3T_rms']-.15)+5*max(0,-.10-min(a['min_local_gain_db'],b['min_local_gain_db']))+.05*max(0,area-50)+.10*max(0,area-100)
                row.update(r,score=score)
                if not hold:
                    p=pools.setdefault(key,[]);obj=dict(i=i,c=r['config'],o=asdict(o),score=score,
                           mean_local_level_db=np.mean([z['p05_local_gain_db'] for z in r['stages']])-.02)
                    if ch:obj['chain']=asdict(ch)
                    p.append(obj);p.sort(key=lambda x:x['score']);del p[5:]
            except (ArithmeticError,ValueError,KeyError) as e:bad+=1;row.update(failed=str(e),c=asdict(c),o=asdict(o))
            row.update(utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-start)
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=bad,elite=pools,complete=time.time()>=end,utc=row['utc'])));tmp.replace(f)
if __name__=='__main__':main()
