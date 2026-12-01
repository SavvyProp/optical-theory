"""Refine ordinary/paired comb restoration using the complete surviving optical pump field."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import warnings
import numpy as np
from restorer import HERE,Config,OPA,run,UnfilteredPump

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())['pilot-128']
    sf=HERE/'refined-status.json';old=json.loads(sf.read_text()) if sf.exists() else {}
    i=old.get('trials',0);fails=old.get('failures',0);elites=old.get('elite',{})
    seedcases={}
    for src in ('trials.jsonl','quadrature-trials.jsonl'):
        with (HERE/src).open() as f:
            for x in map(json.loads,f):
                if 'score' not in x:continue
                c=x['config'];n=c['modes']*c['teeth']
                if n not in (128,256) or c['slope']!=.032 or c['reads']!=96 or x['opa']['return_db']!=1.08:continue
                key=str(n)+'-'+x['opa'].get('scheme','phase-preserving')
                if key not in seedcases or x['score']<seedcases[key]['score']:seedcases[key]=x
    with (HERE/'refined-trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(919317+i);n=(128,128,256)[i%3];scheme=('real-quadrature','phase-preserving')[(i//3)%2]
            breg=('standard','variable')[(i//6)%2];g=f'{n}-{scheme}-{breg}'
            seedcase=seedcases.get(str(n)+'-'+scheme);pool=elites.get(g,[])
            phase='fit';calls=10
            if pool and (i//12)%7==6:
                sel=pool[0];phase='holdout';calls=96
            else:sel=rng.choice(pool[:4]) if pool and rng.random()<.83 else None
            if sel:c=Config(**sel['c']);o=OPA(**sel['o'])
            elif seedcase:c=Config(**seedcase['config']);o=OPA(**seedcase['opa'])
            else:
                c=Config(**(base|dict(modes=2,teeth=n//2,parallel=4 if n==128 else 8,
                         code='flat' if scheme=='real-quadrature' else 'quadratic',route='travel',guard_fit=1.,terminal_fit=1.)))
                o=OPA(scheme=scheme)
            if phase!='holdout':
                # A small set of physical structures, many continuous operating points.
                if rng.random()<.22:
                    m=rng.choice([2,4]);p=rng.choice([2,4,8])
                    c=replace(c,modes=m,teeth=n//m,parallel=p,route='travel',common_bus=rng.choice(['none','signal','both']),
                              tree_layer_db=.025)
                b=180000 if breg=='standard' else (rng.choice([60000,85000,100000,130000,155000]) if rng.random()<.4 or c.bright==180000 else c.bright)
                c=replace(c,bright=b,code='flat' if scheme=='real-quadrature' else 'quadratic',
                          gain_db=min(29.7,max(23.,c.gain_db+rng.gauss(0,.55))),trim_db=min(1.,max(.0,c.trim_db+rng.gauss(0,.15))),
                          terminal_pad=min(7.,max(1.,c.terminal_pad+rng.gauss(0,.65))),terminal_roll=min(5.,max(1.,c.terminal_roll+rng.gauss(0,.4))),
                          lap_db=.15,idler_lap_db=.15,port_db=1.4,pump_lap_db=1.08)
                pre=rng.choice(['none','wide','native']) if rng.random()<.45 else o.prefilter_kind
                o=replace(o,scheme=scheme,prefilter_kind=pre,pair_phase=rng.choice([o.pair_phase,'quadratic']),
                          input_db=.2 if pre=='none' else .35,
                          length_mm=min(25.,max(7.,o.length_mm+rng.gauss(0,1.5))),
                          fit_depletion=min(1.85,max(.4,o.fit_depletion+rng.gauss(0,.20))),
                          coupling=min(.9,max(.35,o.coupling+rng.gauss(0,.09))),
                          pump_excess_db=min(.95,max(-.55,o.pump_excess_db+rng.gauss(0,.12))),
                          reservoir_reads=2048,reference_phase_rad=.035,return_gdd_ps2=.025,
                          slices=6,steps_per_slice=4,return_db=1.08)
            t=time.time();row=dict(i=i,phase=phase,group=g,source='complete optical waveform return')
            try:
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=run(c,o,1839537+i*23,calls,1,engine=UnfilteredPump)
                json.dumps(r,allow_nan=False);a,b=r['stages']
                score=max(a['fj_mac'],b['fj_mac'])+180*max(0,a['full_rms']-.10)+120*max(0,b['full_rms']-.15)+5*max(0,-.10-min(a['min_local_gain_db'],b['min_local_gain_db']))
                row.update(r,score=score)
                if phase!='holdout':
                    pool=elites.setdefault(g,[]);pool.append(dict(score=score,i=i,c=asdict(c),o=asdict(o)))
                    pool.sort(key=lambda x:x['score']);del pool[6:]
            except (ArithmeticError,ValueError,KeyError) as err:row.update(failed=str(err),c=asdict(c),o=asdict(o));fails+=1
            row.update(utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.time()-t)
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            tmp=sf.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=fails,elite=elites,utc=row['utc'],complete=time.time()>=end)));tmp.replace(sf)
if __name__=='__main__':main()
