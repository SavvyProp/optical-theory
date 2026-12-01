"""Numerical selection of native redundant comb coordinates and physical restoration settings."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from physical import HERE,OPA,Config,Chain
from gated import Shutter
from edge_code import measure

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    out=HERE/'edge-trials.jsonl';i=0;pools={}
    if out.exists():
        for ln in out.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    while time.time()<end:
        rng=random.Random(969929+i);n=[128,128,256,128,192,128,256,128][i%8]
        keep=(i//2)%2==0;serial=(i//8)%2==1;under50=(i//16)%2==1
        key=f'{n}-'+('fixed-N' if keep else 'fixed-teeth')+('-serial' if serial else '-parallel')+('-compact' if under50 else '-open')
        pool=sorted(pools.get(key,[]),key=lambda a:a['score'])[:4];hold=bool(pool) and (i//32)%6==5
        if pool and (hold or rng.random()<.68):
            a=pool[0] if hold else rng.choice(pool);c=Config(**a['c']);o=OPA(**a['o']);ch=Chain(**a['ch']) if a['ch'] else None
            sh=Shutter(**a['sh']) if a['sh'] else None
            d=a['d'];edge=a['edge']
        else:
            source=json.loads((HERE/('serial-status.json' if serial else 'refined-status.json')).read_text())['elite']
            a=rng.choice(source[f'{128 if n==192 else n}-real-quadrature-variable'][:3])
            c=Config(**a['c']);o=OPA(**a['o']);ch=Chain(**a['chain']) if serial else None
            h=rng.choice([2,2,4]) if n>=192 else 2;p=rng.choice([2,4] if under50 else [2,4,8])
            # Preserve a selected matrix size by widening the physical comb, or
            # preserve its tooth count by buying a narrower logical matrix.
            F0=n//h;lost=rng.choice([1,1,2])*p;d=F0 if keep else F0-lost;F=F0+lost if keep else F0
            c=replace(c,modes=h,teeth=F,parallel=p,route='travel',common_bus='both' if under50 else c.common_bus,
                     slot_ps=150.,model_fit='none',samples_per_tooth=5,slices=2,steps=3)
            if ch and ch.group>h:ch=replace(ch,group=h)
            edge=rng.choice([1.,1.5,2.,3.]);sh=Shutter(edge_ps=3.,pad_ps=2.,insert_db=.5,length_mm=2.8) if rng.random()<.55 else None
        if not hold:
            edge=np.clip(edge+rng.gauss(0,.35),.4,5.)
            if rng.random()<.2:
                sh=None if sh else Shutter(edge_ps=3.,pad_ps=2.,insert_db=.5,length_mm=2.8)
            c=replace(c,bright=np.clip(c.bright*np.exp(rng.gauss(0,.15)),35000,165000),
                      gain_db=np.clip(c.gain_db+rng.gauss(0,.38),22.,29.7),trim_db=np.clip(c.trim_db+rng.gauss(0,.1),.01,1.1))
            o=replace(o,pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.055),-.7,1.2),
                      length_mm=np.clip(o.length_mm+rng.gauss(0,.65),7.,23.),reference_phase_rad=.035,return_gdd_ps2=.025,slices=5,steps_per_slice=4)
        seed=915713+i*211;calls=96 if hold else 9
        row=dict(i=i,group=key,c=asdict(c),o=asdict(o),ch=asdict(ch) if ch else None,sh=asdict(sh) if sh else None,d=d,
                 edge=edge,seed=seed,calls=calls,phase='holdout' if hold else 'fit')
        try:
            with np.errstate(over='raise',invalid='raise'):r=measure(c,o,ch,d,edge,seed,calls,shutter=sh)
            a,b=r['layers'];area=r['occupied_optical_mm2']
            score=max(z['with_1V_gates_fj'] for z in (a,b))+175*max(0,a['whole_record_rms']-.10)+120*max(0,b['whole_record_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in (a,b)))+(.15 if under50 else .02)*max(0,area-50)+.075*max(0,area-100)
            row.update(result=r,score=score);json.dumps(row,allow_nan=False)
            if not hold:pools.setdefault(key,[]).append(row)
        except (ValueError,ArithmeticError,KeyError) as ex:row['failed']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
