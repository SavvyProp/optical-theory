"""Optimize local Fourier lanes, comb redundancy and the terminal optical pump in a compact stationary cell."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from stationary_edge import HERE,OPA,Chain,setup,measure

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    file=HERE/'stationary-edge-trials.jsonl';pools={};i=0
    if file.exists():
        for ln in file.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    seedop=json.loads((HERE.parent/'validation/midpoint-travel-settings.json').read_text())['cases']['main-N128']['setting']['opa']
    while time.time()<end:
        rng=random.Random(7719123+i);n=[128,128,192,128,256,128][i%6];reg=['locked','port-proxy'][(i//6)%2]
        awgr=(i//12)%2==1;key=f'{n}-{reg}-'+('AWGR' if awgr else 'fixed-fanout')
        elite=sorted(pools.get(key,[]),key=lambda a:a['score'])[:3];hold=bool(elite) and i//24%6==5
        if elite and (hold or rng.random()<.72):
            a=elite[0] if hold else rng.choice(elite);h,L,F,g,pitch=a['site'];opt=a['opts'].copy();o=OPA(**a['o']);d=a['d'];edge=a['edge'];fit=a['fit']
        else:
            h=2;d=n//h;L=rng.choice([2,2,4] if awgr else [1,2,2,4]);g=rng.choice([k for k in [2,4] if L%k==0]) if awgr else 1
            F=d+rng.choice([0,4,8,12]);pitch=25.;edge=rng.choice([1.3,1.8,2.4]);fit=6
            o=OPA(**seedop);opt=dict(bright=rng.choice([45000,60000,90000,120000]),gain_db=rng.choice([25.,27.,28.5,29.3]),
                       trim_db=.4,fit_steps=5,restorer_read_margin_ps=1.8,output_shutter_ps=1.5,fit_guard=0,chirp=0.,slices=3)
        if not hold:
            opt.update(bright=np.clip(opt['bright']*np.exp(rng.gauss(0,.16)),28000,180000),gain_db=np.clip(opt['gain_db']+rng.gauss(0,.35),22.,29.8),
                       trim_db=np.clip(opt['trim_db']+rng.gauss(0,.07),.05,1.),fit_guard=rng.choice([0,2,4,6]))
            o=replace(o,pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.08),-.45,1.2),
                      length_mm=np.clip(o.length_mm+rng.gauss(0,.65),8.,23.),reference_phase_rad=.035,return_gdd_ps2=.025,slices=5,steps_per_slice=4)
            edge=np.clip(edge+rng.gauss(0,.22),.6,4.);fit=rng.choice([0,6,6,8])
        seed=903717+179*i;calls=96 if hold else 8
        row=dict(i=i,seed=seed,group=key,site=[h,L,F,g,pitch],opts=opt,o=asdict(o),d=d,edge=edge,fit=fit,phase='holdout' if hold else 'fit')
        try:
            c,geom=setup(h,L,F,g,pitch,reg,opts=opt)
            with np.errstate(over='raise',invalid='raise'):r=measure(c,geom,o,None,d,edge,seed,calls,fit=fit)
            a,b=r['layers'];area=r['occupied_optical_mm2']
            score=max(z['with_1V_gates_fj'] for z in (a,b))+180*max(0,a['whole_record_rms']-.10)+125*max(0,b['whole_record_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in (a,b)))+.15*max(0,area-50)+.12*max(0,area-100)
            row.update(result=r,score=score);json.dumps(row,allow_nan=False)
            if not hold:pools.setdefault(key,[]).append(row)
        except (ValueError,ArithmeticError,KeyError) as ex:row['failed']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with file.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
