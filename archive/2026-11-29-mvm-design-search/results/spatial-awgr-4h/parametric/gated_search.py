"""Optimize the aperture on the delivered optical word along with the restoring pump."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from physical import HERE,Config,Chain,OPA,physical_replay
from gated import Shutter

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    out=HERE/'gated-trials.jsonl';i=0;pools={}
    if out.exists():
        for ln in out.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    while time.time()<end:
        rng=random.Random(7281671+i);n=(128,128,256,128)[i%4];serial=(i//4)%2==1
        fixture=('fast','moderate','slow')[(i//8)%3];br=('variable','standard')[(i//24)%2]
        group=f'{n}-{serial}-{fixture}-{br}';ref=bool(pools.get(group)) and (i//48)%5==4
        pool=sorted(pools.get(group,[]),key=lambda a:a['score'])[:3]
        if pool and (ref or rng.random()<.75):
            start=pool[0] if ref else rng.choice(pool)
            c=Config(**start['c']);o=OPA(**start['o']);ch=Chain(**start['ch']) if start['ch'] else None
            sh=Shutter(**start['aperture'])
        else:
            plan=json.loads((HERE/('serial-status.json' if serial else 'refined-status.json')).read_text())['elite']
            obj=rng.choice(plan[f'{n}-real-quadrature-{br}'][:2])
            c=Config(**obj['c']);o=OPA(**obj['o']);ch=Chain(**obj['chain']) if serial else None
            edge,loss,length={'fast':(1.5,.35,1.9),'moderate':(6.,.7,4.),'slow':(17.,1.4,11.)}[fixture]
            sh=Shutter(edge_ps=edge,pad_ps=edge,insert_db=loss,length_mm=length)
        if not ref:
            c=replace(c,model_fit='none',samples_per_tooth=5,slices=2,steps=3,terminal_fit=1.,guard_fit=1.,
                      gain_db=np.clip(c.gain_db+rng.gauss(0,.3),23.,29.7),slot_ps=max(c.slot_ps,145.))
            o=replace(o,slices=5,steps_per_slice=4,pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.07),-.8,1.4),
                      reference_phase_rad=.035,return_gdd_ps2=.025)
            sh=replace(sh,pad_ps=np.clip(sh.pad_ps+rng.gauss(0,sh.edge_ps*.18),.5,sh.edge_ps*1.55),
                       scale_extra_db=np.clip(sh.scale_extra_db+rng.gauss(0,.08),-.2,.5))
        seed=831733+233*i;calls=96 if ref else 10
        row=dict(i=i,seed=seed,calls=calls,group=group,c=asdict(c),o=asdict(o),ch=asdict(ch) if ch else None,
                 aperture=asdict(sh),phase='held-out' if ref else 'fit')
        try:
            with np.errstate(over='raise',invalid='raise'):r=physical_replay(c,o,ch,seed,calls,shutter=sh)
            a,b=r['stages'];area=r['physical_layout']['combined_occupied_optical_mm2']
            score=max(z['core_and_1V_gates_fj'] for z in (a,b))+175*max(0,a['entire_3T_rms']-.1)+120*max(0,b['entire_3T_rms']-.15)+5*max(0,-.10-min(z['min_local_gain_db'] for z in (a,b)))+.05*max(0,area-50)+.10*max(0,area-100)
            row.update(result=r,score=score);json.dumps(row,allow_nan=False)
            if not ref:pools.setdefault(group,[]).append(row)
        except (ArithmeticError,ValueError,KeyError) as e:row['failed']=str(e)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
