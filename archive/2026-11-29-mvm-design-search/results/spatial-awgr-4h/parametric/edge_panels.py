"""Fix logical width and stimulus while varying physical teeth, native code, shutter and gain trim."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse
import json
import time
import numpy as np
from physical import HERE,Config,OPA,Chain
from gated import Shutter
from edge_code import measure

def freeze(name):
    path=HERE/(name+'-edge-settings.json')
    if path.exists():return json.loads(path.read_text())['cases']
    src=HERE.parent/'validation/midpoint-travel-settings.json'
    base=json.loads(src.read_text())['cases']['main-N128']['setting'];cases={}
    for title,F,d,p,excess,sh,edge in [
            ('128-native',64,64,8,.00,None,2.),('112-same-chip',64,56,8,.035,None,2.),
            ('120-same-chip',64,60,8,.045,None,1.55),('128-72teeth',72,64,8,.035,None,2.),
            ('128-72teeth-shutter',72,64,8,.055,Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.4,length_mm=2.8),2.),
            ('128-68teeth-compact',68,64,4,.055,Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.4,length_mm=2.8),1.5),
            ('128-72teeth-compact',72,64,4,.055,None,2.)]:
        c=replace(Config(**base['config']),teeth=F,parallel=p,model_fit='none')
        o=OPA(**base['opa']);o=replace(o,pump_excess_db=o.pump_excess_db+excess)
        cases[title]=dict(c=asdict(c),o=asdict(o),sh=asdict(sh) if sh else None,d=d,edge=edge)
    path.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),cases=cases,source=str(src.relative_to(HERE.parent))),indent=1)+'\n')
    return cases

def main():
    a=argparse.ArgumentParser();a.add_argument('--name',default='fixed');a.add_argument('--out',default='initial')
    a.add_argument('--cases',nargs='*');a.add_argument('--conditions',nargs='+',default=['R96','fresh'])
    a.add_argument('--seeds',type=int,nargs='+',default=[902179,849173,574069]);p=a.parse_args();case=freeze(p.name)
    f=HERE/(p.name+'-'+p.out+'-edge.jsonl');done={tuple(q['id']) for q in map(json.loads,f.open())} if f.exists() else set()
    for seed in p.seeds:
        for cond in p.conditions:
            for k,b in case.items():
                if (p.cases and k not in p.cases) or (k,cond,seed) in done:continue
                c=Config(**b['c']);o=OPA(**b['o']);sh=Shutter(**b['sh']) if b['sh'] else None
                calls=96;kind='dense';fresh=cond=='fresh'
                if fresh:calls=20
                if cond=='4p5dB':c=replace(c,pump_lap_db=4.5,return_gdd_ps2=.035);o=replace(o,return_db=4.5,return_gdd_ps2=.12)
                if cond=='archive':c=replace(c,slope=.008)
                if cond=='material-and-noise':c=replace(c,slope=.008);o=replace(o,eta_shg_Wcm2=o.eta_shg_Wcm2*.5,reference_phase_rad=.10)
                if cond=='dense-grid':c=replace(c,slices=4,steps=5,samples_per_tooth=8);o=replace(o,slices=9,steps_per_slice=5)
                if cond=='orthogonal':kind='orthogonal'
                t=time.time();row=dict(id=[k,cond,seed])
                try:
                    with np.errstate(over='raise',invalid='raise'):r=measure(c,o,None,b['d'],b['edge'],seed,calls,kind=kind,fresh=fresh,shutter=sh)
                    json.dumps(r,allow_nan=False);row['result']=r
                except (ArithmeticError,ValueError,KeyError) as e:row['failed']=str(e)
                row.update(seconds=time.time()-t,utc=datetime.now(timezone.utc).isoformat())
                with f.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
