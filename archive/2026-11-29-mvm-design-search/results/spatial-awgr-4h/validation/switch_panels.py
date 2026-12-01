"""Test slower, longer switches on a compatible optical slot and area geometry."""
from dataclasses import asdict,replace
import json
import math
import time
import sys
from cascade import Config,HERE
from ring import replay
sys.path.insert(0,str(HERE.parent/'modes'))
from audit import optical_calendar,floorplan
from electrical import gate_schedule

def main():
    ref=json.loads((HERE/'first-orthogonal-configs.json').read_text())['pilot-128']
    cases=[('short-target',1.9,1.5,.15,1.4,42.,140.,1.),
           ('intermediate',4.,10.,.25,2.5,32.,220.,1.),
           ('packaged-speed',11.,34.,.35,3.,22.,320.,2.2)]
    out=HERE/'switch-envelope.jsonl';seen=set()
    if out.exists():seen={(x['key'],x['seed']) for x in map(json.loads,out.read_text().splitlines())}
    with out.open('a',buffering=1) as fp:
        for seed in (711971,413567):
            for n in (128,64,256):
                for label,length,edge,lap,port,ext,slot,volt in cases:
                    for guard in ('active','passive'):
                        key=f'{n}-{label}-{guard}'
                        if (key,seed) in seen:continue
                        k=n//2;p=8 if n==256 else 4
                        c=Config(**(ref|dict(modes=2,teeth=k,parallel=p,route='travel',common_bus='both',
                           guard_device=guard,guard_fit=1.,terminal_fit=1.,tree_layer_db=.04,
                           slot_ps=slot,gate_mm=length,read_gate_ps=edge,read_margin_ps=edge,
                           edge_ps=edge,read_extinction_db=ext,residual_db=min(52.,2*ext),
                           gain_db=26.25,trim_db=.42,lap_db=lap,idler_lap_db=lap,port_db=port,
                           nsp=1.6,samples_per_tooth=5,min_samples=96,slices=2)))
                        cfg=asdict(c);begin=time.time()
                        try:
                            geom=floorplan(cfg);timing=optical_calendar(cfg);sch=gate_schedule(cfg)
                            r=replay(c,seed,96,1)
                            dynamic=sch['equivalent_device_ps_linear_ramps']*volt**2/50.
                            rr=dict(key=key,seed=seed,geometry=geom,calendar=timing,gate_voltage=volt,
                                    pulses=sch['device_pulses'],driver_pj_per_vector=dynamic,
                                    driver_only_fj_mac=dynamic*1000/n**2,result=r)
                        except (ValueError,KeyError) as e:rr=dict(key=key,seed=seed,failed=str(e))
                        rr['elapsed_s']=time.time()-begin;fp.write(json.dumps(rr,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
