"""All native basis fields, including exterior spectra, through the programmed physical schedules."""
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from ring import Config, Ring, native_weights
from weak import HERE

def evaluate(m,k,p,route,tap,bus='none',**changes):
    c=Config(modes=m,teeth=k,parallel=p,route=route,port_db=1.4,lap_db=.04,idler_lap_db=.04,
             exchange_db=.14,edge_ps=0,delay_jitter_fs=0,ret_jitter=0,lap_jitter=0,
             facet_jitter=0,bypass_jitter=0,residual_db=600,isolation_db=600,gain_db=120,cap_db=120,
             bright=1e-10,vacuum=False,noise=False,code='quadratic',reads=1,
             active_db=.12,bypass_db=.02,signal_tap=tap,idler_tap=1.-(1.-tap)/2,samples_per_tooth=4,min_samples=48,
             steps=2,common_bus=bus)
    c=replace(c,**changes)
    n=m*k;rng=np.random.default_rng(231724)
    stages=[Ring(c,47+z) for z in range(2)]
    w=[native_weights(rng,n,'dense') for _ in stages]
    for stage,matrix in zip(stages,w):stage.program(matrix)
    sumerr=np.zeros(2);sumout=np.zeros(2);maxabs=np.zeros(2)
    for lo in range(0,n,4):
        x=np.eye(n)[lo:lo+4];field=stages[0].encode(x);truth=x
        for h,(stage,matrix) in enumerate(zip(stages,w)):
            field,_,_=stage.flow(field,rng,training=True);field*=np.sqrt(stage.gain)
            truth=truth@matrix.T;target=stage.encode(truth)
            sumerr[h]+=np.sum(abs(field-target)**2);sumout[h]+=np.sum(abs(target)**2)
            maxabs[h]=max(maxabs[h],abs(field-target).max())
    return dict(modes=m,teeth=k,parallel=p,route=route,signal_tap=tap,common_bus=bus,n=n,
                first_field_rms=np.sqrt(sumerr[0]/sumout[0]),cascade_field_rms=np.sqrt(sumerr[1]/sumout[1]),
                peak_abs_error=maxabs.tolist())

if __name__=='__main__':
    rows=[]
    for m,k,p in [(2,8,1),(3,8,2),(4,8,4),(2,32,4),(4,16,2),(8,8,2)]:
        for route in ('block','travel'):
            for tap in (1.,.45):
                rows.append(evaluate(m,k,p,route,tap))
    (HERE/'basis.json').write_text(json.dumps(rows,indent=1)+'\n')
    print('maximum two-stage full-field residual',max(r['cascade_field_rms'] for r in rows))
