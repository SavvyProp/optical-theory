"""Refine pair geometry/cold pulse under the finite, loaded 601 matrix anchor."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import csv,itertools,json,sys
import numpy as np
from replay import HERE,target,cascade,NativePSA,output_pair

def load_anchor():
    folder=HERE.parents[1]/'qualification'
    main=folder/'601-two-reasonable-gains.json'
    file=main if main.exists() else folder/'601-two-reasonable-gains.partial.json'
    return json.loads(file.read_text())

def test(job):
    options,seed,reads,stress=job
    source=load_anchor()
    a=source['settings']
    amp=SimpleNamespace(**{**a,**options})
    c=replace(target(),input_gain_db=amp.front,input_length_mm=amp.input_amp_length,
        input_cold_scale=amp.input_cold,loss_db=amp.gain,mask_boost_db=amp.mask_db,
        output_nominal_extra_db=amp.output_extra_db,input_feed_scale=amp.input_feed,
        input_coupler=amp.input_coupling,output_feed_loading=amp.output_feed,brightness=amp.brightness,
        matrix_noise_factor=amp.noise_factor)
    original=cascade.NativePSA
    cascade.NativePSA=lambda p,seed:output_pair(amp,c,seed) if p.nominal_gain_db>16. else NativePSA(p,seed)
    try:r=cascade.evaluate(c,seed,reads,stress)
    finally:cascade.NativePSA=original
    m=np.mean([s['matrix_fj'] for s in source['stages']])
    other=np.mean([s['total_fj']-s['matrix_fj']-s['input_amp_fj']-s['output_amp_fj'] for s in source['stages']])
    ratio=10**((a['front']+a['gain']-a['mask_db']-amp.front-amp.gain+amp.mask_db)/10)
    amp_out=r['stages'][0]['output_restorer'];amp_in=r['stages'][0]['input_amplifier']
    price=m*ratio+other+amp_out['supplied_fj_mac']+amp_in['supplied_fj_mac']
    merit=price+62*max(0.,r['rms_2']-.18)+45*max(0.,r['rms_1']-.13)+7*max(0.,-.025-r['min_local_gain_db'])+1.1*max(0.,r['amplifier_peak_w']-11)
    return dict(settings=json.dumps(options,sort_keys=True,separators=(',',':')),seed=seed,reads=reads,stress=stress,
         priority=merit,projected_total_fj=price,matrix_fj=m*ratio,front_fj=amp_in['supplied_fj_mac'],pair_fj=amp_out['supplied_fj_mac'],
         one_rms=r['rms_1'],two_rms=r['rms_2'],gain_db=r['min_local_gain_db'],peak_w=r['amplifier_peak_w'],
         output_peak_w=amp_out['actual_peak_w_per_guide'],median_device_gain_db=json.dumps(amp_out['loaded_gain_median_db']))

def table(path,jobs,workers=2):
    with ProcessPoolExecutor(workers) as p,path.open('w') as f:
        writer=None
        for r in p.map(test,jobs):
            if writer is None:writer=csv.DictWriter(f,r.keys());writer.writeheader()
            writer.writerow(r);f.flush()

def main():
    a=sys.argv[1] if len(sys.argv)>1 else 'screen'
    if a=='screen':
        cases=[]
        for front,out,first,length,boost in itertools.product([9.,9.5,10.5,11.],[39.,40.,41.],[18.5,21.],[2.3,3.1,3.65],[.35,.68]):
            if out+(.35+.15)-first>23.5:continue
            cases.append(dict(front=front,gain=out,pair_first_db=first,pair_first_mm=6.7,pair_last_mm=length,
               mask_db=boost,input_amp_length=.84 if front<10 else .78,input_cold=1.04 if front<10 else 1.065))
        table(HERE/'601-screen.csv',((c,882137,6,'dense') for c in cases))
    else:
        rows=list(csv.DictReader((HERE/'601-screen.csv').open()))
        prefix='601'
        if a=='strict':
            def benchmark_limits(row):
                z=json.loads(row['settings'])
                onoff_1=z['pair_first_db']+.55+.076*z['pair_first_mm']
                onoff_2=z['gain']+.35+.15-z['pair_first_db']+.55+.076*z['pair_last_mm']
                return max(onoff_1,onoff_2)<=23.5
            rows=[r for r in rows if benchmark_limits(r)]
            prefix='601-onoff'
        picks={'balanced':min(rows,key=lambda r:float(r['priority'])),
               'precision':min(rows,key=lambda r:float(r['priority'])+160*max(0.,float(r['two_rms'])-.15)),
               'cool':min(rows,key=lambda r:float(r['priority'])+2.3*max(0.,float(r['peak_w'])-8.5))}
        cfg={k:json.loads(v['settings']) for k,v in picks.items()}
        (HERE/(prefix+'-frozen.json')).write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),cases=cfg),indent=1)+'\n')
        table(HERE/(prefix+'-validation.csv'),((c,seed,reads,stress) for c in cfg.values() for seed,reads,stress in 
              [(938237,20,'dense'),(512967,20,'dense'),(493720,10,'focus')]))
if __name__=='__main__':main()
