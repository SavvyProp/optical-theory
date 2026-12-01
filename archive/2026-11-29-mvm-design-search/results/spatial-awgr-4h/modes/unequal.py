"""Apportion parallel nonlinear guides and lossless recombiner power between A and B."""
from dataclasses import asdict,replace
import json,time,signal,warnings
from weak import HERE
from fixed import reference
from quadrature import Front,cell,replay_quad

def cases():
    for k,pa,pb in [(64,4,4),(60,5,3),(72,6,3),(72,6,4),(48,6,3),(64,8,4),(60,5,5),(80,5,4)]:
        for frac in (.60,.68):
            c=reference(2,k,pa,route='serpentine',common_bus='both',irregular_tree=True,bright=65000,gain_db=23.8,trim_db=.16,
                 model_fit='block',fit_samples=8,fit_group_teeth=12,fit_rounds=1,fit_target_db=.25,fit_strength=.90,
                 walk_ps=0.,slices=1,steps=2,samples_per_tooth=4,min_samples=48)
            f=Front(amplitude=.95,front_nslices=1,front_walk_ps=0.,front_fit='loaded scalar',front_shared_pump=True,final_fraction_A=frac,
                    bankB_parallel=pb,bank_delay_jitter_fs=3.)
            for slot in (130.,135.,140.,150.,160.,170.,185.,200.,215.,230.,245.,260.,280.,300.,330.,360.,400.):
                delta=(slot-140)*.299792458/2.2/10*.08;x=replace(c,slot_ps=slot,lap_db=.15+delta,idler_lap_db=.15+delta)
                try:a=cell(x,f)
                except ValueError:continue
                if a['return_geometry_ok']:yield (k,pa,pb,frac),x,f;break

def run(count=4):
    path=HERE/'asymmetric-quadrature.jsonl';done={tuple(r['parameters']) for r in map(json.loads,path.open())} if path.exists() else set();i=0
    with path.open('a',buffering=1) as fp:
        for key,c,f in cases():
            if i>=count:break
            if key in done:continue
            try:
                with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);r=replay_quad(c,f,719431,6,1)
            except (ArithmeticError,ValueError) as exc:r=dict(failed=str(exc),config=asdict(c),front=asdict(f))
            r.update(parameters=list(key),name='asymmetric-'+str(key));fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');i+=1
    return dict(artifact=path.name,new_trials=i)
