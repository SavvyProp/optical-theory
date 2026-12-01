"""Refine ordinary and folded-native widths near the 50 mm² quality frontier."""
from dataclasses import asdict,replace
import json,math,signal,warnings
from weak import HERE
from fixed import reference
from sizefocus import clocked
from training import bounded_pilot
from quad_search import size
from quadrature import Front,replay_quad,cell

def configs():
    for k,fg,g,b in [(80,22.5,25.0,180000),(88,22.5,25.2,180000),(96,22.5,25.8,200000),(80,25.,25.4,240000),(88,20.,25.4,240000),
             (96,20.,26.2,240000),(72,25.,25.2,150000),(76,23.75,25.3,180000),(84,23.75,26.,210000),(80,22.5,25.8,240000)]:
        c=reference(2,k,4,route='serpentine',common_bus='both',spacing_ghz=fg,bright=b,gain_db=g,trim_db=.19,
            model_fit='block',fit_samples=8,fit_group_teeth=10,fit_strength=.80,fit_target_db=.22,
            walk_ps=0.,steps=2,slices=1,samples_per_tooth=4,min_samples=48,pump_launch_jitter_fs=3.,pump_return_jitter_fs=3.)
        c,place,clock=clocked(c);yield str((k,fg,g,b)),c,None
    for k,g,b in [(32,23.6,85000),(40,24.3,85000),(48,24.8,100000),(56,25.2,110000),(64,25.6,110000)]:
        for medium in ('temporal','joint'):
            c,f=size(2,k,2,'travel' if medium=='temporal' else 'serpentine',medium=='temporal',b,g,1.,False)
            c=replace(c,model_fit='block',fit_samples=8,fit_target_db=.25,fit_strength=.87,fit_group_teeth=10)
            f=replace(f,front_fit='loaded scalar',front_shared_pump=True,duplex_guide=medium=='joint',duplex_gain_A=.85,duplex_gain_B=.7,duplex_extra_relative=.03,duplex_cross_db=43.,duplex_pumpB_walk_ps=0.)
            yield str((k,g,b,medium)),c,f

def run(start=0,count=4):
    path=HERE/'50mm-width-retuned.jsonl';done={r['parameters'] for r in map(json.loads,path.open())} if path.exists() else set();i=0
    with path.open('a',buffering=1) as f:
        for key,c,front in list(configs())[start:]:
            if i>=count:break
            if key in done:continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    r=(bounded_pilot(c) if front is None else replay_quad(c,front,193571,5,1))
            except (ValueError,ArithmeticError,TimeoutError) as exc:r=dict(failed=str(exc),config=asdict(c))
            r.update(parameters=key,name='50mm-'+key);f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');i+=1
    return dict(artifact=path.name,scored=i)
