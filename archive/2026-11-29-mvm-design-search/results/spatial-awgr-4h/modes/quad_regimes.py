"""Spend additional pump energy or optical flight to reduce normalized full-field error."""
from dataclasses import replace,asdict
import json,math,sys,warnings
from weak import HERE
from ring import Config
sys.path.insert(0,str(HERE))
from quadrature import Front,cell,replay_quad

def proposals():
    b=json.loads((HERE/'frozen-candidates.json').read_text());a=next(x for x in b['candidates'] if x['id']=='locked-iq256');c=Config(**a['config']);f=Front(**a['front']);c=replace(c,samples_per_tooth=4,steps=2,slices=2,fit_samples=8)
    for pitch,fs,bright,gain,eta,amp,tap,rel,trim,control in [
       (25.,3,60000,23.,.60,.95,1.,1.,.31,'matched'),(20.,3,65000,23.3,.60,1.,1.,.85,.31,'narrow spectrum'),
       (18.75,3,75000,23.2,.60,1.10,.7,.7,.31,'narrow spectrum'),(25.,1,65000,23.5,.62,1.,.8,.8,.31,'stable passive'),
       (25.,3,70000,21.8,.60,1.45,.72,.55,.30,'higher front gain'),(25.,3,90000,22.2,.60,1.55,.65,.45,.31,'higher front gain'),
       (20.,1,75000,22.8,.62,1.20,.75,.70,.31,'narrow/stable'),(25.,3,75000,22.,.60,1.33,.85,.65,.31,'higher front gain'),
       (20.,3,65000,23.3,.60,1.,1.,.85,.31,'second fit iteration'),(25.,3,60000,23.,.60,.95,1.,1.,.31,'second fit iteration')]:
        src=replace(c,spacing_ghz=pitch,delay_jitter_fs=fs,pump_launch_jitter_fs=4.,pump_return_jitter_fs=4.,bright=bright,gain_db=gain,
                    fit_target_db=trim,fit_rounds=2 if control=='second fit iteration' else 1)
        front=replace(f,amplitude=amp,front_signal_tap=tap,front_relative_slope=rel,
                 final_fraction_A=eta,bank_delay_jitter_fs=3.,front_nslices=2)
        for slot in (135.,140.,148.,156.,164.,172.,180.,192.,205.,216.,232.):
            dl=(slot-140)*.299792458/2.2/10*.08;cc=replace(src,slot_ps=slot,lap_db=.15+dl,idler_lap_db=.15+dl)
            try:pt=cell(cc,front)
            except ValueError:continue
            if pt['return_geometry_ok']:yield (pitch,fs,bright,gain,amp,tap,rel,control),cc,front;break

def run(count=5):
    path=HERE/'quadrature-regimes.jsonl';done={tuple(r['parameters']) for r in map(json.loads,path.open())} if path.exists() else set();i=0
    with path.open('a',buffering=1) as out:
        for key,c,f in proposals():
            if i>=count:break
            if key in done:continue
            try:
                with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);r=replay_quad(c,f,813790,7,1)
            except (ArithmeticError,ValueError) as exc:r=dict(failed=str(exc),config=asdict(c),front=asdict(f))
            r.update(name='I/Q-regime-'+str(key),parameters=key);out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');i+=1
    return dict(artifact=path.name,scored=i)
