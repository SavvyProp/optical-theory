"""Native complex port implementation and width/energy decisions on independent real W."""
from dataclasses import asdict,replace
import json,math,signal,sys,time,warnings
from weak import HERE,END
from fixed import reference
sys.path.insert(0,str(HERE))
from quadrature import Front,cell,replay_quad
from challenges import write_priority
from pacer import case

def size(m,k,p,route,weave,B,G,front,lowclock,medium=False,seed=40151):
    f=Front(amplitude=front,temporal_weave=weave,front_nslices=1,front_walk_ps=0.)
    c=reference(m,k,p,route=route,common_bus='both',bright=B,gain_db=G,trim_db=.2,model_fit='scalar',fit_strength=.87,
       fit_samples=6,fit_target_db=.24,walk_ps=0.,steps=2,slices=1,samples_per_tooth=4,min_samples=48,
       delay_jitter_fs=1. if lowclock else 3.,pump_launch_jitter_fs=5. if lowclock else 0.,pump_return_jitter_fs=5. if lowclock else 0.)
    for slot in (110.,120.,128.,135.,140.,148.,156.,164.,180.,195.,208.,220.,232.,244.,256.,268.,282.,304.):
        dl=(slot-140)*.299792458/2.2/10*.08;cc=replace(c,slot_ps=slot,lap_db=.15+dl,idler_lap_db=.15+dl)
        if medium:cc=replace(cc,lap_db=.30+dl,idler_lap_db=.30+dl,port_db=2.5,exchange_db=.35)
        try:q=cell(cc,f)
        except ValueError:continue
        if q['return_geometry_ok']:return cc,f
    raise ValueError('No positive flight')

def configurations():
    # Multiple spatial widths and both duplicated-arm and two-slot layouts.
    for G,B,g in [(23.,150000,.8),(22.,90000,.9),(24.,180000,1.),(25.,180000,.75),(25.,240000,1.),(23.,120000,.66),
                  (25.5,120000,1.15),(26.5,240000,.92),(24.,210000,1.15),(22.,180000,.74),(26.,120000,.86)]:
        for m,k,p,rt,w in [(2,64,4,'serpentine',False),(2,64,4,'serpentine',True),(2,48,4,'serpentine',False),(2,32,4,'serpentine',True),
                (2,64,2,'travel',True),(2,80,4,'serpentine',False),(2,96,4,'serpentine',False),(2,128,8,'serpentine',True)]:
            yield (m,k,p,rt,w,B,G,g,False)

def run(count):
    path=HERE/'quadrature-guided.jsonl';seen={tuple(r['parameters']) for r in map(json.loads,path.open())} if path.exists() else set();i=0
    old=signal.getsignal(signal.SIGALRM)
    def expire(*_):raise TimeoutError('coarse search budget 50 s')
    with path.open('a',buffering=1) as fp:
        for v in configurations():
            if v in seen:continue
            if i>=count or time.time()>=END:break
            try:
                c,f=size(*v);signal.signal(signal.SIGALRM,expire);signal.setitimer(signal.ITIMER_REAL,50.)
                with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);r=replay_quad(c,f,70719,5,1)
            except (ValueError,ArithmeticError,TimeoutError) as exc:r=dict(failed=str(exc))
            finally:signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,old)
            r.update(parameters=v);fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');i+=1
    return dict(artifact=path.name,new_trials=i)
