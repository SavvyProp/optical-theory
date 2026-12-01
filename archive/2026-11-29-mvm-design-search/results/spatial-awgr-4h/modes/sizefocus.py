"""Adaptive non-power-of-two native width, compact area and clock-physics challenges."""
from dataclasses import asdict,replace
from pathlib import Path
import json,math,sys,time,warnings
from fixed import reference
from weak import HERE,layout,weak,END
sys.path.insert(0,str(HERE))
from audit import floorplan,optical_calendar
from electrical import gate_schedule
from ring import replay

def clocked(c):
    for slot in (96.,102.,110.,118.,126.,135.,140.,146.,152.,160.,168.,175.,184.,192.,204.,216.,228.,240.,252.,272.,292.,320.):
        d=(slot-140.)*.299792458/2.2/10*.08
        x=replace(c,slot_ps=slot,lap_db=c.lap_db+d,idler_lap_db=c.idler_lap_db+d)
        try:
            p=floorplan(asdict(x));o=optical_calendar(asdict(x))
        except ValueError:continue
        if p['positive_flight'] and o['pass_signal_packet']:return x,p,o
    raise ValueError('No fitted clock')

def tune(m,k,p,pitch,route,jitter,gain,B,tag='size',bus='both',calls=5):
    c=reference(m,k,p,route=route,common_bus=bus,spacing_ghz=pitch,delay_jitter_fs=jitter,
           pump_launch_jitter_fs=5.,pump_return_jitter_fs=5.,gain_db=gain,bright=B,trim_db=.11,
           model_fit='scalar',fit_target_db=.20,fit_strength=.85,fit_samples=6,fit_rounds=1,
           walk_ps=0.,slices=1,samples_per_tooth=4,min_samples=48,steps=2)
    if (2*k-2)*pitch>6501 or 2*k-1>516:raise ValueError('Outside aperture')
    return clocked(c)

def queue():
    # Interleave widths so an early interruption still samples both area objectives.
    for ii in range(5):
        for m,k,p,pitch,rt in [(2,80,4,25.,'serpentine'),(2,96,4,25.,'serpentine'),(2,112,4,18.75,'serpentine'),
             (2,128,4,18.75,'serpentine'),(2,144,8,18.75,'serpentine'),(2,160,8,18.75,'serpentine'),
             (2,192,8,12.5,'serpentine'),(2,96,4,18.75,'travel'),(2,128,8,18.75,'serpentine'),
             (3,80,4,25.,'travel'),(2,224,8,12.5,'serpentine'),(2,256,8,12.5,'travel'),
             (4,64,4,25.,'serpentine'),(2,72,4,25.,'serpentine'),(3,64,4,25.,'travel'),
             (2,104,4,25.,'serpentine'),(2,120,4,18.75,'serpentine'),(2,136,8,18.75,'serpentine')]:
            g,b,jit=[(25.2,180000,3.),(23.5,160000,1.),(26.8,240000,3.),(25.5,140000,1.),(28.5,320000,1.)][ii]
            yield (m,k,p,pitch,rt,jit,g,b)

def run(count=4):
    fp=HERE/'area-capacity-focus.jsonl';done={tuple(r['parameters']) for r in map(json.loads,fp.open())} if fp.exists() else set();f=fp.open('a',buffering=1);added=0
    for parms in queue():
        if tuple(parms) in done:continue
        if added>=count or time.time()>=END:break
        m,k,p,pitch,rt,jit,g,b=parms;n=m*k;r=dict(parameters=parms,n=n)
        try:
            c,place,clk=tune(*parms);d=asdict(c);r.update(config=d,plan_mm2=place['nominal_occupied_optical_mm2'],
                site_floor_mm2=layout(d)['counted_area_mm2'],signal_margin_ps=clk['signal_margin_ps'],weak_fj=weak(d)['fj_mac'])
            if r['weak_fj']>125.:r['failed']='drive much larger than target'
            else:
                from training import bounded_pilot
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning);z=bounded_pilot(c)
                if 'stages' in z:
                    r.update(stages=z['stages'],rate_gvec_s=z['rate_gvec_s'],tops=z['tops'],calls=z['calls'],seed=z['seed'],streams=z['streams'])
                    r['gate_1V_fj']=gate_schedule(d)['equivalent_device_ps_linear_ramps']/50.*1000/n**2
                else:r.update(failed=z['failed'])
        except (ArithmeticError,ValueError,MemoryError,TimeoutError) as exc:r['failed']=str(exc)
        f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');added+=1
    f.close();return {'artifact':fp.name,'new_width_challenges':added}
