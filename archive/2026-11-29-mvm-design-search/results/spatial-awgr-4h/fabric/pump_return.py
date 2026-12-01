"""Compare direct injection and exact cold/hot coherent reuse in real optical pulses.

This sweep separately apportions common-loop loss and used-only leg loss to a
physical tap/bypass. Free-flying pump pulse durations, actual fiber length for
the issue rate and uncompensated 770-nm dispersion change the refill energy.
"""
import datetime,json,math
from pathlib import Path
import numpy as np
from banked_star import replay
from stationary_run import setup
HERE=Path(__file__).resolve().parent

def optimum(overlap,power,reads):
    # Minimize [1/L + (1-1/L) E|p-u H p|^2/P]/(1-u²) for a real tunable
    # feedback coupler, after one common reference phase for the pump ring.
    # overlap=<p,Hp>/P after loss, power=||Hp||²/P.
    a=1-1/reads;b=a*abs(overlap);z=1+a*power
    return 0. if b==0 else (2*b)/(z+np.sqrt(max(0,z*z-4*b*b)))

def run():
    path=HERE/'fiber-and-tap.jsonl';done={tuple(q['key']) for l in path.open() for q in [json.loads(l)]} if path.exists() else set()
    # D ~ -125 ps/(nm km) near 775 nm, corresponding to beta2 ~ +40 ps²/km.
    # Candidate fiber length = c*(issue minus 45 ps of chip/connector flight)/ng.
    cards={'flat-direct':dict(reads=1,calls=8,pump_tap=1.),
           'flat-96':dict(reads=96,calls=96,pump_tap=1.),'flat-384':dict(reads=384,calls=384,pump_tap=1.),
           'flat-quarter':dict(reads=96,calls=36,pump_tap=.25),'flat-half':dict(reads=96,calls=36,pump_tap=.5),
           'bypass-quarter':dict(reads=96,calls=36,pump_tap=.25,return_db=.20,used_pump_separate_db=.88),
           'bypass-half':dict(reads=96,calls=36,pump_tap=.5,return_db=.20,used_pump_separate_db=.88),
           'raw-fiber':dict(reads=96,calls=36,pump_tap=1.,fiber_gvd_ps2_per_km=40.,fiber_gdd_compensation=0.,pump_return_jitter_fs=3.),
           'raw-fiber-quarter':dict(reads=96,calls=36,pump_tap=.25,return_db=.20,used_pump_separate_db=.88,fiber_gvd_ps2_per_km=40.,pump_return_jitter_fs=3.),
           'half-gdd':dict(reads=96,calls=36,pump_tap=1.,fiber_gvd_ps2_per_km=40.,fiber_gdd_compensation=.50,return_db=1.35,pump_return_jitter_fs=3.),
           '90pct-gdd':dict(reads=96,calls=36,pump_tap=1.,fiber_gvd_ps2_per_km=40.,fiber_gdd_compensation=.90,return_db=1.60,pump_return_jitter_fs=3.),
           'long-raw':dict(reads=384,calls=384,pump_tap=1.,fiber_gvd_ps2_per_km=40.,fiber_gdd_compensation=0.,pump_return_jitter_fs=3.),
           }
    dims=[(2,2,64,1,25.),(1,4,128,2,25.),(2,4,128,2,25.)]
    for label,p in cards.items():
        for dim in dims:
            key=(label,','.join(map(str,dim)));row=dict(key=key,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            if key in done:continue
            cfg,g=setup(*dim,'locked');cfg.update(lock_return_phase=True,clip_topup_to_window=True,check_pump_window=True,adaptive_rk=True,device_seed=52331,**p)
            try:
                q=replay(cfg,343333,p['calls'],1);json.dumps(q,allow_nan=False);row.update(result=q,geometry=g)
            except (ArithmeticError,ValueError) as e:row['rejected']=str(e)
            with path.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            print(key,[(round(z['reused_core_fj'],3),round(z['full_rms'],3)) for z in q['layers']] if 'result' in row else row['rejected'],flush=True)
if __name__=='__main__':run()
