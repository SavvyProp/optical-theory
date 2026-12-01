"""Feedback from 11% front depletion motivates independent A/B mask fit, lower loading and reservoir size."""
from dataclasses import asdict,replace
import json,math,signal,warnings
from weak import HERE
from fixed import reference
from quad_search import size
from quadrature import Front,replay_quad

def deck():
    # Gain and supply are independently varied at identical two-quadrature ports.
    for m,k,p,rt,weave in [(2,64,4,'serpentine',False),(2,48,4,'serpentine',False),(2,64,4,'serpentine',True),
                (2,96,4,'serpentine',False),(2,64,2,'travel',False),(2,32,4,'serpentine',True)]:
        for b,g,tau,fslope,front,sat in [(90000,24.,1.,1.,1.,30.),(120000,26.,.70,.70,1.,30.),(60000,23.,1.,1.,.95,30.),
             (90000,25.,.7,.70,1.,15.),(120000,25.,1.,.45,.8,20.),(120000,25.5,1.,1.,1.15,20.),(160000,26.5,.5,.7,1.16,30.),
             (90000,24.,1.,1.,1.,10.),(180000,27.,1.,1.,1.,15.),(100000,23.5,.5,1.,1.16,45.)]:
            yield (m,k,p,rt,weave,b,g,tau,fslope,front,sat)

def config(parms):
    m,k,p,rt,weave,b,g,tau,fslope,front,sat=parms;c,f=size(m,k,p,rt,weave,b,g,front,False)
    c=replace(c,model_fit='block',fit_group_teeth=12,fit_rounds=1,fit_samples=8,sat_pj=sat,
              trim_db=.18,fit_target_db=.25,fit_strength=.92)
    f=replace(f,front_relative_slope=fslope,front_signal_tap=tau,front_shared_pump=True,front_fit='loaded scalar',front_fit_samples=16)
    return c,f

def run(start=0,count=4):
    path=HERE/'quadrature-retuned.jsonl';done={tuple(r['parameters']) for r in map(json.loads,path.open())} if path.exists() else set();rows=list(deck())[start:];i=0
    old=signal.getsignal(signal.SIGALRM)
    def expire(*_):raise TimeoutError('optical hypothesis exceeded pilot allocation')
    with path.open('a',buffering=1) as fp:
        for parms in rows:
            if i>=count:break
            if parms in done:continue
            try:
                c,f=config(parms);signal.signal(signal.SIGALRM,expire);signal.setitimer(signal.ITIMER_REAL,50.)
                with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);r=replay_quad(c,f,701931,6,1)
            except (ValueError,ArithmeticError,TimeoutError) as exc:r=dict(failed=str(exc))
            finally:signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,old)
            r['parameters']=parms;fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');i+=1
    return dict(artifact=path.name,new_trials=i)
