"""Spectrally coherent external pump return, including fixed calibration and source cost."""
from dataclasses import replace
import json,math
from ring import Ring,native_weights
from fixed import reference,run
from weak import HERE
import numpy as np

def optimal_u(mu,r,R):
    b=r*mu*(R-1)/R;c=r*r*(R-1)/R
    # Rationalized root of b*u²-(1+c)*u+b=0, stable at tiny overlap.
    return 2*b/(1+c+math.sqrt(max(0.,(1+c)**2-4*b*b)))
def trace(c,seed=4207):
    r=Ring(c,seed);w=native_weights(np.random.default_rng(seed),r.n,'dense');r.program(w)
    z=r.loop_overlap;ret=10**(-c.pump_lap_db/20);u=optimal_u(z,ret,c.reads)
    def frac(u):return (1-2*u*ret*z*(c.reads-1)/c.reads+u*u*ret**2*(c.reads-1)/c.reads)/(1-u*u)
    return dict(overlap=z,optimal_coupler_field=u,fixed_fraction_of_direct=frac(c.u_ret),optimized_fraction_of_direct=frac(u))
def trials():
    for m,k,p in [(2,32,4),(2,64,4),(2,128,8)]:
        for gdd in (0.,.001,.003,.01,.03,.08,.15):
            for db in (1.08,2.5):
                c=reference(m,k,p,route='serpentine',common_bus='both',tree_layer_db=.025,gain_db=25.7,
                         trim_db=-.05,walk_ps=0.,slices=1,samples_per_tooth=4,
                         pump_lap_db=db,return_gdd_ps2=gdd)
                z=trace(c)
                name=f'{m}x{k}-P{p}-{gdd:g}ps2-{db:g}dB'
                yield name,c,z
if __name__=='__main__':
    rows=list(trials())
    (HERE/'fiber-overlap.json').write_text(json.dumps([dict(name=n,**z) for n,c,z in rows],indent=1)+'\n')
    actual=[]
    for n,c,z in rows:
        actual.append((n+'-fixed',c))
        actual.append((n+'-tuned',replace(c,u_ret=z['optimal_coupler_field'])))
    run(actual,HERE/'fiber-loaded.jsonl',8,1,31979)
