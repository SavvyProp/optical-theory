"""Use existing return phase trims to alternate an unwanted four-wave manifold.

The same finite-guard layout also admits a small linear power taper on all
signal returns. Try both on problems with independent matrix and vector seeds.
"""

import argparse
import itertools
import numpy as np

from dark_auxiliary_fwm import HERE, relative
from dark_auxiliary_loaded import input_set, matrices, projection_db
from dark_auxiliary_search import assumptions, save
from dark_finite_guard import layout, stage


def candidate(a):
    r=np.random.default_rng(a.seed)
    if a.complex_weights:
        w=r.normal(size=(2,a.width,a.width))+1j*r.normal(size=(2,a.width,a.width))
        w/=np.linalg.norm(w,axis=2,keepdims=True)
    else:
        w=matrices(a.width,a.seed)
    calibrate=input_set(r,a.calibrate,a.width,a.complex)
    trims=[]
    for i,wi in enumerate(w):
        values,_=stage(wi,calibrate,a,a.seed+813+i)
        target=calibrate@wi.T
        trims.append(float(a.trim_db-np.median(projection_db(values,target))))
    x=input_set(r,a.inputs,a.width,a.complex)
    if a.hard_inputs:
        # A unit basis vector, a basis vector with the norm of a typical
        # dense input, a dark field, and a dense cancellation vector.
        extra=np.zeros((4,a.width),complex)
        extra[0,0]=1;extra[1,0]=np.sqrt(a.width);extra[3]=x[0]
        extra[3]-=w[0,0].conj()*(extra[3]@w[0,0])
        x=np.concatenate((x,extra))
    y,e1=stage(w[0],x,a,a.seed+931,trims[0],True)
    z,e2=stage(w[1],y,a,a.seed+937,trims[1])
    target=x@w[0].T@w[1].T
    d=a.inputs
    result=dict(settings=vars(a),floorplan=layout(a),gain_trim_db=trims,
                native_two_stage_field_rms=relative(z[:d],target[:d]),
                sampled_minimum_local_gain_db=min(min(projection_db(y[:d],x[:d]@w[0].T)),min(projection_db(z[:d],y[:d]@w[1].T))),
                core_stage_fj_mac=[e1["core_fj_mac"],e2["core_fj_mac"]],
                energy_by_rail=[e1["rails_fj_mac"],e2["rails_fj_mac"]])
    if a.hard_inputs:
        result.update(unit_basis_relative_rms=relative(z[d],target[d]),
                      typical_norm_basis_relative_rms=relative(z[d+1],target[d+1]),
                      dark_output_absolute_rms_per_native_coordinate=float(np.sqrt(np.mean(abs(z[d+2])**2))),
                      designed_dark_coordinate_absolute_rms_stage_one=abs(y[d+3,0]))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("echo","gain","power","weights","width","scaled","margin32","holdout"))
    m=p.parse_args().mode
    if m=="echo":
        cases=(dict(reference_pair_leakage=h,interlap_reference_echo=echo,noise=noise,pump_noise=noise)
               for h,echo,noise in itertools.product((0.,.01,.035), (False,True), (False,True)))
    elif m=="gain":
        cases=(dict(circulating_power_taper_db=t,trim_db=g)
               for t,g in itertools.product((-3.,-1.5,0.,1.,2.),(.10,.20)))
    elif m=="power":
        cases=(dict(native_photon_scale=p,rf=f)
               for p,f in itertools.product((.5,1.,1.5,2.,3.),(.60,.85)))
    elif m=="weights":
        cases=(dict(seed=s,complex=True,complex_weights=iq,hard_inputs=True)
               for s,iq in itertools.product((261137,261147,261151),(False,True)))
    elif m=="width":
        cases=(dict(width=n,channels=c,complex_weights=True,complex=True)
               for n,c in itertools.product((16,32,48,64),(1,2)))
    elif m=="scaled":
        cases=(dict(seed=s,width=n,channels=c,complex_weights=True,complex=True,
                    trim_db=t,hard_inputs=True,inputs=12)
               for s,(n,c),t in itertools.product((261137,261149,261157),((32,2),(48,1)),(.15,.24)))
    elif m=="margin32":
        cases=(dict(seed=s,width=32,channels=c,complex_weights=True,complex=True,
                    trim_db=t,hard_inputs=True,inputs=16,calibrate=8)
               for s,c,t in itertools.product((261161,261167,261169),(1,2),(.27,.32)))
    else:
        import json
        rows=[v for name in ("gain","power") for v in json.loads((HERE/f"lap-phase-{name}.json").read_text())["rows"]]
        passing=[v for v in rows if v["sampled_minimum_local_gain_db"]>=0 and v["native_two_stage_field_rms"]<=.10]
        pool=passing or rows
        base=min(pool,key=lambda v:max(v["core_stage_fj_mac"]) if passing else v["native_two_stage_field_rms"]+max(0.,-v["sampled_minimum_local_gain_db"])/20)["settings"]
        cases=({**{k:base[k] for k in ("rf","circulating_power_taper_db","native_photon_scale","trim_db")},
                "seed":seed,"complex_weights":iq,"complex":True,"inputs":12,"hard_inputs":True}
               for seed,iq in itertools.product((261137,261147,261151),(False,True)))
    path=HERE/f"lap-phase-{m}.json";doc=dict(complete=False,rows=[])
    for case in cases:
        opts=dict(width=64,channels=2,common_field_return=.65,returned=True,bright=.45,rf=.7,
                  trim_db=.15,crosstalk=.01,reference_pair_leakage=.01,cross_quartet=.01,
                  interlap_reference_echo=True,edge_ps=1.5,recombiner_db=.03,calibrate=6,
                  inputs=6,circulating_power_taper_db=0.,native_photon_scale=1.,
                  complex_weights=False,complex=False,hard_inputs=False)
        opts.update(case)
        a=assumptions(**opts)
        doc["rows"].append(candidate(a));save(path,doc)
    doc["complete"]=True;save(path,doc)
