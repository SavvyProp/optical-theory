"""Apply frequency-allowed crosstalk terms, and include cancellation and one-hot cases."""

import argparse
import itertools
import numpy as np

from dark_auxiliary_fwm import HERE, relative
from dark_auxiliary_loaded import input_set, matrices, projection_db
from dark_auxiliary_search import assumptions, save
from dark_parallel_fwm import stage
from dark_single_gate import gate_area


def test(a):
    n=a.width
    cal_rng=np.random.default_rng(83191+a.seed)
    w1,w2=matrices(n,a.seed)
    # Ensure a strictly dark output row despite substantial other weights.
    w1[1]=0;w2[1]=0
    # A second independent row nearly cancels row 0, a dynamic-range test.
    w2[2]=w2[0]+.01*w2[2]
    samples=input_set(cal_rng,12,n,a.complex)
    trims=[]
    for i,w in enumerate((w1,w2)):
        cal,_=stage(w,samples,a,a.seed+i+80)
        trims.append(a.trim_db-np.quantile(projection_db(cal,samples@w.T),.35))
    x=np.vstack([input_set(np.random.default_rng(79151+a.seed),8,n,a.complex),np.eye(n)[:4],np.zeros((1,n))])
    y,c1=stage(w1,x,a,a.seed+104,trims[0],True)
    z,c2=stage(w2,y,a,a.seed+108,trims[1])
    exact=x@w1.T@w2.T
    dense_obs=z[:8];dense_ref=exact[:8]
    return dict(settings=vars(a), area=gate_area(n,a.channels,a.returned),
                dense_two_stage_rms=relative(dense_obs,dense_ref),
                dense_minimum_local_gain_db=min(np.min(projection_db(y[:8],x[:8]@w1.T)),
                                                np.min(projection_db(dense_obs,y[:8]@w2.T))),
                one_hot_0_to_3_rms=[relative(v,t) for v,t in zip(z[8:-1],exact[8:-1])],
                deterministic_dark_row_rms_per_unit_coordinate=float(np.sqrt(np.mean(abs(dense_obs[:,1])**2))),
                zero_input_native_rms_per_unit_coordinate=float(np.sqrt(np.mean(abs(z[-1])**2))),
                relative_error_of_near_null_row_difference=relative(dense_obs[:,2]-dense_obs[:,0],
                                                                    dense_ref[:,2]-dense_ref[:,0]),
                core_stage_fj_mac=[c1["core_fj_mac"],c2["core_fj_mac"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("selective","noise","holdout"))
    args=p.parse_args()
    if args.mode=="selective":
        options=itertools.product((0.,.003,.01,.03),(.0,.02),(False,True))
        rows=(dict(reference_pair_leakage=s,cross_quartet=k,reference_pair_echo=e,noise=False,pump_noise=False)
              for s,k,e in options)
    elif args.mode=="noise":
        options=itertools.product((0.,.01,.03),(.0,.02),(False,True))
        rows=(dict(reference_pair_leakage=s,cross_quartet=k,reference_pair_echo=e) for s,k,e in options)
    else:
        rows=(dict(reference_pair_leakage=.01,cross_quartet=.02,reference_pair_echo=True,
                   seed=n,complex=iq) for n,iq in itertools.product((261129,261131),(False,True)))
    path=HERE/f"dark-spur-{args.mode}.json";doc=dict(complete=False,rows=[])
    for row in rows:
        settings=dict(width=64,channels=2,returned=False,bright=.41,rf=.75,
                      trim_db=.21,crosstalk=.01,calibrate=8,seed=261127,complex=False)
        settings.update(row);doc["rows"].append(test(assumptions(**settings)));save(path,doc)
    doc["complete"]=True;save(path,doc)
