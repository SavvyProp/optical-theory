"""Test proportional mask corrections learned on independent bright basis packets."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dark_auxiliary_fwm import HERE, floorplan, relative
from dark_auxiliary_loaded import input_set, matrices, projection_db, run_stage
from dark_auxiliary_search import assumptions


def calibrate(w, a, seed, iterations):
    clean=SimpleNamespace(**vars(a))
    clean.noise=False
    clean.pump_noise=False
    n=len(w)
    rng=np.random.default_rng(seed)
    program=w.astype(complex)
    history=[]
    for _ in range(iterations):
        # All coordinates share a bright packet; a single lit tooth cannot
        # represent the loading of the general dense use case.
        q,_=np.linalg.qr(rng.normal(size=w.shape))
        x=np.sqrt(n)*q
        y,_=run_stage(program,x,clean,seed)
        response=y.T @ x / n
        scalar=np.vdot(w,response)/np.vdot(w,w)
        history.append(dict(coherent_scalar_magnitude=float(abs(scalar)),
                            normalized_response_error=relative(response/scalar,w)))
        program+=.8*(w-response/scalar)
    validation=input_set(rng,12,n,a.complex)
    candidate,_=run_stage(program,validation,a,seed+618)
    return program,history,float(a.trim_db - np.quantile(projection_db(candidate,validation@w.T),a.gain_quantile))


def fitted(a, iterations):
    n=a.width
    w1,w2=matrices(n,a.seed)
    m1,h1,t1=calibrate(w1,a,50213+a.seed,iterations)
    m2,h2,t2=calibrate(w2,a,72123+a.seed,iterations)
    x=input_set(np.random.default_rng(124603+a.seed),a.inputs,n,a.complex)
    y,e1=run_stage(m1,x,a,a.seed+812,amp_trim_db=t1,inject_input_noise=True)
    z,e2=run_stage(m2,y,a,a.seed+340,amp_trim_db=t2)
    return dict(width=n, design="matrix-specific bright-field mask correction",
                independent_vectors=a.inputs, matrix_pair_seed=a.seed, complex_inputs=a.complex,
                learned_masks_iterations=iterations, gain_trims_db=[t1,t2],fit_history=[h1,h2],
                actual_settings=vars(a),
                native_two_stage_field_rms=relative(z,x@w1.T@w2.T),
                worst_sampled_local_gain_db=min(min(projection_db(y,x@w1.T)),min(projection_db(z,y@w2.T))),
                stage_core_fj_mac=[e1["core_fj_mac"],e2["core_fj_mac"]],
                ledgers=[e1["rails_fj_mac"],e2["rails_fj_mac"]],area=floorplan(n,a.pitch,a.returned),
                calibration_burden="Per new matrix per stage: one dense bright orthogonal N-packet set for "
                "each mask update, plus 12 vectors for native gain. Digitization/computation and this optical "
                "metrology are not charged in the reported core energy; reproducible model calibration could "
                "be done off chip and is a distinct assumption.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--bright",type=float,default=.46)
    p.add_argument("--trim",type=float,default=.13)
    p.add_argument("--rf",type=float,default=.6)
    p.add_argument("--iterations",type=int,default=2)
    p.add_argument("--quantile",type=float,default=.25)
    p.add_argument("--inputs",type=int,default=12)
    p.add_argument("--complex",action="store_true")
    p.add_argument("--save",type=Path,required=True)
    v=p.parse_args()
    a=assumptions(width=v.width,seed=v.seed,bright=v.bright,rf=v.rf,trim_db=v.trim,
                  gain_quantile=v.quantile,inputs=v.inputs,complex=v.complex)
    r=fitted(a,v.iterations)
    v.save.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(r["native_two_stage_field_rms"],r["worst_sampled_local_gain_db"],r["stage_core_fj_mac"])
