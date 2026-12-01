"""Refine channel count and native gain with isolated matrix-pair and convergence holdouts."""

import argparse
import itertools
import json
from dark_auxiliary_fwm import HERE
from dark_auxiliary_search import assumptions, save
from dark_parallel_fwm import evaluate


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("direct","returns","holdout","coupling","risk","quadrature","density"))
    args=p.parse_args(); mode=args.mode
    if mode in ("direct","returns"):
        choices=(dict(channels=c,returned=mode=="returns",bright=f,rf=r,trim_db=t)
                 for c,f,r,t in itertools.product((2,4),(.23,.41),(.45,.75),(.21,.31)))
    else:
        prior=[]
        for nm in ("direct","returns"):
            hist=json.loads((HERE/f"multimode-{nm}.json").read_text())["rows"]
            prior.extend(r for r in hist if r["native_two_stage_field_rms"]<=.1 and r["minimum_projected_local_gain_db"]>=0.)
        if prior:
            selection=min(prior,key=lambda r:max(r["per_stage_fj_mac"]))
        else:
            allrows=json.loads((HERE/"multimode-direct.json").read_text())["rows"]
            selection=min(allrows,key=lambda r:r["native_two_stage_field_rms"]+max(0.,-r["minimum_projected_local_gain_db"])/20)
        x=selection["settings"]; base={k:x[k] for k in ("channels","returned","bright","rf","trim_db")}
        if mode=="holdout":
            choices=({**base,"seed":seed,"complex":iq,"inputs":12,"calibrate":8}
                     for seed,iq in itertools.product((261130,261132,261134),(False,True)))
        elif mode=="coupling":
            choices=({**base,"crosstalk":l,"mismatch":m,"inputs":10,"calibrate":8}
                     for l,m in itertools.product((0,.02,.05,.1),(.003,.02)))
        elif mode=="risk":
            choices=({**base,"kerr_imbalance":imb,"sat_pj":sat,"inputs":10,"calibrate":8}
                     for imb,sat in itertools.product((.01,.1,.3),(10.,30.)))
        elif mode=="quadrature":
            choices=({**base,"complex":True,"pad":pad,"accuracy":acc,"inputs":5,"calibrate":5}
                     for pad,acc in ((4,7.),(6,7.),(6,10.)))
        else:
            choices=({**base,"width":n,"inputs":10,"calibrate":8} for n in (16,32,48,64))
    record=dict(mode=mode,complete=False,rows=[])
    path=HERE/f"multimode-{mode}.json"
    for opts in choices:
        opts={"crosstalk":.01,"inputs":6,"calibrate":5,**opts}
        record["rows"].append(evaluate(assumptions(**opts)))
        save(path,record)
    record["complete"]=True;save(path,record)
