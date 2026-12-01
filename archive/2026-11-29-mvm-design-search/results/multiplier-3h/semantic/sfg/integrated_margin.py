"""Held-out independent margin trials of the three-guide 48 and scalable six-guide 72 loops."""
import json
from integrated_native import case
for n,k,l,tm,db,b in [(48,2,2,4,25,100000),(72,6,1,2,27,150000),(96,8,1,3,26,150000)]:
    state=[]
    for seed in [1111,2222,3333,4444,5555,6666]:
        for sl in [4.,1.]:
            prev=[x for x in state if x['slope']==sl]
            if prev:
                # Estimate the required margin from the previous three disjoint matrices.
                margins=[r['gain_margin_db']-min(z[0] for z in r['each_stage_heldout_gain_db_quantiles']) for r in prev[-3:]]
                margin=max(.10,min(.5,max(margins)+.04))
            else:margin=.20
            r=case(n,k,l,tm,db,b,sl,.65,.03,40,.03,seed,'dense',10.,db+3,3.01,True,gain_margin_db=margin)
            r['prior_margin_trial_seeds']=[r['seed'] for r in prev[-3:]]
            state.append(r);print(json.dumps(r,allow_nan=False),flush=True)
