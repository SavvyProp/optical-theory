"""Blind matrix families and paid slope/routing stress for noncyclic diagonal masks."""
import json
from ordinary_diagonals import experiment
if __name__=='__main__':
    for n,k,l,g in [(48,2,2,25),(64,2,2,24),(64,2,3,25)]:
        for seed in [101,117,159,211]:
            for p,sl,tl,route in [('dense',4,4,0),('dense',4,4,.6),('dense',2,2,.6),
                                  ('dense',1,1,.6),('correlated',4,4,0),('complex',4,4,0),('orthogonal',4,4,0)]:
                print(json.dumps(experiment(n,k,l,g,100000,seed,.65,3,cols=24,phase_slope=sl,terminal_slope=tl,route_db=route,profile=p),allow_nan=False),flush=True)
