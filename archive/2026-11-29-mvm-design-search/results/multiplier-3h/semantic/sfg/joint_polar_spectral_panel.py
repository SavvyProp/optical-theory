"""Crossed TE/TM and disjoint spectral-band lanes at matched physical frequency budget."""
import json
from polarization_lanes import test
if __name__=='__main__':
    for n in [48,64]:
        for k in [1,2,3]:
            for bands in [2,3]:
                for gamma,slope,eps in [(1.,4.,0.),(.65,4.,.15),(.65,2.,.15)]:
                    for db in [24,25]:
                        print(json.dumps(test(n,k,db,100000,261126,gamma,eps,slope,bands=bands),allow_nan=False),flush=True)
