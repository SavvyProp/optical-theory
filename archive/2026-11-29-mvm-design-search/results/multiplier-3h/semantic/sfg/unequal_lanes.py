"""Allocate fewer expensive polarization tasks and bias physical collection by cost."""
import json
import numpy as np
from polarization_lanes import test
if __name__=='__main__':
    for n in [64,48]:
        for gamma,slope in [(.65,4.),(.35,4.),(.65,2.)]:
            for share in [0.,.125,.25,.375,.5]:
                optimum=np.sqrt(share)/gamma/(np.sqrt(1-share)+np.sqrt(share)/gamma) if share else 0.
                for collect in sorted(set([.5 if share else 0.,round(optimum,4)])):
                    for seed in [101,261126]:
                        z=test(n,2,25,100000,seed,gamma,.15,slope,bands=2,weak_share=share,weak_collect=collect,route_loss_db=.3)
                        print(json.dumps(z,allow_nan=False),flush=True)
