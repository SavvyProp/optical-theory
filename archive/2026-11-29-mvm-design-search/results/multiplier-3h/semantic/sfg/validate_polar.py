"""Held-out 64-wide dual-polarization/spectral banks under PMD and insertion loss."""
import json
from polarization_lanes import test
if __name__=='__main__':
    for seed in [101,117,159,211,261126]:
        for gamma,slope in [(1.,4.),(.65,4.),(.65,2.)]:
            for ops,cal,loss in [(None,False,0.),(None,False,.5),([.02,.006,.1],False,.5),([.02,.006,.1],True,.5)]:
                r=test(64,2,25,100000,seed,gamma,.15,slope,bands=2,pol_ops=ops,calibrated=cal,route_loss_db=loss,cols=20)
                print(json.dumps(r,allow_nan=False),flush=True)
