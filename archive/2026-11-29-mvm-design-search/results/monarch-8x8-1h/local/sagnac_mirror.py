"""Validate the mirror-apodized, phase-equalizer-free Sagnac under two input loads."""
import json
from sagnac import PairedCRT,SagnacCRT,HERE,config,run
import numpy as np

if __name__=='__main__':
    with (HERE/'sagnac-mirror.jsonl').open('w') as dst:
        for kind in ('dense','rank-one'):
            for p in (25.,50.):
                for ll in (5.,7.,10.,14.):
                    for low_db in (0.,.2):
                        d=dict(profile='mirror-apodized',length_mm=ll,extra_walk=(.164-3.75034/21)*ll,
                                intrinsic_shg21=20.44*2.1**2,native_db_cm=.76,high_db_cm=.69,mult=2,phase_error=.002)
                        c=config(p,d,8813,calls=4)
                        c.update(equalize=False,equalizer_db=0.,pump_guard=.06,port_db=1.4+low_db,lap_db=.15+low_db,kind=kind)
                        # Real symmetric QPM lets the two counterpropagating
                        # fields use the same batched propagation. No equalizer.
                        r=run(c,PairedCRT)
                        dst.write(json.dumps(dict(config=c,tr_visit_db=low_db,result=r),allow_nan=False)+'\n');dst.flush()
