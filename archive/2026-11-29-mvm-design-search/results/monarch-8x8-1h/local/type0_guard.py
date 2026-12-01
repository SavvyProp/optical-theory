"""Guard the high-frequency programmed envelope for measured longitudinal walkoff."""
import json
from type0_port import HERE,PairedCRT,run,config

with (HERE/'type0-physical-guard.jsonl').open('w') as dst:
    for p in (25.,50.):
        for model in ('sidewall','chen5'):
            if model=='sidewall':
                dev=dict(profile='fit-0',length_mm=21.,mult=3,native_db_cm=.25,high_db_cm=.9,phase_error=.002)
            else:
                ell=5.
                dev=dict(profile='qpm12',length_mm=ell,extra_walk=(.164-3.75034/21)*ell,
                    intrinsic_shg21=20.44*2.1**2,native_db_cm=.76,high_db_cm=.69,mult=4,phase_error=.002)
            for guard in (0.,.05,.12,.23):
                c=config(p,dev,8031,calls=4)
                c['pump_guard']=guard
                r=run(c,PairedCRT)
                dst.write(json.dumps(dict(model=model,config=c,result=r))+'\n');dst.flush()
