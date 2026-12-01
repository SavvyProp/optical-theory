import json
from functools import partial
import numpy as np
from integrated_native import case
from autonomous_pump_loop import PumpStage,ActiveBank
for n,k,l,tm,db,br in [(48,2,2,4,25,100000),(72,6,1,2,27,150000)]:
    for seed in [101,159,261126]:
        for u,eff,delay in [(0.,.2,0.),(.95,.2,.003),(.85,.2,.003),(.72,.2,.003),(.85,.35,.003)]:
            ActiveBank.histories.clear()
            z=case(n,k,l,tm,db,br,4.,.65,.03,40.,.03,seed,'dense',10.,db+3,3.01,True,streams=3,gain_margin_db=.12,
                   stage_factory=partial(PumpStage,period=0,eff=eff,saturation=10.,control='template',tau=delay,injection_lock=u))
            h=[v for v in ActiveBank.histories if not v.learn and v.calls>=17];f=1000/(17*n*n)
            z.update(lock_memory_amplitude=u,pump_amplifier_eff=eff,known_loop_delay_ps=delay,
                     detailed_W_wall_fj=[dict(cold=v.paid_seed*f,active_gain=v.paid_active*f,lock_seed=v.paid_lock*f,
                        rms_pump_field_error=np.sqrt(np.mean(v.error))) for v in h])
            print(json.dumps(z,allow_nan=False),flush=True)
