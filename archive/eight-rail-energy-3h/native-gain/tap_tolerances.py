"""Calculate coherent 65-return sensitivity of the two-arm tap before matrix precompensation."""
from dataclasses import replace
import json
import math
from pathlib import Path
import numpy as np
from tap_soa import Tap,gain_needed,ports
from tap_cases import plan

HERE=Path(__file__).resolve().parent


def calculate():
    cases={}
    for name,c in plan().items():
        t=Tap(**c['tap']);s=c['soa'];a=10**(-s.get('insertion_db',1.)/20)
        g=gain_needed(t,a,s['signal_net_db']);f,_=ports(t,a,g,g,0.)
        def transfer(ts):
            x,_=ports(ts,a,g,g,0.);r=x/f
            return dict(amplitude_db_after_65=65*20*math.log10(abs(r)),phase_rad_after_65=65*float(np.angle(r)))
        cases[name]=dict(gross_gain_db=10*math.log10(g),
             edge_group_delay_mismatch_fs={str(fs):transfer(replace(t,relative_phase_rad=2*math.pi*1.572e-3*fs)) for fs in (1,5,25,100)},
             common_actual_fraction={str(p):transfer(replace(t,fraction=p)) for p in (.08,.10,.12)})
    return cases


if __name__=='__main__':
    (HERE/'tap-tolerances.json').write_text(json.dumps(calculate(),indent=1)+'\n')
